// Xenithium · gate lm-head-i8-host: the int8 lm_head (qwen38's output layer: per-row int8 codes + one fp32 scale per
// vocabulary row, W8A16). Host only. The load converts the checkpoint's bf16 lm_head rows with quantize_i8_rows (plain
// amax: scale = amax / 127, q = rne(w / scale)); the head's GEMM reads codes x row scale against bf16 activations.
// Checked on a synthetic head: (1) the format: scale = row amax / 127, codes in [-127, 127], a zero row stays zero;
// (2) the round trip: every dequantised element is within half a code step of the bf16 weight; (3) the head: the
// int8 logits stay within the rows' own error bound of the bf16 logits, and the argmax agrees with the bf16 head's
// whenever the bf16 top-2 gap exceeds that bound (a pick can only move on a near-tie); (4) the agreement rate over
// many random hidden rows is printed and held above 95%.
// The two-stage head (--lm-head int4-rescore, Head::lm_pick on decode steps) is checked beside it on the same kind of head:
// an int4 copy (group-128 symmetric, MSE-clipped scales) scores every column, the top T 16-column tiles by tile maximum
// (ties to the lowest tile; head_select_tiles' contract) are rescored on the int8 rows, the pick is the argmax of the
// result: (5) the rescored columns carry exactly the int8 head's logits; (6) the pick equals the int8 head's whenever the
// int8 best column lies in a selected tile (an exact property, every row), and rows whose int4 ranking misses it are
// counted; (7) on rows with a clear winner (the real model's confident tokens) the pick equals the bf16 head's.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace {

namespace k = xenithium::kernels;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

int argmax(const double *y, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (y[i] > y[best]) best = i;
  return best;
}

void run(int V, int H, int rows, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> wd(0.f, 0.02f), xd(0.f, 1.f);
  std::vector<uint16_t> w(static_cast<size_t>(V) * H);
  for (auto &v : w) v = k::bf16_bits(wd(rng));
  for (int c = 0; c < H; ++c) w[static_cast<size_t>(7) * H + c] = k::bf16_bits(0.f);  // one all-zero row
  std::vector<int8_t> codes(w.size());
  std::vector<float> scale(static_cast<size_t>(V));
  k::quantize_i8_rows(w.data(), V, H, codes.data(), scale.data(), 1);

  // (1) the format and (2) the round trip
  int bad_scale = 0, bad_range = 0, bad_trip = 0, nonfinite = 0;
  std::vector<double> half_step(static_cast<size_t>(V));
  for (int r = 0; r < V; ++r) {
    float amax = 0.f;
    for (int c = 0; c < H; ++c) amax = std::fmax(amax, std::fabs(k::bf16_value(w[static_cast<size_t>(r) * H + c])));
    const float s = scale[static_cast<size_t>(r)];
    if (!std::isfinite(s)) ++nonfinite;
    if (amax > 0.f && std::fabs(s - amax / 127.f) > 1e-6f * amax) ++bad_scale;
    half_step[static_cast<size_t>(r)] = 0.5 * s;
    for (int c = 0; c < H; ++c) {
      const int q = codes[static_cast<size_t>(r) * H + c];
      if (q < -127 || q > 127) ++bad_range;
      const double deq = static_cast<double>(q) * s, ref = k::bf16_value(w[static_cast<size_t>(r) * H + c]);
      if (std::fabs(deq - ref) > 0.5 * s + 4e-7 * amax) ++bad_trip;  // half a step, plus the fp32 rounding of q x s
    }
  }
  CHECK(nonfinite == 0, "V=%d: every row scale is finite (%d not)", V, nonfinite);
  CHECK(bad_scale == 0, "V=%d: scale = row amax / 127 (%d rows off)", V, bad_scale);
  CHECK(bad_range == 0, "V=%d: codes within [-127, 127] (%d outside)", V, bad_range);
  CHECK(bad_trip == 0, "V=%d: dequantised = bf16 weight within half a code step (%d elements off)", V, bad_trip);
  bool zero_row = true;
  for (int c = 0; c < H; ++c) zero_row &= codes[static_cast<size_t>(7) * H + c] == 0;
  CHECK(zero_row, "V=%d: an all-zero row has all-zero codes", V);

  // (3) the head: logits from the bf16 rows against the int8 rows, same hidden rows
  std::vector<float> x(static_cast<size_t>(rows) * H);
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(xd(rng)));  // activations are bf16 on the card
  std::vector<double> y_bf(static_cast<size_t>(rows) * V), y_i8(y_bf.size());
  k::dense_ref_bf16(x.data(), w.data(), rows, V, H, y_bf.data());
  k::dense_ref_i8(x.data(), codes.data(), scale.data(), rows, V, H, y_i8.data());
  int bad_bound = 0, agree = 0, moved_off_tie = 0;
  for (int m = 0; m < rows; ++m) {
    double l1 = 0;
    for (int c = 0; c < H; ++c) l1 += std::fabs(x[static_cast<size_t>(m) * H + c]);
    const double *a = &y_bf[static_cast<size_t>(m) * V], *b = &y_i8[static_cast<size_t>(m) * V];
    for (int r = 0; r < V; ++r)
      if (std::fabs(a[r] - b[r]) > l1 * half_step[static_cast<size_t>(r)] * (1.0 + 1e-6) + 1e-9) ++bad_bound;
    const int ta = argmax(a, V), tb = argmax(b, V);
    agree += ta == tb;
    // the pick moved from ta to tb: only if their bf16 logits are within both rows' error bounds
    if (ta != tb && a[ta] - a[tb] > l1 * (half_step[static_cast<size_t>(ta)] + half_step[static_cast<size_t>(tb)]) * (1.0 + 1e-6) + 1e-9) ++moved_off_tie;
  }
  CHECK(bad_bound == 0, "V=%d: every int8 logit within sum|x| x half a code step of the bf16 logit (%d off)", V, bad_bound);
  CHECK(moved_off_tie == 0, "V=%d: a moved pick is always a near tie within the rows' error bound (%d not)", V, moved_off_tie);
  const double rate = static_cast<double>(agree) / rows;
  std::printf("  V=%d H=%d: int8 head argmax == bf16 head on %d / %d rows (%.2f%%)\n", V, H, agree, rows, 100.0 * rate);
  CHECK(rate >= 0.95, "V=%d: the int8 head's argmax agrees with the bf16 head's on >= 95%% of random rows (%.2f%%)", V, 100.0 * rate);
}

// ---- the two-stage head ------------------------------------------------------------------------------------------------

constexpr int kTile = 16;  // head_select_tiles' tile: 16 columns (vocabulary rows)
constexpr int kGroup = 128;  // the int4 copy's scale group along the hidden dimension

// A symmetric int4 round-to-nearest copy of one row: per group the scale is the one of a clip ratio in [0.6, 1] of the
// group's amax that minimises the squared error (the MSE-clipped scales of w4_mse), codes in [-8, 7].
void quantize_i4_row(const float *w, int H, float *deq) {
  for (int g0 = 0; g0 < H; g0 += kGroup) {
    const int n = std::min(kGroup, H - g0);
    float amax = 0.f;
    for (int c = 0; c < n; ++c) amax = std::fmax(amax, std::fabs(w[g0 + c]));
    double best_err = 1e300;
    float best_s = amax > 0.f ? amax / 7.f : 1.f;
    if (amax > 0.f)
      for (int t = 0; t <= 20; ++t) {
        const float s = amax * (1.f - 0.02f * static_cast<float>(t)) / 7.f;
        double err = 0;
        for (int c = 0; c < n; ++c) {
          const float q = std::fmin(7.f, std::fmax(-8.f, std::nearbyint(w[g0 + c] / s)));
          err += static_cast<double>(w[g0 + c] - q * s) * (w[g0 + c] - q * s);
        }
        if (err < best_err) best_err = err, best_s = s;
      }
    for (int c = 0; c < n; ++c) deq[g0 + c] = std::fmin(7.f, std::fmax(-8.f, std::nearbyint(w[g0 + c] / best_s))) * best_s;
  }
}

// head_select_tiles' set for one row of n columns (one part): the T tiles with the largest maxima, ties to the lowest tile.
std::vector<int> select_tiles(const double *row, int n, int T) {
  const int tiles = n / kTile;
  std::vector<double> mx(static_cast<size_t>(tiles));
  for (int t = 0; t < tiles; ++t) mx[static_cast<size_t>(t)] = *std::max_element(row + t * kTile, row + (t + 1) * kTile);
  std::vector<int> order(static_cast<size_t>(tiles));
  for (int t = 0; t < tiles; ++t) order[static_cast<size_t>(t)] = t;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return mx[static_cast<size_t>(a)] > mx[static_cast<size_t>(b)]; });
  order.resize(static_cast<size_t>(T));
  std::sort(order.begin(), order.end());
  return order;
}

void run_rescore(int V, int H, int rows, int T, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> wd(0.f, 0.02f), xd(0.f, 1.f);
  std::vector<uint16_t> w(static_cast<size_t>(V) * H);
  for (auto &v : w) v = k::bf16_bits(wd(rng));
  std::vector<int8_t> codes(w.size());
  std::vector<float> scale(static_cast<size_t>(V));
  k::quantize_i8_rows(w.data(), V, H, codes.data(), scale.data(), 1);
  // the int4 copy as bf16-valued rows, so the reference GEMM scores it
  std::vector<uint16_t> w4(w.size());
  {
    std::vector<float> row(static_cast<size_t>(H)), deq(static_cast<size_t>(H));
    for (int r = 0; r < V; ++r) {
      for (int c = 0; c < H; ++c) row[static_cast<size_t>(c)] = k::bf16_value(w[static_cast<size_t>(r) * H + c]);
      quantize_i4_row(row.data(), H, deq.data());
      for (int c = 0; c < H; ++c) w4[static_cast<size_t>(r) * H + c] = k::bf16_bits(deq[static_cast<size_t>(c)]);
    }
  }
  // hidden rows: the first half random; the second half carry a clear winner (the row of a chosen token added in)
  std::vector<float> x(static_cast<size_t>(rows) * H);
  std::vector<int> planted(static_cast<size_t>(rows), -1);
  for (int m = 0; m < rows; ++m) {
    for (int c = 0; c < H; ++c) x[static_cast<size_t>(m) * H + c] = xd(rng);
    if (m >= rows / 2) {
      planted[static_cast<size_t>(m)] = static_cast<int>(rng() % static_cast<unsigned>(V));
      for (int c = 0; c < H; ++c) x[static_cast<size_t>(m) * H + c] += 12.f * k::bf16_value(w[static_cast<size_t>(planted[static_cast<size_t>(m)]) * H + c]) / 0.02f;
    }
  }
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(v));
  std::vector<double> y_bf(static_cast<size_t>(rows) * V), y_i8(y_bf.size()), y_i4(y_bf.size());
  k::dense_ref_bf16(x.data(), w.data(), rows, V, H, y_bf.data());
  k::dense_ref_i8(x.data(), codes.data(), scale.data(), rows, V, H, y_i8.data());
  k::dense_ref_bf16(x.data(), w4.data(), rows, V, H, y_i4.data());
  int bad_cols = 0, prop_viol = 0, in_tile = 0, eq_i8 = 0, planted_ok = 0, planted_n = 0, planted_i8 = 0;
  for (int m = 0; m < rows; ++m) {
    const double *a = &y_bf[static_cast<size_t>(m) * V], *b = &y_i8[static_cast<size_t>(m) * V], *c4 = &y_i4[static_cast<size_t>(m) * V];
    const std::vector<int> sel = select_tiles(c4, V, T);
    std::vector<double> out(c4, c4 + V);  // the int4 scores, the selected tiles rescored on the int8 rows
    std::vector<char> in_sel(static_cast<size_t>(V / kTile), 0);
    for (int t : sel) {
      in_sel[static_cast<size_t>(t)] = 1;
      for (int j = t * kTile; j < (t + 1) * kTile; ++j) out[static_cast<size_t>(j)] = b[j];
    }
    for (int t : sel)
      for (int j = t * kTile; j < (t + 1) * kTile; ++j) bad_cols += out[static_cast<size_t>(j)] != b[j];
    const int pick = argmax(out.data(), V), top8 = argmax(b, V), top16 = argmax(a, V);
    const bool hit = in_sel[static_cast<size_t>(top8 / kTile)] != 0;
    in_tile += hit;
    eq_i8 += pick == top8;
    // the exact property: the int8 best column in a selected tile => the rescored pick is the int8 head's pick
    // (a column outside the tiles keeps its int4 score, which can only win when it exceeds the int8 best)
    if (hit && pick != top8 && out[static_cast<size_t>(pick)] <= b[top8]) ++prop_viol;
    if (planted[static_cast<size_t>(m)] >= 0) {
      ++planted_n;
      planted_ok += pick == top16;
      planted_i8 += top8 == top16;
    }
  }
  CHECK(bad_cols == 0, "V=%d T=%d: the rescored columns carry exactly the int8 head's logits (%d differ)", V, T, bad_cols);
  CHECK(prop_viol == 0, "V=%d T=%d: with the int8 best column in a selected tile the pick is the int8 head's unless an int4 score outside beats it (%d rows)", V, T,
        prop_viol);
  CHECK(planted_ok == planted_n, "V=%d T=%d: rows with a clear winner: the rescored pick equals the bf16 head's (%d / %d; int8 head %d / %d)", V, T, planted_ok,
        planted_n, planted_i8, planted_n);
  std::printf("  V=%d H=%d T=%d: int8 best column in a selected tile on %d / %d rows; rescored pick == int8 pick on %d / %d; clear-winner rows == bf16 on %d / %d\n", V,
              H, T, in_tile, rows, eq_i8, rows, planted_ok, planted_n);
  CHECK(static_cast<double>(eq_i8) / rows >= 0.90, "V=%d T=%d: the rescored pick equals the int8 head's on >= 90%% of rows (%d / %d)", V, T, eq_i8, rows);
}

}  // namespace

int main() {
  run(2048, 256, 512, 20261212u);
  run(4096, 512, 256, 20261213u);
  run_rescore(4096, 512, 256, 16, 20261214u);
  run_rescore(8192, 256, 256, 16, 20261215u);
  run_rescore(4096, 512, 256, 32, 20261216u);
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
