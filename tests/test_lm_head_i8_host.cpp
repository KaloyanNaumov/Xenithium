// Xenithium · gate lm-head-i8-host: the int8 lm_head (qwen38's output layer: per-row int8 codes + one fp32 scale per
// vocabulary row, W8A16). Host only. The load converts the checkpoint's bf16 lm_head rows with quantize_i8_rows (plain
// amax: scale = amax / 127, q = rne(w / scale)); the head's GEMM reads codes x row scale against bf16 activations.
// Checked on a synthetic head: (1) the format: scale = row amax / 127, codes in [-127, 127], a zero row stays zero;
// (2) the round trip: every dequantised element is within half a code step of the bf16 weight; (3) the head: the
// int8 logits stay within the rows' own error bound of the bf16 logits, and the argmax agrees with the bf16 head's
// whenever the bf16 top-2 gap exceeds that bound (a pick can only move on a near-tie); (4) the agreement rate over
// many random hidden rows is printed and held above 95%.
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

}  // namespace

int main() {
  run(2048, 256, 512, 20261212u);
  run(4096, 512, 256, 20261213u);
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
