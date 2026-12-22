// Xenithium · gate moe-i8-host: the signed int8 routed experts' host side (kernels/moe/i8_experts.hpp, format "w8r1").
// Host only:
//   the quantiser   scale = max|row| / 127, codes round-to-nearest-even in [-127, 127], a zero row -> scale 0;
//   the TP blob     Qwen4-35B-A3B's size on two cards (1,583,104 bytes per card and expert, 15.10 GiB per card for its
//                   10,240 experts), every code and scale of both cards' blobs at the byte the layout names;
//   W8A16           the kernels' reference (i8_gate_up_ref, i8_down_ref) against a double reference on the fp32 weights
//                   the codes were quantised from;
//   W8A8            the int8-activation reference (i8_gate_up_a8_ref, i8_down_a8_ref) against W8A16 on a multi-row tile;
//   the decode grid the 8-bit decode launches' plain code (w8_step.hpp, also the FP8 experts'): the rows of a slot from
//                   its two mask words (rows 0-63), the grid at every shape, each 8-row block of a slot computed once;
//   W8A8 gate_up    the launch's items (a8_item): a work-group of the quantising form is one 64-column scale group of
//                   one (segment, half); its rule (a 16-column maximum per item, their maximum per group) gives the
//                   quantiser launch's codes and scales (i8_quantize_act), zero groups and ties included.
// The device kernels are held to these references by xenithium-test-moe-fp8 (GPU).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/moe/w8_step.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// One expert: fp32 weights (checkpoint orientation) and their int8 codes and scales.
struct Expert {
  int H, I;
  std::vector<float> wg, wu, wd;  // gate, up [I][H]; down [H][I]
  std::vector<int8_t> g, u, d;
  std::vector<float> gs, us, ds;
  k::I8ExpertSrc view() const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data()}; }
};

Expert make_expert(int H, int I, uint32_t seed) {
  Expert e{H, I, {}, {}, {}, {}, {}, {}, {}, {}, {}};
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.02f);
  const size_t n = static_cast<size_t>(H) * I;
  e.wg.resize(n), e.wu.resize(n), e.wd.resize(n);
  for (auto *w : {&e.wg, &e.wu, &e.wd})
    for (auto &v : *w) v = nd(rng);
  e.g.resize(n), e.u.resize(n), e.d.resize(n);
  e.gs.resize(static_cast<size_t>(I)), e.us.resize(static_cast<size_t>(I)), e.ds.resize(static_cast<size_t>(H));
  k::i8_quantize_rows(e.wg.data(), I, H, e.g.data(), e.gs.data());
  k::i8_quantize_rows(e.wu.data(), I, H, e.u.data(), e.us.data());
  k::i8_quantize_rows(e.wd.data(), H, I, e.d.data(), e.ds.data());
  return e;
}

std::vector<float> bf16_rows(int rows, int cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(rows) * cols);
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(nd(rng)));
  return x;
}

double rel_l2(const std::vector<float> &got, const std::vector<double> &ref) {
  double e2 = 0, r2 = 0;
  for (size_t i = 0; i < ref.size(); ++i) e2 += (got[i] - ref[i]) * (got[i] - ref[i]), r2 += ref[i] * ref[i];
  return std::sqrt(e2 / std::max(r2, 1e-300));
}
std::vector<double> as_double(const std::vector<float> &v) { return {v.begin(), v.end()}; }

void test_quantiser() {
  const int rows = 4, cols = 6;
  // row 0: its largest magnitude is negative; row 1: ties at half a step; row 2: all zero; row 3: one value
  const std::vector<float> w = {0.5f, -1.27f, 0.01f,  0.f, 1.f,  -0.004f,
                                127.f, 0.5f,  1.5f,  2.5f, -0.5f, -1.5f,
                                0.f,  0.f,   0.f,   0.f,  0.f,  0.f,
                                0.f,  0.f,   3e-5f, 0.f,  0.f,  0.f};
  std::vector<int8_t> c(static_cast<size_t>(rows) * cols);
  std::vector<float> s(static_cast<size_t>(rows));
  double ref2 = 0;
  const double err2 = k::i8_quantize_rows(w.data(), rows, cols, c.data(), s.data(), &ref2);
  expect(s[0] == 1.27f / 127.0f && s[1] == 1.f && s[2] == 0.f && s[3] == 3e-5f / 127.0f, "quantiser: scale = max|row| / 127, 0 for a zero row");
  expect(c[1] == -127 && c[6] == 127 && c[20] == 127, "quantiser: the row's largest magnitude is code +-127");
  expect(c[7] == 0 && c[8] == 2 && c[9] == 2 && c[10] == 0 && c[11] == -2, "quantiser: ties round to the even code");
  bool zero = true, bounded = true;
  double sum2 = 0, e2 = 0;
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < cols; ++i) {
      const size_t at = static_cast<size_t>(r) * cols + i;
      if (r == 2) zero &= c[at] == 0;
      const double d = static_cast<double>(c[at]) * s[static_cast<size_t>(r)] - w[at];
      bounded &= c[at] >= -127 && std::fabs(d) <= 0.5 * s[static_cast<size_t>(r)] * (1 + 1e-6);
      sum2 += static_cast<double>(w[at]) * w[at], e2 += d * d;
    }
  expect(zero, "quantiser: a zero row has zero codes");
  expect(bounded, "quantiser: codes in [-127, 127], each value within half a step");
  expect(std::fabs(err2 - e2) <= 1e-12 * sum2 && std::fabs(ref2 - sum2) <= 1e-12 * sum2, "quantiser: returns the squared error and the squared norm");
}

void test_layout_and_pack() {
  constexpr int kQ4Hidden = 2048, kQ4Inter = 512, kQ4Layers = 40, kQ4Experts = 256;
  const k::I8ExpertLayout q4 = k::i8_expert_layout(kQ4Hidden, kQ4Inter, 2);
  const double gib = static_cast<double>(q4.stride) * kQ4Layers * kQ4Experts / (1ull << 30);
  char what[200];
  std::snprintf(what, sizeof what, "layout: Qwen4-35B-A3B on two cards is %zu bytes per card and expert (want 1583104), %.2f GiB per card (want 15.10)",
                q4.stride, gib);
  expect(q4.stride == 1583104 && q4.bytes == q4.stride && std::fabs(gib - 15.10) < 0.005, what);
  bool refused = false;
  try {
    k::i8_expert_layout(2560, 640, 4);  // 160 columns per card
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "layout: a card slice that is not whole 128-column blocks is refused");

  const int H = 256, I = 512;
  const Expert e = make_expert(H, I, 7u);
  const k::I8ExpertLayout l = k::i8_expert_layout(H, I, 2);
  const int IC = I / 2, TI = IC / 16, T = H / 16;
  auto in_block = [](int kk, int lane) {  // the header's rule: call j = k / 16, byte (kin / 2) * 32 + lane * 2 + (kin & 1)
    const int j = (kk % 128) / 16, kin = kk % 16;
    return static_cast<size_t>(j) * 256 + static_cast<size_t>(kin / 2) * 32 + static_cast<size_t>(lane) * 2 + static_cast<size_t>(kin & 1);
  };
  bool ok = l.stride % 1024 == 0;
  std::vector<uint8_t> blob(l.stride, 0xAA);
  for (int c = 0; c < 2; ++c) {
    k::i8_pack_expert(l, e.view(), c, blob.data());
    for (int n = 0; n < IC; ++n)
      for (int kk = 0; kk < H; ++kk) {
        const size_t blk = static_cast<size_t>(kk / 128) * 2 * TI + static_cast<size_t>(n / 16), at = static_cast<size_t>(c * IC + n) * H + kk;
        ok &= static_cast<int8_t>(blob[l.gu_codes + blk * 2048 + in_block(kk, n % 16)]) == e.g[at];
        ok &= static_cast<int8_t>(blob[l.gu_codes + (blk + TI) * 2048 + in_block(kk, n % 16)]) == e.u[at];
      }
    for (int n = 0; n < H; ++n)
      for (int kk = 0; kk < IC; ++kk) {
        const size_t blk = static_cast<size_t>(kk / 128) * T + static_cast<size_t>(n / 16);
        ok &= static_cast<int8_t>(blob[l.dn_codes + blk * 2048 + in_block(kk, n % 16)]) == e.d[static_cast<size_t>(n) * I + c * IC + kk];
      }
    const auto *gus = reinterpret_cast<const float *>(blob.data() + l.gu_scales);
    const auto *dns = reinterpret_cast<const float *>(blob.data() + l.dn_scales);
    for (int n = 0; n < IC; ++n) ok &= gus[n] == e.gs[static_cast<size_t>(c * IC + n)] && gus[IC + n] == e.us[static_cast<size_t>(c * IC + n)];
    for (int n = 0; n < H; ++n) ok &= dns[n] == e.ds[static_cast<size_t>(n)];
    for (size_t i = l.bytes; i < l.stride; ++i) ok &= blob[i] == 0;
  }
  expect(ok, "packer: both cards' blobs hold every code and scale where the layout says, the padding zero");
}

// W8A16 against the fp32 weights, and W8A8 against W8A16, on `rows` rows of one expert on two cards.
void test_references() {
  const int H = 512, I = 256, rows = 8;
  const Expert e = make_expert(H, I, 11u);
  const k::I8ExpertLayout l = k::i8_expert_layout(H, I, 2);
  const int IC = l.span.len;
  const std::vector<float> x = bf16_rows(rows, H, 12u);
  double worst_h = 0, worst_y = 0, worst_h8 = 0, worst_y8 = 0;
  for (int c = 0; c < 2; ++c) {
    // the double reference on the fp32 weights, with the kernels' rounding points (g, u, h in bf16)
    std::vector<double> h_ref(static_cast<size_t>(rows) * IC), y_ref(static_cast<size_t>(rows) * H);
    std::vector<float> h_fp(h_ref.size());
    for (int r = 0; r < rows; ++r) {
      for (int n = 0; n < IC; ++n) {
        double g = 0, u = 0;
        for (int kk = 0; kk < H; ++kk) {
          const size_t at = static_cast<size_t>(c * IC + n) * H + kk;
          g += static_cast<double>(x[static_cast<size_t>(r) * H + kk]) * e.wg[at], u += static_cast<double>(x[static_cast<size_t>(r) * H + kk]) * e.wu[at];
        }
        const float gb = k::bf16_value(k::bf16_bits(static_cast<float>(g))), ub = k::bf16_value(k::bf16_bits(static_cast<float>(u)));
        h_fp[static_cast<size_t>(r) * IC + n] = k::bf16_value(k::bf16_bits(gb / (1.f + std::exp(-gb)) * ub));
        h_ref[static_cast<size_t>(r) * IC + n] = h_fp[static_cast<size_t>(r) * IC + n];
      }
      for (int n = 0; n < H; ++n) {
        double y = 0;
        for (int kk = 0; kk < IC; ++kk) y += static_cast<double>(h_fp[static_cast<size_t>(r) * IC + kk]) * e.wd[static_cast<size_t>(n) * I + c * IC + kk];
        y_ref[static_cast<size_t>(r) * H + n] = y;
      }
    }
    const k::I8GateUpRef gu = k::i8_gate_up_ref(l, e.view(), c, x.data(), rows);
    const k::I8DownRef dn = k::i8_down_ref(l, e.view(), c, h_fp.data(), rows, false);
    worst_h = std::max(worst_h, rel_l2(gu.h, h_ref));
    worst_y = std::max(worst_y, rel_l2(dn.y, y_ref));
    // W8A8 against W8A16: the same codes, int8 activations; down from the W8A16 h (y in bf16 on both)
    const k::I8GateUpRef gu8 = k::i8_gate_up_a8_ref(l, e.view(), c, x.data(), rows);
    const k::I8DownRef dn16 = k::i8_down_ref(l, e.view(), c, gu.h.data(), rows, true);
    const k::I8DownRef dn8 = k::i8_down_a8_ref(l, e.view(), c, gu.h.data(), rows);
    worst_h8 = std::max(worst_h8, rel_l2(gu8.h, as_double(gu.h)));
    worst_y8 = std::max(worst_y8, rel_l2(dn8.y, as_double(dn16.y)));
  }
  // Uniform rounding of a normal row to 127 steps of its maximum leaves about 1 % of its norm; int8 activations the same
  // again per 128 / 64 values. The bounds are twice the measured errors (h 0.0126, y 0.0069; W8A8 h 0.0109, y 0.0108).
  constexpr double kW8A16HBound = 0.025, kW8A16YBound = 0.014, kW8A8HBound = 0.022, kW8A8YBound = 0.022;
  char what[240];
  std::snprintf(what, sizeof what, "W8A16 reference vs the fp32 weights: h rel L2 %.4f (bound %.3f), y %.4f (bound %.3f)", worst_h, kW8A16HBound, worst_y,
                kW8A16YBound);
  expect(worst_h <= kW8A16HBound && worst_y <= kW8A16YBound, what);
  std::snprintf(what, sizeof what, "W8A8 reference vs W8A16 on %d rows: h rel L2 %.4f (bound %.3f), y %.4f (bound %.3f)", rows, worst_h8, kW8A8HBound,
                worst_y8, kW8A8YBound);
  expect(worst_h8 <= kW8A8HBound && worst_y8 <= kW8A8YBound, what);
  expect(worst_h > 0 && worst_h8 > 0 && worst_y8 > 0, "the references differ from what they are compared with (the comparisons are not of a value with itself)");
}
// The decode launches' rows and grid (w8_step.hpp).
void test_step_grid() {
  namespace w8 = k::w8;
  std::mt19937 rng(31u);
  // mask_rows: the M rows after `skip`, ascending over both words, the tail repeating the last row
  bool rows_ok = true;
  auto check_mask = [&](uint32_t lo, uint32_t hi) {
    std::vector<int> want;
    for (int r = 0; r < 64; ++r)
      if (((r < 32 ? lo >> r : hi >> (r - 32)) & 1u) != 0u) want.push_back(r);
    for (int skip = 0; skip < static_cast<int>(want.size()); skip += w8::kR) {
      auto same = [&]<int M>() {
        int got[M];
        w8::mask_rows<M>(lo, hi, skip, got);
        for (int i = 0; i < M; ++i) rows_ok &= got[i] == want[std::min<size_t>(static_cast<size_t>(skip + i), want.size() - 1)];
      };
      same.template operator()<1>(), same.template operator()<2>(), same.template operator()<4>(), same.template operator()<8>();
    }
  };
  for (int r : {0, 31, 32, 33, 63}) check_mask(r < 32 ? 1u << r : 0u, r < 32 ? 0u : 1u << (r - 32));  // one row, either word
  check_mask(0x80000000u, 0x1u), check_mask(~0u, ~0u), check_mask(~0u, 0u), check_mask(0u, ~0u), check_mask(0xffu, 0xff000000u);
  for (int i = 0; i < 2000; ++i) {
    uint32_t lo = rng(), hi = rng();
    if (i % 3 == 0) lo &= rng() & rng(), hi &= rng() & rng();  // sparse slots (a slot has 2 rows on average)
    if ((lo | hi) != 0u) check_mask(lo, hi);
  }
  expect(rows_ok, "decode grid: a slot's rows from its two mask words, rows 0-63, at every block and row tier");

  // step_grid: the shared slot's rows lead; a slot's blocks are the grid's rows (<= 32 rows) or its own loop (64 rows)
  bool grid_ok = true;
  for (int shape : {4, 8, 16, 32, 64})
    for (int step_rows = 1; step_rows <= shape; ++step_rows)
      for (const bool shared : {false, true}) {
        const int live = step_rows * 8;
        const w8::StepGrid g = w8::step_grid(shape, step_rows, live, shared);
        grid_ok &= g.wide == (shape == 64) && g.shared_rows == (shared ? (step_rows + 7) / 8 : 0) && g.rows0() == g.shared_rows + live * g.slot_rows;
        // every 8-row block of a slot with c rows is computed by one work-group row, as the kernels walk them
        for (int c = 1; c <= step_rows; ++c) {
          std::vector<int> seen(static_cast<size_t>((c + 7) / 8), 0);
          for (int v = 0; v < g.slot_rows; ++v)
            for (int b = v % g.slot_rows; b * w8::kR < c; b += g.slot_rows) ++seen[static_cast<size_t>(b)];
          for (int n : seen) grid_ok &= n == 1;
        }
      }
  expect(grid_ok, "decode grid: shapes 4-64, steps of 1-64 rows: the shared rows lead, each block of a slot is computed once");
  expect(w8::step_grid(64, 64, 256, true).rows0() == 8 + 256 && w8::step_grid(32, 32, 256, true).rows0() == 4 + 256 * 4,
         "decode grid: the 64-row shape launches one grid row per slot (264 with the shared slot's 8), the 32-row shape four");
}

// The W8A8 gate_up's items and the quantising form's rule.
void test_a8_quant() {
  namespace w8 = k::w8;
  bool items_ok = true;
  for (int TI : {8, 16, 32}) {
    const int segs = 3;
    std::vector<int> seen(static_cast<size_t>(segs) * 2 * TI, 0);
    for (size_t gid = 0; gid < seen.size(); ++gid) {
      const w8::A8Item it = w8::a8_item(gid, TI), first = w8::a8_item(gid / w8::kA8QuantTiles * w8::kA8QuantTiles, TI);
      items_ok &= it.seg == first.seg && it.half == first.half && it.tile / w8::kA8QuantTiles == first.tile / w8::kA8QuantTiles &&
                  it.tile == first.tile + static_cast<int>(gid % w8::kA8QuantTiles);
      ++seen[(static_cast<size_t>(it.seg) * 2 + it.half) * TI + it.tile];
    }
    for (int n : seen) items_ok &= n == 1;
  }
  expect(items_ok, "W8A8 gate_up: a work-group of four items is one 64-column group of one (segment, half); every tile once");

  // The rule: an item has 16 columns of a row; the group's maximum is the maximum of its four items' maxima.
  const int rows = 6, cols = 256, G = k::kI8HGroup, T = w8::kW;
  std::vector<float> h = bf16_rows(rows, cols, 41u);
  for (int i = 0; i < G; ++i) h[static_cast<size_t>(1) * cols + G + i] = 0.f;  // row 1, group 1: zeros
  for (int i = 0; i < G; ++i) h[static_cast<size_t>(2) * cols + i] = i == 37 ? -127.f : 0.5f * static_cast<float>(i % 9);  // ties (inv = 1)
  for (int g = 0; g < 4; ++g) h[static_cast<size_t>(3) * cols + g * G + g * T + 5] = 50.f;  // the maximum in each of the four items
  std::vector<int8_t> want(h.size()), got(h.size());
  std::vector<float> want_s(static_cast<size_t>(rows) * (cols / G)), got_s(want_s.size(), -1.f);
  k::i8_quantize_act(h.data(), rows, cols, G, want.data(), want_s.data());
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < cols / G; ++g) {
      float am[w8::kA8QuantTiles], amax = 0.f;
      for (int t = 0; t < w8::kA8QuantTiles; ++t) {
        am[t] = 0.f;
        for (int i = 0; i < T; ++i) am[t] = std::max(am[t], std::fabs(h[static_cast<size_t>(r) * cols + g * G + t * T + i]));
      }
      for (float a : am) amax = std::max(amax, a);
      const float inv = amax > 0.f ? 127.f / amax : 0.f;
      for (int i = 0; i < G; ++i)
        got[static_cast<size_t>(r) * cols + g * G + i] =
            static_cast<int8_t>(std::clamp(std::nearbyint(h[static_cast<size_t>(r) * cols + g * G + i] * inv), -127.f, 127.f));
      got_s[static_cast<size_t>(r) * (cols / G) + g] = amax > 0.f ? amax / 127.f : 0.f;
    }
  expect(got == want && got_s == want_s, "W8A8 gate_up: the per-item maxima give the quantiser's codes and scales");
  const int8_t *t2 = want.data() + static_cast<size_t>(2) * cols;
  expect(want_s[static_cast<size_t>(1) * (cols / G) + 1] == 0.f && want[static_cast<size_t>(1) * cols + G + 3] == 0 && t2[1] == 0 && t2[3] == 2 && t2[5] == 2 &&
             t2[7] == 4 && t2[37] == -127,
         "W8A8 gate_up: a zero group has scale 0 and codes 0; ties round to the even code");
}

}  // namespace

int main() {
  test_quantiser();
  test_layout_and_pack();
  test_references();
  test_step_grid();
  test_a8_quant();
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
