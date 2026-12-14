// Xenithium · gate moe-a8-group-host: decode W4A8's h scale group (moe.cpp gate_up8g / down, A8). Host only, no card:
//   the rules     moe_decode's shape rules (moe_a8_inter_ok / _rows_ok / _rot_ok, the ones it throws by): TP4's 160
//                 columns a card have a 32-column group, TP2's 320 and the one-card shapes keep 64, the step stays at
//                 32 rows, rot needs the 64-column group; the h scale buffer is sized by the group (moe_hs_elems);
//   the plan      the epilogue plan at two tiles a work-group (the 32-column group): items, SLM bytes, fit, and the
//                 four-tile plan unchanged (TP2's code path);
//   the math      the kernels' quantise rule (s = amax / 127, q = rne(h x 127 / amax) clamped to +-127, an all-zero
//                 block q = 0 s = 0) over a down projection of int4 weights with 128-k group scales: the 32- and the
//                 64-column group against the exact (W4A16) sum: a losslessly quantised h is exact at either group,
//                 and on random h the error is bounded and the finer group is no worse (max abs / relative rms).
// The device kernels are held to the separate quantiser launch and to the reference by xenithium-test-moe (GPU).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/a8_gate_up_split.hpp"
#include "xenithium/kernels/moe/a8_group.hpp"

namespace k = xenithium::kernels;
namespace s = xenithium::kernels::a8split;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// The kernels' rule (rot_quant.hpp quant_block) in plain float: one block of G values.
void quant_block(const float *v, int G, int8_t *q, float *sv) {
  float amax = 0.f;
  for (int i = 0; i < G; ++i) amax = std::max(amax, std::fabs(v[i]));
  *sv = 0.f;
  for (int i = 0; i < G; ++i) q[i] = 0;
  if (amax > 0.f) {
    const float inv = 127.f / amax;
    *sv = amax / 127.f;
    for (int i = 0; i < G; ++i) {
      const float t = std::nearbyint(v[i] * inv);  // round to nearest even
      q[i] = static_cast<int8_t>(std::max(-127.f, std::min(127.f, t)));
    }
  }
}

struct Stats {
  double max_abs = 0, sum_sq_err = 0, sum_sq_ref = 0;
  double rel_rms() const { return std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-30)); }
};

// y[n] = sum_k w[n][k] * h[k], w = (q4 - 8) * scale[n][k / 128]. Exact (W4A16: h in double) against the W4A8 form with
// h's scale group G: per group g, (sum_k q4s[k] * qh[k]) * s_h[g] * scale (the kernels' acc += (float(int32) * sa) * sw).
struct Down {
  int N, I;
  std::vector<int> w4;      // [N][I], 0..15
  std::vector<float> scale;  // [N][I / 128 rounded up]
  float sc(int n, int k) const { return scale[static_cast<size_t>(n) * ((I + 127) / 128) + k / 128]; }
};

void run(const Down &d, const std::vector<float> &h, int G, Stats &st) {
  const int NG = d.I / G;
  std::vector<int8_t> qh(d.I);
  std::vector<float> sh(NG);
  for (int g = 0; g < NG; ++g) quant_block(&h[static_cast<size_t>(g) * G], G, &qh[static_cast<size_t>(g) * G], &sh[g]);
  for (int n = 0; n < d.N; ++n) {
    double exact = 0, a8 = 0;
    for (int k = 0; k < d.I; ++k) exact += static_cast<double>(d.sc(n, k)) * (d.w4[static_cast<size_t>(n) * d.I + k] - 8) * h[k];
    for (int g = 0; g < NG; ++g) {
      // a group lies inside one 128-k scale group: G divides 128
      int32_t isum = 0;
      for (int i = 0; i < G; ++i) isum += (d.w4[static_cast<size_t>(n) * d.I + g * G + i] - 8) * qh[static_cast<size_t>(g) * G + i];
      a8 += static_cast<double>(static_cast<float>(isum) * sh[g]) * d.sc(n, g * G);
    }
    const double e = a8 - exact;
    st.max_abs = std::max(st.max_abs, std::fabs(e));
    st.sum_sq_err += e * e;
    st.sum_sq_ref += exact * exact;
  }
}

}  // namespace

int main() {
  // ---- the rules -----------------------------------------------------------------------------------------------------
  {
    expect(k::moe_tp_piece(320) == 64 && k::moe_tp_piece(160) == 32 && k::moe_tp_piece(640) == 64 && k::moe_tp_piece(96) == 32, "the h group follows the tp piece: 320 -> 64, 160 -> 32, 640 -> 64, 96 -> 32");
    bool ok = true;
    for (int ic : {32, 64, 96, 128, 160, 320, 640}) ok &= k::moe_a8_inter_ok(ic);
    for (int ic : {0, 16, 48, 100, 161, 321}) ok &= !k::moe_a8_inter_ok(ic);
    expect(ok, "a8 decode takes any inter_local of 32 columns (160 at TP4 was refused as not a multiple of 64), nothing else");
    expect(k::moe_a8_rows_ok(1) && k::moe_a8_rows_ok(32) && !k::moe_a8_rows_ok(33) && !k::moe_a8_rows_ok(64) && !k::moe_a8_rows_ok(0), "a8 decode steps stay at 1..32 rows (33 and up are refused, as before)");
    expect(k::moe_a8_rot_ok(320) && k::moe_a8_rot_ok(640) && !k::moe_a8_rot_ok(160), "rot (a 64-column Hadamard block) needs the 64-column group: refused at 160");
    // the h scale buffer (moe_hs_elems): one float per (slot row, group), a row of it moe_a8_groups long
    const bool one = k::moe_a8_groups(640) == 10, two = k::moe_a8_groups(320) == 5, four = k::moe_a8_groups(160) == 5, small = k::moe_a8_groups(32) == 1 && k::moe_a8_groups(96) == 3;
    expect(one && two && four && small, "h scale groups a row: 10 of 64 on one card (640), 5 on TP2 (320), 5 of 32 on TP4 (160): the buffer holds every group (96 columns: 3 of 32)");
  }
  // ---- the plan ------------------------------------------------------------------------------------------------------
  {
    bool fit = true, items = true, h_half = true, same4 = true;
    for (int blocks : {1, 2, 4})
      for (int ks : {1, 2, 4, 8}) {
        const s::Plan q = s::plan(blocks, ks, 8, s::kSlmMax, s::kTilesQuarter);
        const s::Plan f = s::plan(blocks, ks);
        fit &= q.total_bytes() <= s::kSlmMax && q.passes * q.per_pass == blocks;
        items &= q.items() == 4 * ks && f.items() == 8 * ks;
        h_half &= 2 * q.h_bytes() == f.h_bytes();
        const s::Plan f4 = s::plan(blocks, ks, 8, s::kSlmMax, s::kTiles);
        same4 &= f.per_pass == f4.per_pass && f.total_bytes() == f4.total_bytes() && f.tiles == 4;
      }
    expect(fit, "the 32-column plan fits 128 KiB in whole passes (blocks 1/2/4 x k split 1-8)");
    expect(items, "a 32-column work-group has 2 tiles x gate|up x k parts = 4 x ks items (the 64-column one 8 x ks)");
    expect(h_half, "its h region is half the 64-column group's");
    expect(same4, "the default plan is the four-tile plan (TP2's code path is the one it was)");
    const s::Plan q32 = s::plan(4, 8, 8, s::kSlmMax, s::kTilesQuarter);
    expect(q32.per_pass == 4 && q32.passes == 1 && q32.total_bytes() == 69632u,
           "the 32-row shape at k split 8 takes one pass at 32 columns (64 KiB of sums + 4 KiB of h), where 64 columns need two");
  }
  // ---- the math ------------------------------------------------------------------------------------------------------
  {
    std::mt19937 rng(3232u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> q4(0, 15);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    const int I = 160 * 4;  // a TP4 expert's h across four cards' worth, a whole number of 128-k scale groups: 640
    Down d;
    d.N = 256, d.I = I;
    d.w4.resize(static_cast<size_t>(d.N) * d.I);
    for (auto &v : d.w4) v = q4(rng);
    d.scale.resize(static_cast<size_t>(d.N) * ((I + 127) / 128));
    for (auto &v : d.scale) v = sc(rng);
    // losslessly quantised h: every group of G holds integers with |max| = 127, so s = 1 and q = h exactly
    for (int G : {32, 64}) {
      std::vector<float> h(I);
      std::uniform_int_distribution<int> iv(-127, 127);
      for (int i = 0; i < I; ++i) h[i] = static_cast<float>(iv(rng));
      for (int g = 0; g < I / G; ++g) h[static_cast<size_t>(g) * G] = (g % 2) ? 127.f : -127.f;
      Stats st;
      run(d, h, G, st);
      expect(st.max_abs < 1e-9 * std::max(1.0, std::sqrt(st.sum_sq_ref)), "a losslessly quantised h is exact at the " + std::to_string(G) + "-column group (max abs " + std::to_string(st.max_abs) + ")");
    }
    // random h with outliers: the error against the exact sum
    Stats s32, s64;
    double worst32 = 0, worst64 = 0;
    for (int rep = 0; rep < 200; ++rep) {
      std::vector<float> h(I);
      for (int i = 0; i < I; ++i) h[i] = nd(rng) * ((rng() % 23 == 0) ? 12.f : 1.f);
      Stats a, b;
      run(d, h, 32, a);
      run(d, h, 64, b);
      s32.max_abs = std::max(s32.max_abs, a.max_abs), s32.sum_sq_err += a.sum_sq_err, s32.sum_sq_ref += a.sum_sq_ref;
      s64.max_abs = std::max(s64.max_abs, b.max_abs), s64.sum_sq_err += b.sum_sq_err, s64.sum_sq_ref += b.sum_sq_ref;
      worst32 = std::max(worst32, a.rel_rms()), worst64 = std::max(worst64, b.rel_rms());
    }
    char buf[300];
    std::snprintf(buf, sizeof buf, "random h with outliers vs the exact sum: relative rms 32-col %.3e (worst %.3e, max abs %.3e), 64-col %.3e (worst %.3e, max abs %.3e); bound 2e-2",
                  s32.rel_rms(), worst32, s32.max_abs, s64.rel_rms(), worst64, s64.max_abs);
    expect(s32.rel_rms() < 2e-2 && s64.rel_rms() < 2e-2 && worst32 < 2e-2 && worst64 < 2e-2, buf);
    expect(s32.rel_rms() <= s64.rel_rms() * 1.001 && s32.max_abs <= s64.max_abs * 1.05, "the finer h group is no worse than the 64-column one (aggregate relative rms, max abs)");
  }
  std::printf("%s (%d failures)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
