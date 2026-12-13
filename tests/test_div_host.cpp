// xenithium-test-div-host: reciprocal versus true division, on the host, for the kernels that divide by a constant or regroup a norm's product.
//
// Two defects, one cause (the device compiler's fast floating point model):
//  1. `x / 127.f` (a division by a compile-time constant, esimd::div_ieee included) is emitted as `x * (1 / 127.f)`: one ulp off the quotient for ~5 %
//     of the inputs. Every W4A8 / W8A8 activation quantiser stores its group scale as amax / 127 (the host references do the same), and the
//     kernels now take the 127 as a kernel argument (kernels/gemm/a8_scale.hpp). The group rule below is the one rule of row_quant.hpp,
//     rot_quant.hpp (quant_block), w4a8_rows.hpp (quant), w4a16_rows.cpp (quant_2d16, glu_q8), rmsnorm.cpp (Q8), moe_rows_gu.cpp, gqa*.cpp.
//     The test is the model of the defect against the rule: inputs where `amax * (1 / 127) != amax / 127`, the codes (127 / amax) not moved.
//  2. GDN's gated norm `y = o * rr * w * gate`, written the same in three kernels, regrouped by operand rank where the row loop hoists `w`
//     (kernels/linear_attention/gdn_norm.hpp pins ((o * rr) * w) * gate). The model: the regroupings move bf16 y elements by one ulp at a rate
//     of the order of the card's fused_norm_same misses (1 in 10^4 to 10^5 elements).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/a8_scale.hpp"

namespace k = xenithium::kernels;

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

float bf16_round(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&v, &u, 4);
  return v;
}
int64_t bf16_key(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  const int64_t m = static_cast<int64_t>(u & 0x7fffffffu) >> 16;
  return (u >> 31) ? -m : m;
}

// one 128-value group the way the kernels quantise it: scale amax / divisor (the rule; divisor 127 as a runtime value) or amax x (1 / 127) (the defect)
struct Group {
  float scale;
  std::vector<int8_t> codes;
};
Group quant_group(const std::vector<float> &v, bool reciprocal) {
  float amax = 0.f;
  for (float x : v) amax = std::max(amax, std::fabs(x));
  Group g{0.f, std::vector<int8_t>(v.size(), 0)};
  if (amax > 0.f) {
    const float inv = 127.f / amax;
    g.scale = reciprocal ? amax * (1.f / 127.f) : k::a8_row_scale(amax, k::a8_scale_recip());
    for (size_t i = 0; i < v.size(); ++i) g.codes[i] = static_cast<int8_t>(std::clamp(std::nearbyint(v[i] * inv), -127.f, 127.f));
  }
  return g;
}

void test_group_scale() {
  std::mt19937 rng(20261213u);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> mag(-6.f, 6.f);
  const int groups = 40000;
  int moved = 0, rule_bad = 0, codes_moved = 0;
  float example = 0.f;
  for (int gi = 0; gi < groups; ++gi) {
    const float sc = std::exp2(mag(rng));  // activations of any magnitude
    std::vector<float> v(128);
    for (auto &x : v) x = bf16_round(nd(rng) * sc);
    const Group rule = quant_group(v, false), recip = quant_group(v, true);
    float amax = 0.f;
    for (float x : v) amax = std::max(amax, std::fabs(x));
    rule_bad += rule.scale != (amax > 0.f ? amax / 127.f : 0.f);
    if (recip.scale != rule.scale) {
      ++moved;
      if (example == 0.f) example = amax;
    }
    codes_moved += recip.codes != rule.codes;
  }
  std::printf("  %d of %d groups: amax x (1 / 127) differs from amax / 127 (%.2f %%); first amax %.9g\n", moved, groups, 100.0 * moved / groups, double(example));
  expect(rule_bad == 0, "the group rule: a8_row_scale(amax, a8_scale_recip()) == amax / 127 for every group");
  expect(moved > groups / 50 && moved < groups / 10, "the defect model: amax x (1 / 127) moves the scale of a few percent of groups (the card's 4 to 5 %)");
  expect(codes_moved == 0, "the codes use 127 / amax: the scale defect never moves a code, only the dequantised values");
  // the example is a real input of the defect, as a fixed case
  expect(example > 0.f && example * (1.f / 127.f) != example / 127.f, "an amax where the product and the quotient differ: " + std::to_string(example));
  expect(k::a8_row_scale(example, k::a8_scale_recip()) == example / 127.f, "the rule gives the quotient for it");
  expect(k::a8_row_scale(0.f, k::a8_scale_recip()) == 0.f, "an all-zero group has scale 0");
}

// the fma-corrected product is the correctly rounded quotient: every bf16 value, and a stride of 257 over all positive finite floats
// (the full 2^31 was checked once on the host: 0 differ, subnormals included)
void test_quot127_exact() {
  const float r = k::a8_scale_recip();
  volatile float div = 127.f;
  uint64_t bad = 0, n = 0;
  auto check = [&](uint32_t u) {
    float a;
    std::memcpy(&a, &u, 4);
    const float want = a / div;
    ++n;
    bad += k::a8_quot127(a, r) != want;
  };
  for (uint32_t u = 0; u < 0x7f800000u; u += 257u) check(u);
  for (uint32_t h = 0; h < 0x7f80u; ++h) check(h << 16);
  expect(bad == 0, "a8_quot127(amax, 1/127) == amax / 127 for every checked amax (" + std::to_string(n) + " values, " + std::to_string(bad) + " differ)");
  expect(k::a8_row_scale(0.f) == 0.f, "an all-zero group has scale 0 (quot127 rule)");
}

// y = o * rr * w * gate with the groupings a rank-based reassociation can produce; reference grouping first
void test_norm_grouping() {
  std::mt19937 rng(77u);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int rows = 4000, n = 128;
  long total = 0, moved[3] = {0, 0, 0};
  int64_t worst = 0;
  for (int r = 0; r < rows; ++r) {
    std::vector<float> o(n), w(n), z(n);
    double ss = 0;
    for (int i = 0; i < n; ++i) {
      o[i] = bf16_round(nd(rng) * 2.f);
      w[i] = bf16_round(1.f + 0.3f * nd(rng));
      z[i] = bf16_round(nd(rng) * 2.f);
      ss += double(o[i]) * double(o[i]);
    }
    const float rr = 1.f / std::sqrt(static_cast<float>(ss) * (1.f / n) + 1e-6f);
    for (int i = 0; i < n; ++i) {
      const float gate = z[i] * (1.f / (1.f + std::exp(-z[i])));
      const float a = bf16_round(((o[i] * rr) * w[i]) * gate);  // the pinned order
      const float b = bf16_round(((o[i] * w[i]) * rr) * gate);  // w hoisted and met first
      const float c = bf16_round((o[i] * (rr * w[i])) * gate);
      const float d = bf16_round(((o[i] * gate) * w[i]) * rr);
      const float alt[3] = {b, c, d};
      for (int j = 0; j < 3; ++j) {
        moved[j] += alt[j] != a;
        if (alt[j] != a) worst = std::max<int64_t>(worst, std::llabs(bf16_key(alt[j]) - bf16_key(a)));
      }
      ++total;
    }
  }
  std::printf("  %ld y elements; regrouped ((o w) rr / o (rr w) / (o gate) w rr) differ from ((o rr) w) gate in %ld / %ld / %ld (worst %lld bf16 ulp)\n", total, moved[0], moved[1],
              moved[2], static_cast<long long>(worst));
  expect(moved[0] + moved[1] + moved[2] > 0, "a regrouped product moves bf16 y elements (the fused / unfused mismatch is reachable by regrouping alone)");
  expect(worst <= 1, "every such element is one bf16 ulp off (the card's differing y elements are the same size)");
  expect(moved[0] < total / 100 && moved[1] < total / 100 && moved[2] < total / 100, "and only a small share of them (the card: 1 to 15 in 18,944 to 2.6 million)");
}
}  // namespace

int main() {
  test_group_scale();
  test_quot127_exact();
  test_norm_grouping();
  std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "all passed", g_failures, g_failures == 1 ? "" : "s");
  return g_failures ? 1 : 0;
}
