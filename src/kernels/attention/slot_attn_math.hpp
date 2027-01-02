// Xenithium · the arithmetic slot_attn's kernels and host references share, written once so both sides run the same
// IEEE fp32 operations (fused multiply-adds spelled out, bf16 rounding by bits). Private to src/kernels/attention.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace xenithium::kernels::slot_attn_math {

// fp32 -> the nearest bf16 (ties to even) as an fp32 value; NaN stays a quiet NaN.
inline float round_bf16(float v) {
  uint32_t b = std::bit_cast<uint32_t>(v);
  if ((b & 0x7fffffffu) > 0x7f800000u) return std::bit_cast<float>((b | 0x00400000u) & 0xffff0000u);
  b += 0x7fffu + ((b >> 16) & 1u);
  return std::bit_cast<float>(b & 0xffff0000u);
}

inline uint16_t bf16_bits_of(float v) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(round_bf16(v)) >> 16); }
inline float bf16_to_float(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

inline float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

// The fixed tree over 16 lane values: pairs at distance 8, 4, 2, 1 (v[l] += v[l + d] for l < d); v[0]. The kernels run
// it with sub-group shifts, lane 0's result.
inline float tree16(float (&v)[16]) {
  for (int d = 8; d >= 1; d >>= 1)
    for (int l = 0; l < d; ++l) v[l] = v[l] + v[l + d];
  return v[0];
}

// e^x as exp2(x log2 e): 2^n exactly for the integer part, the fraction's 2^f by its Taylor series to degree 8 (error
// under 2^-22 relative on [0, 1), plus the rounding of x log2 e for larger |x|); 0 below 2^-100 (no subnormal anywhere
// downstream).
inline constexpr float kLog2e = 1.44269504088896340736f;
inline constexpr float kExpFloor = -100.f;
inline float exp(float x) {
  const float t = x * kLog2e;
  if (!(t >= kExpFloor)) return 0.f;  // NaN too
  const float n = std::floor(t);
  const float f = t - n;
  // (ln 2)^k / k!, k = 8 .. 0
  constexpr float c8 = 1.32154868e-06f, c7 = 1.52527338e-05f, c6 = 1.54035304e-04f, c5 = 1.33335581e-03f, c4 = 9.61812911e-03f,
                  c3 = 5.55041087e-02f, c2 = 2.40226507e-01f, c1 = 6.93147181e-01f, c0 = 1.f;
  float p = c8;
  p = fma(p, f, c7);
  p = fma(p, f, c6);
  p = fma(p, f, c5);
  p = fma(p, f, c4);
  p = fma(p, f, c3);
  p = fma(p, f, c2);
  p = fma(p, f, c1);
  p = fma(p, f, c0);
  const int e = static_cast<int>(n);
  if (e > 127) return INFINITY;
  return p * std::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23);
}

// 1 / sqrt(x) and 1 / x for normal positive x, by Newton steps (fma form) from a bit-pattern seed: plain IEEE
// operations, so the card and the host agree bit for bit, where the card's correctly rounded divide and square root are
// long software sequences. Relative error within a few ulps (seed error 3.5 % / 12 %, each step squares it).
inline constexpr uint32_t kRsqrtSeed = 0x5f375a86u;
inline constexpr uint32_t kRecipSeed = 0x7ef311c7u;
inline constexpr int kRsqrtSteps = 3, kRecipSteps = 4;
inline float rsqrt(float x) {
  float y = std::bit_cast<float>(kRsqrtSeed - (std::bit_cast<uint32_t>(x) >> 1));
  const float half_x = 0.5f * x;
  for (int i = 0; i < kRsqrtSteps; ++i) y = fma(y, fma(-half_x, y * y, 0.5f), y);
  return y;
}
inline float recip(float x) {
  float y = std::bit_cast<float>(kRecipSeed - std::bit_cast<uint32_t>(x));
  for (int i = 0; i < kRecipSteps; ++i) y = fma(y, fma(-x, y, 1.f), y);
  return y;
}

// Qwen3RMSNorm of one head (x already bf16 values) given inv = 1 / sqrt(ss / D + eps): bf16(w bf16(x inv)).
inline float norm_one(float x, float inv, float w) { return round_bf16(w * round_bf16(x * inv)); }

// The rotate-half rope of one pair (a = n_j, b = n_{j + D/2}) at (cos c, sin s): {out_j, out_{j + D/2}}.
struct Pair {
  float lo, hi;
};
inline Pair rope_pair(float a, float b, float c, float s) {
  return {round_bf16(round_bf16(a * c) - round_bf16(b * s)), round_bf16(round_bf16(b * c) + round_bf16(a * s))};
}

}  // namespace xenithium::kernels::slot_attn_math
