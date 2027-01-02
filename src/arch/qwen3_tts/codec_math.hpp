// Xenithium · the arithmetic the Qwen3-TTS card ops (the codec decoder's, the code picks') and their host references
// share, written once so both sides run the same IEEE fp32 operations (fused multiply-adds spelled out, no library
// call whose result the two sides could round differently). The reciprocal, reciprocal square root and exponential are
// the engine's fixed forms (the same Newton and Taylor sequences kernels/attention/slot_attn_math.hpp uses); erf is the
// Abramowitz-Stegun 7.1.26 rational form; log is an atanh series. Private to src/arch/qwen3_tts.
//
// A codec op is bit-exact against its reference when it is made of these and of plain adds, multiplies and compares,
// and its translation unit turns contraction off (codec_ops.cpp's pragma): a plain `a * b + c` then rounds twice on
// both sides, and every fused one is spelled `fma`. Where an op needs a transcendental these do not cover
// (SnakeBeta's sin), it uses the library's and is gated to a bound instead of to bits.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace xenithium::arch::qwen3_tts::devmath {

inline float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

// e^x as exp2(x log2 e): 2^n exactly for the integer part, the fraction's 2^f by its Taylor series to degree 8
// (error under 2^-22 relative on [0, 1), plus the rounding of x log2 e for larger |x|); 0 below 2^-100, so no
// subnormal appears anywhere downstream.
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
// operations, so the card and the host agree bit for bit where the card's correctly rounded divide and square root are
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

// ln x for normal positive x: x = m 2^e with m in [sqrt 1/2, sqrt 2], ln m = 2 atanh s with s = (m - 1) / (m + 1),
// |s| <= 0.1716, by its series to s^9 (the next term is under 3e-9 of ln m), plus e ln 2.
inline constexpr float kLn2 = 0.693147180559945309417f;
inline constexpr uint32_t kSqrt2Bits = 0x3fb504f3u;     // sqrt 2 in fp32
inline constexpr uint32_t kExponentOne = 0x00800000u;  // one step of the exponent field
inline float log(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  int e = static_cast<int>(bits >> 23) - 127;
  uint32_t mbits = (bits & (kExponentOne - 1)) | 0x3f800000u;  // m in [1, 2)
  if (mbits > kSqrt2Bits) {  // halve it (exactly) into (sqrt 1/2, 1)
    mbits -= kExponentOne;
    ++e;
  }
  const float m = std::bit_cast<float>(mbits);
  const float s = (m - 1.f) * recip(m + 1.f), s2 = s * s;
  float p = 1.f / 9.f;
  p = fma(p, s2, 1.f / 7.f);
  p = fma(p, s2, 1.f / 5.f);
  p = fma(p, s2, 1.f / 3.f);
  p = fma(p, s2, 1.f);
  return fma(2.f * s, p, static_cast<float>(e) * kLn2);
}

// sigmoid(x) = 1 / (1 + e^-x) and silu(x) = x sigmoid(x) (the transformer's SwiGLU) with the forms above.
inline float sigmoid(float x) { return recip(1.f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

// erf(x) for every fp32 x, by Abramowitz-Stegun 7.1.26: 1 - (a1 t + .. + a5 t^5) e^(-x^2) with
// t = 1 / (1 + 0.3275911 x) for x >= 0, odd in x. Its stated error is under 1.5e-7 absolute, which is a hundredth of
// the waveform's 16-bit step; the reference's std::erf in double is the truth the ops are bounded against. Every op is
// one of the shared forms, so the card and the host agree bit for bit on the approximation.
inline constexpr float kErfP = 0.3275911f;
inline constexpr float kErfA1 = 0.254829592f, kErfA2 = -0.284496736f, kErfA3 = 1.421413741f, kErfA4 = -1.453152027f,
                     kErfA5 = 1.061405429f;
inline float erf(float x) {
  const float a = std::fabs(x);
  const float t = recip(1.f + kErfP * a);
  float p = kErfA5;
  p = fma(p, t, kErfA4);
  p = fma(p, t, kErfA3);
  p = fma(p, t, kErfA2);
  p = fma(p, t, kErfA1);
  const float v = 1.f - p * t * exp(-(a * a));
  return x < 0.f ? -v : v;  // erf(0) = 0 exactly
}

// The exact GELU the ConvNeXt block defines: 0.5 x x (1 + erf(x / sqrt 2)).
inline float gelu(float x) { return 0.5f * x * (1.f + erf(x * 0.70710678118654752440f)); }

}  // namespace xenithium::arch::qwen3_tts::devmath
