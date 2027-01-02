// Xenithium · the code predictor's pick: the arithmetic the card's kernel (code_pick.cpp) and its host reference
// (sampling.cpp: pick_code_ref) share, so the two choose the same code bit for bit. Both translation units turn
// contraction off before including it. Private to src/arch/qwen3_tts.
//
// A sampled pick is Gumbel-max: the kept id with the largest (logit - top) / T + g, g standard Gumbel noise keyed by
// the sequence's key, the draw and the id, is distributed as the kept ids' softmax(logit / T). Kept: the top_k largest
// logits (the lower id first among equals), then the shortest prefix of them whose weights e^((logit - top) / T)
// reach top_p of their sum.
#pragma once

#include <bit>
#include <cstdint>

#include "codec_math.hpp"
#include "xenithium/util/gumbel.hpp"

namespace xenithium::arch::qwen3_tts::pickmath {

inline constexpr uint32_t kSignBit = 0x80000000u;
inline constexpr uint32_t kIdMask = 0xffffffffu;
inline constexpr uint64_t kDrawStride = 0x9e3779b97f4a7c15ull;  // golden-ratio step: spreads consecutive draws apart
inline constexpr float kUnitFrom24Bits = 1.0f / 16777216.0f;   // 2^-24

// An fp32 value's order-preserving unsigned form, with -0 == +0.
inline uint32_t ordered(float v) {
  uint32_t b = std::bit_cast<uint32_t>(v);
  if (b == kSignBit) b = 0;
  return (b & kSignBit) ? ~b : b | kSignBit;
}
inline float unordered(uint32_t o) { return std::bit_cast<float>((o & kSignBit) ? o & ~kSignBit : ~o); }

// A value keyed with its id: the larger value first, the lower id first among equals. No two ids share a key, and
// every key of a non-NaN value is above 0 (the empty key).
inline uint64_t key(float v, int32_t id) { return static_cast<uint64_t>(ordered(v)) << 32 | (kIdMask - static_cast<uint32_t>(id)); }
inline int32_t key_id(uint64_t k) { return static_cast<int32_t>(kIdMask - static_cast<uint32_t>(k & kIdMask)); }
inline float key_value(uint64_t k) { return unordered(static_cast<uint32_t>(k >> 32)); }

// Standard Gumbel noise -ln(-ln u) for (key, draw, id), u uniform in (0, 1) from 24 bits of a hash.
inline float noise(uint64_t key, uint64_t draw, int32_t id) {
  const uint64_t h = util::mix64(key ^ util::mix64(draw * kDrawStride ^ static_cast<uint64_t>(static_cast<uint32_t>(id))));
  const float u = (static_cast<float>(static_cast<uint32_t>(h >> 40)) + 0.5f) * kUnitFrom24Bits;
  return -devmath::log(-devmath::log(u));
}

// A kept id's Gumbel-max score: (v - top) / T + g, two roundings.
inline float score(float v, float top, float inv_t, float g) { return (v - top) * inv_t + g; }

// How many of the first `kept` keys (sorted, largest first) the nucleus keeps: the shortest prefix whose weights
// reach top_p of the kept keys' sum, both summed in key order.
template <class Keys>
int nucleus(const Keys &keys, int kept, float inv_t, float top_p) {
  const float top = key_value(keys[0]);
  float total = 0.f;
  for (int i = 0; i < kept; ++i) total += devmath::exp((key_value(keys[i]) - top) * inv_t);
  const float want = top_p * total;
  float cum = 0.f;
  for (int i = 0; i < kept; ++i)
    if ((cum += devmath::exp((key_value(keys[i]) - top) * inv_t)) >= want) return i + 1;
  return kept;
}

}  // namespace xenithium::arch::qwen3_tts::pickmath
