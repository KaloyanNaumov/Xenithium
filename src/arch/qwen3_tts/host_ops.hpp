// Xenithium · the host math the Qwen3-TTS references share (codec_ref.cpp, speech_ref.cpp): fp32 activations,
// every sum taken in double in a fixed order, so a result does not depend on the thread count. Weights are fp32 or
// bf16 (the checkpoint's bits, widened exactly). Private to src/arch/qwen3_tts.
#pragma once

#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <vector>

#include "xenithium/util/workers.hpp"

namespace xenithium::arch::qwen3_tts::host {

inline constexpr int64_t kGrain = 4;  // outputs per range handed to a thread

// bf16 as stored: the top 16 bits of an fp32.
struct Bf16 {
  uint16_t bits = 0;
};
static_assert(sizeof(Bf16) == 2);

template <class W>
concept WeightElem = std::same_as<W, float> || std::same_as<W, Bf16>;

inline float widen(float v) { return v; }
inline float widen(Bf16 v) { return std::bit_cast<float>(static_cast<uint32_t>(v.bits) << 16); }

// Time-major activations [time][width].
struct Rows {
  int time = 0, width = 0;
  std::vector<float> v;
  Rows() = default;
  Rows(int t, int w) : time(t), width(w), v(static_cast<size_t>(t) * w, 0.f) {}
  float *row(int t) { return v.data() + static_cast<size_t>(t) * width; }
  const float *row(int t) const { return v.data() + static_cast<size_t>(t) * width; }
};

inline void for_each_index(util::Workers &wk, int n, const std::function<void(int)> &fn) {
  wk.for_ranges(n, kGrain, [&](int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i) fn(static_cast<int>(i));
  });
}

// y[t][o] = bias[o] + sum_i x[t][i] w[o][i]. Weight [out][in]; bias optional (fp32).
template <WeightElem W>
Rows linear(util::Workers &wk, const Rows &x, std::span<const W> w, const float *bias, int out_width) {
  Rows y(x.time, out_width);
  for_each_index(wk, out_width, [&](int o) {
    std::vector<float> wo(static_cast<size_t>(x.width));
    for (int i = 0; i < x.width; ++i) wo[static_cast<size_t>(i)] = widen(w[static_cast<size_t>(o) * x.width + i]);
    for (int t = 0; t < x.time; ++t) {
      double acc = bias ? bias[o] : 0.0;
      const float *xt = x.row(t);
      for (int i = 0; i < x.width; ++i) acc += static_cast<double>(xt[i]) * wo[static_cast<size_t>(i)];
      y.row(t)[o] = static_cast<float>(acc);
    }
  });
  return y;
}

// RMSNorm of `width` values in place: x / sqrt(mean(x^2) + eps) x weight.
template <WeightElem W>
void rms_norm_span(float *x, int width, std::span<const W> weight, double eps) {
  double ss = 0;
  for (int i = 0; i < width; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double inv = 1.0 / std::sqrt(ss / width + eps);
  for (int i = 0; i < width; ++i) x[i] = static_cast<float>(widen(weight[static_cast<size_t>(i)]) * (x[i] * inv));
}

template <WeightElem W>
Rows rms_norm(const Rows &x, std::span<const W> weight, double eps) {
  Rows y = x;
  for (int t = 0; t < y.time; ++t) rms_norm_span(y.row(t), y.width, weight, eps);
  return y;
}

// Rotate-half rope over one head of `dim` values at position `pos`: pairs (j, j + dim / 2) at angle pos x theta^(-2j / dim).
inline void rope_half(float *head, int dim, int64_t pos, double theta) {
  const int half = dim / 2;
  for (int j = 0; j < half; ++j) {
    const double inv_freq = 1.0 / std::pow(theta, (2.0 * j) / dim), angle = static_cast<double>(pos) * inv_freq;
    const double c = std::cos(angle), s = std::sin(angle), a = head[j], b = head[j + half];
    head[j] = static_cast<float>(a * c - b * s);
    head[j + half] = static_cast<float>(b * c + a * s);
  }
}

inline double silu(double v) { return v / (1.0 + std::exp(-v)); }
inline double gelu(double v) { return 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))); }

}  // namespace xenithium::arch::qwen3_tts::host
