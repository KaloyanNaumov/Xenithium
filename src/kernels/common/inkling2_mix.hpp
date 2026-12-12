#pragma once

#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include "common/exp_cw.hpp"
#include "common/inkling2_finish.hpp"
#include "common/inkling2_rms.hpp"
#include "common/inkling2_route.hpp"

namespace xenithium::kernels::i2res {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
inline constexpr int kW = 16;
using vf = esimd::simd<float, kW>;
using i2rms::rms_scale;
using i2rms::row_ss;

inline esimd::simd<float, kI2MixMaxStates> mix_weights(esimd::simd<float, kI2MixMaxStates> sc, int n_states) SYCL_ESIMD_FUNCTION {
  const float m = esimd::hmax<float>(sc);
  esimd::simd<float, kI2MixMaxStates> e = expdev::exp_cw<kI2MixMaxStates>(sc - m);
  const esimd::simd<int32_t, kI2MixMaxStates> lane(0, 1);
  e.merge(esimd::simd<float, kI2MixMaxStates>(0.f), lane >= n_states);
  const float den = esimd::reduce<float>(e, std::plus<>());
  return esimd::div_ieee(e, esimd::simd<float, kI2MixMaxStates>(den));
}
inline constexpr int width = 2304, wg = i2dev::kRouteItems, rank_size = 64;
inline constexpr uint32_t message_off = width * sizeof(float);
inline constexpr uint32_t rank_off = 2 * message_off;
inline constexpr uint32_t scale_off = rank_off + rank_size * sizeof(float);
inline constexpr uint32_t ctrl_bytes = scale_off + 2 * sizeof(float);

inline float slm_rms() SYCL_ESIMD_FUNCTION {
  vf ss(0.f);
  for (int c = 0; c < width; c += kW) {
    const vf v = esimd::slm_block_load<float, kW>(static_cast<uint32_t>(c) * sizeof(float));
    ss += v * v;
  }
  return rms_scale(esimd::reduce<float>(ss, std::plus<>()), 1.f / width);
}

template <bool KeepInSlm>
inline void weighted_norm(int item, const float *norm, float *out) SYCL_ESIMD_FUNCTION {
  esimd::barrier();
  if (item == 0) esimd::slm_scalar_store<float>(scale_off, slm_rms());
  esimd::barrier();
  const float scale = esimd::slm_scalar_load<float>(scale_off);
  for (int c = item * kW; c < width; c += wg * kW) {
    const uint32_t off = static_cast<uint32_t>(c) * sizeof(float);
    const vf v = esimd::slm_block_load<float, kW>(off);
    const vf x = v * scale * esimd::block_load<float, kW>(norm + c);
    if constexpr (KeepInSlm) esimd::slm_block_store<float, kW>(off, x);
    esimd::block_store<float, kW>(out + c, x);
  }
}

// The preceding residual mix supplies SLM row zero. The controller replaces it with the blend.
inline void controller_row(int item, size_t base, I2CtrlStream s) SYCL_ESIMD_FUNCTION {
  const float *m = s.message + base;
  for (int c = item * kW; c < width; c += wg * kW) {
    const uint32_t off = static_cast<uint32_t>(c) * sizeof(float);
    esimd::slm_block_store<float, kW>(message_off + off, esimd::block_load<float, kW>(m + c));
  }
  if (item == 0) {
    esimd::slm_scalar_store<float>(scale_off, slm_rms());
    esimd::slm_scalar_store<float>(scale_off + sizeof(float), rms_scale(row_ss(m, width / kW), 1.f / width));
  }
  esimd::barrier();
  const float rd = esimd::slm_scalar_load<float>(scale_off);
  const float rm = esimd::slm_scalar_load<float>(scale_off + sizeof(float));
  for (int k = item; k < rank_size; k += wg) {
    const float *wd = s.down + k * 2 * width;
    vf ad(0.f), am(0.f);
    for (int c = 0; c < width; c += 64) {
      const uint32_t off = static_cast<uint32_t>(c) * sizeof(float);
      auto dv = esimd::slm_block_load<float, 64>(off);
      auto mv = esimd::slm_block_load<float, 64>(message_off + off);
      auto dw = esimd::block_load<float, 64>(wd + c);
      auto mw = esimd::block_load<float, 64>(wd + width + c);
#pragma unroll
      for (int i = 0; i < 64; i += kW) {
        ad += dw.template select<kW, 1>(i) * dv.template select<kW, 1>(i);
        am += mw.template select<kW, 1>(i) * mv.template select<kW, 1>(i);
      }
    }
    const float a = esimd::reduce<float>(ad, std::plus<>()) * rd + esimd::reduce<float>(am, std::plus<>()) * rm;
    esimd::slm_scalar_store<float>(rank_off + k * sizeof(float), a);
  }
  esimd::barrier();
  const auto a = esimd::slm_block_load<float, rank_size>(rank_off);
  for (int c = item * kW; c < width; c += wg * kW) {
    vf gv, fv;
    for (int i = 0; i < kW; ++i) {
      const size_t offset = static_cast<size_t>(c + i) * rank_size;
      gv[i] = esimd::reduce<float>(esimd::block_load<float, rank_size>(s.gain + offset) * a, std::plus<>());
      fv[i] = esimd::reduce<float>(esimd::block_load<float, rank_size>(s.forget + offset) * a, std::plus<>());
    }
    const uint32_t off = static_cast<uint32_t>(c) * sizeof(float);
    const vf dv = esimd::slm_block_load<float, kW>(off);
    const vf mv = esimd::slm_block_load<float, kW>(message_off + off);
    const vf v = (vf(1.f) - xesimd::tanh_cody_waite(fv)) * dv + xesimd::tanh_cody_waite(gv) * mv;
    esimd::slm_block_store<float, kW>(off, v);
  }
}

inline const float *state_row(const I2MixInputs &s, int i) SYCL_ESIMD_FUNCTION {
  return i == 0 ? s.rows[0] : i == 1 ? s.rows[1] : i == 2 ? s.rows[2] : i == 3 ? s.rows[3] :
         i == 4 ? s.rows[4] : i == 5 ? s.rows[5] : i == 6 ? s.rows[6] : s.rows[7];
}

inline void mix_to_slm(int item, size_t base, const float *query, I2MixInputs state, int n_states,
                       float inv_sqrt_e, float *save_last) SYCL_ESIMD_FUNCTION {
  if (item == 0) {
    vf ss(0.f);
    for (int c = 0; c < width; c += kW) {
      const vf v = i2dev::read_row<kW>(state_row(state, n_states - 1) + base + c);
      ss += v * v;
    }
    esimd::slm_scalar_store<float>(scale_off, rms_scale(esimd::reduce<float>(ss, std::plus<>()), 1.f / width));
  }
  esimd::barrier();
  const float scale = esimd::slm_scalar_load<float>(scale_off);
  auto read = [=](int i, int c) SYCL_ESIMD_FUNCTION {
    const float *src = state_row(state, i) + base + c;
    return i == n_states - 1 ? vf(i2dev::read_row<kW>(src) * scale) : esimd::block_load<float, kW>(src);
  };
  if (item < kI2MixMaxStates) {
    float score = -1e30f;
    if (item < n_states) {
      vf sum(0.f);
      for (int c = 0; c < width; c += kW) sum += esimd::block_load<float, kW>(query + c) * read(item, c);
      score = esimd::reduce<float>(sum, std::plus<>()) * inv_sqrt_e;
    }
    esimd::slm_scalar_store<float>(rank_off + item * sizeof(float), score);
  }
  esimd::barrier();
  const auto scores = esimd::slm_block_load<float, kI2MixMaxStates>(rank_off);
  const auto mix = mix_weights(scores, n_states);
  for (int c = item * kW; c < width; c += wg * kW) {
    vf v(0.f);
    for (int i = 0; i < n_states; ++i) {
      const vf x = read(i, c);
      v += x * static_cast<float>(mix[i]);
      if (save_last && i == n_states - 1) esimd::block_store<float, kW>(save_last + base + c, x);
    }
    esimd::slm_block_store<float, kW>(static_cast<uint32_t>(c) * sizeof(float), v);
  }
}

inline void ffn_row(int item, int r, I2FfnRoute ffn) SYCL_ESIMD_FUNCTION {
  constexpr float inv_sqrt_e = 1.f / 48.f;
  const size_t base = static_cast<size_t>(r) * width;
  mix_to_slm(item, base, ffn.query, ffn.states, ffn.n_states, inv_sqrt_e, nullptr);
  if (ffn.stream.message) {
    esimd::barrier();
    controller_row(item, base, ffn.stream);
  }
  weighted_norm<true>(item, ffn.stream.norm, ffn.stream.output + base);
  esimd::barrier();
  i2dev::route_row<true, message_off>(item, width, 128, 8, nullptr, ffn.router, ffn.bias, ffn.ids + r * 8, ffn.weights + r * 8);
}

inline void next_attention_stream(int item, int row, int k, const I2NextAttention &next) SYCL_ESIMD_FUNCTION {
  constexpr float inv_sqrt_e = 1.f / 48.f;
  const size_t base = static_cast<size_t>(row) * width;
  I2MixInputs state{};
#pragma unroll
  for (int i = 0; i < kI2MixMaxStates; ++i) state.rows[i] = next.states[i];
  const float *query = next.global ? next.queries + k * width : next.queries;
  const I2CtrlStream stream = k == 0 ? next.streams[0] : k == 1 ? next.streams[1] : next.streams[2];
  mix_to_slm(item, base, query, state, next.n_states, inv_sqrt_e, k == 0 ? next.save_last : nullptr);
  if (stream.message) {
    esimd::barrier();
    controller_row(item, base, stream);
  }
  if (stream.norm) {
    weighted_norm<false>(item, stream.norm, stream.output + base);
  } else {
    for (int c = item * kW; c < width; c += wg * kW) {
      const vf v = esimd::slm_block_load<float, kW>(static_cast<uint32_t>(c) * sizeof(float));
      esimd::block_store<float, kW>(stream.output + base + c, v);
    }
  }
}

}  // namespace xenithium::kernels::i2res
