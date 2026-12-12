#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include "xenithium/kernels/residual/inkling2.hpp"

namespace xenithium::kernels::i2dev {

// A workgroup owns R columns over a short step. Earlier rows of this step
// come from SLM. Older positions and the new rows use disjoint history slots.
template <int R>
inline sycl::ext::intel::esimd::simd<float, R> conv_epilogue(I2ConvEpilogue cfg, int t, int col,
    sycl::ext::intel::esimd::simd<float, R> raw, uint32_t slm_base) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  using Vec = esimd::simd<float, R>;
  const int p = (cfg.device_pos ? *cfg.device_pos : cfg.pos) + t;
  auto taps = esimd::block_load<float, R * 4>(cfg.taps + col * 4);
  Vec result(0.f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    Vec prev(0.f);
    if (j == 0) prev = raw;
    else if (t >= j) prev = esimd::slm_block_load<float, R>(slm_base + (t - j) * R * sizeof(float));
    else if (p >= j) prev = esimd::block_load<float, R>(cfg.hist + static_cast<size_t>((p - j) % kI2ConvSlots) * cfg.width + col);
    result += taps.template select<R, 4>(3 - j) * prev;
  }
  result = (result + raw) * 0.44721359549995794f;
  if (cfg.add) result += esimd::block_load<float, R>(cfg.add + static_cast<size_t>(t) * cfg.width + col);
  esimd::block_store<float, R>(cfg.hist + static_cast<size_t>(p % kI2ConvSlots) * cfg.width + col, raw);
  return result;
}

}  // namespace xenithium::kernels::i2dev
