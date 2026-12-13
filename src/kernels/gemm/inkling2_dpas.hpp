#pragma once

#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels::i2dev {

// XMX over the compact pack: integer codes are exact FP16 operands, each scale applies to its group's FP32 dot.
template <int TYPE, int M, bool SlmInput = false, bool Compensated = false>
inline simd<float, M * 16> packed_dpas_rows(const float *const (&xp)[M], const uint8_t *tile, int cols, uint32_t slm_offset = 0) SYCL_ESIMD_FUNCTION {
  constexpr int group_k = TYPE == kI2PackNvfp4 ? 16 : 32;
  simd<float, M * 16> acc(0.f);
  for (int k = 0; k < cols; k += 64, tile += i2_dpas_block_bytes(TYPE)) {
#pragma unroll
    for (int g = 0; g < 64 / group_k; ++g) {
      simd<float, 16> scale;
      if constexpr (TYPE == kI2PackNvfp4) scale = e4m3<16>(esimd::block_load<uint8_t, 16>(tile + g * 16));
      else scale = esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(tile) + g * 16);
      simd<float, M * 16> part(0.f);
#pragma unroll
      for (int j = 0; j < group_k; j += 16) {
        const int c = g * group_k + j;
        simd<sycl::half, 256> b;
        if constexpr (TYPE == kI2PackNvfp4) {
          const simd<uint16_t, 128> code = esimd::block_load<uint8_t, 128>(tile + 64 + c * 8);
          simd<uint16_t, 128> lo = i2_fp4_half_bits(code);
          simd<uint16_t, 128> hi = i2_fp4_half_bits(simd<uint16_t, 128>(code >> 4));
          b.template select<128, 2>(0) = lo.template bit_cast_view<sycl::half>();
          b.template select<128, 2>(1) = hi.template bit_cast_view<sycl::half>();
        } else {
          const simd<int8_t, 256> code = esimd::block_load<int8_t, 256>(reinterpret_cast<const int8_t *>(tile + 64 + c * 16));
          b = simd<sycl::half, 256>(code);
        }
        simd<sycl::half, M * 16> a, low;
#pragma unroll
        for (int t = 0; t < M; ++t) {
          simd<float, 16> v;
          if constexpr (SlmInput) {
            static_assert(M == 1);
            v = esimd::slm_block_load<float, 16>(slm_offset + static_cast<uint32_t>((k + c) * sizeof(float)));
          } else {
            v = esimd::block_load<float, 16>(xp[t] + k + c);
          }
          const simd<sycl::half, 16> high(v);
          a.template select<16, 1>(t * 16) = high;
          if constexpr (Compensated) low.template select<16, 1>(t * 16) = simd<sycl::half, 16>(v - simd<float, 16>(high));
        }
        part = esimd::xmx::dpas<8, M, float, float, sycl::half, sycl::half>(part, b, a);
        if constexpr (Compensated) part = esimd::xmx::dpas<8, M, float, float, sycl::half, sycl::half>(part, b, low);
      }
#pragma unroll
      for (int t = 0; t < M; ++t) {
        auto v = acc.template select<16, 1>(t * 16);
        v += part.template select<16, 1>(t * 16) * scale;
      }
    }
  }
  return acc;
}

}  // namespace xenithium::kernels::i2dev
