#pragma once

#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include "xenithium/kernels/residual/inkling2.hpp"

namespace xenithium::kernels::i2rms {

namespace esimd = sycl::ext::intel::esimd;
// 1 / sqrt(ss / n + 1e-6), IEEE square root and division
inline float rms_scale(float ss, float inv_n) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, 1> m(ss * inv_n + kI2RmsEps);
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(m))[0];
}

// sum of x^2 over n16 x 16 columns
template <typename T>
inline float row_ss(const T *x, int n16) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> acc(0.f);
  for (int i = 0; i < n16; ++i) {
    const esimd::simd<float, 16> v = esimd::block_load<T, 16>(x + i * 16);
    acc += v * v;
  }
  return esimd::reduce<float>(acc, std::plus<>());
}

}  // namespace xenithium::kernels::i2rms
