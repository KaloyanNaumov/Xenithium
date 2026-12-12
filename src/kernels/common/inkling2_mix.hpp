#pragma once

#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include "common/exp_cw.hpp"
#include "common/inkling2_rms.hpp"

namespace xenithium::kernels::i2res {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
inline constexpr int kW = 16;
using vf = esimd::simd<float, kW>;

inline esimd::simd<float, kI2MixMaxStates> mix_weights(esimd::simd<float, kI2MixMaxStates> sc, int n_states) SYCL_ESIMD_FUNCTION {
  const float m = esimd::hmax<float>(sc);
  esimd::simd<float, kI2MixMaxStates> e = expdev::exp_cw<kI2MixMaxStates>(sc - m);
  const esimd::simd<int32_t, kI2MixMaxStates> lane(0, 1);
  e.merge(esimd::simd<float, kI2MixMaxStates>(0.f), lane >= n_states);
  const float den = esimd::reduce<float>(e, std::plus<>());
  return esimd::div_ieee(e, esimd::simd<float, kI2MixMaxStates>(den));
}
inline constexpr int width = 2304;

}  // namespace xenithium::kernels::i2res
