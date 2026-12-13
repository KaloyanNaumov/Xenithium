// Xenithium · the GDN gated RMSNorm's arithmetic, one function for every launch that norms o rows of gdn_rows / gdn_scan:
// the row core's fused norm (GdnRowsScratch::fused_norm), the norm launch of its own, and the scan's fold.
//
//   y = o * rsqrt(mean(o^2) + eps) * w * gate          (o: the bf16 row as float; gate: silu(z) or sigmoid(z), computed by the caller)
//
// The expression was written out three times, verbatim, and still gave different bits (xenithium-test-gdn fused_norm_same: 1-15 y / out
// elements per shape, one bf16 ulp, the recurrence state exact). The device compiler runs on the fast floating point model, which lets
// it regroup the product `o * rr * w * gate` by operand rank (a `w` that the row loop hoists ranks first, a `w` loaded in a norm of its own
// does not) and contract `o * o` into the reduction's adds. The product here is written on the raw vectors under
// `#pragma clang fp reassociate(off) contract(off)`, so its grouping is the source's, ((o * rr) * w) * gate, in every kernel it is
// inlined into; the pragma governs operations written in this scope, which `simd::operator*` (a call into the library) is not.
// The mean is a product by 1 / N (N a power of two: exact), the rsqrt an IEEE 1 / sqrt: both as before.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

#include <functional>

namespace xenithium::kernels {

inline float gdn_rsqrt_ieee(float v) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(esimd::simd<float, 1>(v)))[0];
}

template <int N>
inline sycl::ext::intel::esimd::simd<float, N> gdn_gated_norm_y(sycl::ext::intel::esimd::simd<float, N> ov, sycl::ext::intel::esimd::simd<float, N> wn,
                                                                 sycl::ext::intel::esimd::simd<float, N> gate, float eps) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  namespace esimd = sycl::ext::intel::esimd;
  static_assert(N > 0 && (N & (N - 1)) == 0, "gdn_gated_norm_y: the mean's 1 / N must be exact");
  const esimd::simd<float, N> sq(ov.data() * ov.data());
  const float rr = gdn_rsqrt_ieee(esimd::reduce<float>(sq, std::plus<>()) * (1.f / static_cast<float>(N)) + eps);
  return esimd::simd<float, N>(((ov.data() * rr) * wn.data()) * gate.data());
}

}  // namespace xenithium::kernels
