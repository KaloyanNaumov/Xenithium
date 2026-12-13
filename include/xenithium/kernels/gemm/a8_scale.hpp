// Xenithium · the W8A8 / W4A8 quantisers' scale: s = amax / 127, correctly rounded, without a division.
// Host-testable (no SYCL). Every X-DIV site (pf_dense, row_quant, rot_quant, w4a8_rows, w4a16_rows, rmsnorm Q8, moe rows, gqa) reads it.
//
// A device compiler turns `x / 127.f` (a division by a compile-time constant) into `x * (1.f / 127.f)` even where the source says
// esimd::div_ieee: the product is one ulp off the quotient for ~5 % of the amaxes, and every output of such a row then carries it
// (xenithium-test-dflash, pf_dense W8A8 per row above 32 rows: 4 to 4.7 % of elements one ulp off, whole rows at a time). X-DIV put a
// runtime divisor into the kernel so the division stayed a true IEEE division; on Xe div_ieee is a long sequence per group.
//
// The reciprocal r = fl(1/127) goes into the kernel as a runtime value (a volatile read on the host, so the device cannot fold it) and
// the quotient is the product corrected once: q = amax * r; e = fma(-q, 127, amax); q = fma(e, r, q). Checked on the host for every
// positive finite float (2^31 values, subnormals included) against the true amax / 127.f: 0 differ (test_div_host re-checks a stride of
// them). llvm.fma is neither reassociated nor re-fused, so the three operations survive the fast floating point model.
#pragma once

namespace xenithium::kernels {

inline constexpr float kA8ScaleDiv = 127.f;
// The divisor, opaque to the compiler (the reference rule below and the tests).
inline float a8_scale_divisor() {
  volatile float d = kA8ScaleDiv;
  return d;
}
// 1 / 127 rounded to float, opaque to the device compiler: the value a kernel captures as r127.
inline float a8_scale_recip() {
  volatile float r = 1.f / kA8ScaleDiv;
  return r;
}
// amax / 127 correctly rounded: a product, one exact residual, one corrected product (3 flops, no division).
inline float a8_quot127(float amax, float r127) {
  const float q = amax * r127;
  const float e = __builtin_fmaf(-q, kA8ScaleDiv, amax);
  return __builtin_fmaf(e, r127, q);
}
// The rule: the row's scale from its absolute maximum (== amax / 127.f exactly); an all-zero row has scale 0.
inline float a8_row_scale(float amax, float r127 = a8_scale_recip()) { return amax > 0.f ? a8_quot127(amax, r127) : 0.f; }

}  // namespace xenithium::kernels
