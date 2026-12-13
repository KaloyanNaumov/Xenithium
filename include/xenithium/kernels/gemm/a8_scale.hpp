// Xenithium · the W8A8 per-row quantiser's scale: s = amax / 127 by an IEEE division, never a multiply by 1 / 127.
// Host-testable (no SYCL). pf_dense.cpp's quant_row reads the divisor from here.
//
// A device compiler turns `x / 127.f` (a division by a compile-time constant) into `x * (1.f / 127.f)` even where the source says
// esimd::div_ieee: the product is one ulp off the quotient for ~5 % of the amaxes, and every output of such a row then carries it
// (xenithium-test-dflash, pf_dense W8A8 per row above 32 rows: 4 to 4.7 % of elements one ulp off, whole rows at a time). The
// divisor goes into the kernel as an argument (a volatile read on the host), so the device sees a runtime value and emits the
// division.
#pragma once

namespace xenithium::kernels {

inline constexpr float kA8ScaleDiv = 127.f;
// The divisor a kernel captures: the same 127, opaque to the device compiler.
inline float a8_scale_divisor() {
  volatile float d = kA8ScaleDiv;
  return d;
}
// The rule (host): the row's scale from its absolute maximum; an all-zero row has scale 0.
inline float a8_row_scale(float amax, float divisor = kA8ScaleDiv) { return amax > 0.f ? amax / divisor : 0.f; }

}  // namespace xenithium::kernels
