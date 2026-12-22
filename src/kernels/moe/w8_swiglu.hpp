// Xenithium · the int8-row experts' swiglu (MoeWFmt::w8r1): h = bf16((g x u) x sigmoid(g)) with that product order pinned.
// Private to src/kernels/moe. In b-line: moe.cpp's decode gate_up (its W8 instances) and moe_swiglu_rows, moe_rows_gu.cpp's
// W8 blocks; on this line only moe_rows_gu_split.cpp (XEN_MOE_GU_SPLIT) uses it.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
//
// Why pinned: the kernels build with icpx's default fast floating point, which lets the compiler re-associate
// `gb * sigmoid_v(gb) * ub` per kernel instance. IGC's ISA of the q8-experts build (c232 ROWS-FIX.md) has every int4 gate_up
// instance and most W8 ones computing (g u) sigmoid(g), but the W8 gate_up's one-row bodies - the 1-row step (MC = 1) and
// the KR = 1 row tier of the 8-, 16- and 32-row shapes - computing (g sigmoid(g)) u. The two fp32 products differ in their
// last bit now and then, which moves a bf16 h about once in 10^5: a row's h, and every bit after it, depended on how many
// rows shared its step or its expert (card KL probe: rows 1 vs rows 4 per-chunk nll DIFFERENT; int4 bit-identical).
// Here both products are plain vector multiplies under reassociate(off) - on the raw vectors, since simd's own operators
// carry the ESIMD header's floating-point options - in the order the int4 and the 2- / 4-row W8 instances already had, so
// those keep their bits.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::w8sw {

// the decode / prefill sigmoid_v: 1 / (1 + exp(-x)) on the device's exp and inv
template <int N>
inline sycl::ext::intel::esimd::simd<float, N> sigmoid(sycl::ext::intel::esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// h = bf16((gb x ub) x sigmoid(gb)) of bf16-valued g and u, in this order in every kernel and instance
template <int N>
inline sycl::ext::intel::esimd::simd<sycl::ext::oneapi::bfloat16, N> swiglu(sycl::ext::intel::esimd::simd<float, N> gb,
                                                                             sycl::ext::intel::esimd::simd<float, N> ub) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  namespace esimd = sycl::ext::intel::esimd;
  const esimd::simd<float, N> sg = sigmoid<N>(gb);
  const auto gu = gb.data() * ub.data();  // fp32 g x u
  return esimd::simd<float, N>(gu * sg.data());  // then x sigmoid(g), then bf16
}

}  // namespace xenithium::kernels::w8sw
