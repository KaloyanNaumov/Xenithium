// Xenithium · the routed experts as FP8 E4M3 with 128 x 128 block scales (MoeShape::fp8), W8A16: every code is widened to
// bf16 exactly inside the DPAS tile (tile/fp8_tile.hpp, which yields w x 2^-8), each 128-k group's fp32 sum takes its
// block's scale x 2^8, and the gate / up / h / y rounding points are the int4 path's (moe.hpp): g, u, h bf16, y fp32
// (decode, bf16 under MoeShape::down_bf16) or bf16 (moe_rows). The blob is fp8_experts.hpp's per-card TP layout.
//
// moe_decode and moe_rows call these for the routed slots when MoeShape::fp8; routing, the shared expert, the combine
// and the wires are the int4 path's launches. A slot's / segment's rows are packed in ascending order into blocks of 8;
// a block of 1, 2, 3-4 or 5-8 rows computes on a DPAS repeat count of 1, 2, 4 or 8 (the row tiers of w8_rows.hpp; a
// short tier's tail repeats the last row and is never stored). A row's sums do not depend on its tier: the same bits
// as the 8-row body. No W4A8, no rotation. Host reference: fp8_gate_up_ref / fp8_down_ref (fp8_experts.hpp).
#pragma once

#include <cstddef>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {

// fp8_expert_layout's sections as the MoeWeights::blob offsets (stride: its blob stride, optional).
MoeBlobLayout moe_fp8_blob(int hidden, int inter, int cards, size_t *stride = nullptr);

// Decode: gate_up of routed slots [0, live) of the route record -> sc.h ([slot x shape + row][max(inter, shared_inter)]),
// h = bf16(silu(bf16 g) bf16 u); ksplit work-items per tile share k (1, 2, 4 or 8; parts summed in order).
sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                            int ksplit = 8);
// Decode: down of routed slots [0, live) -> sc.partial ([slot x shape + row][hidden] fp32: this card's k part of y_e).
sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc);

// moe_rows: gate_up of the segments -> sc.h ([list row][inter_local]); down -> sc.y ([list row][hidden], bf16).
sycl::event moe_rows_fp8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc);
sycl::event moe_rows_fp8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc);

}  // namespace xenithium::kernels
