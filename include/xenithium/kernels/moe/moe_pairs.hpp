// Xenithium · MoE: add host-computed (row, expert) outputs to a card's fp32 partial (the prompt group's few-row experts).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace xenithium::kernels {

// y fp32 [m][hidden] (this card's partial, as moe_rows_picks' y). For each of n rows u: row urow[u] gets, in list order,
// pair p in [uoff[u], uoff[u + 1]): topw(row, pe[p]) x bf16(v[p]) (v: fp32 [pairs][hidden], each expert's down output as
// the CPU pool computes it, rounded to bf16 here as moe_rows_picks rounds its own). ids / topw: device [m][topk]
// (moe_route_picks). A pair whose expert is not among its row's picks adds nothing. All pointers: device memory.
sycl::event moe_pairs_add(sycl::queue &q, int n, int hidden, int topk, const int32_t *urow, const int32_t *uoff, const int32_t *pe, const float *v,
                          const int32_t *ids, const float *topw, float *y);

}  // namespace xenithium::kernels
