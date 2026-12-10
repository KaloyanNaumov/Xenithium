// Xenithium · mHC residual mixer of GLM-5.3 on the card (the math: mhc_ref.hpp).
// Both cards hold all 4 streams and run the same code: no exchange.
//
// mhc_pre is one launch: rows x kchunks work-groups, each a slice of the 24-row GEMM (fn . flat: 128 h of each
// stream) plus the slice's sum of squares, partials to scratch in a fixed slot. The last work-group of a row to finish (a device-scope
// counter, reset by that work-group) sums the partials in slice order, runs the sigmoids and the Sinkhorn (one
// sub-group, a lane per comb element), writes the row's MhcMix, then the block input. The bits do not depend on the
// order the work-groups finish in.
// mhc_post is one element-wise launch, in place on the streams.
//
// Rounding: streams and the block input are bf16; every sum and coefficient is fp32. fn is bf16 row-major [24][4 hidden]
// (the pack's BF16 matrix as stored, no packing).
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace xenithium::kernels {

using mhc_bf16 = sycl::ext::oneapi::bfloat16;

struct MhcWeights {
  const mhc_bf16 *fn = nullptr;   // [24][4 hidden]
  const float *base = nullptr;    // [24]
  const float *scale = nullptr;   // [3]
};

// k values of one pre work-group's GEMM slice (128 h of each of the 4 streams); hidden % 128 == 0.
inline constexpr int kMhcKChunk = 512;
inline int mhc_kchunks(const MhcShape &s) { return s.width() / kMhcKChunk; }

// Device scratch of one queue. count must be zero when allocated (the kernel leaves it zero after each call).
struct MhcScratch {
  float *part = nullptr;      // [rows_cap][kchunks][25]
  uint32_t *count = nullptr;  // [rows_cap]
};
inline size_t mhc_part_floats(const MhcShape &s) { return static_cast<size_t>(s.rows_cap) * mhc_kchunks(s) * (kMhcMixes + 1); }
inline size_t mhc_count_words(const MhcShape &s) { return static_cast<size_t>(s.rows_cap); }

struct MhcEvents {
  sycl::event done;
};

// res bf16 [rows][4][hidden] (read only); norm_w fp32 [hidden] or null; x bf16 [rows][hidden]; mix [rows].
// rows <= s.rows_cap. prev [rows]: s.lag_pre only (DeepSeek-V4.1): x uses prev's pre (null = stream 0). prev may be mix
// itself (the call reads prev before it writes mix), so a model can keep one mix buffer for the whole chain.
MhcEvents mhc_pre(sycl::queue &q, const MhcShape &s, int rows, const mhc_bf16 *res, const MhcWeights &w, const MhcScratch &sc,
                  const float *norm_w, mhc_bf16 *x, MhcMix *mix, const MhcMix *prev = nullptr);
// mhc_post(res, block, mix) then mhc_pre(res, w, ..., mix) as one launch, the same bits as the two calls. The decode
// step's sequence pre, post_pre x 89, post runs 91 launches instead of 180.
MhcEvents mhc_post_pre(sycl::queue &q, const MhcShape &s, int rows, mhc_bf16 *res, const mhc_bf16 *block, const MhcWeights &w, const MhcScratch &sc,
                       const float *norm_w, mhc_bf16 *x, MhcMix *mix, const MhcMix *prev = nullptr);
// The head of a lag_pre model: x = sum over s of prev.pre[s] * stream[s] (prev null = stream 0), then rmsnorm * norm_w
// (eps norm_eps) when norm_w is given. One work-group per row.
sycl::event mhc_collapse(sycl::queue &q, const MhcShape &s, int rows, const mhc_bf16 *res, const MhcMix *prev, const float *norm_w, mhc_bf16 *x);
// res bf16 [rows][4][hidden] in place; block bf16 [rows][hidden]; mix [rows] from mhc_pre.
sycl::event mhc_post(sycl::queue &q, const MhcShape &s, int rows, mhc_bf16 *res, const mhc_bf16 *block, const MhcMix *mix);
// The GLM head's norm: out[r] = bf16(rmsnorm(mean of the streams) x norm_w), fp32. res [rows][streams][hidden]; out [rows][hidden].
sycl::event mhc_mean_norm(sycl::queue &q, int rows, int hidden, int streams, const mhc_bf16 *res, const float *norm_w, float eps, mhc_bf16 *out);
// mhc_post(res, block, mix) then mhc_mean_norm as one launch, the same bits as the two calls (res and out). streams == 4.
sycl::event mhc_post_mean_norm(sycl::queue &q, int rows, int hidden, int streams, mhc_bf16 *res, const mhc_bf16 *block, const MhcMix *mix,
                               const float *norm_w, float eps, mhc_bf16 *out);
// XEN_MHC_CACHE (mhc.cpp) is read once at start-up. Tests set it here to compare the two forms in one process.
void mhc_cache_set(bool on);

}  // namespace xenithium::kernels
