// Xenithium · the hyper-connection mixer's combine + norm for one work-item (private to src/kernels). The mixer's own
// launches (hc_fused.cpp) and a producer's launch that runs the combine + norm behind its own sum (the decode MoE's
// combine: moe.cpp) inline the same body, so every form writes the same bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/residual/hc_up_mix_body.hpp"

namespace xenithium::kernels::hc_norm {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = hc_bf16;

inline constexpr int kNormParts = 8;  // work-items per (row, stream)
inline constexpr int kNormChunk = 64;  // bf16 per load
inline constexpr int kStreams = kHcUpMixStreams;  // the fused up-mix is built for 4 streams
static_assert(kRowSumItems == kStreams * kNormParts, "a row's work-group (row_sum.hpp) is the norm's items");

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// The combine's scale of stream st's block on a row: 2 sigmoid(bf16(inj_s) / S).
inline float combine_scale(const float *inj_row, int inj_col, int st, int S) SYCL_ESIMD_FUNCTION {
  const float l = static_cast<float>(bf16(inj_row[inj_col + st]));
  esimd::simd<float, 1> lv(l / static_cast<float>(S));
  return 2.f * static_cast<float>(sigmoid_v<1>(lv)[0]);
}

// norm_reg's body for one item: PER values of one (row, stream) at res + base (and xn + base), the stream's norm
// weights at w_st. block_chunk(j) gives the block's j-th CHUNK values of the item's part (COMBINE only). The
// kNormParts items of the stream store their partial sums of squares at SLM byte slm_parts + 4 p and every item adds
// them in part order after a barrier of the whole work-group (all its items must call this). CHUNK: bf16 per load and
// the lanes the squares are summed in (kNormChunk; another value sums them in another order).
template <bool COMBINE, int PER, int CHUNK = kNormChunk, class BlockChunk>
inline void norm_part(bf16 *res, size_t base, BlockChunk block_chunk, float m, const bf16 *w_st, uint32_t slm_parts, int p, int H, float eps,
                      bf16 *xn) SYCL_ESIMD_FUNCTION {
  static_assert(PER % CHUNK == 0, "whole chunks per item");
  constexpr int kCh = PER / CHUNK;
  esimd::simd<float, PER> vals;
  esimd::simd<float, CHUNK> acc(0.f);
#pragma unroll
  for (int j = 0; j < kCh; ++j) {
    esimd::simd<float, CHUNK> v = esimd::block_load<bf16, CHUNK>(res + base + j * CHUNK);
    if constexpr (COMBINE) {
      const esimd::simd<float, CHUNK> b = block_chunk(j);
      const esimd::simd<bf16, CHUNK> r = b * m + v;  // one mad per element, as norm_fast
      v = r;
    }
    vals.template select<CHUNK, 1>(j * CHUNK) = v;
    acc += v * v;
  }
  esimd::simd<bf16, PER> wv;
#pragma unroll
  for (int j = 0; j < kCh; ++j)
    wv.template select<CHUNK, 1>(j * CHUNK) = esimd::block_load<bf16, CHUNK>(w_st + p * PER + j * CHUNK);
  esimd::slm_block_store<float, 1>(slm_parts + static_cast<uint32_t>(p * sizeof(float)), esimd::simd<float, 1>(esimd::reduce<float>(acc, std::plus<>())));
  esimd::barrier();
  const esimd::simd<float, kNormParts> parts = esimd::slm_block_load<float, kNormParts>(slm_parts);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kNormParts; ++i) ss += parts[i];
  const esimd::simd<float, 1> mean(ss / static_cast<float>(H) + eps);
  const float rr = esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(mean))[0];
#pragma unroll
  for (int j = 0; j < kCh; ++j) {
    const esimd::simd<float, CHUNK> v = vals.template select<CHUNK, 1>(j * CHUNK);
    if constexpr (COMBINE) esimd::block_store<bf16, CHUNK>(res + base + j * CHUNK, esimd::simd<bf16, CHUNK>(v));
    const esimd::simd<float, CHUNK> y = v * rr;
    const esimd::simd<float, CHUNK> wf = wv.template select<CHUNK, 1>(j * CHUNK);
    esimd::block_store<bf16, CHUNK>(xn + base + j * CHUNK, esimd::simd<bf16, CHUNK>(y * wf + y));  // Gemma (1 + w)
  }
}

// A row's work-group of kStreams x kNormParts items whose first half left the row's rounded block in SLM (H bf16 from
// byte 0; the partial sums of squares follow it): item lid = (stream, part) of `row` runs norm_part with its block
// values from there. After a barrier of the whole work-group; all its items must call this.
template <int PER>
inline constexpr uint32_t kSlmBlockBytes = PER * kNormParts * sizeof(bf16);
template <int PER>
inline constexpr uint32_t kSlmRowBytes = kSlmBlockBytes<PER> + kStreams * kNormParts * sizeof(float);
template <int PER>
inline void norm_from_slm(int row, int lid, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *w, float eps, bf16 *xn) SYCL_ESIMD_FUNCTION {
  constexpr int S = kStreams, H = PER * kNormParts;
  const int st = lid / kNormParts, p = lid % kNormParts;
  const size_t base = (static_cast<size_t>(row) * S + st) * H + static_cast<size_t>(p) * PER;
  const float m = combine_scale(inj + static_cast<size_t>(row) * inj_ld, inj_col, st, S);
  auto block_chunk = [&](int j) SYCL_ESIMD_FUNCTION {
    const uint32_t at = static_cast<uint32_t>((p * PER + j * kNormChunk) * sizeof(bf16));
    return esimd::simd<float, kNormChunk>(esimd::slm_block_load<bf16, kNormChunk>(at));
  };
  norm_part<true, PER>(res, base, block_chunk, m, w + static_cast<size_t>(st) * H, kSlmBlockBytes<PER> + static_cast<uint32_t>(st * kNormParts * sizeof(float)), p,
                       H, eps, xn);
}

}  // namespace xenithium::kernels::hc_norm
