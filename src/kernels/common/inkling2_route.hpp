#pragma once

#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels::i2dev {

inline constexpr int kRouteItems = 32;
inline constexpr uint32_t kRouteBytes = (256 + 8) * sizeof(float) + 8 * sizeof(int32_t);

// A workgroup ranks its row. ScoreBase lies beyond the input row if the caller stages that row in SLM.
template <bool StagedInput, uint32_t ScoreBase>
inline void route_row(int lane, int E, int experts, int topk, const float *xr, const float *router,
                      const float *bias, int32_t *ids, float *w) SYCL_ESIMD_FUNCTION {
  constexpr int wg = kRouteItems;
  constexpr uint32_t selected = ScoreBase + 256 * sizeof(float);
  constexpr uint32_t selected_ids = selected + 8 * sizeof(float);
  simd<float, 8> scores(0.f);
  for (int e = lane; e < experts; e += wg) {
    const float *wr = router + static_cast<size_t>(e) * E;
    simd<float, kL> acc(0.f);
    for (int c = 0; c < E; c += kL) {
      simd<float, kL> v;
      if constexpr (StagedInput) v = esimd::slm_block_load<float, kL>(static_cast<uint32_t>(c) * sizeof(float));
      else v = esimd::block_load<float, kL>(xr + c);
      acc += esimd::block_load<float, kL>(wr + c) * v;
    }
    scores[e / wg] = i2dev::lane_sum<kL>(acc);
  }
  scores = i2dev::sigmoid_dev<8>(scores);
  for (int e = lane; e < experts; e += wg)
    esimd::slm_scalar_store<float>(ScoreBase + e * sizeof(float), scores[e / wg] + bias[e]);
  if (lane < topk) {
    esimd::slm_scalar_store<float>(selected + lane * sizeof(float), 0.f);
    esimd::slm_scalar_store<int32_t>(selected_ids + lane * sizeof(int32_t), 0);
  }
  esimd::barrier();
  for (int e = lane; e < experts; e += wg) {
    const float be = scores[e / wg] + bias[e];
    if (!(be >= -INFINITY)) continue;
    int rank = 0;
    for (int c = 0; c < experts; c += 32) {
      const simd<float, 32> bj = esimd::slm_block_load<float, 32>(ScoreBase + c * sizeof(float));
      const esimd::simd_mask<32> above = (bj > be) | ((bj == be) & (simd<int32_t, 32>(c, 1) < e));
      rank += __builtin_popcount(esimd::pack_mask(above));
    }
    if (rank < topk) {
      esimd::slm_scalar_store<float>(selected + rank * sizeof(float), scores[e / wg]);
      esimd::slm_scalar_store<int32_t>(selected_ids + rank * sizeof(int32_t), e);
    }
  }
  esimd::barrier();
  if (lane == 0) {
    const simd<float, 8> sel = esimd::slm_block_load<float, 8>(selected);
    float total = 0.f;
    for (int r = 0; r < topk; ++r) total += sel[r];
    const simd<float, 8> weight = esimd::div_ieee(sel, simd<float, 8>(total + 1e-20f)) * static_cast<float>(topk);
    const simd<int32_t, 8> ranked_ids = esimd::slm_block_load<int32_t, 8>(selected_ids);
    for (int r = 0; r < topk; ++r) {
      w[r] = weight[r];
      ids[r] = ranked_ids[r];
    }
  }
}

}  // namespace xenithium::kernels::i2dev
