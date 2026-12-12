#include "xenithium/kernels/moe/inkling2.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using i2dev::kL;

class I2RouteScoreK;
class I2RouteSelectK;
template <int TYPE>
class I2GateUpK;
template <int TYPE>
class I2DownSumK;

constexpr int kGuRows = 4;  // output rows of gate and of up per work-item (8 row dots share the activation loads)
constexpr int kDnRows = 4;  // output rows of down per work-item

// h[pair][r] = SiTU(s_gate x gate_r . x[t], s_up x up_r . x[t]) for every (row, rank) pair and intermediate channel r.
// Later, for grouped rows (verify, prefill): bucket the pairs by expert and give rows_dot the rows of one expert as its
// TT activation rows, so a weight segment is loaded once for the rows that picked the same expert.
template <int TYPE>
sycl::event gate_up(sycl::queue &q, int T, const float *x, const int32_t *ids, const uint8_t *layer, size_t stride, int E, int F, int topk,
                    float *h) {
  const size_t rbE = i2_packed_row_bytes(TYPE, E), up_off = i2_expert_up_off(TYPE, F, E);
  return q.parallel_for<I2GateUpK<TYPE>>(
      sycl::nd_range<2>({static_cast<size_t>(T) * topk, static_cast<size_t>(F / kGuRows)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int pair = static_cast<int>(it.get_global_id(0)), r0 = static_cast<int>(it.get_global_id(1)) * kGuRows;
        const int t = pair / topk;
        const uint8_t *blob = layer + static_cast<size_t>(ids[pair]) * stride;
        const float *head = reinterpret_cast<const float *>(blob);
        const float s_gate = head[0], s_up = head[1];
        const uint8_t *rp[2 * kGuRows];
#pragma unroll
        for (int r = 0; r < kGuRows; ++r) {
          rp[r] = blob + kI2ExpertHead + static_cast<size_t>(r0 + r) * rbE;
          rp[kGuRows + r] = blob + up_off + static_cast<size_t>(r0 + r) * rbE;
        }
        const float *xp[1] = {x + static_cast<size_t>(t) * E};
        simd<float, kL> acc[2 * kGuRows];
#pragma unroll
        for (int i = 0; i < 2 * kGuRows; ++i) acc[i] = 0.f;
        i2dev::rows_dot<TYPE, 2 * kGuRows, 1>(rp, E, xp, acc);
        simd<float, 8> gu;  // lanes 0-3: g, 4-7: u
#pragma unroll
        for (int r = 0; r < kGuRows; ++r) {
          gu[r] = i2dev::lane_sum<kL>(acc[r]) * s_gate;
          gu[kGuRows + r] = i2dev::lane_sum<kL>(acc[kGuRows + r]) * s_up;
        }
        // SiTU: ((4 tanh(g / 4)) x sigmoid(g)) x (25 tanh(u / 25))
        const simd<float, 8> cap({4.f, 4.f, 4.f, 4.f, 25.f, 25.f, 25.f, 25.f});
        simd<float, 8> th = i2dev::tanh_dev<8>(esimd::div_ieee(gu, cap)) * cap;
        simd<float, 8> sg = i2dev::sigmoid_dev<8>(gu);
        const simd<float, 4> a = th.template select<4, 1>(0), b = th.template select<4, 1>(4), s = sg.template select<4, 1>(0);
        const simd<float, 4> hv = (a * s) * b;
        float *hp = h + static_cast<size_t>(pair) * F + r0;
#pragma unroll
        for (int r = 0; r < kGuRows; ++r) hp[r] = hv[r];
      });
}

// sum[t][e] = sum over ranks k, in rank order, of w[t][k] x (s_down x down_k[e] . h[t][k]).
template <int TYPE>
sycl::event down_sum(sycl::queue &q, int T, const int32_t *ids, const float *w, const uint8_t *layer, size_t stride, int E, int F, int topk,
                     const float *h, float *sum) {
  const size_t rbF = i2_packed_row_bytes(TYPE, F), down_off = i2_expert_down_off(TYPE, F, E);
  return q.parallel_for<I2DownSumK<TYPE>>(
      sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(E / kDnRows)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int t = static_cast<int>(it.get_global_id(0)), e0 = static_cast<int>(it.get_global_id(1)) * kDnRows;
        simd<float, kDnRows> total(0.f);
        for (int k = 0; k < topk; ++k) {
          const int pair = t * topk + k;
          const uint8_t *blob = layer + static_cast<size_t>(ids[pair]) * stride;
          const float s_down = reinterpret_cast<const float *>(blob)[2], wk = w[pair];
          const uint8_t *rp[kDnRows];
#pragma unroll
          for (int r = 0; r < kDnRows; ++r) rp[r] = blob + down_off + static_cast<size_t>(e0 + r) * rbF;
          const float *xp[1] = {h + static_cast<size_t>(pair) * F};
          simd<float, kL> acc[kDnRows];
#pragma unroll
          for (int r = 0; r < kDnRows; ++r) acc[r] = 0.f;
          i2dev::rows_dot<TYPE, kDnRows, 1>(rp, F, xp, acc);
          simd<float, kDnRows> d;
#pragma unroll
          for (int r = 0; r < kDnRows; ++r) d[r] = i2dev::lane_sum<kL>(acc[r]);
          total = total + (d * s_down) * wk;
        }
        float *op = sum + static_cast<size_t>(t) * E + e0;
#pragma unroll
        for (int r = 0; r < kDnRows; ++r) op[r] = total[r];
      });
}

template <int TYPE>
sycl::event experts(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer, size_t stride, int E, int F,
                    int topk, float *sum, float *scratch) {
  gate_up<TYPE>(q, T, x, ids, layer, stride, E, F, topk, scratch);
  return down_sum<TYPE>(q, T, ids, w, layer, stride, E, F, topk, scratch, sum);
}

}  // namespace

sycl::event i2_route(sycl::queue &q, int T, const float *x, const float *router, const float *bias, int experts, int E, int topk, int32_t *ids,
                     float *w, float *scratch) {
  if (T < 1 || experts < 32 || experts % 32 || experts > 256 || E < 32 || E % 32 || topk < 1 || topk > 8 || topk > experts)
    throw std::invalid_argument("i2_route: T, experts (a multiple of 32 up to 256), E (a multiple of 32) or topk (1..8)");
  const int per_row = 2 * experts + 8;  // s, s + bias, the selected s (i2_route_scratch_floats)
  // s = sigmoid(router[e] . x[t]), b = s + bias[e]
  q.parallel_for<I2RouteScoreK>(sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(experts)}, {1, 1}),
                                [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                                  const int t = static_cast<int>(it.get_global_id(0)), e = static_cast<int>(it.get_global_id(1));
                                  const float *wr = router + static_cast<size_t>(e) * E, *xr = x + static_cast<size_t>(t) * E;
                                  simd<float, kL> acc(0.f);
                                  for (int c = 0; c < E; c += kL) acc = acc + esimd::block_load<float, kL>(wr + c) * esimd::block_load<float, kL>(xr + c);
                                  const simd<float, 8> s = i2dev::sigmoid_dev<8>(simd<float, 8>(i2dev::lane_sum<kL>(acc)));
                                  float *row = scratch + static_cast<size_t>(t) * per_row;
                                  const float sv = s[0];
                                  row[e] = sv;
                                  row[experts + e] = sv + bias[e];
                                });
  // the ranks (b descending, ties to the lower id), the first topk in rank order, their weights
  return q.parallel_for<I2RouteSelectK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_global_id(0));
    float *row = scratch + static_cast<size_t>(t) * per_row;
    const float *s = row, *b = row + experts;
    float *sel = row + 2 * experts;
#pragma unroll
    for (int r = 0; r < 8; ++r) sel[r] = 0.f;
    for (int e = 0; e < experts; ++e) {
      const float be = b[e];
      if (!(be >= -INFINITY)) continue;  // a NaN score is no candidate
      int rank = 0;
      for (int c = 0; c < experts; c += 32) {
        const simd<float, 32> bj = esimd::block_load<float, 32>(b + c);
        const simd<int32_t, 32> idx(c, 1);
        const esimd::simd_mask<32> above = (bj > be) | ((bj == be) & (idx < e));
        rank += __builtin_popcount(esimd::pack_mask(above));
      }
      if (rank < topk) {
        sel[rank] = s[e];
        ids[t * topk + rank] = e;
      }
    }
    float total = 0.f;
    for (int r = 0; r < topk; ++r) total += sel[r];
    const simd<float, 8> sv = esimd::block_load<float, 8>(sel);
    const simd<float, 8> wv = esimd::div_ieee(sv, simd<float, 8>(total + 1e-20f)) * static_cast<float>(topk);
    for (int r = 0; r < topk; ++r) w[t * topk + r] = wv[r];
  });
}

sycl::event i2_experts(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer, size_t expert_stride,
                       int type, int E, int F, int topk, float *sum, float *scratch) {
  if (type != kI2PackNvfp4 && type != kI2PackQ8) throw std::invalid_argument("i2_experts: the type is not NVFP4 (40) or Q8_0 (8)");
  if (T < 1 || E < 64 || E % 64 || F < 64 || F % 64 || topk < 1 || topk > 8)
    throw std::invalid_argument("i2_experts: T, E or F (multiples of 64) or topk (1..8)");
  if (type == kI2PackNvfp4) return experts<kI2PackNvfp4>(q, T, x, ids, w, layer, expert_stride, E, F, topk, sum, scratch);
  return experts<kI2PackQ8>(q, T, x, ids, w, layer, expert_stride, E, F, topk, sum, scratch);
}

}  // namespace xenithium::kernels
