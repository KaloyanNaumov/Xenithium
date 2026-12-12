#include "xenithium/kernels/inkling2_trace.hpp"
#include "xenithium/kernels/moe/inkling2.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "common/inkling2_conv.hpp"
#include "common/inkling2_mix.hpp"
#include "gemm/inkling2_dpas.hpp"
#include "common/inkling2_route.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using i2dev::kL;

class I2RouteK;
template <int TYPE>
class I2GateUpK;
template <int TYPE>
class I2DownSumK;
template <int TYPE, bool DOWN>
class I2ExpertRowsK;
class I2ExpertCombineK;
template <int TYPE>
class I2TiledGateUpK;
template <int TYPE>
class I2TiledDownK;
template <int TYPE>
class I2DownNextK;

constexpr int kGuRows = 4;  // output rows of gate and of up per work-item (8 row dots share the activation loads)
constexpr int kDnRows = 4;  // output rows of down per work-item

// h[pair][r] = SiTU(s_gate x gate_r . x[t], s_up x up_r . x[t]) for every (row, rank) pair and intermediate channel r.
template <int TYPE>
sycl::event gate_up(sycl::queue &q, int T, const float *x, const int32_t *ids, const uint8_t *layer, size_t stride, int E, int F, int topk,
                    float *h) {
  const size_t rbE = i2_packed_row_bytes(TYPE, E), up_off = i2_expert_up_off(TYPE, F, E);
  return i2_trace_queue(q, "I2GateUpK").parallel_for<I2GateUpK<TYPE>>(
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
        esimd::block_store<float, kGuRows>(hp, hv);
      });
}

// sum[t][e] = sum over ranks k, in rank order, of w[t][k] x (s_down x down_k[e] . h[t][k]).
template <int TYPE>
sycl::event down_sum(sycl::queue &q, int T, const int32_t *ids, const float *w, const uint8_t *layer, size_t stride, int E, int F, int topk,
                     const float *h, float *sum) {
  const size_t rbF = i2_packed_row_bytes(TYPE, F), down_off = i2_expert_down_off(TYPE, F, E);
  return i2_trace_queue(q, "I2DownSumK").parallel_for<I2DownSumK<TYPE>>(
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

inline simd<float, 8> situ8(simd<float, 16> dot, const float *scale) SYCL_ESIMD_FUNCTION {
  const simd<float, 8> g = dot.template select<8, 1>(0) * scale[0];
  const simd<float, 8> u = dot.template select<8, 1>(8) * scale[1];
  const auto a = 4.f * i2dev::tanh_dev<8>(g * 0.25f) * i2dev::sigmoid_dev<8>(g);
  return a * (25.f * i2dev::tanh_dev<8>(esimd::div_ieee(u, simd<float, 8>(25.f))));
}

template <int TYPE>
inline simd<float, 16> down_rank(const float *h, const int32_t *ids, const uint8_t *layer, size_t stride, int F,
                                 size_t down_off, size_t tile_bytes, int pair, int tile) SYCL_ESIMD_FUNCTION {
  const uint8_t *blob = layer + static_cast<size_t>(ids[pair]) * stride;
  const float *xp[1] = {h + static_cast<size_t>(pair) * F};
  const auto dot = i2dev::packed_dpas_rows<TYPE, 1, false, true>(xp, blob + down_off + tile * tile_bytes, F);
  return dot * reinterpret_cast<const float *>(blob)[2];
}

inline simd<float, 16> sum_ranks(uint32_t slm_offset, int topk, const float *weights) SYCL_ESIMD_FUNCTION {
  simd<float, 16> raw(0.f);
  for (int k = 0; k < topk; ++k) raw += esimd::slm_block_load<float, 16>(slm_offset + k * 64) * weights[k];
  return raw;
}

// A group computes four output tiles over the eight experts. Only the last group mixes the resulting row.
template <int TYPE>
sycl::event down_next(sycl::queue &q, const float *h, const int32_t *ids, const float *w, const uint8_t *layer, size_t stride,
                      int F, size_t down_off, size_t tile_bytes, I2ConvEpilogue ep, float *sum, I2NextAttention next) {
  constexpr int width = i2res::width, wg = i2res::wg, group_tiles = 4, topk = 8, groups = width / (16 * group_tiles);
  static_assert(wg == group_tiles * topk);
  return i2_trace_queue(q, "I2DownNextK").parallel_for<I2DownNextK<TYPE>>(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    // Counter election uses its own SLM word. Down rank values and subsequent mix temporaries can share SLM.
    esimd::slm_init<i2res::ctrl_bytes + sizeof(uint32_t)>();
    const int item = it.get_local_id(0), tile = it.get_group(0) * group_tiles + item / topk, rank = item % topk;
    const auto d = down_rank<TYPE>(h, ids, layer, stride, F, down_off, tile_bytes, rank, tile);
    esimd::slm_block_store<float, 16>(item * 64, d);
    esimd::barrier();
    if (rank == 0) {
      const auto raw = sum_ranks(item * 64, topk, w);
      const auto result = i2dev::conv_epilogue<16>(ep, 0, tile * 16, raw, 0);
      i2dev::publish_row<16>(sum + tile * 16, result);
    }
    if (!i2dev::last_group(item, groups, next.counter, i2res::ctrl_bytes)) return;

    const int streams = next.global || next.streams[0].message ? 3 : 1;
    for (int k = 0; k < streams; ++k) {
      i2res::next_attention_stream(item, 0, k, next);
      esimd::barrier();
    }
  });
}

template <int TYPE>
sycl::event tiled_decode(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer,
                         size_t stride, int E, int F, int topk, float *sum, float *h, I2ConvEpilogue ep, const I2NextAttention *next) {
  const size_t gu_tile = 16 * i2_packed_row_bytes(TYPE, E), dn_tile = 16 * i2_packed_row_bytes(TYPE, F);
  const size_t down_off = i2_expert_down_off(TYPE, F, E);
  i2_trace_queue(q, "I2TiledGateUpK").parallel_for<I2TiledGateUpK<TYPE>>(sycl::nd_range<2>({static_cast<size_t>(T) * topk, static_cast<size_t>(F / 8)}, {1, 1}),
                                      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int pair = it.get_global_id(0), tile = it.get_global_id(1);
    const uint8_t *blob = layer + static_cast<size_t>(ids[pair]) * stride;
    const float *xp[1] = {x + static_cast<size_t>(pair / topk) * E};
    const auto dot = i2dev::packed_dpas_rows<TYPE, 1, false, true>(xp, blob + kI2ExpertHead + tile * gu_tile, E);
    esimd::block_store<float, 8>(h + static_cast<size_t>(pair) * F + tile * 8, situ8(dot, reinterpret_cast<const float *>(blob)));
  });
  if (next) return down_next<TYPE>(q, h, ids, w, layer, stride, F, down_off, dn_tile, ep, sum, *next);
  const int group_rows = ep.taps ? T : 1;
  return i2_trace_queue(q, "I2TiledDownK").parallel_for<I2TiledDownK<TYPE>>(
      sycl::nd_range<2>({static_cast<size_t>(T / group_rows) * topk, static_cast<size_t>(E / 16)}, {static_cast<size_t>(topk), 1}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t raw_base = 8 * 8 * 64;
        esimd::slm_init<raw_base + 8 * 64>();
        const int tile = it.get_global_id(1), first = it.get_group(0) * group_rows, rank = it.get_local_id(0);
        for (int r = 0; r < group_rows; ++r) {
          const int pair = (first + r) * topk + rank;
          const auto d = down_rank<TYPE>(h, ids, layer, stride, F, down_off, dn_tile, pair, tile);
          esimd::slm_block_store<float, 16>((r * 8 + rank) * 64, d);
        }
        esimd::barrier();
        for (int r = rank; r < group_rows; r += topk) {
          const int t = first + r;
          const auto raw = sum_ranks(r * 8 * 64, topk, w + t * topk);
          float *dst = sum + static_cast<size_t>(t) * E + tile * 16;
          if (!ep.taps) esimd::block_store<float, 16>(dst, raw);
          else if (group_rows == 1) esimd::block_store<float, 16>(dst, i2dev::conv_epilogue<16>(ep, 0, tile * 16, raw, raw_base));
          else esimd::slm_block_store<float, 16>(raw_base + r * 64, raw);
        }
        if (group_rows > 1) {
          esimd::barrier();
          for (int r = rank; r < group_rows; r += topk) {
            const auto raw = esimd::slm_block_load<float, 16>(raw_base + r * 64);
            const auto out = i2dev::conv_epilogue<16>(ep, r, tile * 16, raw, raw_base);
            esimd::block_store<float, 16>(sum + static_cast<size_t>(r) * E + tile * 16, out);
          }
        }
      });
}

// Both GEMMs use the same expert-ordered list. A DPAS block holds at most eight tokens of one expert.
template <int TYPE, bool DOWN>
void grouped_gemm(sycl::queue &q, int max_blocks, const int32_t *blocks, const int32_t *count, const int32_t *rows,
                  const float *input, const uint8_t *layer, size_t stride, int E, int F, float *out) {
  constexpr int width = DOWN ? 16 : 8;
  const int outputs = DOWN ? E : F, cols = DOWN ? F : E;
  const size_t row_bytes = i2_packed_row_bytes(TYPE, cols);
  const size_t first = DOWN ? i2_expert_down_off(TYPE, F, E) : i2_expert_gate_off();
  i2_trace_queue(q, DOWN ? "I2ExpertRowsK down" : "I2ExpertRowsK gate/up").parallel_for<I2ExpertRowsK<TYPE, DOWN>>(
      sycl::nd_range<2>({static_cast<size_t>(max_blocks), static_cast<size_t>(outputs / width)}, {1, 1}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int block = it.get_global_id(0);
        if (block >= *count) return;
        const int32_t *b = blocks + 4 * block;
        const int pos = b[1], n = b[2], col = it.get_global_id(1) * width;
        const uint8_t *blob = layer + static_cast<size_t>(b[0]) * stride;
        const float *scale = reinterpret_cast<const float *>(blob);
        const float *xp[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const int p = pos + (t < n ? t : n - 1);
          xp[t] = input + static_cast<size_t>(DOWN ? p : rows[p]) * cols;
        }
        const uint8_t *wp = blob + first + it.get_global_id(1) * (16 * row_bytes);
        auto acc = i2dev::packed_dpas_rows<TYPE, 8>(xp, wp, cols);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < n) {
            float *dst = out + static_cast<size_t>(pos + t) * outputs + col;
            if constexpr (DOWN) {
              const simd<float, 16> v = acc.template select<16, 1>(16 * t);
              esimd::block_store<float, 16>(dst, v * scale[2]);
            } else {
              const simd<float, 16> dot = acc.template select<16, 1>(16 * t);
              esimd::block_store<float, 8>(dst, situ8(dot, scale));
            }
          }
        }
      });
}

sycl::event combine_rows(sycl::queue &q, int T, int E, int topk, const int32_t *slots, const float *down, const float *w, float *sum) {
  return i2_trace_queue(q, "I2ExpertCombineK").parallel_for<I2ExpertCombineK>(sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(E / 32)}, {1, 1}),
                                         [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int t = it.get_global_id(0), col = 32 * it.get_global_id(1);
    simd<float, 32> total(0.f);
    for (int k = 0; k < topk; ++k) {
      const int pair = t * topk + k;
      total += esimd::block_load<float, 32>(down + static_cast<size_t>(slots[pair]) * E + col) * w[pair];
    }
    esimd::block_store<float, 32>(sum + static_cast<size_t>(t) * E + col, total);
  });
}

template <int TYPE>
sycl::event grouped_experts(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer,
                            size_t stride, int E, int F, int topk, float *sum, float *scratch, int expert_count) {
  const int pairs = T * topk, max_blocks = i2_expert_blocks(pairs, expert_count);
  float *h = scratch, *down = h + static_cast<size_t>(pairs) * F;
  int32_t *rows = reinterpret_cast<int32_t *>(down + static_cast<size_t>(pairs) * E);
  int32_t *slots = rows + pairs, *blocks = slots + pairs, *count = blocks + 4 * max_blocks;
  moe_group_blocks(i2_trace_queue(q, "moe_group_blocks"), T, expert_count, topk, ids, 8, rows, slots, blocks, count);
  grouped_gemm<TYPE, false>(q, max_blocks, blocks, count, rows, x, layer, stride, E, F, h);
  grouped_gemm<TYPE, true>(q, max_blocks, blocks, count, rows, h, layer, stride, E, F, down);
  return combine_rows(q, T, E, topk, slots, down, w, sum);
}

}  // namespace

sycl::event i2_route(sycl::queue &q, int T, const float *x, const float *router, const float *bias, int experts, int E, int topk, int32_t *ids,
                     float *w, float *scratch) {
  if (T < 1 || experts < 32 || experts % 32 || experts > 256 || E < 32 || E % 32 || topk < 1 || topk > 8 || topk > experts)
    throw std::invalid_argument("i2_route: T, experts (a multiple of 32 up to 256), E (a multiple of 32) or topk (1..8)");
  constexpr int wg = i2dev::kRouteItems;
  // A thread computes at most eight expert scores. Compare scores inside this group before any leave the card's SLM.
  return i2_trace_queue(q, "I2RouteK").parallel_for<I2RouteK>(sycl::nd_range<1>(static_cast<size_t>(T) * wg, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<i2dev::kRouteBytes>();
    const int t = it.get_group(0), lane = it.get_local_id(0);
    const float *xr = x + static_cast<size_t>(t) * E;
    i2dev::route_row<false, 0>(lane, E, experts, topk, xr, router, bias, ids + t * topk, w + t * topk);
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

sycl::event i2_experts_tiled(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer,
                             size_t stride, int type, int E, int F, int topk, float *sum, float *scratch, int expert_count, I2ConvEpilogue ep,
                             const I2NextAttention *next) {
  if (type != kI2PackNvfp4 && type != kI2PackQ8) throw std::invalid_argument("i2_experts: the type is not NVFP4 (40) or Q8_0 (8)");
  if (T < 1 || E < 64 || E % 64 || F < 64 || F % 64 || topk < 1 || topk > 8)
    throw std::invalid_argument("i2_experts: T, E or F (multiples of 64) or topk (1..8)");
  if (expert_count < topk || expert_count > kMoeMaxExperts) throw std::invalid_argument("i2_experts_tiled: invalid expert count");
  if (ep.taps && (T > 8 || ep.width != E || !ep.hist)) throw std::invalid_argument("i2_experts_tiled: invalid convolution epilogue");
  if (next && (T != 1 || topk != 8 || E != i2res::width || !ep.taps || !next->counter || !next->queries ||
               next->n_states < 1 || next->n_states > kI2MixMaxStates || next->states[next->n_states - 1] != sum))
    throw std::invalid_argument("i2_experts_tiled: invalid next attention mix");
  if (T >= 16) {
    if (type == kI2PackNvfp4) return grouped_experts<kI2PackNvfp4>(q, T, x, ids, w, layer, stride, E, F, topk, sum, scratch, expert_count);
    return grouped_experts<kI2PackQ8>(q, T, x, ids, w, layer, stride, E, F, topk, sum, scratch, expert_count);
  }
  if (type == kI2PackNvfp4) return tiled_decode<kI2PackNvfp4>(q, T, x, ids, w, layer, stride, E, F, topk, sum, scratch, ep, next);
  return tiled_decode<kI2PackQ8>(q, T, x, ids, w, layer, stride, E, F, topk, sum, scratch, ep, next);
}

}  // namespace xenithium::kernels
