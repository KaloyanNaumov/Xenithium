#include "xenithium/kernels/inkling2_trace.hpp"
#include "xenithium/kernels/head/inkling2.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels {

class I2HeadArgmaxK;
class I2HeadMergeK;

sycl::event i2_head(sycl::queue &q, int T, const float *x, const uint8_t *W, int row0, int nrows, int E, float *logits, size_t stride, int col0) {
  i2dev::check_q8_rows("i2_head", T, nrows, E);
  if (T == 1) return i2dev::q8_rows<8, 1, true>(q, T, x, static_cast<size_t>(E), W, row0, nrows, E, logits, stride, col0);
  return i2dev::q8_rows<2, 4, true>(q, T, x, static_cast<size_t>(E), W, row0, nrows, E, logits, stride, col0);
}

template <int TT>
class I2HeadTileK;

template <int TT>
static sycl::event project_tiles(sycl::queue &q, int T, const float *x, const uint8_t *weights, int rows, int cols, float *logits,
                                 int32_t id0, int32_t excluded, uint64_t *tile_winners) {
  namespace esimd = sycl::ext::intel::esimd;
  using esimd::simd;
  constexpr int R = kI2HeadTile;
  const int tiles = (rows + R - 1) / R;
  const int blocks = cols / 32;
  return i2_trace_queue(q, "I2HeadTileK").parallel_for<I2HeadTileK<TT>>(sycl::nd_range<1>(static_cast<size_t>((T + TT - 1) / TT) * tiles, 1),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int tile = static_cast<int>(it.get_global_id(0) % tiles);
        const int t0 = static_cast<int>(it.get_global_id(0) / tiles) * TT;
        const uint8_t *w = weights + static_cast<size_t>(tile) * blocks * kI2HeadBlockBytes;
        simd<float, 32> acc[TT][R];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
          for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
        }
        for (int b = 0; b < blocks; ++b, w += kI2HeadBlockBytes) {
          const simd<float, R> scales = esimd::block_load<sycl::half, R>(reinterpret_cast<const sycl::half *>(w));
          auto bytes = esimd::block_load<int8_t, R * 32>(reinterpret_cast<const int8_t *>(w + 2 * R));
          simd<float, 32> activation[TT];
#pragma unroll
          for (int t = 0; t < TT; ++t) {
            const int row = t0 + t < T ? t0 + t : T - 1;
            activation[t] = esimd::block_load<float, 32>(x + static_cast<size_t>(row) * cols + b * 32);
          }
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const simd<int8_t, 32> codes = bytes.template select<32, 1>(32 * r);
            const simd<float, 32> decoded = simd<float, 32>(codes) * scales[r];
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[t][r] += decoded * activation[t];
          }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          if (t0 + t >= T) break;
          simd<float, R> v;
#pragma unroll
          for (int r = 0; r < R; ++r) v[r] = i2dev::lane_sum(acc[t][r]);
          v = i2dev::tanh_dev<R>(esimd::div_ieee(v, simd<float, R>(30.f))) * 30.f;
          float *dest = logits + static_cast<size_t>(t0 + t) * rows + tile * R;
          uint64_t winner = 0;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const int col = tile * R + r;
            if (col < rows) {
              dest[r] = v[r];
              if (id0 + col != excluded) {
                const uint64_t key = i2_head_pick_key(v[r], static_cast<uint32_t>(id0 + col));
                winner = key > winner ? key : winner;
              }
            }
          }
          tile_winners[static_cast<size_t>(t0 + t) * tiles + tile] = winner;
        }
      });
}

sycl::event i2_head_tiled(sycl::queue &q, int T, const float *x, const uint8_t *weights, int rows, int cols, float *logits,
                                 int32_t id0, int32_t excluded, uint64_t *tile_winners) {
  i2dev::check_q8_rows("i2_head_tiled", T, rows, cols);
  if (T == 1) return project_tiles<1>(q, T, x, weights, rows, cols, logits, id0, excluded, tile_winners);
  return project_tiles<2>(q, T, x, weights, rows, cols, logits, id0, excluded, tile_winners);
}

sycl::event i2_head_merge(sycl::queue &q, int T, int tiles, const uint64_t *tile_winners, int32_t *ids) {
  constexpr int lanes = 256;
  return i2_trace_queue(q, "I2HeadMergeK").parallel_for<I2HeadMergeK>(sycl::nd_range<1>(static_cast<size_t>(T) * lanes, lanes), [=](sycl::nd_item<1> it) {
    const size_t row = it.get_group(0);
    const int lane = static_cast<int>(it.get_local_id(0));
    uint64_t best = 0;
    for (int i = lane; i < tiles; i += lanes) best = sycl::max(best, tile_winners[row * tiles + i]);
    best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
    if (lane == 0) ids[row] = static_cast<int32_t>(~static_cast<uint32_t>(best));
  });
}

sycl::event i2_head_argmax(sycl::queue &q, int T, const float *logits, size_t stride, int n, int32_t *ids, int32_t id0) {
  namespace esimd = sycl::ext::intel::esimd;
  if (T < 1 || n < 32) throw std::invalid_argument("i2_head_argmax: T or n (n >= 32)");
  return i2_trace_queue(q, "I2HeadArgmaxK").parallel_for<I2HeadArgmaxK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_global_id(0));
    const float *p = logits + static_cast<size_t>(t) * stride;
    float best = -INFINITY;
    int bi = 0;
    for (int c = 0; c < n; c += 32) {
      const int c0 = c + 32 <= n ? c : n - 32;  // the last chunk overlaps the one before: its seen lanes are not above `best`
      const esimd::simd<float, 32> v = esimd::block_load<float, 32>(p + c0);
      const float m = esimd::hmax<float>(v);
      if (m > best) {
        best = m;
        bi = c0 + static_cast<int>(esimd::fbl<uint32_t>(esimd::pack_mask(v == m)));
      }
    }
    ids[t] = id0 + bi;
  });
}

}  // namespace xenithium::kernels
