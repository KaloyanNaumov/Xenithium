#include "xenithium/kernels/inkling2_trace.hpp"
#include "xenithium/kernels/gemm/block_scaled.hpp"

#include <stdexcept>
#include <string>

#include "common/inkling2_conv.hpp"
#include "common/inkling2_rms.hpp"
#include "common/inkling2_mix.hpp"
#include "gemm/block_scaled_dev.hpp"
#include "gemm/inkling2_dpas.hpp"

namespace xenithium::kernels {

namespace {

namespace esimd = sycl::ext::intel::esimd;
class I2NormQkvK;
template <bool FinishFfn> class I2OutputK;
template <int M> class I2Q8TiledK;

template <int Splits>
inline esimd::simd<float, 16> sum_tiles(uint32_t offset) SYCL_ESIMD_FUNCTION {
  auto sum = esimd::slm_block_load<float, 16>(offset);
#pragma unroll
  for (int s = 1; s < Splits; ++s) sum += esimd::slm_block_load<float, 16>(offset + s * 16 * sizeof(float));
  return sum;
}

template <int M>
sycl::event q8_tiles(sycl::queue &q, int T, const float *x, int cols, const uint8_t *W, int rows, float *y, int stride) {
  const size_t tile_bytes = static_cast<size_t>(cols / 64) * i2_dpas_block_bytes(kI2PackQ8);
  const int tiles = (rows + 15) / 16;
  return i2_trace_queue(q, "I2Q8TiledK").parallel_for<I2Q8TiledK<M>>(sycl::nd_range<1>(static_cast<size_t>((T + M - 1) / M) * tiles, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int group = static_cast<int>(it.get_global_id(0));
    const int t0 = group / tiles * M, n0 = group % tiles * 16;
    const int live = rows - n0 < 16 ? rows - n0 : 16;
    const float *xp[M];
#pragma unroll
    for (int t = 0; t < M; ++t) xp[t] = x + static_cast<size_t>(t0 + t < T ? t0 + t : T - 1) * cols;
    auto tile = i2dev::packed_dpas_rows<kI2PackQ8, M, false, true>(xp, W + (group % tiles) * tile_bytes, cols);
#pragma unroll
    for (int t = 0; t < M; ++t) {
      if (t0 + t >= T) break;
      float *dest = y + static_cast<size_t>(t0 + t) * stride + n0;
      esimd::simd<float, 16> v = tile.template select<16, 1>(t * 16);
      if (live == 16) esimd::block_store<float, 16>(dest, v);
      else for (int c = 0; c < live; ++c) dest[c] = v[c];
    }
  });
}

}  // namespace

sycl::event i2_norm_qkv(sycl::queue &q, int T, I2Projection query, I2Projection key, I2Projection value) {
  constexpr int E = 2304, WG = 16, R = 16, splits = 4, block = WG / splits * R;
  constexpr uint32_t partial_at = E * sizeof(float);
  const int ngq = (query.rows + block - 1) / block, ngk = (key.rows + block - 1) / block;
  const int groups = ngq + ngk + (value.rows + block - 1) / block;
  const size_t tile_bytes = E / 64 * i2_dpas_block_bytes(kI2PackQ8);
  return i2_trace_queue(q, "I2NormQkvK").parallel_for<I2NormQkvK>(sycl::nd_range<1>(static_cast<size_t>(T) * groups * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<(E + WG * R) * sizeof(float)>();
    const int grp = static_cast<int>(it.get_group(0)), t = grp / groups, g = grp % groups;
    const int lid = static_cast<int>(it.get_local_id(0));
    const I2Projection proj = g < ngq ? query : g < ngq + ngk ? key : value;
    const int base = (g < ngq ? g : g < ngq + ngk ? g - ngq : g - ngq - ngk) * block + (lid / splits) * R;
    const float *x = proj.input + static_cast<size_t>(t) * E;
    esimd::simd<float, 32> ss(0.f);
    for (int c = lid * 32; c < E; c += WG * 32) {
      const auto v = esimd::block_load<float, 32>(x + c);
      ss += v * v;
    }
    esimd::slm_scalar_store<float>(partial_at + lid * sizeof(float), esimd::reduce<float>(ss, std::plus<>()));
    esimd::barrier();
    const auto norms = esimd::slm_block_load<float, WG>(partial_at);
    const float scale = i2rms::rms_scale(esimd::reduce<float>(norms, std::plus<>()), 1.f / E);
    for (int c = lid * 32; c < E; c += WG * 32) {
      auto v = esimd::block_load<float, 32>(x + c);
      const auto w = esimd::block_load<float, 32>(proj.norm + c);
      esimd::slm_block_store<float, 32>(static_cast<uint32_t>(c * sizeof(float)), v * scale * w);
    }
    esimd::barrier();
    const int piece = lid % splits;
    if (base < proj.rows) {
      const float *unused[1] = {nullptr};
      const auto *tile = proj.weights + (base / R) * tile_bytes + piece * (tile_bytes / splits);
      const auto part = i2dev::packed_dpas_rows<kI2PackQ8, 1, true, true>(unused, tile, E / splits, piece * (E / splits) * sizeof(float));
      esimd::slm_block_store<float, R>(partial_at + lid * R * sizeof(float), part);
    }
    esimd::barrier();
    if (piece || base >= proj.rows) return;
    const auto dot = sum_tiles<splits>(partial_at + lid * R * sizeof(float));
    float *dest = proj.output + static_cast<size_t>(t) * proj.stride + base;
    if (base + R <= proj.rows) esimd::block_store<float, R>(dest, dot);
    else for (int j = 0; base + j < proj.rows; ++j) dest[j] = dot[j];
  });
}

template <bool FinishFfn>
static sycl::event q8_output(sycl::queue &q, int T, const float *x, int cols, const uint8_t *weights, I2ConvEpilogue conv, float *out,
                             I2FfnRoute ffn, uint32_t *finish_count) {
  constexpr int R = 16, splits = 8;
  constexpr uint32_t partial_at = 8 * R * sizeof(float);
  if (T < 1 || T > 8 || conv.width % R) throw std::invalid_argument("i2_q8_output: invalid shape");
  const size_t tile_bytes = static_cast<size_t>(cols / 64) * i2_dpas_block_bytes(kI2PackQ8);
  constexpr int tiles_per_group = FinishFfn ? 4 : 1;
  constexpr int partials_slm = 8 * R * (splits + 1) * sizeof(float);
  const size_t wg = FinishFfn ? i2res::wg : static_cast<size_t>(T) * splits;
  const int groups = conv.width / (tiles_per_group * R);
  return i2_trace_queue(q, "I2OutputK").parallel_for<I2OutputK<FinishFfn>>(sycl::nd_range<1>(groups * wg, wg),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<FinishFfn ? i2res::ctrl_bytes : partials_slm>();
        const int lid = static_cast<int>(it.get_local_id(0)), piece = lid % splits;
        const int t = FinishFfn ? 0 : lid / splits;
        const int tile_id = static_cast<int>(it.get_group(0)) * tiles_per_group + (FinishFfn ? lid / splits : 0);
        const int col = tile_id * R;
        const int blocks = cols / 64, k0 = blocks * piece / splits, k1 = blocks * (piece + 1) / splits;
        const float *xp[1] = {x + static_cast<size_t>(t) * cols + k0 * 64};
        const auto *tile = weights + (col / R) * tile_bytes + k0 * i2_dpas_block_bytes(kI2PackQ8);
        const auto part = i2dev::packed_dpas_rows<kI2PackQ8, 1, false, true>(xp, tile, (k1 - k0) * 64);
        esimd::slm_block_store<float, R>(partial_at + lid * R * sizeof(float), part);
        esimd::barrier();
        esimd::simd<float, R> raw;
        if (piece == 0) {
          raw = sum_tiles<splits>(partial_at + lid * R * sizeof(float));
          if (T > 1) esimd::slm_block_store<float, R>(t * R * sizeof(float), raw);
        }
        if (T > 1) esimd::barrier();
        if (piece == 0) {
          const auto result = i2dev::conv_epilogue<R>(conv, t, col, raw, 0);
          float *dest = out + static_cast<size_t>(t) * conv.width + col;
          if constexpr (FinishFfn) i2dev::publish_row<R>(dest, result);
          else esimd::block_store<float, R>(dest, result);
        }
        if constexpr (FinishFfn) {
          if (i2dev::last_group(lid, groups, finish_count, 0)) i2res::ffn_row(lid, 0, ffn);
        }
      });
}

sycl::event i2_q8_output(sycl::queue &q, int T, const float *x, int cols, const uint8_t *weights, I2ConvEpilogue conv, float *out,
                         const I2FfnRoute *ffn, uint32_t *finish_count) {
  if (ffn) {
    if (T != 1 || conv.width != i2res::width || !finish_count) throw std::invalid_argument("i2_q8_output: invalid fused FFN shape");
    return q8_output<true>(q, T, x, cols, weights, conv, out, *ffn, finish_count);
  }
  return q8_output<false>(q, T, x, cols, weights, conv, out, {}, nullptr);
}

sycl::event i2_q8_projection(sycl::queue &q, int T, const float *x, int cols, const uint8_t *W, int rows, float *y, int stride) {
  if (T >= 16) return q8_tiles<8>(q, T, x, cols, W, rows, y, stride);
  return q8_tiles<1>(q, T, x, cols, W, rows, y, stride);
}

sycl::event i2_q8_gemv(sycl::queue &q, int T, const float *x, size_t x_stride, const uint8_t *W, int row0, int nrows, int cols, float *y,
                       size_t y_stride, int y_col0) {
  i2dev::check_q8_rows("i2_q8_gemv", T, nrows, cols);
  // one row: 8 output rows share an activation load; more rows: a weight segment serves 4 rows
  if (T == 1) return i2dev::q8_rows<8, 1, false>(q, T, x, x_stride, W, row0, nrows, cols, y, y_stride, y_col0);
  return i2dev::q8_rows<2, 4, false>(q, T, x, x_stride, W, row0, nrows, cols, y, y_stride, y_col0);
}

}  // namespace xenithium::kernels
