// Xenithium · block-scaled dense rows (Inkling 2): Q8_0 weights (an FP16 scale per 32 signed bytes) times FP32 rows, FP32
// sums. The packed layout and the host twin are in tile/inkling2.hpp (i2_q8_pack, i2_q8_gemv_ref).
// The row-major API keeps 32 lane sums per dot. The projection APIs use VNNI tiles from i2_pack_dpas_tile.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels {

// y[t][y_col0 + r] = sum_c W[row0 + r][c] x[t][c] for t in [0, T), r in [0, nrows).
// x: FP32 [T][x_stride], the first `cols` of a row are read. W: a packed Q8_0 matrix of `cols` columns (cols % 32 == 0).
// y: FP32 [T][y_stride]. The Q / R / gate / sink, K + taps, V + taps and O projections are calls with their row ranges.
sycl::event i2_q8_gemv(sycl::queue &q, int T, const float *x, size_t x_stride, const uint8_t *W, int row0, int nrows, int cols, float *y,
                       size_t y_stride, int y_col0);

struct I2ConvEpilogue;
struct I2FfnRoute;
// O projection, post-attention short convolution, history update and residual, T = 1..8.
sycl::event i2_q8_output(sycl::queue &q, int T, const float *x, int cols, const uint8_t *weights, I2ConvEpilogue conv, float *out,
                         const I2FfnRoute *ffn = nullptr, uint32_t *finish_count = nullptr);

// Weights are packed in 16-row Q8 DPAS tiles. The last tile may contain padding.
sycl::event i2_q8_projection(sycl::queue &q, int T, const float *x, int cols, const uint8_t *W, int rows, float *y, int stride);

struct I2Projection {
  const float *input;
  const float *norm;
  const uint8_t *weights;
  float *output;
  int rows, stride;
};

// One dispatch for the three projections of a decode or verify visit. Inputs have 2304 columns.
sycl::event i2_norm_qkv(sycl::queue &q, int T, I2Projection query, I2Projection key, I2Projection value);

}  // namespace xenithium::kernels
