// Xenithium · block-scaled dense rows (Inkling 2): Q8_0 weights (an FP16 scale per 32 signed bytes) times FP32 rows, FP32
// sums. The packed layout and the host twin are in tile/inkling2.hpp (i2_q8_pack, i2_q8_gemv_ref).
// ESIMD, one work-item per R output rows and TT activation rows: a weight block is loaded and widened once for its
// TT rows. Every row dot keeps 32 lane sums and adds the lanes at the end (the twin's i2_row_dot_ref).
// Not run on a card yet: compare with i2_q8_gemv_ref to a tolerance (the lane-add order is the compiler's).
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

}  // namespace xenithium::kernels
