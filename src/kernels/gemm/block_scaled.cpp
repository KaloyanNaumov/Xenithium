#include "xenithium/kernels/gemm/block_scaled.hpp"

#include <stdexcept>
#include <string>

#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels {

sycl::event i2_q8_gemv(sycl::queue &q, int T, const float *x, size_t x_stride, const uint8_t *W, int row0, int nrows, int cols, float *y,
                       size_t y_stride, int y_col0) {
  i2dev::check_q8_rows("i2_q8_gemv", T, nrows, cols);
  // one row: 8 output rows share an activation load; more rows: a weight segment serves 4 rows
  if (T == 1) return i2dev::q8_rows<8, 1, false>(q, T, x, x_stride, W, row0, nrows, cols, y, y_stride, y_col0);
  return i2dev::q8_rows<2, 4, false>(q, T, x, x_stride, W, row0, nrows, cols, y, y_stride, y_col0);
}

}  // namespace xenithium::kernels
