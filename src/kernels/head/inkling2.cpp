#include "xenithium/kernels/head/inkling2.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels {

class I2HeadArgmaxK;

sycl::event i2_head(sycl::queue &q, int T, const float *x, const uint8_t *W, int row0, int nrows, int E, float *logits, size_t stride, int col0) {
  i2dev::check_q8_rows("i2_head", T, nrows, E);
  if (T == 1) return i2dev::q8_rows<8, 1, true>(q, T, x, static_cast<size_t>(E), W, row0, nrows, E, logits, stride, col0);
  return i2dev::q8_rows<2, 4, true>(q, T, x, static_cast<size_t>(E), W, row0, nrows, E, logits, stride, col0);
}

sycl::event i2_head_argmax(sycl::queue &q, int T, const float *logits, size_t stride, int n, int32_t *ids, int32_t id0) {
  namespace esimd = sycl::ext::intel::esimd;
  if (T < 1 || n < 32) throw std::invalid_argument("i2_head_argmax: T or n (n >= 32)");
  return q.parallel_for<I2HeadArgmaxK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
