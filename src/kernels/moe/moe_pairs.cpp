// Xenithium · MoE: add host-computed (row, expert) outputs to a card's fp32 partial.
#include "xenithium/kernels/moe/moe_pairs.hpp"

#include <stdexcept>

namespace xenithium::kernels {

class MoePairsAdd;

sycl::event moe_pairs_add(sycl::queue &q, int n, int hidden, int topk, const int32_t *urow, const int32_t *uoff, const int32_t *pe, const float *v,
                          const int32_t *ids, const float *topw, float *y) {
  if (n < 0 || hidden < 1 || topk < 1 || topk > 64) throw std::invalid_argument("moe_pairs_add: arguments");
  if (n == 0) return q.ext_oneapi_submit_barrier();
  if (!urow || !uoff || !pe || !v || !ids || !topw || !y) throw std::invalid_argument("moe_pairs_add: null pointer");
  const size_t H = static_cast<size_t>(hidden);
  return q.parallel_for<MoePairsAdd>(sycl::range<2>(static_cast<size_t>(n), H), [=](sycl::item<2> it) {
    const int u = static_cast<int>(it[0]);
    const size_t h = it[1];
    const int row = urow[u];
    float acc = y[static_cast<size_t>(row) * H + h];
    for (int p = uoff[u]; p < uoff[u + 1]; ++p) {
      const int e = pe[p];
      float w = 0.f;
      for (int k = 0; k < topk; ++k)
        if (ids[row * topk + k] == e) w = topw[row * topk + k];
      acc += w * static_cast<float>(sycl::ext::oneapi::bfloat16(v[static_cast<size_t>(p) * H + h]));
    }
    y[static_cast<size_t>(row) * H + h] = acc;
  });
}

}  // namespace xenithium::kernels
