// Muse Glimmer's Muse-only card ops. Every table these consume is produced by the HOST functions in
// arch/muse_glimmer/vision.hpp (muse_grid_embed / muse_window_permute / muse_rope / muse_merge_indices); none of
// those tables are rebuilt here. The shared ops (biased LayerNorm, linears, SDPA, gelu-erf) come from
// kernels/encoder/vit.hpp and are deliberately not duplicated.
#include "xenithium/arch/muse_glimmer/vision_device.hpp"

#include <cmath>

namespace xenithium::arch::muse_glimmer {

namespace {

template <int I>
struct MuseGridAddK;
template <int I>
struct MuseRopeApplyK;
template <int I>
struct MuseGatherK;
template <int I>
struct MuseInverseGatherK;
template <int I>
struct MuseMergeShuffleK;
template <int I>
struct MuseRmsnormK;

}  // namespace

sycl::event muse_grid_add(sycl::queue &q, int n, int dim, const float *grid, kBf16 *x) {
  return q.parallel_for<MuseGridAddK<0>>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(dim)), [=](sycl::id<2> id) {
    const size_t p = id[0], d = id[1];
    const size_t at = p * static_cast<size_t>(dim) + d;
    x[at] = kBf16(static_cast<float>(x[at]) + kBf16(grid[at]));
  });
}

sycl::event muse_rope_apply(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn,
                            kernels::VitRows<kBf16> qkv) {
  const size_t rw = static_cast<size_t>(qkv.row_words);
  const size_t stride = static_cast<size_t>(heads) * static_cast<size_t>(hd);  // == hidden
  const size_t half = static_cast<size_t>(hd) / 2;
  return q.parallel_for<MuseRopeApplyK<0>>(
      sycl::range<3>(static_cast<size_t>(n), static_cast<size_t>(heads), half), [=](sycl::id<3> id) {
        const size_t p = id[0], h = id[1], i = id[2];
        // The host table is [slot][dim], shared by every head: dims 0..47 are the width / height angles and
        // dims 48..95 repeat them, so i < hd/2 indexes the angle of both halves of the rotate_half pair.
        const size_t tab = p * static_cast<size_t>(hd) + i;
        const float c = cs[tab], s = sn[tab];
        const size_t base = p * rw + h * static_cast<size_t>(hd);
        // dims i and i + 48 share the angle; rotate_half pairs (i, i + 48) over all 96 dims.
        for (size_t k = 0; k < 2; ++k) {  // k = 0: q (offset 0), k = 1: k (offset hidden)
          const size_t a = base + k * stride + i, b = a + half;
          const float va = static_cast<float>(qkv.data[a]), vb = static_cast<float>(qkv.data[b]);
          qkv.data[a] = kBf16(sycl::fma(va, c, -vb * s));
          qkv.data[b] = kBf16(sycl::fma(vb, c, va * s));
        }
      });
}

sycl::event muse_gather(sycl::queue &q, int n, int dim, const int32_t *idx, const kBf16 *in, kBf16 *out) {
  return q.parallel_for<MuseGatherK<0>>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(dim)), [=](sycl::id<2> id) {
    const size_t slot = id[0], d = id[1];
    const size_t src = static_cast<size_t>(idx[slot]);
    out[slot * static_cast<size_t>(dim) + d] = in[src * static_cast<size_t>(dim) + d];
  });
}

sycl::event muse_inverse_gather(sycl::queue &q, int n, int dim, const int32_t *inv, const kBf16 *in, kBf16 *out) {
  return q.parallel_for<MuseInverseGatherK<0>>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(dim)), [=](sycl::id<2> id) {
    const size_t src = id[0], d = id[1];
    const size_t slot = static_cast<size_t>(inv[src]);
    out[src * static_cast<size_t>(dim) + d] = in[slot * static_cast<size_t>(dim) + d];
  });
}

sycl::event muse_merge_shuffle(sycl::queue &q, int merged_tokens, int hidden, const int32_t *idx,
                               const kBf16 *in, kBf16 *out) {
  const size_t h = static_cast<size_t>(hidden);
  return q.parallel_for<MuseMergeShuffleK<0>>(
      sycl::range<2>(static_cast<size_t>(merged_tokens), 4 * h), [=](sycl::id<2> id) {
        const size_t n = id[0], j = id[1];
        // Muse folds [token, patch, channel] into [token, channel, patch].
        const size_t src = static_cast<size_t>(idx[n * 4 + j % 4]);
        out[n * 4 * h + j] = in[src * h + j / 4];
      });
}

sycl::event muse_rmsnorm(sycl::queue &q, int n, int dim, float eps, const kBf16 *x, kBf16 *out) {
  const size_t h = static_cast<size_t>(dim);
  return q.parallel_for<MuseRmsnormK<0>>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const size_t r = id[0] * h;
    float ss = 0.f;
    for (size_t d = 0; d < h; ++d) {
      const float v = static_cast<float>(x[r + d]);
      ss += v * v;
    }
    const float scale = 1.f / sycl::sqrt(ss / static_cast<float>(dim) + eps);
    for (size_t d = 0; d < h; ++d) out[r + d] = kBf16(static_cast<float>(x[r + d]) * scale);
  });
}

}  // namespace xenithium::arch::muse_glimmer
