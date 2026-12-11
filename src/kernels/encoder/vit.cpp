// Xenithium · the vision encoder's own kernels (xenithium/kernels/encoder/vit.hpp): position-grid sampling and the
// 2-D rope. Compiled -fp-model=precise (src/kernels/CMakeLists.txt): the rounding points of the header hold on the card.
#include <sycl/ext/intel/math.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

#include "xenithium/kernels/encoder/vit.hpp"

namespace xenithium::kernels {

namespace {
class VitPosAddK;
template <int Lanes>
class VitRopeK;
class VitLnK;

// bf16 <-> fp32 as a bfloat16 converts: fp32 holds the bf16 bits in its high half; back rounds to nearest even
inline float bf16_to_f32(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t f32_to_bf16(float f) { return sycl::bit_cast<uint16_t>(vit_bf16(f)); }

[[nodiscard]] bool aligned_to(const void *p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; }

// The rope over items of `Lanes` consecutive angles of one head (one load / store of Lanes bf16 per half head). An
// item reads its words before it writes them, so q_out / kv_out may be views of the qkv rows; move_v false: kv_out's v
// half already is the qkv rows' v (in place), nothing to copy.
template <int Lanes>
sycl::event rope_items(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, VitRows<const vit_bf16> qkv, VitRows<vit_bf16> q_out,
                       VitRows<vit_bf16> kv_out, bool move_v) {
  using Words = sycl::vec<uint16_t, Lanes>;
  using Floats = sycl::vec<float, Lanes>;
  const int half = hd / 2;
  const auto *in_words = reinterpret_cast<const uint16_t *>(qkv.data);
  auto *q_words = reinterpret_cast<uint16_t *>(q_out.data), *kv_words = reinterpret_cast<uint16_t *>(kv_out.data);
  const int in_row = qkv.row_words, q_row = q_out.row_words, kv_row_words = kv_out.row_words;
  const sycl::range<3> items(static_cast<size_t>(n), static_cast<size_t>(2 * heads), static_cast<size_t>(half / Lanes));
  return q.parallel_for<VitRopeK<Lanes>>(items, [=](sycl::id<3> id) {
    const size_t p = id[0], h = id[1], i = id[2] * Lanes, H = static_cast<size_t>(heads), D = static_cast<size_t>(hd), hf = static_cast<size_t>(half);
    // h: the q heads, then the k heads (consecutive in [3][heads][hd])
    const uint16_t *in = in_words + p * static_cast<size_t>(in_row);
    uint16_t *kv_row = kv_words + p * static_cast<size_t>(kv_row_words);
    uint16_t *out = h < H ? q_words + p * static_cast<size_t>(q_row) + h * D : kv_row + (h - H) * D;
    const Words x1 = *reinterpret_cast<const Words *>(in + h * D + i), x2 = *reinterpret_cast<const Words *>(in + h * D + i + hf);
    const Floats c = *reinterpret_cast<const Floats *>(cs + p * hf + i), s = *reinterpret_cast<const Floats *>(sn + p * hf + i);
    Words y1, y2;
#pragma unroll
    for (int l = 0; l < Lanes; ++l) {
      const float a = bf16_to_f32(x1[l]), b = bf16_to_f32(x2[l]);
      y1[l] = f32_to_bf16(sycl::fma(a, c[l], -(b * s[l])));
      y2[l] = f32_to_bf16(sycl::fma(b, c[l], a * s[l]));
    }
    *reinterpret_cast<Words *>(out + i) = y1;
    *reinterpret_cast<Words *>(out + i + hf) = y2;
    if (move_v) {  // a share of v: q head h's items copy the first half of v head h, k head h's the second half of v head
                   // h - H (from [2][j] of the qkv row to [1][j] of the kv row)
      const size_t v_head = h < H ? h : h - H, v_at = (h < H ? 0 : hf) + i;
      *reinterpret_cast<Words *>(kv_row + (H + v_head) * D + v_at) = *reinterpret_cast<const Words *>(in + (2 * H + v_head) * D + v_at);
    }
  });
}

// Angles per rope item where the rows allow 8-byte loads (the tower's head_dim 72: 36 angles a head). Measured on a
// B70, one-word items moved ~235 GB/s.
constexpr int kRopeWideLanes = 4;
}  // namespace

sycl::event vit_pos_add(sycl::queue &q, int n, int hidden, const vit_bf16 *table, const int32_t *idx, const vit_bf16 *w, vit_bf16 *x) {
  return q.parallel_for<VitPosAddK>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const size_t p = id[0], h = id[1];
    float s = 0.f;
    for (int k = 0; k < 4; ++k) {
      const float e = static_cast<float>(vit_bf16(static_cast<float>(table[static_cast<size_t>(idx[p * 4 + k]) * hidden + h]) * static_cast<float>(w[p * 4 + k])));
      s = k == 0 ? e : s + e;
    }
    vit_bf16 &o = x[p * hidden + h];
    o = vit_bf16(static_cast<float>(o) + static_cast<float>(vit_bf16(s)));
  });
}

sycl::event vit_rope(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, VitRows<const vit_bf16> qkv, VitRows<vit_bf16> q_out,
                     VitRows<vit_bf16> kv_out) {
  constexpr size_t kWords = kRopeWideLanes * sizeof(uint16_t), kFloats = kRopeWideLanes * sizeof(float);
  const bool wide = (hd / 2) % kRopeWideLanes == 0 && qkv.row_words % kRopeWideLanes == 0 && q_out.row_words % kRopeWideLanes == 0 &&
                    kv_out.row_words % kRopeWideLanes == 0 && aligned_to(qkv.data, kWords) && aligned_to(q_out.data, kWords) && aligned_to(kv_out.data, kWords) &&
                    aligned_to(cs, kFloats) && aligned_to(sn, kFloats);
  const bool move_v = kv_out.data != qkv.data + static_cast<size_t>(heads) * hd || kv_out.row_words != qkv.row_words;
  if (wide) return rope_items<kRopeWideLanes>(q, n, heads, hd, cs, sn, qkv, q_out, kv_out, move_v);
  return rope_items<1>(q, n, heads, hd, cs, sn, qkv, q_out, kv_out, move_v);
}

sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const vit_bf16 *x, const float *gamma, const float *beta, float eps, vit_bf16 *y) {
  constexpr int L = 16;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(L), h);
    h.parallel_for<VitLnK>(sycl::nd_range<1>(static_cast<size_t>(m) * L, L), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const size_t r = it.get_group(0);
      const int l = static_cast<int>(it.get_local_id(0));
      const vit_bf16 *xr = x + r * n;
      float s = 0.f;
      for (int c = l; c < n; c += L) s += static_cast<float>(xr[c]);
      part[l] = s;
      sycl::group_barrier(it.get_group());
      float sum = 0.f;
      for (int k = 0; k < L; ++k) sum += part[k];
      namespace imf = sycl::ext::intel::math;  // IEEE division / sqrt (the plain operators are approximate on the card)
      const float mean = imf::fdiv_rn(sum, static_cast<float>(n));
      sycl::group_barrier(it.get_group());
      s = 0.f;
      for (int c = l; c < n; c += L) {
        const float d = static_cast<float>(xr[c]) - mean;
        s += d * d;
      }
      part[l] = s;
      sycl::group_barrier(it.get_group());
      float ss = 0.f;
      for (int k = 0; k < L; ++k) ss += part[k];
      const float rstd = imf::fdiv_rn(1.f, imf::fsqrt_rn(imf::fdiv_rn(ss, static_cast<float>(n)) + eps));
      for (int c = l; c < n; c += L) y[r * n + c] = vit_bf16(sycl::fma((static_cast<float>(xr[c]) - mean) * rstd, gamma[c], beta[c]));
    });
  });
}

}  // namespace xenithium::kernels
