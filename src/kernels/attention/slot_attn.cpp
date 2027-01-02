// Xenithium · slot_attn kernels (semantics in slot_attn.hpp). Plain SYCL; the arithmetic is slot_attn_math.hpp's
// (tree16 as sub-group shifts, the pair tree in local memory) and this file builds -fp-model=precise (no contraction or
// reassociation), so the card runs the host references' operations.
#include "xenithium/kernels/attention/slot_attn.hpp"

#include <cmath>

#include "slot_attn_math.hpp"

namespace xenithium::kernels {

namespace m = slot_attn_math;

namespace {

constexpr int L = kSlotAttnLanes;
constexpr int T = kSlotAttnItems;
constexpr int V8 = kSlotAttnVec;
constexpr int G_MAX = kSlotAttnMaxGroup;
constexpr int kOutUnroll = 4;  // output positions whose V loads are in flight together

using Vec8 = sycl::vec<uint32_t, V8 / 2>;  // 8 bf16 values: element 2k in the low half of word k

inline size_t cache_at(int kv_heads, int capacity, int head_dim, int slot, int kv_head, int pos) {
  return ((static_cast<size_t>(slot) * kv_heads + kv_head) * capacity + pos) * head_dim;
}

inline void unpack(const Vec8 &w, float (&out)[V8]) {
  for (int k = 0; k < V8 / 2; ++k) {
    out[2 * k] = sycl::bit_cast<float>(w[k] << 16);
    out[2 * k + 1] = sycl::bit_cast<float>(w[k] & 0xffff0000u);
  }
}

// tree16 over the sub-group's lanes, every lane receiving lane 0's result.
inline float tree16(const sycl::sub_group &sg, float v) {
  for (int d = 8; d >= 1; d >>= 1) v = v + sycl::shift_group_left(sg, v, static_cast<unsigned>(d));
  return sycl::group_broadcast(sg, v, 0);
}

// tree16 of 16 values in local memory, in registers (slot_attn_math::tree16's order).
inline float tree16_of(const sycl::local_accessor<float, 1> &v, int first, int stride) {
  float x[L];
  for (int i = 0; i < L; ++i) x[i] = v[first + i * stride];
  return m::tree16(x);
}

}  // namespace

sycl::event slot_attn_prep(sycl::queue &q, int rows, const SlotAttnShape &s, const float *qkv, const sa_bf16 *q_norm, const sa_bf16 *k_norm,
                           const float *rope, SlotRows at, SlotKv kv, sa_bf16 *q_out) {
  const int D = s.head_dim, Hq = s.q_heads, Hkv = s.kv_heads, cap = s.capacity, W = s.qkv_width(), heads = Hq + 2 * Hkv;
  const float eps = s.eps, inv_d = 1.f / static_cast<float>(D);  // host, IEEE: the reference's 1 / D
  const auto *qw = reinterpret_cast<const uint16_t *>(q_norm);
  const auto *kw = reinterpret_cast<const uint16_t *>(k_norm);
  auto *kc = reinterpret_cast<uint16_t *>(kv.k);
  auto *vc = reinterpret_cast<uint16_t *>(kv.v);
  auto *qo = reinterpret_cast<uint16_t *>(q_out);
  const int32_t *slot = at.slot, *pos = at.pos;
  const sycl::nd_range<1> range(sycl::range<1>(static_cast<size_t>(rows) * heads * L), sycl::range<1>(L));
  return q.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const sycl::sub_group sg = it.get_sub_group();
    const int g = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
    const int r = g / heads, h = g % heads, p = pos[r], sl = slot[r];
    const float *x = qkv + static_cast<size_t>(r) * W + static_cast<size_t>(h) * D;
    if (h >= Hq + Hkv) {
      uint16_t *dst = vc + cache_at(Hkv, cap, D, sl, h - Hq - Hkv, p);
      for (int i = l; i < D; i += L) dst[i] = m::bf16_bits_of(x[i]);
      return;
    }
    const uint16_t *w = h < Hq ? qw : kw;
    uint16_t *dst = h < Hq ? qo + (static_cast<size_t>(r) * Hq + h) * D : kc + cache_at(Hkv, cap, D, sl, h - Hq, p);
    float part = 0.f;
    for (int i = l; i < D; i += L) {
      const float v = m::round_bf16(x[i]);
      part = m::fma(v, v, part);
    }
    const float ss = tree16(sg, part);
    const float inv = m::rsqrt(ss * inv_d + eps);
    const int half = D / 2;
    const float *rope_row = rope + static_cast<size_t>(p) * D;
    for (int j = l; j < half; j += L) {
      const float a = m::norm_one(m::round_bf16(x[j]), inv, m::bf16_to_float(w[j]));
      const float b = m::norm_one(m::round_bf16(x[j + half]), inv, m::bf16_to_float(w[j + half]));
      const m::Pair o = m::rope_pair(a, b, rope_row[j], rope_row[half + j]);
      dst[j] = m::bf16_bits_of(o.lo);
      dst[j + half] = m::bf16_bits_of(o.hi);
    }
  });
}

sycl::event slot_attn(sycl::queue &q, int rows, const SlotAttnShape &s, const sa_bf16 *qn, SlotRows at, const sa_bf16 *k_cache, const sa_bf16 *v_cache,
                      float *scratch, sa_bf16 *out) {
  const int D = s.head_dim, Hq = s.q_heads, Hkv = s.kv_heads, cap = s.capacity, G = s.group(), P = slot_attn_parts(s), pairs = s.out_pairs();
  const int dvecs = D / V8;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));  // host, IEEE: the reference's expression
  const auto *qb = reinterpret_cast<const uint16_t *>(qn);
  const auto *kc = reinterpret_cast<const uint16_t *>(k_cache);
  const auto *vc = reinterpret_cast<const uint16_t *>(v_cache);
  auto *ob = reinterpret_cast<uint16_t *>(out);
  const int32_t *slot = at.slot, *pos = at.pos;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> q_slm(sycl::range<1>(static_cast<size_t>(G) * D), h);
    sycl::local_accessor<float, 1> sg_max(sycl::range<1>(static_cast<size_t>(L) * G), h);  // [sub-group][q head]
    sycl::local_accessor<float, 1> sg_sum(sycl::range<1>(static_cast<size_t>(L) * G), h);
    sycl::local_accessor<float, 1> parts(sycl::range<1>(static_cast<size_t>(P) * G * D), h);
    const sycl::nd_range<1> range(sycl::range<1>(static_cast<size_t>(rows) * Hkv * T), sycl::range<1>(T));
    h.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const sycl::sub_group sg = it.get_sub_group();
      const int sgi = static_cast<int>(sg.get_group_linear_id()), lane = static_cast<int>(sg.get_local_linear_id());
      const int t = sgi * L + lane;  // the item's index in the semantics
      const int g = static_cast<int>(it.get_group(0));
      const int r = g / Hkv, kvh = g % Hkv, n = pos[r] + 1;
      const size_t head0 = static_cast<size_t>(r) * Hq + static_cast<size_t>(kvh) * G;  // the group's first q head, row-major
      for (int i = t; i < G * D; i += T) q_slm[i] = m::bf16_to_float(qb[head0 * D + i]);
      sycl::group_barrier(it.get_group());
      const size_t base = cache_at(Hkv, cap, D, slot[r], kvh, 0);
      float *e = scratch + head0 * cap;  // e[hh x cap + j]

      // scores of positions t, t + T, ...: each K row read once for the group's q heads
      float top[G_MAX];
      for (int hh = 0; hh < G_MAX; ++hh) top[hh] = -INFINITY;
      for (int j = t; j < n; j += T) {
        const Vec8 *krow = reinterpret_cast<const Vec8 *>(kc + base + static_cast<size_t>(j) * D);
        float d[G_MAX] = {};
        for (int c = 0; c < dvecs; ++c) {
          float k8[V8];
          unpack(krow[c], k8);
          for (int hh = 0; hh < G; ++hh)
            for (int i = 0; i < V8; ++i) d[hh] = m::fma(q_slm[hh * D + c * V8 + i], k8[i], d[hh]);
        }
        for (int hh = 0; hh < G; ++hh) {
          const float sj = m::round_bf16(m::round_bf16(d[hh]) * scale);
          e[static_cast<size_t>(hh) * cap + j] = sj;
          top[hh] = sycl::fmax(top[hh], sj);
        }
      }

      // softmax: the max (exact in any order: per sub-group, then over the sub-groups' in local memory)
      for (int hh = 0; hh < G; ++hh) {
        const float mx = sycl::reduce_over_group(sg, top[hh], sycl::maximum<float>());
        if (lane == 0) sg_max[sgi * G + hh] = mx;
      }
      sycl::group_barrier(it.get_group());
      // the exponentials and their sums: tree16 per sub-group, then tree16 over the sub-groups
      for (int hh = 0; hh < G; ++hh) {
        float mx = -INFINITY;
        for (int i = 0; i < L; ++i) mx = sycl::fmax(mx, sg_max[i * G + hh]);
        float sum = 0.f;
        for (int j = t; j < n; j += T) {
          const float ex = m::exp(e[static_cast<size_t>(hh) * cap + j] - mx);
          e[static_cast<size_t>(hh) * cap + j] = ex;
          sum = sum + ex;
        }
        const float sub = tree16(sg, sum);
        if (lane == 0) sg_sum[sgi * G + hh] = sub;
      }
      sycl::group_barrier(it.get_group());  // also publishes e to the group's items
      float inv_t[G_MAX] = {};
      for (int hh = 0; hh < G; ++hh) inv_t[hh] = m::recip(tree16_of(sg_sum, hh, G));

      // output: item (part p, q head hh, dims c x 8 ..) sums positions p, p + P, ... ascending
      const int pair = t % pairs, p = t / pairs, hh = pair / dvecs, c = pair % dvecs;
      float inv = inv_t[0];
      for (int k = 1; k < G_MAX; ++k)
        if (k == hh) inv = inv_t[k];
      const float *eh = e + static_cast<size_t>(hh) * cap;
      const Vec8 *vcol = reinterpret_cast<const Vec8 *>(vc + base) + c;  // + j x dvecs: position j's 8 dims
      float acc[V8] = {};
      int j = p;
      for (; j + (kOutUnroll - 1) * P < n; j += kOutUnroll * P) {
        Vec8 w[kOutUnroll];
        float pj[kOutUnroll];
        for (int u = 0; u < kOutUnroll; ++u) w[u] = vcol[static_cast<size_t>(j + u * P) * dvecs], pj[u] = eh[j + u * P];
        for (int u = 0; u < kOutUnroll; ++u) {
          float v8[V8];
          unpack(w[u], v8);
          const float pr = m::round_bf16(pj[u] * inv);
          for (int i = 0; i < V8; ++i) acc[i] = m::fma(pr, v8[i], acc[i]);
        }
      }
      for (; j < n; j += P) {
        float v8[V8];
        unpack(vcol[static_cast<size_t>(j) * dvecs], v8);
        const float pr = m::round_bf16(eh[j] * inv);
        for (int i = 0; i < V8; ++i) acc[i] = m::fma(pr, v8[i], acc[i]);
      }
      for (int i = 0; i < V8; ++i) parts[(static_cast<size_t>(p) * G + hh) * D + c * V8 + i] = acc[i];
      sycl::group_barrier(it.get_group());

      // the parts added in order
      for (int i = t; i < G * D; i += T) {
        float v = parts[i];
        for (int pp = 1; pp < P; ++pp) v = v + parts[static_cast<size_t>(pp) * G * D + i];
        ob[head0 * D + i] = m::bf16_bits_of(v);
      }
    });
  });
}

}  // namespace xenithium::kernels
