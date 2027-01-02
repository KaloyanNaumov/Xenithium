// Xenithium · host references of slot_attn (slot_attn.hpp): the operations of the kernels in the same order, from the
// shared arithmetic (slot_attn_math.hpp), so they are bit-exact. Compiled -fp-model=precise (REF).
#include <algorithm>
#include <cmath>
#include <vector>

#include "slot_attn_math.hpp"
#include "xenithium/kernels/attention/slot_attn.hpp"

namespace xenithium::kernels {

namespace m = slot_attn_math;

namespace {

constexpr int L = kSlotAttnLanes;

size_t cache_at(const SlotAttnShape &s, int slot, int kv_head, int pos) {
  return ((static_cast<size_t>(slot) * s.kv_heads + kv_head) * s.capacity + pos) * s.head_dim;
}

// The lane sum of a[i] b[i] over D values (lane l: i = l, l + 16, ... ascending, fma; then tree16).
template <class A, class B>
float lane_dot(int D, A a, B b) {
  float lane[L] = {};
  for (int l = 0; l < L; ++l)
    for (int i = l; i < D; i += L) lane[l] = m::fma(a(i), b(i), lane[l]);
  return m::tree16(lane);
}

// One q or k head: norm then rope, written to dst (bf16 bits).
void norm_rope_head(const SlotAttnShape &s, const float *x_fp32, const uint16_t *w, const float *rope_row, uint16_t *dst) {
  const int D = s.head_dim, half = D / 2;
  auto x = [&](int i) { return m::round_bf16(x_fp32[i]); };
  const float ss = lane_dot(D, x, x);
  const float inv = m::rsqrt(ss * (1.f / static_cast<float>(D)) + s.eps);
  for (int j = 0; j < half; ++j) {
    const float a = m::norm_one(x(j), inv, m::bf16_to_float(w[j]));
    const float b = m::norm_one(x(j + half), inv, m::bf16_to_float(w[j + half]));
    const m::Pair o = m::rope_pair(a, b, rope_row[j], rope_row[half + j]);
    dst[j] = m::bf16_bits_of(o.lo);
    dst[j + half] = m::bf16_bits_of(o.hi);
  }
}

}  // namespace

float slot_attn_exp(float x) { return m::exp(x); }
float slot_attn_rsqrt(float x) { return m::rsqrt(x); }
float slot_attn_recip(float x) { return m::recip(x); }

std::vector<float> slot_attn_rope_table(int capacity, int head_dim, double theta) {
  const int half = head_dim / 2;
  std::vector<float> inv_freq(static_cast<size_t>(half));
  for (int j = 0; j < half; ++j)
    inv_freq[static_cast<size_t>(j)] = 1.f / std::pow(static_cast<float>(theta), static_cast<float>(2 * j) / static_cast<float>(head_dim));
  std::vector<float> t(static_cast<size_t>(capacity) * head_dim);
  for (int p = 0; p < capacity; ++p)
    for (int j = 0; j < half; ++j) {
      const float angle = static_cast<float>(p) * inv_freq[static_cast<size_t>(j)];
      t[static_cast<size_t>(p) * head_dim + j] = m::round_bf16(std::cos(angle));
      t[static_cast<size_t>(p) * head_dim + half + j] = m::round_bf16(std::sin(angle));
    }
  return t;
}

void slot_attn_prep_ref(int rows, const SlotAttnShape &s, const float *qkv, const uint16_t *q_norm, const uint16_t *k_norm, const float *rope,
                        const int32_t *slot, const int32_t *pos, uint16_t *k_cache, uint16_t *v_cache, uint16_t *q_out) {
  const int D = s.head_dim, W = s.qkv_width();
  for (int r = 0; r < rows; ++r) {
    const float *row = qkv + static_cast<size_t>(r) * W;
    const float *rope_row = rope + static_cast<size_t>(pos[r]) * D;
    for (int h = 0; h < s.q_heads; ++h) norm_rope_head(s, row + h * D, q_norm, rope_row, q_out + (static_cast<size_t>(r) * s.q_heads + h) * D);
    for (int h = 0; h < s.kv_heads; ++h) {
      norm_rope_head(s, row + (s.q_heads + h) * D, k_norm, rope_row, k_cache + cache_at(s, slot[r], h, pos[r]));
      const float *v = row + (s.q_heads + s.kv_heads + h) * D;
      uint16_t *dst = v_cache + cache_at(s, slot[r], h, pos[r]);
      for (int i = 0; i < D; ++i) dst[i] = m::bf16_bits_of(v[i]);
    }
  }
}

void slot_attn_ref(int rows, const SlotAttnShape &s, const uint16_t *qn, const int32_t *slot, const int32_t *pos, const uint16_t *k_cache,
                   const uint16_t *v_cache, uint16_t *out) {
  constexpr int T = kSlotAttnItems;
  const int D = s.head_dim, group = s.group(), P = slot_attn_parts(s);
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  std::vector<float> e, item_sum(T), part(static_cast<size_t>(P) * D);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < s.q_heads; ++h) {
      const uint16_t *q = qn + (static_cast<size_t>(r) * s.q_heads + h) * D;
      const int n = pos[r] + 1, kvh = h / group;
      auto v_at = [&](int j) { return v_cache + cache_at(s, slot[r], kvh, j); };
      e.assign(static_cast<size_t>(n), 0.f);
      float top = -INFINITY;
      for (int j = 0; j < n; ++j) {
        const uint16_t *k = k_cache + cache_at(s, slot[r], kvh, j);
        float d = 0.f;
        for (int i = 0; i < D; ++i) d = m::fma(m::bf16_to_float(q[i]), m::bf16_to_float(k[i]), d);
        e[static_cast<size_t>(j)] = m::round_bf16(m::round_bf16(d) * scale);
        top = std::max(top, e[static_cast<size_t>(j)]);
      }
      for (int t = 0; t < T; ++t) {
        float sum = 0.f;
        for (int j = t; j < n; j += T) {
          e[static_cast<size_t>(j)] = m::exp(e[static_cast<size_t>(j)] - top);
          sum = sum + e[static_cast<size_t>(j)];
        }
        item_sum[static_cast<size_t>(t)] = sum;
      }
      float sg_sum[L];  // tree16 of each sub-group's items, then of the sub-groups
      for (int sg = 0; sg < L; ++sg) {
        float lanes[L];
        for (int l = 0; l < L; ++l) lanes[l] = item_sum[static_cast<size_t>(sg * L + l)];
        sg_sum[sg] = m::tree16(lanes);
      }
      const float inv_t = m::recip(m::tree16(sg_sum));
      for (int t = 0; t < P; ++t)
        for (int i = 0; i < D; ++i) {
          float acc = 0.f;
          for (int j = t; j < n; j += P) acc = m::fma(m::round_bf16(e[static_cast<size_t>(j)] * inv_t), m::bf16_to_float(v_at(j)[i]), acc);
          part[static_cast<size_t>(t) * D + i] = acc;
        }
      uint16_t *o = out + (static_cast<size_t>(r) * s.q_heads + h) * D;
      for (int i = 0; i < D; ++i) {
        float v = part[static_cast<size_t>(i)];
        for (int t = 1; t < P; ++t) v = v + part[static_cast<size_t>(t) * D + i];
        o[i] = m::bf16_bits_of(v);
      }
    }
}

}  // namespace xenithium::kernels
