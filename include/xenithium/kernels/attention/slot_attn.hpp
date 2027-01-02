// Xenithium · grouped-query attention over a per-slot contiguous KV cache with per-head q / k RMS norms and the full
// rotary (Qwen3 decoder layers: the Qwen3-TTS talker and code predictor). Decode rows of many sequences and prefill rows
// of one alike: a row names its slot and its position.
//
// Semantics, per row r at position p = pos[r] of slot s = slot[r], from the GEMM's fp32 output qkv [rows][(Hq + 2 Hkv) D]
// (q heads, then k heads, then v heads, D = head_dim), the rounding points a bf16 model has:
//   x         = bf16(proj)                                     every element of q, k and v
//   norm (q and k heads, Qwen3RMSNorm):
//             ss = tree16 of 16 lane sums of x_i^2 (lane l: i = l, l + 16, ... ascending, fma; tree16 = pairs at
//             distance 8, 4, 2, 1), var = ss x fp32(1 / D) (= ss / D exactly for a power-of-two D),
//             inv = slot_attn_rsqrt(var + eps), y_i = bf16(x_i inv), n_i = bf16(w_i y_i)
//   rope      (rotate-half over all D dims; cos / sin from the table, bf16 values held as fp32), for j < D / 2:
//             out_j       = bf16(bf16(n_j c_j) - bf16(n_{j+D/2} s_j))
//             out_{j+D/2} = bf16(bf16(n_{j+D/2} c_j) + bf16(n_j s_j))
//   cache     K[s][h][p] = the k head's out, V[s][h][p] = the v head's x
// and the attention of each q head h (kv head h / (Hq / Hkv)) over positions j = 0 .. p, with T = kSlotAttnItems items
// and P = slot_attn_parts(shape) output parts:
//   scores    d_j = sum_i q_i K_ji (i ascending, fma), s_j = bf16(bf16(d_j) x scale), scale = 1 / sqrt(D) (fp32)
//   softmax   m = max_j s_j, e_j = slot_attn_exp(s_j - m); item t's sum = e_j for j = t, t + T, ... added ascending;
//             total = tree16 over the 16 sub-groups of (tree16 over each sub-group's 16 items: item t = 16 x sub-group
//             + lane); inv_t = slot_attn_recip(total); p_j = bf16(e_j inv_t)
//   out       part t's sum P_t,i = p_j V_ji for j = t, t + P, ... (ascending, fma); o_i = bf16(P_0,i + P_1,i + ...)
//             (parts ascending)
// Every operation is IEEE fp32 (multiply, add, fma) and bf16 rounding is to nearest even, so the host references below
// give the same bits. slot_attn_exp, slot_attn_rsqrt and slot_attn_recip are fixed sequences of such operations (the
// card's correctly rounded divide and square root are long software sequences: ~7 us of a launch). The exponential is
// exp2 of x log2 e: the integer part as a power of two, the fraction through a degree-8 Taylor polynomial; relative
// error 2^-22 near 0, growing with |x| through the rounding of x log2 e to 3.5e-6 at -60; arguments below
// -100 / log2 e give 0. The reciprocal square root and the reciprocal are Newton steps from a bit-pattern seed, within
// a few ulps.
//
// Launches: prep (one 16-lane sub-group per (row, head)), then the attention: one work-group of T items per (row, kv
// head) for all its q heads (each K / V row read once per group). Its items take positions t, t + T, ... for the scores
// and the softmax and (part, q head, 8 dims) for the output. A row's bits depend only on its own slot's cache and
// position, never on the call's other rows.
//
// KV cache: K and V each bf16 [slots][Hkv][capacity][D]. A prep launch writes every row's K / V before the attention
// launch reads any (prefill rows of one slot attend each other's positions causally). Limits: SlotAttnShape::valid.
#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

namespace xenithium::kernels {

using sa_bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kSlotAttnLanes = 16;        // lanes per sub-group (prep: per head)
inline constexpr int kSlotAttnItems = kSlotAttnLanes * kSlotAttnLanes;  // attention: items per (row, kv head) work-group
inline constexpr int kSlotAttnVec = 8;           // attention output: dims per item (one 16-byte load of a V row)
inline constexpr int kSlotAttnMaxGroup = 4;      // q heads per kv head
inline constexpr int kSlotAttnMaxHeadDim = 256;

struct SlotAttnShape {
  int q_heads = 0, kv_heads = 0, head_dim = 0;
  int capacity = 0;  // positions per slot in the cache
  float eps = 0;     // the q / k norms' epsilon
  [[nodiscard]] int qkv_width() const { return (q_heads + 2 * kv_heads) * head_dim; }
  [[nodiscard]] int group() const { return kv_heads > 0 ? q_heads / kv_heads : 0; }
  // (q head, 8 dims) pairs of one kv head: each part of the output has one item per pair
  [[nodiscard]] int out_pairs() const { return group() * head_dim / kSlotAttnVec; }
  [[nodiscard]] bool valid() const {
    return q_heads > 0 && kv_heads > 0 && q_heads % kv_heads == 0 && group() <= kSlotAttnMaxGroup && head_dim > 0 &&
           head_dim % kSlotAttnLanes == 0 && head_dim <= kSlotAttnMaxHeadDim && kSlotAttnItems % out_pairs() == 0 && capacity > 0;
  }
};

// The output parts P of a shape (SlotAttnShape::valid): the items over the (q head, 8 dims) pairs.
inline int slot_attn_parts(const SlotAttnShape &s) { return kSlotAttnItems / s.out_pairs(); }

// The rows' slots and positions, device int32 [rows] each.
struct SlotRows {
  const int32_t *slot = nullptr;
  const int32_t *pos = nullptr;
};

struct SlotKv {
  sa_bf16 *k = nullptr;  // [slots][kv_heads][capacity][head_dim]
  sa_bf16 *v = nullptr;
};

// The rope table: fp32 [capacity][head_dim], row p = cos_j (j < D / 2) then sin_j, each rounded to bf16, of the angle
// p x inv_freq_j with inv_freq_j = 1 / theta^(2j / D) (fp32 as the reference model computes it). Host.
std::vector<float> slot_attn_rope_table(int capacity, int head_dim, double theta);

// Norms, rope and cache writes of `rows` rows: qkv fp32 [rows][qkv_width] -> q_out bf16 [rows][Hq D], K / V at (slot,
// pos). q_norm / k_norm: bf16 [D]; rope: the table on the card.
sycl::event slot_attn_prep(sycl::queue &q, int rows, const SlotAttnShape &s, const float *qkv, const sa_bf16 *q_norm, const sa_bf16 *k_norm,
                           const float *rope, SlotRows at, SlotKv kv, sa_bf16 *q_out);

// The scratch of slot_attn: fp32 [rows][Hq][capacity] (scores, then exponentials).
inline size_t slot_attn_scratch_floats(int rows, const SlotAttnShape &s) {
  return static_cast<size_t>(rows) * static_cast<size_t>(s.q_heads) * static_cast<size_t>(s.capacity);
}

// Attention of `rows` rows: qn bf16 [rows][Hq D] (slot_attn_prep's q_out) -> out bf16 [rows][Hq D]; row r reads
// positions 0 .. pos[r] of its slot.
sycl::event slot_attn(sycl::queue &q, int rows, const SlotAttnShape &s, const sa_bf16 *qn, SlotRows at, const sa_bf16 *k_cache, const sa_bf16 *v_cache,
                      float *scratch, sa_bf16 *out);

// ---- host references (bf16 tensors as uint16 bits; the same operations in the same order: bit-exact) ----
float slot_attn_exp(float x);
float slot_attn_rsqrt(float x);  // the norms' 1 / sqrt
float slot_attn_recip(float x);  // the softmax's 1 / total
void slot_attn_prep_ref(int rows, const SlotAttnShape &s, const float *qkv, const uint16_t *q_norm, const uint16_t *k_norm, const float *rope,
                        const int32_t *slot, const int32_t *pos, uint16_t *k_cache, uint16_t *v_cache, uint16_t *q_out);
void slot_attn_ref(int rows, const SlotAttnShape &s, const uint16_t *qn, const int32_t *slot, const int32_t *pos, const uint16_t *k_cache,
                   const uint16_t *v_cache, uint16_t *out);

}  // namespace xenithium::kernels
