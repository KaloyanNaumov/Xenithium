// Xenithium · Kimi Delta Attention (KDA) decode block, one card's heads (GLM-5.3-Flash `kda` layers).
// Semantics (llama.cpp src/models/glm5-next.cpp build_kda_layer and its ggml-cpu ops), per token, per head h (64 heads of 128):
//   q|k|v = x . Wqkv^T                        (attn_q, attn_k, attn_v: hidden -> 64 x 128 each)
//   conv c = silu(sum_i w[ch][i] u[t-3+i])    per channel of q|k|v, taps oldest first, over the last 3 inputs
//                                             (the conv tail, zero at the start) and this one
//   q, k l2-normalised: q / sqrt(sum q^2 + 1e-6)
//   fa = x . Wfa^T, ga = x . Wga^T            (ssm_f_a, ssm_g_a: hidden -> rank 128, shared by all heads)
//   g[h][i] = lb sigmoid(-a[h] (fb[h][i] . fa + dt_bias[h][i]))   one log-decay per key dim i; fb = ssm_f_b rows,
//                                             a = ssm_a, lb = gate_lower_bound (-5), so g is in (lb, 0)
//   beta = sigmoid(x . Wbeta^T)               (ssm_beta: one per head)
//   S fp32 [V][K] per head (S[v][i]: value v, key dim i):
//     S[v][i] *= exp(g[i]); d = (v - S k) beta; S += d k^T; o = (S q) / sqrt(128)
//   y = bf16(o rsqrt(mean(o^2) + 1e-5) w_norm sigmoid(gb[h] . ga))   (ssm_norm; gb = ssm_g_b rows)
//   out = y . Wout^T                          (attn_output: 64 x 128 -> hidden)
// TP over C cards: card c holds heads [c hc, c hc + hc) (hc = heads / C): its rows of q, k, v, f_b, g_b, beta, its conv
// channels, dt_bias entries and its k slice of attn_output; f_a and g_a on every card. Each card computes its fp32
// out partial; the entry ends with the two-card sum (wire.hpp), so both cards hold the same bf16 out.
// Rows: a call carries 1..rows_cap consecutive tokens of ONE sequence, all final (no speculative rows: this build runs
// without speculative decoding). The state after the call is the state after its last row.
// Launches: qkv GEMM (int8), lr GEMM (bf16: fa | ga | beta), core (conv, decay, recurrence, gated norm; one work-group
// per head, or per segment and head: KdaSegs), out GEMM (int8, fp32 partials), pair_reduce. The core reads its head's
// f_b and g_b rows itself (2 x 32 KB per head) instead of through two more launches.
// Rounding: the projections stay fp32 from the GEMMs, except fa and ga, which round to bf16 before the f_b and g_b dots
// (the prompt path runs those dots as bf16 GEMMs). The other bf16 points are y (the out GEMM's input) and out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/linear_attention/kda_ref.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {

using kda_bf16 = sycl::ext::oneapi::bfloat16;

struct KdaWeights {
  DenseWeights qkv;  // int8 [q | k | v][hidden]: this card's rows (n = qkv_n())
  DenseWeights lr;   // bf16 [fa (rank) | ga (rank) | beta (hc) | zero rows to lr_n()][hidden]
  const kda_bf16 *fb = nullptr, *gb = nullptr;  // bf16 [width][rank]: this card's rows of ssm_f_b, ssm_g_b
  DenseWeights out;  // int8 [hidden][width]: this card's k slice of attn_output
  const float *conv = nullptr;     // fp32 [3 width][taps]: q | k | v channels of this card
  const float *a = nullptr;        // fp32 [hc]: ssm_a
  const float *dt_bias = nullptr;  // fp32 [width]: ssm_dt.bias
  const float *norm = nullptr;     // fp32 [dim]: ssm_norm
};

// One sequence's state for one layer on this card (device). Zeroed = empty history. With KdaSegs the buffers hold one
// copy per state slot, one after the other: S [slots][hc][dim][dim], win [slots][taps - 1][3 width].
struct KdaState {
  float *S = nullptr;    // [hc][dim][dim]: S[h][v][i]
  float *win = nullptr;  // [taps - 1][3 width]: the conv tail (the last 3 inputs of each channel), oldest first
};
// Zero S and the conv tail (a fresh sequence). slot: the state copy (0 with one sequence).
sycl::event kda_state_reset(sycl::queue &q, const KdaShape &s, const KdaState &st, int slot = 0);

// Several sequences in one step (rows.hpp): segment g = rows [g * seg_rows, + seg_rows), each one consecutive tokens of
// its own sequence. The core reads each segment's state slot (record int kSegSlot) on the device and uses that copy of
// S and the conv tail. The default (rec null, or a stride below kSegRec) = one segment on copy 0: kda_decode as before.
// Each row gets what a step of its own sequence alone computes for it, bit for bit.
// The segments of one call are different sequences: no two of them have the same state slot. The caller checks it (the
// records are device memory; glm53 Model::step_segs does). With more than one segment the core runs one work-group per
// (segment, head), and two segments on one slot would load and store the same state at the same time
// (XEN_KDA_SEG_GRID, kda.cpp; 0 = one work-group per head, the segments in order).
struct KdaSegs {
  const int32_t *rec = nullptr;  // device: the segment records, `stride` ints apart
  int stride = 0;
  int seg_rows = 0;  // rows per segment (0 = all rows, one segment)
  int grid = -1;     // the gate only: 0 / 1 = this call's grid without / with the segment dimension (-1: XEN_KDA_SEG_GRID)
};

// A snapshot of the states that the core itself writes and reads: no copy commands (glm53 XEN_KDA_INLINE_SAVE, the KDA
// states of a verify step). One copy of S and of the conv tail per slot, `stride` floats from a slot's copy to the next
// slot's. stride 0: one copy for every slot, for calls of one segment. Null S: no snapshot.
//   kda_decode   the core writes each segment's state, as it first loads it, to its slot's copy: the state before the
//                call. The rows and the live state after them are the same as without a snapshot.
//   kda_replay   the core loads the state from the slot's copy, not from the live state, and stores the live state
//                after the rows. That is, bit for bit, a copy of the snapshot back to the live state, then kda_replay.
struct KdaSnap {
  float *S = nullptr;    // device: slot 0's copy of S [hc][dim][dim]
  float *win = nullptr;  // device: slot 0's copy of the conv tail [taps - 1][3 width]
  size_t stride = 0;
};

// Every buffer holds row_shape(rows_cap) rows (the GEMMs' row shape).
struct KdaScratch {
  float *proj = nullptr;      // [rows][qkv_n]
  float *lr = nullptr;        // [rows][lr_n]
  kda_bf16 *core = nullptr;   // [rows][width]: y
  float *partial = nullptr;   // [rows][hidden]
};

struct KdaEvents {
  sycl::event qkv, lr, core, out, reduce;
};

// x bf16 [row_shape(rows)][hidden] (rows past `rows` readable, never used); out bf16 [rows][hidden].
// wire: null with one card. wire_parity alternates per call on the wire's inbox. save: KdaSnap (the states before the call).
KdaEvents kda_decode(sycl::queue &q, const KdaShape &s, int rows, const kda_bf16 *x, const KdaWeights &w, const KdaState &st,
                     const KdaScratch &sc, const PairWire *wire, int wire_parity, kda_bf16 *out, const KdaSegs &segs = {},
                     const KdaSnap &save = {});

// The core alone, again, for the first `rows` rows of the last kda_decode on sc.proj / sc.lr (no GEMM, no wire): st is the
// state before that call (the caller put it back, or `from` holds it: KdaSnap), sc.proj and sc.lr still hold the call's
// projections. It is kda_decode's core kernel on the same row inputs, so the state after it is bit for bit the state
// after a kda_decode of those rows alone. sc.core gets the rows' y again (not used). A verify step's partial acceptance
// (glm53 spec_recover).
sycl::event kda_replay(sycl::queue &q, const KdaShape &s, int rows, const KdaWeights &w, const KdaState &st, const KdaScratch &sc,
                       const KdaSegs &segs = {}, const KdaSnap &from = {});

// Many rows (a prompt chunk): kda_decode's semantics and rounding points for m consecutive rows of one sequence, after
// the state's history. The GEMMs run on pf_dense (XMX), so the projections differ from kda_decode's by the fp32 summation
// order only; the core is kda_decode's (one work-group per head, the rows in order). sc holds m rows (row_shape(m) for
// x); wire: null with one card, else the row wire (no split). The state after the call is the state after row m - 1.
KdaEvents kda_rows(sycl::queue &q, const KdaShape &s, int m, const kda_bf16 *x, const KdaWeights &w, const KdaState &st,
                   const KdaScratch &sc, const PairRowsWire *wire, int wire_parity, kda_bf16 *out);

}  // namespace xenithium::kernels
