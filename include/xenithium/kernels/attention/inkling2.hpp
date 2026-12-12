// Xenithium · Inkling 2 (`inkling2_loop`) attention kernels: the projection epilogue (causal 4-tap convolution of K and
// V, clips, FP16 KV store) and the relative-position GQA attention with a sink and a sigmoid output gate. No RoPE.
//
// All rows are FP32 [T][cols] in device USM. The rows of one call are the consecutive causal positions
// pos0 .. pos0 + T - 1. The KV caches and the convolution rings are indexed by absolute position, so a later call at an
// earlier position overwrites the rejected rows. The kernels are ESIMD at 128 GRF. The queue is in-order.
//
// Fixed by the kernels: head dimension D = 128, relative dimension R = 16, three query heads per KV head.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/inkling2_split.hpp"

namespace xenithium::kernels {

inline constexpr int kI2AttnPartFloats = 144;   // one piece's partial of one query head: max, denominator, 128 weighted V
inline constexpr float kI2QkClip = 22.62741661f;
inline constexpr float kI2RelClip = 8.f;

struct I2AttnShape {
  int Hq = 24, Hkv = 8, D = 128, R = 16, rel = 1024, window = 1024;
  bool global = false;
  // Window visits: the cells of the KV ring (window + the most rows of one call, 1032 in Basalt). cell = position % ring.
  // Global visits: the capacity in positions. cell = position.
  int ring = 1032;
  // Row stride of kproj and vproj. 0 = Hkv * D + Hkv * 4. The tap columns are read on global visits only.
  int kv_stride = 0;
  const int *device_pos = nullptr;  // replay reads the absolute start position here

  int q_cols() const { return Hq * D + Hq * R + Hq * D + Hq; }  // Q | R | gate | sink
  int kv_cols() const { return kv_stride ? kv_stride : Hkv * D + Hkv * 4; }
};

// The projection epilogue of one visit.
//   qproj float [T][q_cols()]: Q (Hq*D) | R (Hq*R) | gate (Hq*D) | sink (Hq), the raw projections of the q input.
//   kproj, vproj float [T][kv_cols()]: K or V (Hkv*D), then on global visits the dynamic taps a[g][j] at Hkv*D + g*4 + j.
//   q_clip float [Hq*D], rel_clip float [Hq*R], conv_k and conv_v float [Hkv*D][4].
//   hist_k, hist_v float [16][Hkv*D]: the raw rings of the two convolutions. The call reads and then writes them.
//   kcache, vcache FP16 [cells][Hkv][D]. qout float [T][Hq*D], rout float [T][Hq*R].
// C(x)[p][c] = (x[p][c] + sum_{j=0..3} (w[c][3-j] + a[p][g][j]) * x[p-j][c]) / s. Window: a = 0, s = sqrt(5). Global: s = 3.
// K = clip(C(Kraw), 22.62741661) per KV head, V = RMS(C(Vraw)) per KV head, both stored as FP16 at the row's cell.
// Q = tau * clip(Qraw * q_clip, 22.62741661) per head, R = tau * clip(Rraw * rel_clip, 8) per head.
// tau = 1 + 0.1 * ln(max(1, (p + 1) / 8192)) on global visits, 1 on window visits.
// clip(z, c) = z * min(1, c / (sqrt(sum(z^2)) + 1e-6)).
sycl::event i2_attn_prep(sycl::queue &q, const I2AttnShape &shape, int T, int64_t pos0, const float *qproj, const float *kproj,
                         const float *vproj, const float *q_clip, const float *rel_clip, const float *conv_k, const float *conv_v,
                         float *hist_k, float *hist_v, sycl::half *kcache, sycl::half *vcache, float *qout, float *rout);

// One workgroup per (row, query head). T=1..8. Fuses the projection epilogue, attention, sink and gate.
sycl::event i2_attn_decode(sycl::queue &q, const I2AttnShape &shape, int T, int64_t pos0, const float *qproj,
                          const float *kproj, const float *vproj, const float *q_clip, const float *rel_clip,
                          const float *conv_k, const float *conv_v, float *hist_k, float *hist_v, sycl::half *kcache,
                          sycl::half *vcache, const float *table, float *out);

// Scratch of i2_attn for calls of at most T rows, in floats.
size_t i2_attn_scratch_floats(const I2AttnShape &shape, int T);

// The attention of one visit after i2_attn_prep of the same rows.
//   score(h, t) = Q[h] . K[t][h/3] / sqrt(128) + R[h] . rel_table[:, p - t]   (the second term only for p - t < rel)
//   keys: max(0, p - window + 1) <= t <= p on window visits, 0 <= t <= p on global visits.
//   out[h] = sigmoid(gate[h]) * sum_t exp(score) V[t][h/3] / (sum_t exp(score) + exp(sink[h]))
// qout, rout: from i2_attn_prep. qproj: the same rows as in i2_attn_prep (the gate and the sink). rel_table float [R][rel].
// out float [T][Hq*D]. scratch: i2_attn_scratch_floats(shape, T) floats.
sycl::event i2_attn(sycl::queue &q, const I2AttnShape &shape, int T, int64_t pos0, const float *qout, const float *rout,
                    const float *qproj, const float *rel_table, const sycl::half *kcache, const sycl::half *vcache, float *out,
                    float *scratch);

}  // namespace xenithium::kernels
