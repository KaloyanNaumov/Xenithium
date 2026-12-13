// Xenithium · Inkling 2 (`inkling2_loop`) residual-path kernels: embedding, RMS, residual mix, loop controller,
// weighted norm and the fixed causal 4-tap convolution.
//
// All rows are FP32 [T][cols] in device USM, row stride = cols. The rows of one call are the consecutive causal positions
// pos0 .. pos0 + T - 1. Every reduction and nonlinearity is FP32. RMS(x) = x / sqrt(mean(x^2) + 1e-6).
// The kernels are ESIMD at 128 GRF. One work-item holds 16 columns per instruction, so every width (E, C, rank) must be
// a multiple of 16. The queue is in-order: a call reads what the call before it wrote.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels {

using I2Bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kI2ConvSlots = 16;      // raw rows that a convolution ring keeps: slot = position % 16
inline constexpr int kI2MixMaxStates = 8;    // most states of one mix (the model has 5 at most)
inline constexpr int kI2MixMaxQueries = 4;   // most independently allocated mix outputs
inline constexpr float kI2RmsEps = 1e-6f;

// h[r] = norm_w * RMS(embd[ids[r]]). ids int32 [T] (device), embd bf16 [vocab][E], norm_w float [E], h float [T][E].
sycl::event i2_embed(sycl::queue &q, int T, const int32_t *ids, const I2Bf16 *embd, const float *norm_w, int E, float *h);

// y[r] = RMS(x[r]). x, y float [T][E]. y may be x.
sycl::event i2_rms(sycl::queue &q, int T, const float *x, int E, float *y);

// y[r] = w * RMS(x[r]). x, y float [T][E], w float [E]. y may be x.
sycl::event i2_norm(sycl::queue &q, int T, int E, const float *x, const float *w, float *y);

// out[k][r] = sum_i softmax_i(queries[k] . states[i][r] / sqrt(E)) * states[i][r].
// queries float [nq][E], 1 <= nq <= 4. states[i] float [T][E], ALREADY RMS-normalized, oldest first, current last,
// 1 <= n_states <= 8. With raw_last, the last state is normalized inside the mix.
// save_last optionally receives that normalized state. norm_out optionally weights RMS(out[k]).
// A positive out_stride writes any number of contiguous query outputs at out[0] + k * out_stride.
sycl::event i2_mix(sycl::queue &q, int T, int E, int nq, const float *queries, const float *const *states, int n_states, float *const *out,
                   bool raw_last = false, float *save_last = nullptr, const float *norm_out = nullptr, size_t out_stride = 0);

// The loop controller of one stream, in place on d:
//   a = Wdown [RMS(d); RMS(m)], g = tanh(Wgain a), f = tanh(Wforget a), d = (1 - f) * d + g * m.
// d, m float [T][E]. Wdown float [rank][2E], Wgain and Wforget float [E][rank], rank <= 64.
// scratch: i2_ctrl_scratch_floats(T, rank) floats.
size_t i2_ctrl_scratch_floats(int T, int rank);
sycl::event i2_ctrl(sycl::queue &q, int T, int E, int rank, float *d, const float *m, const float *Wdown, const float *Wgain,
                    const float *Wforget, float *scratch);

// Independent controller streams of the same visit. A null norm leaves the blend unnormalized.
struct I2CtrlStream {
  const float *message, *down, *gain, *forget, *norm;
  float *output;
};

// The next visit's attention inputs. states ends with the raw output of the current visit.
// When streams have no message, their outputs hold the mixed rows (only output zero for a window visit).
struct I2NextAttention {
  const float *queries;
  bool global;
  int n_states;
  const float *states[kI2MixMaxStates];
  float *save_last;
  I2CtrlStream streams[3];
  float *scratch;  // i2_wide_mix_scratch_floats(T) floats, for the wide kernels of i2_next_attention
};

// Scratch of the wide mix, controller and router kernels for T rows.
size_t i2_wide_mix_scratch_floats(int T);

// The attention mix of each stream, then its controller and its norm. Every step is a wide kernel. A row's result
// does not depend on T: each row has the same sums in the same order.
sycl::event i2_next_attention(sycl::queue &q, int T, const I2NextAttention &next);

struct I2MixInputs {
  const float *rows[kI2MixMaxStates] = {};
};
struct I2FfnRoute {
  I2MixInputs states;
  int n_states;
  const float *query;
  I2CtrlStream stream;
  const float *router, *bias;
  int32_t *ids;
  float *weights;
  float *scratch;  // i2_wide_mix_scratch_floats(T) floats
};

// Mix residual states (last state is raw), optionally blend the FFN message, normalize and route 8 of 128 experts.
// stream.norm and stream.output hold the expert input norm weights and FP32 output. A null message skips the controller.
sycl::event i2_ffn_route(sycl::queue &q, int T, I2FfnRoute ffn);

// The fixed-tap causal convolution of one raw stream (the attention output projection, the weighted MoE sum):
//   y[p][c] = add[p][c] + (x[p][c] + sum_{j=0..3} taps[c][3 - j] * x[p - j][c]) / sqrt(5)
// x before position 0 is zero. A row before pos0 comes from the ring: hist float [16][C], slot = position % 16.
// x_raw float [T][C], taps float [C][4], add float [T][C] or nullptr, y float [T][C]. y is not x_raw. y may be add.
// The call does not write the ring: call i2_conv_store after it.
sycl::event i2_conv_fixed(sycl::queue &q, int T, int64_t pos0, int C, const float *x_raw, const float *taps, const float *hist,
                          const float *add, float *y);

struct I2ConvEpilogue {
  int pos;
  const int *device_pos;
  int width;
  const float *taps;
  float *hist;
  const float *add;
};

// Also store the new raw rows. Short steps read and write disjoint ring slots in the same kernel.
sycl::event i2_conv_update(sycl::queue &q, int T, int64_t pos0, const int *device_pos, int C, const float *x_raw,
                           const float *taps, float *hist, const float *add, float *y);

// hist[(pos0 + r) % 16] = x_raw[r] for the last min(T, 16) rows. x_raw float [T][stride], the first C columns of a row.
// stride = 0 means stride = C.
sycl::event i2_conv_store(sycl::queue &q, int T, int64_t pos0, int C, const float *x_raw, float *hist, int stride = 0);

}  // namespace xenithium::kernels
