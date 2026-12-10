// Xenithium · KDA shape and host reference (host only, no SYCL). The semantics are in kda.hpp.
#pragma once

#include <cstddef>
#include <vector>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {

inline constexpr int kKdaDim = 128;  // head size (kernel constant)
inline constexpr int kKdaTaps = 4;   // conv taps (a tail of 3)
inline constexpr int kKdaRank = 128; // f_a / g_a rank (kernel constant)
inline constexpr float kKdaL2Eps = 1e-6f;    // q / k l2 norm (FLA)
inline constexpr float kKdaNormEps = 1e-5f;  // ssm_norm (the model's rms_norm_eps)

struct KdaShape {
  int hidden = 4096, heads = 64, dim = 128, taps = 4, rank = 128;
  float gate_lower_bound = -5.0f;
  int cards = 2, card = 0;
  int rows_cap = kStepRows32;
  int hc() const { return heads / cards; }        // this card's heads
  int width() const { return hc() * dim; }        // this card's channels of q, k or v (= its y and out k width)
  int qkv_n() const { return 3 * width(); }       // q | k | v rows
  int lr_n() const { return (2 * rank + hc() + 15) / 16 * 16; }  // fa | ga | beta rows, padded to 16
};

// One sequence's state on this card: S [hc][dim][dim], the conv tail [taps - 1][3 width].
inline size_t kda_S_elems(const KdaShape &s) { return static_cast<size_t>(s.hc()) * s.dim * s.dim; }
inline size_t kda_win_elems(const KdaShape &s) { return static_cast<size_t>(s.taps - 1) * s.qkv_n(); }

// ---- host reference (one card's heads; the whole layer with cards = 1) -------------------------
struct KdaRefWeights {
  std::vector<float> qkv;    // [qkv_n][hidden]
  std::vector<float> lr;     // [2 rank + hc][hidden]: fa | ga | beta
  std::vector<float> fb, gb; // [width][rank]
  std::vector<float> out;    // [hidden][width]
  std::vector<float> conv;   // [3 width][taps]
  std::vector<float> a, dt_bias, norm;  // [hc], [width], [dim]
};
struct KdaRefState {
  std::vector<double> S;    // [hc][dim][dim]
  std::vector<double> win;  // [taps - 1][3 width]
  void reset(const KdaShape &s);
};
// x [hidden] -> q | k | v [qkv_n] and fa | ga | beta logits [2 rank + hc] (fp64 sums, stored as float).
void kda_ref_proj(const KdaShape &s, const KdaRefWeights &w, const float *x, float *qkv, float *lr);
// One token through conv, decay, recurrence and gated norm; advances st. o, y [width].
// round_y: y rounded to bf16 as the device's out GEMM input (false: the fp64 values, for llama.cpp's fp32 graph).
void kda_ref_core(const KdaShape &s, const KdaRefWeights &w, KdaRefState &st, const float *qkv, const float *lr, float *o, float *y,
                  bool round_y = true);
// This card's attn_output partial [hidden] from y [width].
void kda_ref_out(const KdaShape &s, const KdaRefWeights &w, const float *y, double *part);

}  // namespace xenithium::kernels
