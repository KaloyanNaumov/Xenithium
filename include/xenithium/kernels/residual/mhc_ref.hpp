// Xenithium · mHC (GLM-5.3 residual mixer) shape, per-row mix record and the fp64 host reference
// (host-only: no SYCL; built in xenithium_pack). The device side is mhc.hpp.
//
// A position carries S = 4 residual streams of `hidden` each, laid out [row][stream][hidden]. One
// mixer call, from the model (llama.cpp src/models/glm5-next.cpp build_hc_pre / build_hc_post):
//   flat     = the 4 streams as one vector of K = 4 * hidden
//   mixes    = fn . flat * rsqrt(mean(flat^2) + norm_eps)            fn [24][K]
//   pre[s]   = sigmoid(mixes[s] * scale[0] + base[s]) + eps            s < 4
//   post[s]  = 2 sigmoid(mixes[4 + s] * scale[1] + base[4 + s])
//   c[d][s]  = mixes[8 + d + 4 s] * scale[2] + base[8 + d + 4 s]       (llama.cpp's [dst, src] tensor, dst fastest)
//   comb     = Sinkhorn of c: softmax over d for each s, + eps; normalise each d (sum over s, + eps); then
//              (sinkhorn - 1) times: normalise each s (sum over d, + eps), normalise each d.
//   x        = sum over s of pre[s] * stream[s]; the block input is rmsnorm(x) * norm_w (eps norm_eps) when norm_w is
//              given, else x.
// After the block (post):
//   stream[d] = block * post[d] + sum over s of comb[d][s] * stream[s]
// DeepSeek-V4.1 (MhcShape::lag_pre; llama.cpp src/models/deepseek41.cpp): the mix is computed the same way, but the block
// input uses the pre of the mix before it (prev: the previous sublayer's MhcMix; null = stream 0 alone, the first
// layer's attention): x = sum over s of prev.pre[s] * stream[s]. This call's pre goes to mix.pre for the next one. The
// head collapses the streams with the last FFN mix's pre (mhc_collapse). Every call writes mix.pre.
#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {

inline constexpr int kMhcStreams = 4;
inline constexpr int kMhcMixes = (2 + kMhcStreams) * kMhcStreams;  // 24

struct MhcShape {
  int hidden = 4096, streams = kMhcStreams, sinkhorn = 20;
  float eps = 1e-6f;        // hc_eps: pre's offset and the Sinkhorn sums
  float norm_eps = 1e-5f;   // rms_norm_eps: the flat norm of the streams and the block-input norm
  bool lag_pre = false;     // DeepSeek-V4.1 (hidden 5120, eps 1e-6, norm_eps 1e-20): x uses prev.pre, see above
  int rows_cap = kStepRows32;       // rows of one call the scratch holds (kStepRows32 for decode; the prompt chunk for many rows)
  int width() const { return streams * hidden; }
};

// One row's mixer coefficients: written by mhc_pre, read by mhc_post. comb[d * 4 + s] = comb[dst][src].
struct MhcMix {
  float post[kMhcStreams];
  float comb[kMhcStreams * kMhcStreams];
  float pre[kMhcStreams];  // sigmoid(...) + eps: the block input's weights (lag_pre: the next call's)
};

// Reference, fp64 sums, fp32 out. res [rows][4][hidden]; fn [24][4 hidden] (row-major, the values the device holds);
// base [24]; scale [3]; norm_w [hidden] or null. x [rows][hidden]; mix [rows]; mixes [rows][24] or null.
// prev [rows] (lag_pre only; null = stream 0; may be mix itself).
void mhc_pre_ref(const MhcShape &s, int rows, const float *res, const float *fn, const float *base, const float *scale, const float *norm_w,
                 float *x, MhcMix *mix, float *mixes = nullptr, const MhcMix *prev = nullptr);
// The head's collapse (lag_pre models): x = sum over s of prev.pre[s] * stream[s], then rmsnorm * norm_w when given.
void mhc_collapse_ref(const MhcShape &s, int rows, const float *res, const MhcMix *prev, const float *norm_w, float *x);
// res [rows][4][hidden] updated in place from block [rows][hidden].
void mhc_post_ref(const MhcShape &s, int rows, float *res, const float *block, const MhcMix *mix);

}  // namespace xenithium::kernels
