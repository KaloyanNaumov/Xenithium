// Xenithium · Inkling 2 residual-path kernels (residual/inkling2.hpp): ESIMD, 128 GRF, 16 columns per instruction.
// Each kernel keeps the written order of its sums. A row's sum of squares is 16 lane sums that meet in one reduce.
#include "xenithium/kernels/inkling2_trace.hpp"
#include "xenithium/kernels/residual/inkling2.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include "common/exp_cw.hpp"
#include "common/inkling2_rms.hpp"
#include "common/inkling2_mix.hpp"
#include "gemm/block_scaled_dev.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;

constexpr int kW = 16;  // columns per instruction
constexpr int kCtrlRank = 64;
using vf = esimd::simd<float, kW>;

class I2EmbedK;
class I2RmsK;
class I2NormK;
class I2MixK;
class I2CtrlDownK;
class I2CtrlBlendK;
template <bool Add>
class I2ConvFixedK;
class I2ConvStoreK;

void need(bool ok, const char *what) {
  if (!ok) throw std::invalid_argument(std::string("inkling2 residual kernels: ") + what);
}

using i2rms::rms_scale;
using i2rms::row_ss;

using i2res::mix_weights;

}  // namespace

sycl::event i2_embed(sycl::queue &q, int T, const int32_t *ids, const I2Bf16 *embd, const float *norm_w, int E, float *h) {
  need(T > 0 && E > 0 && E % kW == 0, "embed: E must be a multiple of 16");
  const int n = E / kW;
  const float inv_e = 1.f / static_cast<float>(E);
  return i2_trace_queue(q, "I2EmbedK").parallel_for<I2EmbedK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t r = it.get_global_id(0);
    const I2Bf16 *row = embd + static_cast<size_t>(ids[r]) * E;
    const float s = rms_scale(row_ss(row, n), inv_e);
    float *o = h + r * E;
    for (int i = 0; i < n; ++i) {
      const vf v = esimd::block_load<I2Bf16, kW>(row + i * kW);
      const vf w = esimd::block_load<float, kW>(norm_w + i * kW);
      esimd::block_store<float, kW>(o + i * kW, v * s * w);
    }
  });
}

sycl::event i2_rms(sycl::queue &q, int T, const float *x, int E, float *y) {
  need(T > 0 && E > 0 && E % kW == 0, "rms: E must be a multiple of 16");
  const int n = E / kW;
  const float inv_e = 1.f / static_cast<float>(E);
  return i2_trace_queue(q, "I2RmsK").parallel_for<I2RmsK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t r = it.get_global_id(0);
    const float *xr = x + r * E;
    float *o = y + r * E;
    const float s = rms_scale(row_ss(xr, n), inv_e);
    for (int i = 0; i < n; ++i) {
      const vf v = esimd::block_load<float, kW>(xr + i * kW);
      esimd::block_store<float, kW>(o + i * kW, v * s);
    }
  });
}

sycl::event i2_norm(sycl::queue &q, int T, int E, const float *x, const float *w, float *y) {
  need(T > 0 && E > 0 && E % kW == 0, "norm: E must be a multiple of 16");
  const int n = E / kW;
  const float inv_e = 1.f / static_cast<float>(E);
  return i2_trace_queue(q, "I2NormK").parallel_for<I2NormK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t r = it.get_global_id(0);
    const float *xr = x + r * E;
    float *o = y + r * E;
    const float s = rms_scale(row_ss(xr, n), inv_e);
    for (int i = 0; i < n; ++i) {
      const vf v = esimd::block_load<float, kW>(xr + i * kW);
      const vf wv = esimd::block_load<float, kW>(w + i * kW);
      esimd::block_store<float, kW>(o + i * kW, v * s * wv);
    }
  });
}

// One item per (row, query): the scores of the states, their softmax, the weighted sum in state order.
sycl::event i2_mix(sycl::queue &q, int T, int E, int nq, const float *queries, const float *const *states, int n_states, float *const *out,
                   bool raw_last, float *save_last, const float *norm_out, size_t out_stride) {
  need(T > 0 && E > 0 && E % kW == 0, "mix: E must be a multiple of 16");
  need(nq >= 1 && (out_stride ? out_stride >= static_cast<size_t>(T) * E : nq <= kI2MixMaxQueries), "mix: invalid output layout");
  need(n_states >= 1 && n_states <= kI2MixMaxStates, "mix: 1 to 8 states");
  const float *sp[kI2MixMaxStates] = {};
  float *op[kI2MixMaxQueries] = {};
  for (int i = 0; i < n_states; ++i) sp[i] = states[i];
  for (int k = 0; k < (out_stride ? 1 : nq); ++k) op[k] = out[k];
  const float *s0 = sp[0], *s1 = sp[1], *s2 = sp[2], *s3 = sp[3], *s4 = sp[4], *s5 = sp[5], *s6 = sp[6], *s7 = sp[7];
  float *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3];
  const int n = E / kW;
  const float inv_sqrt_e = 1.f / std::sqrt(static_cast<float>(E));
  const float inv_e = 1.f / static_cast<float>(E);
  return i2_trace_queue(q, "I2MixK").parallel_for<I2MixK>(sycl::nd_range<1>(static_cast<size_t>(T) * nq, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const size_t r = gid / nq;
    const int k = static_cast<int>(gid % nq);
    auto state = [=](int i) SYCL_ESIMD_FUNCTION {
      return i == 0 ? s0 : i == 1 ? s1 : i == 2 ? s2 : i == 3 ? s3 : i == 4 ? s4 : i == 5 ? s5 : i == 6 ? s6 : s7;
    };
    const float scale = raw_last ? rms_scale(row_ss(state(n_states - 1) + r * E, n), inv_e) : 1.f;
    auto read_state = [=](int i, int c) SYCL_ESIMD_FUNCTION {
      const vf v = esimd::block_load<float, kW>(state(i) + r * E + c * kW);
      return raw_last && i == n_states - 1 ? vf(v * scale) : v;
    };
    const float *qv = queries + static_cast<size_t>(k) * E;
    esimd::simd<float, kI2MixMaxStates> sc(-1e30f);
    for (int i = 0; i < n_states; ++i) {
      vf acc(0.f);
      for (int c = 0; c < n; ++c) {
        const vf v = read_state(i, c);
        acc += esimd::block_load<float, kW>(qv + c * kW) * v;
        if (save_last && k == 0 && i == n_states - 1) esimd::block_store<float, kW>(save_last + r * E + c * kW, v);
      }
      sc[i] = esimd::reduce<float>(acc, std::plus<>()) * inv_sqrt_e;
    }
    const auto w = mix_weights(sc, n_states);
    float *o = (out_stride ? o0 + k * out_stride : k == 0 ? o0 : k == 1 ? o1 : k == 2 ? o2 : o3) + r * E;
    for (int c = 0; c < n; ++c) {
      vf acc(0.f);
      for (int i = 0; i < n_states; ++i) {
        const float wi = w[i];
        acc += read_state(i, c) * wi;
      }
      esimd::block_store<float, kW>(o + c * kW, acc);
    }
    if (norm_out) {
      const float gain = rms_scale(row_ss(o, n), inv_e);
      for (int c = 0; c < n; ++c) {
        const vf v = esimd::block_load<float, kW>(o + c * kW);
        const vf wv = esimd::block_load<float, kW>(norm_out + c * kW);
        esimd::block_store<float, kW>(o + c * kW, v * gain * wv);
      }
    }
  });
}

// Scratch of one row: the rank dots of Wdown with d, the rank dots with m, then the two RMS factors.
size_t i2_ctrl_scratch_floats(int T, int rank) { return static_cast<size_t>(T) * (2 * static_cast<size_t>(rank) + kW); }

sycl::event i2_ctrl(sycl::queue &q, int T, int E, int rank, float *d, const float *m, const float *Wdown, const float *Wgain,
                    const float *Wforget, float *scratch) {
  need(T > 0 && E > 0 && E % kW == 0, "ctrl: E must be a multiple of 16");
  need(rank == kCtrlRank, "ctrl: the rank must be 64");
  const int n = E / kW;
  const int stride = 2 * kCtrlRank + kW;
  const float inv_e = 1.f / static_cast<float>(E);
  // a[k] = rd * (Wdown[k][0:E] . d) + rm * (Wdown[k][E:2E] . m): one item per (row, k) writes the two dots; item k = 0
  // also writes the row's two RMS factors.
  i2_trace_queue(q, "I2CtrlDownK").parallel_for<I2CtrlDownK>(sycl::nd_range<1>(static_cast<size_t>(T) * kCtrlRank, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const size_t r = gid / kCtrlRank;
    const int k = static_cast<int>(gid % kCtrlRank);
    const float *dr = d + r * E, *mr = m + r * E;
    const float *wd = Wdown + static_cast<size_t>(k) * 2 * E;
    float *sr = scratch + r * stride;
    vf ad(0.f), am(0.f);
    for (int c = 0; c < n; ++c) {
      ad += esimd::block_load<float, kW>(wd + c * kW) * esimd::block_load<float, kW>(dr + c * kW);
      am += esimd::block_load<float, kW>(wd + E + c * kW) * esimd::block_load<float, kW>(mr + c * kW);
    }
    sr[k] = esimd::reduce<float>(ad, std::plus<>());
    sr[kCtrlRank + k] = esimd::reduce<float>(am, std::plus<>());
    if (k == 0) {
      sr[2 * kCtrlRank] = rms_scale(row_ss(dr, n), inv_e);
      sr[2 * kCtrlRank + 1] = rms_scale(row_ss(mr, n), inv_e);
    }
  });
  // One item per (row, 16 columns): g, f and the blend in place. An item reads only its own columns of d.
  return i2_trace_queue(q, "I2CtrlBlendK").parallel_for<I2CtrlBlendK>(sycl::nd_range<1>(static_cast<size_t>(T) * n, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const size_t r = gid / n;
    const size_t c0 = (gid % n) * kW;
    const float *sr = scratch + r * stride;
    const float rd = sr[2 * kCtrlRank], rm = sr[2 * kCtrlRank + 1];
    const esimd::simd<float, kCtrlRank> a =
        esimd::block_load<float, kCtrlRank>(sr) * rd + esimd::block_load<float, kCtrlRank>(sr + kCtrlRank) * rm;
    vf gv(0.f), fv(0.f);
    for (int i = 0; i < kW; ++i) {
      const size_t c = c0 + i;
      gv[i] = esimd::reduce<float>(esimd::block_load<float, kCtrlRank>(Wgain + c * kCtrlRank) * a, std::plus<>());
      fv[i] = esimd::reduce<float>(esimd::block_load<float, kCtrlRank>(Wforget + c * kCtrlRank) * a, std::plus<>());
    }
    gv = xesimd::tanh_cody_waite(gv);
    fv = xesimd::tanh_cody_waite(fv);
    float *dp = d + r * E + c0;
    const vf dv = esimd::block_load<float, kW>(dp);
    const vf mv = esimd::block_load<float, kW>(m + r * E + c0);
    esimd::block_store<float, kW>(dp, (vf(1.f) - fv) * dv + gv * mv);
  });
}

// The wide mix: each kernel below runs one work-item per (row, stream, piece). Scratch of one row: three stream slots
// of [scores 8, last-state RMS factor, pad][controller dots 2 x 64, RMS factors 2, pad][work row E], then the router's
// sigmoid scores [128] and biased scores [128].
namespace {

constexpr int kWideE = i2res::width, kRouteExperts = 128, kRouteTopk = 8;
constexpr size_t kSlotScores = 0, kSlotCtrl = 16, kSlotWork = kSlotCtrl + 2 * kCtrlRank + kW;
constexpr size_t kSlotFloats = kSlotWork + kWideE, kRowFloats = 3 * kSlotFloats + 2 * kRouteExperts;

class I2WScoreK;
class I2WMixK;
class I2WCtrlDownK;
class I2WBlendK;
class I2WNormK;
class I2WRouteScoreK;
class I2WTopkK;

struct WideMix {
  const float *query[3];
  const float *states[kI2MixMaxStates];
  int n_states, streams;
  bool ctrl, norm;
  float *save_last;  // stream 0 only
  I2CtrlStream stream[3];
  float *scratch;
};

inline const float *pick_state(const WideMix &w, int i) SYCL_ESIMD_FUNCTION {
  return i == 0 ? w.states[0] : i == 1 ? w.states[1] : i == 2 ? w.states[2] : i == 3 ? w.states[3] :
         i == 4 ? w.states[4] : i == 5 ? w.states[5] : i == 6 ? w.states[6] : w.states[7];
}
inline I2CtrlStream pick_stream(const WideMix &w, int k) SYCL_ESIMD_FUNCTION {
  return k == 0 ? w.stream[0] : k == 1 ? w.stream[1] : w.stream[2];
}
inline const float *pick_query(const WideMix &w, int k) SYCL_ESIMD_FUNCTION {
  return k == 0 ? w.query[0] : k == 1 ? w.query[1] : w.query[2];
}
inline float *slot(float *scratch, int r, int k) SYCL_ESIMD_FUNCTION {
  return scratch + static_cast<size_t>(r) * kRowFloats + static_cast<size_t>(k) * kSlotFloats;
}

// The score of each state, then its softmax and the weighted rows, then the controller, then the norm.
sycl::event wide_mix(sycl::queue &q, int T, const WideMix w) {
  constexpr int n16 = kWideE / kW, pieces = kWideE / 64;
  const float inv_e = 1.f / kWideE, inv_sqrt_e = 1.f / 48.f;
  const size_t slots = static_cast<size_t>(T) * w.streams;
  i2_trace_queue(q, "I2WScoreK").parallel_for<I2WScoreK>(sycl::nd_range<1>(slots * w.n_states, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_global_id(0)), i = gid % w.n_states, j = gid / w.n_states;
    const int r = j / w.streams, k = j % w.streams;
    const float *src = pick_state(w, i) + static_cast<size_t>(r) * kWideE, *qv = pick_query(w, k);
    float *sc = slot(w.scratch, r, k) + kSlotScores;
    const bool last = i == w.n_states - 1;
    const float scale = last ? rms_scale(row_ss(src, n16), inv_e) : 1.f;
    vf acc(0.f);
    for (int c = 0; c < kWideE; c += kW) {
      const vf v = esimd::block_load<float, kW>(src + c);
      acc += esimd::block_load<float, kW>(qv + c) * (last ? vf(v * scale) : v);
    }
    sc[i] = esimd::reduce<float>(acc, std::plus<>()) * inv_sqrt_e;
    if (last) sc[kI2MixMaxStates] = scale;
  });
  sycl::event e = i2_trace_queue(q, "I2WMixK").parallel_for<I2WMixK>(sycl::nd_range<1>(slots * pieces, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_global_id(0)), c0 = (gid % pieces) * 64, j = gid / pieces;
    const int r = j / w.streams, k = j % w.streams, n = w.n_states;
    float *sl = slot(w.scratch, r, k);
    esimd::simd<float, 16> sv = esimd::block_load<float, 16>(sl + kSlotScores);
    // I2WScoreK writes the first n scores only. The other lanes hold old scratch: they must not reach the softmax's max.
    esimd::simd<float, kI2MixMaxStates> scores = sv.template select<kI2MixMaxStates, 1>(0);
    scores.merge(esimd::simd<float, kI2MixMaxStates>(-1e30f), esimd::simd<int32_t, kI2MixMaxStates>(0, 1) >= n);
    const float scale = sv[kI2MixMaxStates];
    const auto mix = mix_weights(scores, n);
    const size_t base = static_cast<size_t>(r) * kWideE;
    float *dst = w.ctrl || w.norm ? sl + kSlotWork : pick_stream(w, k).output + base;
    float *save = k == 0 && w.save_last ? w.save_last + base : nullptr;
#pragma unroll
    for (int c = c0; c < c0 + 64; c += kW) {
      vf v(0.f);
      for (int i = 0; i < n; ++i) {
        vf x = esimd::block_load<float, kW>(pick_state(w, i) + base + c);
        if (i == n - 1) {
          x = x * scale;
          if (save) esimd::block_store<float, kW>(save + c, x);
        }
        v += x * static_cast<float>(mix[i]);
      }
      esimd::block_store<float, kW>(dst + c, v);
    }
  });
  if (w.ctrl) {
    i2_trace_queue(q, "I2WCtrlDownK").parallel_for<I2WCtrlDownK>(sycl::nd_range<1>(slots * kCtrlRank, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0)), rank = gid % kCtrlRank, j = gid / kCtrlRank;
      const int r = j / w.streams, k = j % w.streams;
      const I2CtrlStream s = pick_stream(w, k);
      float *sl = slot(w.scratch, r, k), *sr = sl + kSlotCtrl;
      const float *dr = sl + kSlotWork, *mr = s.message + static_cast<size_t>(r) * kWideE;
      const float *wd = s.down + static_cast<size_t>(rank) * 2 * kWideE;
      vf ad(0.f), am(0.f);
      for (int c = 0; c < kWideE; c += kW) {
        ad += esimd::block_load<float, kW>(wd + c) * esimd::block_load<float, kW>(dr + c);
        am += esimd::block_load<float, kW>(wd + kWideE + c) * esimd::block_load<float, kW>(mr + c);
      }
      sr[rank] = esimd::reduce<float>(ad, std::plus<>());
      sr[kCtrlRank + rank] = esimd::reduce<float>(am, std::plus<>());
      if (rank == 0) {
        sr[2 * kCtrlRank] = rms_scale(row_ss(dr, n16), inv_e);
        sr[2 * kCtrlRank + 1] = rms_scale(row_ss(mr, n16), inv_e);
      }
    });
    // The blend is in place: a work-item reads only its own 16 columns of the work row.
    e = i2_trace_queue(q, "I2WBlendK").parallel_for<I2WBlendK>(sycl::nd_range<1>(slots * n16, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0)), c0 = (gid % n16) * kW, j = gid / n16;
      const int r = j / w.streams, k = j % w.streams;
      const I2CtrlStream s = pick_stream(w, k);
      float *sl = slot(w.scratch, r, k);
      const float *sr = sl + kSlotCtrl;
      const float rd = sr[2 * kCtrlRank], rm = sr[2 * kCtrlRank + 1];
      const esimd::simd<float, kCtrlRank> a =
          esimd::block_load<float, kCtrlRank>(sr) * rd + esimd::block_load<float, kCtrlRank>(sr + kCtrlRank) * rm;
      vf gv, fv;
      for (int i = 0; i < kW; ++i) {
        const size_t c = static_cast<size_t>(c0 + i) * kCtrlRank;
        gv[i] = esimd::reduce<float>(esimd::block_load<float, kCtrlRank>(s.gain + c) * a, std::plus<>());
        fv[i] = esimd::reduce<float>(esimd::block_load<float, kCtrlRank>(s.forget + c) * a, std::plus<>());
      }
      const size_t base = static_cast<size_t>(r) * kWideE;
      const vf dv = esimd::block_load<float, kW>(sl + kSlotWork + c0);
      const vf mv = esimd::block_load<float, kW>(s.message + base + c0);
      const vf v = (vf(1.f) - xesimd::tanh_cody_waite(fv)) * dv + xesimd::tanh_cody_waite(gv) * mv;
      esimd::block_store<float, kW>(w.norm ? sl + kSlotWork + c0 : s.output + base + c0, v);
    });
  }
  if (w.norm) {
    e = i2_trace_queue(q, "I2WNormK").parallel_for<I2WNormK>(sycl::nd_range<1>(slots * pieces, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0)), c0 = (gid % pieces) * 64, j = gid / pieces;
      const int r = j / w.streams, k = j % w.streams;
      const I2CtrlStream s = pick_stream(w, k);
      const float *src = slot(w.scratch, r, k) + kSlotWork;
      const float scale = rms_scale(row_ss(src, n16), inv_e);
      float *dst = s.output + static_cast<size_t>(r) * kWideE;
#pragma unroll
      for (int c = c0; c < c0 + 64; c += kW)
        esimd::block_store<float, kW>(dst + c, esimd::block_load<float, kW>(src + c) * scale * esimd::block_load<float, kW>(s.norm + c));
    });
  }
  return e;
}

}  // namespace

size_t i2_wide_mix_scratch_floats(int T) { return static_cast<size_t>(T) * kRowFloats; }

sycl::event i2_next_attention(sycl::queue &q, int T, const I2NextAttention &next) {
  need(T > 0 && next.queries && next.n_states > 0 && next.n_states <= kI2MixMaxStates && next.scratch, "invalid next attention mix");
  WideMix w{};
  w.streams = next.global || next.streams[0].message ? 3 : 1;
  for (int k = 0; k < 3; ++k) {
    w.query[k] = next.global ? next.queries + static_cast<size_t>(k) * kWideE : next.queries;
    w.stream[k] = next.streams[k];
  }
  for (int i = 0; i < next.n_states; ++i) w.states[i] = next.states[i];
  w.n_states = next.n_states;
  w.ctrl = next.streams[0].message != nullptr;
  w.norm = next.streams[0].norm != nullptr;
  w.save_last = next.save_last;
  w.scratch = next.scratch;
  return wide_mix(q, T, w);
}

sycl::event i2_ffn_route(sycl::queue &q, int T, I2FfnRoute ffn) {
  need(T > 0 && ffn.n_states >= 1 && ffn.n_states <= kI2MixMaxStates && ffn.stream.norm && ffn.scratch, "unsupported FFN mix shape");
  WideMix w{};
  w.streams = 1;
  w.query[0] = w.query[1] = w.query[2] = ffn.query;
  w.stream[0] = w.stream[1] = w.stream[2] = ffn.stream;
  for (int i = 0; i < ffn.n_states; ++i) w.states[i] = ffn.states.rows[i];
  w.n_states = ffn.n_states;
  w.ctrl = ffn.stream.message != nullptr;
  w.norm = true;
  w.scratch = ffn.scratch;
  wide_mix(q, T, w);
  // Four experts per work-item share the loads of the normalized row.
  constexpr int per_item = 4, items = kRouteExperts / per_item;
  const float *x = ffn.stream.output, *router = ffn.router, *bias = ffn.bias;
  float *scratch = ffn.scratch;
  i2_trace_queue(q, "I2WRouteScoreK").parallel_for<I2WRouteScoreK>(sycl::nd_range<1>(static_cast<size_t>(T) * items, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_global_id(0)), r = gid / items, e0 = (gid % items) * per_item;
    const float *xr = x + static_cast<size_t>(r) * kWideE;
    vf acc[per_item];
#pragma unroll
    for (int j = 0; j < per_item; ++j) acc[j] = 0.f;
    for (int c = 0; c < kWideE; c += kW) {
      const vf v = esimd::block_load<float, kW>(xr + c);
#pragma unroll
      for (int j = 0; j < per_item; ++j) acc[j] += esimd::block_load<float, kW>(router + static_cast<size_t>(e0 + j) * kWideE + c) * v;
    }
    esimd::simd<float, per_item> dot;
#pragma unroll
    for (int j = 0; j < per_item; ++j) dot[j] = esimd::reduce<float>(acc[j], std::plus<>());
    const esimd::simd<float, per_item> sg = i2dev::sigmoid_dev<per_item>(dot);
    float *rs = scratch + static_cast<size_t>(r) * kRowFloats + 3 * kSlotFloats;
    esimd::block_store<float, per_item>(rs + e0, sg);
    esimd::block_store<float, per_item>(rs + kRouteExperts + e0, sg + esimd::block_load<float, per_item>(bias + e0));
  });
  int32_t *ids = ffn.ids;
  float *weights = ffn.weights;
  // Top 8 by biased score, the lower expert first on a tie. A NaN score is never picked.
  return i2_trace_queue(q, "I2WTopkK").parallel_for<I2WTopkK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0));
    const float *rs = scratch + static_cast<size_t>(r) * kRowFloats + 3 * kSlotFloats;
    esimd::simd<float, kRouteExperts> sg, be;
#pragma unroll
    for (int c = 0; c < kRouteExperts; c += 32) {
      sg.template select<32, 1>(c) = esimd::block_load<float, 32>(rs + c);
      be.template select<32, 1>(c) = esimd::block_load<float, 32>(rs + kRouteExperts + c);
    }
    be.merge(esimd::simd<float, kRouteExperts>(-INFINITY), be != be);
    const esimd::simd<int32_t, kRouteExperts> lane(0, 1);
    esimd::simd<float, kRouteTopk> sel(0.f);
    esimd::simd<int32_t, kRouteTopk> sel_ids(0);
#pragma unroll
    for (int k = 0; k < kRouteTopk; ++k) {
      const float m = esimd::hmax<float>(be);
      esimd::simd<int32_t, kRouteExperts> cand = lane;
      cand.merge(esimd::simd<int32_t, kRouteExperts>(kRouteExperts), be != m);
      const int32_t first = esimd::hmin<int32_t>(cand);
      esimd::simd<float, kRouteExperts> hit(0.f);
      hit.merge(sg, lane == first);
      sel[k] = esimd::reduce<float>(hit, std::plus<>());
      sel_ids[k] = first;
      be.merge(esimd::simd<float, kRouteExperts>(-INFINITY), lane == first);
    }
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < kRouteTopk; ++k) total += sel[k];
    const esimd::simd<float, kRouteTopk> wv = esimd::div_ieee(sel, esimd::simd<float, kRouteTopk>(total + 1e-20f)) * static_cast<float>(kRouteTopk);
    esimd::block_store<float, kRouteTopk>(weights + r * kRouteTopk, wv);
    esimd::block_store<int32_t, kRouteTopk>(ids + r * kRouteTopk, sel_ids);
  });
}

namespace {

template <bool Add>
sycl::event conv_fixed(sycl::queue &q, int T, int pos0, int C, const float *x_raw, const float *taps, const float *hist, const float *add,
                       float *y, const int *device_pos = nullptr, float *write_hist = nullptr) {
  const int n = C / kW;
  const float inv_s = 0.44721359549995794f;  // 1 / sqrt(5)
  return i2_trace_queue(q, "I2ConvFixedK").parallel_for<I2ConvFixedK<Add>>(sycl::nd_range<1>(static_cast<size_t>(T) * n, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int r = static_cast<int>(gid / n);
    const size_t c0 = (gid % n) * kW;
    const int p = (device_pos ? *device_pos : pos0) + r;
    esimd::simd<float, 4 * kW> tv = esimd::block_load<float, 4 * kW>(taps + c0 * 4);  // [16 columns][4 taps]
    const vf x0 = esimd::block_load<float, kW>(x_raw + static_cast<size_t>(r) * C + c0);
    vf acc(0.f);
    for (int j = 0; j < 4; ++j) {
      vf xj(0.f);
      if (j == 0) {
        xj = x0;
      } else if (r - j >= 0) {
        xj = esimd::block_load<float, kW>(x_raw + static_cast<size_t>(r - j) * C + c0);
      } else if (p - j >= 0) {
        xj = esimd::block_load<float, kW>(hist + static_cast<size_t>((p - j) % kI2ConvSlots) * C + c0);
      }
      const vf wj = tv.template select<kW, 4>(3 - j);
      acc += wj * xj;
    }
    vf o = (acc + x0) * inv_s;
    if constexpr (Add) o += esimd::block_load<float, kW>(add + static_cast<size_t>(r) * C + c0);
    esimd::block_store<float, kW>(y + static_cast<size_t>(r) * C + c0, o);
    if (write_hist) esimd::block_store<float, kW>(write_hist + static_cast<size_t>(p % kI2ConvSlots) * C + c0, x0);
  });
}

}  // namespace

sycl::event i2_conv_fixed(sycl::queue &q, int T, int64_t pos0, int C, const float *x_raw, const float *taps, const float *hist,
                          const float *add, float *y) {
  need(T > 0 && C > 0 && C % kW == 0, "conv: C must be a multiple of 16");
  need(pos0 >= 0 && pos0 + T < (int64_t{1} << 30), "conv: the position is out of range");
  need(y != x_raw, "conv: y must not be x_raw");
  const int p0 = static_cast<int>(pos0);
  return add ? conv_fixed<true>(q, T, p0, C, x_raw, taps, hist, add, y) : conv_fixed<false>(q, T, p0, C, x_raw, taps, hist, add, y);
}

sycl::event i2_conv_update(sycl::queue &q, int T, int64_t pos0, const int *device_pos, int C, const float *x_raw,
                           const float *taps, float *hist, const float *add, float *y) {
  if (T > kI2ConvSlots - 3) {
    // The new rows overlap slots that other work-items still read. Two ordered kernels protect those reads.
    need(!device_pos, "conv update: device position is for decode and verify steps");
    i2_conv_fixed(q, T, pos0, C, x_raw, taps, hist, add, y);
    return i2_conv_store(q, T, pos0, C, x_raw, hist);
  }
  need(T > 0 && C > 0 && C % kW == 0 && y != x_raw, "conv update: invalid shape or output");
  const int p0 = static_cast<int>(pos0);
  return add ? conv_fixed<true>(q, T, p0, C, x_raw, taps, hist, add, y, device_pos, hist)
             : conv_fixed<false>(q, T, p0, C, x_raw, taps, hist, add, y, device_pos, hist);
}

sycl::event i2_conv_store(sycl::queue &q, int T, int64_t pos0, int C, const float *x_raw, float *hist, int stride) {
  need(T > 0 && C > 0 && C % kW == 0, "conv store: C must be a multiple of 16");
  need(pos0 >= 0 && pos0 + T < (int64_t{1} << 30), "conv store: the position is out of range");
  const int ld = stride ? stride : C;
  need(ld >= C, "conv store: the stride is less than C");
  const int n = C / kW;
  const int rows = T < kI2ConvSlots ? T : kI2ConvSlots, first = T - rows;
  const int p0 = static_cast<int>(pos0);
  return i2_trace_queue(q, "I2ConvStoreK").parallel_for<I2ConvStoreK>(sycl::nd_range<1>(static_cast<size_t>(rows) * n, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int r = first + static_cast<int>(gid / n);
    const size_t c0 = (gid % n) * kW;
    const vf v = esimd::block_load<float, kW>(x_raw + static_cast<size_t>(r) * ld + c0);
    esimd::block_store<float, kW>(hist + static_cast<size_t>((p0 + r) % kI2ConvSlots) * C + c0, v);
  });
}

}  // namespace xenithium::kernels
