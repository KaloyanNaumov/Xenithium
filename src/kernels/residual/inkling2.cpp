// Xenithium · Inkling 2 residual-path kernels (residual/inkling2.hpp): ESIMD, 128 GRF, 16 columns per instruction.
// Each kernel keeps the written order of its sums. A row's sum of squares is 16 lane sums that meet in one reduce.
#include "xenithium/kernels/residual/inkling2.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include "common/exp_cw.hpp"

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

// 1 / sqrt(ss / n + 1e-6), IEEE square root and division
inline float rms_scale(float ss, float inv_n) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, 1> m(ss * inv_n + kI2RmsEps);
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(m))[0];
}

// sum of x^2 over n16 x 16 columns
template <typename T>
inline float row_ss(const T *x, int n16) SYCL_ESIMD_FUNCTION {
  vf acc(0.f);
  for (int i = 0; i < n16; ++i) {
    const vf v = esimd::block_load<T, kW>(x + i * kW);
    acc += v * v;
  }
  return esimd::reduce<float>(acc, std::plus<>());
}

}  // namespace

sycl::event i2_embed(sycl::queue &q, int T, const int32_t *ids, const I2Bf16 *embd, const float *norm_w, int E, float *h) {
  need(T > 0 && E > 0 && E % kW == 0, "embed: E must be a multiple of 16");
  const int n = E / kW;
  const float inv_e = 1.f / static_cast<float>(E);
  return q.parallel_for<I2EmbedK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
  return q.parallel_for<I2RmsK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
  return q.parallel_for<I2NormK>(sycl::nd_range<1>(static_cast<size_t>(T), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
sycl::event i2_mix(sycl::queue &q, int T, int E, int nq, const float *queries, const float *const *states, int n_states, float *const *out) {
  need(T > 0 && E > 0 && E % kW == 0, "mix: E must be a multiple of 16");
  need(nq >= 1 && nq <= kI2MixMaxQueries, "mix: 1 to 4 queries");
  need(n_states >= 1 && n_states <= kI2MixMaxStates, "mix: 1 to 8 states");
  const float *sp[kI2MixMaxStates] = {};
  float *op[kI2MixMaxQueries] = {};
  for (int i = 0; i < n_states; ++i) sp[i] = states[i];
  for (int k = 0; k < nq; ++k) op[k] = out[k];
  const float *s0 = sp[0], *s1 = sp[1], *s2 = sp[2], *s3 = sp[3], *s4 = sp[4], *s5 = sp[5], *s6 = sp[6], *s7 = sp[7];
  float *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3];
  const int n = E / kW;
  const float inv_sqrt_e = 1.f / std::sqrt(static_cast<float>(E));
  return q.parallel_for<I2MixK>(sycl::nd_range<1>(static_cast<size_t>(T) * nq, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const size_t r = gid / nq;
    const int k = static_cast<int>(gid % nq);
    auto state = [=](int i) SYCL_ESIMD_FUNCTION {
      return i == 0 ? s0 : i == 1 ? s1 : i == 2 ? s2 : i == 3 ? s3 : i == 4 ? s4 : i == 5 ? s5 : i == 6 ? s6 : s7;
    };
    const float *qv = queries + static_cast<size_t>(k) * E;
    esimd::simd<float, kI2MixMaxStates> sc(-1e30f);
    for (int i = 0; i < n_states; ++i) {
      const float *s = state(i) + r * E;
      vf acc(0.f);
      for (int c = 0; c < n; ++c) acc += esimd::block_load<float, kW>(qv + c * kW) * esimd::block_load<float, kW>(s + c * kW);
      sc[i] = esimd::reduce<float>(acc, std::plus<>()) * inv_sqrt_e;
    }
    const float m = esimd::hmax<float>(sc);
    esimd::simd<float, kI2MixMaxStates> e = expdev::exp_cw<kI2MixMaxStates>(sc - m);
    const esimd::simd<int32_t, kI2MixMaxStates> lane(0, 1);
    e.merge(esimd::simd<float, kI2MixMaxStates>(0.f), lane >= n_states);
    const float den = esimd::reduce<float>(e, std::plus<>());
    const esimd::simd<float, kI2MixMaxStates> w = esimd::div_ieee(e, esimd::simd<float, kI2MixMaxStates>(den));
    float *o = (k == 0 ? o0 : k == 1 ? o1 : k == 2 ? o2 : o3) + r * E;
    for (int c = 0; c < n; ++c) {
      vf acc(0.f);
      for (int i = 0; i < n_states; ++i) {
        const float wi = w[i];
        acc += esimd::block_load<float, kW>(state(i) + r * E + c * kW) * wi;
      }
      esimd::block_store<float, kW>(o + c * kW, acc);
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
  q.parallel_for<I2CtrlDownK>(sycl::nd_range<1>(static_cast<size_t>(T) * kCtrlRank, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
  return q.parallel_for<I2CtrlBlendK>(sycl::nd_range<1>(static_cast<size_t>(T) * n, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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

namespace {

template <bool Add>
sycl::event conv_fixed(sycl::queue &q, int T, int pos0, int C, const float *x_raw, const float *taps, const float *hist, const float *add,
                       float *y) {
  const int n = C / kW;
  const float inv_s = 0.44721359549995794f;  // 1 / sqrt(5)
  return q.parallel_for<I2ConvFixedK<Add>>(sycl::nd_range<1>(static_cast<size_t>(T) * n, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int r = static_cast<int>(gid / n);
    const size_t c0 = (gid % n) * kW;
    const int p = pos0 + r;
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

sycl::event i2_conv_store(sycl::queue &q, int T, int64_t pos0, int C, const float *x_raw, float *hist, int stride) {
  need(T > 0 && C > 0 && C % kW == 0, "conv store: C must be a multiple of 16");
  need(pos0 >= 0 && pos0 + T < (int64_t{1} << 30), "conv store: the position is out of range");
  const int ld = stride ? stride : C;
  need(ld >= C, "conv store: the stride is less than C");
  const int n = C / kW;
  const int rows = T < kI2ConvSlots ? T : kI2ConvSlots, first = T - rows;
  const int p0 = static_cast<int>(pos0);
  return q.parallel_for<I2ConvStoreK>(sycl::nd_range<1>(static_cast<size_t>(rows) * n, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int r = first + static_cast<int>(gid / n);
    const size_t c0 = (gid % n) * kW;
    const vf v = esimd::block_load<float, kW>(x_raw + static_cast<size_t>(r) * ld + c0);
    esimd::block_store<float, kW>(hist + static_cast<size_t>((p0 + r) % kI2ConvSlots) * C + c0, v);
  });
}

}  // namespace xenithium::kernels
