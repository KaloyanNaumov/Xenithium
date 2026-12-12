// Xenithium · Inkling 2 attention kernels (attention/inkling2.hpp): ESIMD, 128 GRF.
//
// i2_attn_prep: one work-group of two items per (row, KV head). Item 0 makes the head's K and V (convolution, clip or
// RMS, FP16 store). Item 1 makes the three query heads' Q and R. The order of each sum is the reference's
// (src/models/inkling2/kernels/prep.cuh): the four taps j = 0..3, then the raw input, then the scale.
// i2_attn: one item per (row, KV head, key-range piece) runs the online softmax of its keys for the three query heads
// with one K load and one V load per key. A second launch, one item per (row, query head), merges the pieces with the
// sink and applies the gate.
#include "xenithium/kernels/attention/inkling2.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "common/exp_cw.hpp"
#include "xenithium/kernels/residual/inkling2.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using half = sycl::half;

constexpr int kW = 16;    // columns per instruction
constexpr int kD = 128;   // head dimension
constexpr int kR = 16;    // relative dimension
constexpr int kG = 3;     // query heads per KV head
constexpr int kTaps = 4;
constexpr float kEmpty = -1e30f;  // the running maximum of a piece with no key
using vf = esimd::simd<float, kW>;
using vd = esimd::simd<float, kD>;

class I2AttnPrepK;
class I2AttnPartK;
class I2AttnMergeK;

void need(bool ok, const char *what) {
  if (!ok) throw std::invalid_argument(std::string("inkling2 attention kernels: ") + what);
}

void check_shape(const I2AttnShape &s, int T, int64_t pos0) {
  need(s.D == kD && s.R == kR, "the head dimension must be 128 and the relative dimension 16");
  need(s.Hkv > 0 && s.Hq == kG * s.Hkv, "three query heads per KV head");
  need(s.rel > 0 && s.window > 0 && s.ring > 0, "rel, window and ring must be positive");
  need(T > 0 && pos0 >= 0 && pos0 + T < (int64_t{1} << 30), "the rows or the position are out of range");
  need(s.kv_cols() >= s.Hkv * kD + (s.global ? s.Hkv * kTaps : 0), "kv_stride is less than the K columns and the taps");
  if (s.global) need(pos0 + T <= s.ring, "a global visit's position is past the KV capacity");
  else need(s.ring >= s.window + T - 1, "the KV ring is smaller than the window and the rows of one call");
}

// z * min(1, c / (sqrt(ss) + 1e-6)): the factor
inline float clip_factor(float ss, float c) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, 1> nrm = esimd::sqrt_ieee(esimd::simd<float, 1>(ss)) + 1e-6f;
  const float f = esimd::div_ieee(esimd::simd<float, 1>(c), nrm)[0];
  return f < 1.f ? f : 1.f;
}

inline float exp1(float x) SYCL_ESIMD_FUNCTION { return expdev::exp_cw<8>(esimd::simd<float, 8>(x))[0]; }

// The split count of a launch: pieces of kI2AttnSplitKeys keys for the row with the most keys, at most the maximum.
int split_count(const I2AttnShape &s, int T, int pos0) {
  const int p = pos0 + T - 1;
  const int lo = s.global ? 0 : (p - s.window + 1 > 0 ? p - s.window + 1 : 0);
  const int nk = p - lo + 1;
  const int n = (nk + kI2AttnSplitKeys - 1) / kI2AttnSplitKeys;
  return n < 1 ? 1 : n > kI2AttnMaxSplits ? kI2AttnMaxSplits : n;
}

}  // namespace

sycl::event i2_attn_prep(sycl::queue &q, const I2AttnShape &shape, int T, int64_t pos0, const float *qproj, const float *kproj,
                         const float *vproj, const float *q_clip, const float *rel_clip, const float *conv_k, const float *conv_v,
                         float *hist_k, float *hist_v, sycl::half *kcache, sycl::half *vcache, float *qout, float *rout) {
  check_shape(shape, T, pos0);
  const int Hq = shape.Hq, Hkv = shape.Hkv, ring = shape.ring;
  const bool global = shape.global;
  const int ldq = shape.q_cols(), ldkv = shape.kv_cols();
  const int kvw = Hkv * kD;                 // K or V columns of a row, the width of a convolution ring
  const int off_r = Hq * kD;                // R in a qproj row
  const int off_taps = Hkv * kD;            // the dynamic taps in a kproj / vproj row
  const int p0 = static_cast<int>(pos0);
  // The items read ring slots of positions pos0 - 3 .. pos0 - 1 and the rows write slots of pos0 .. pos0 + T - 1: with
  // at most 13 rows the two sets are disjoint and the items store their own raw rows.
  const bool store_here = T <= kI2ConvSlots - (kTaps - 1);
  const float inv_k = global ? 1.f / 3.f : 0.44721359549995794f;  // 1 / 3, 1 / sqrt(5)
  sycl::event ev = q.parallel_for<I2AttnPrepK>(sycl::nd_range<1>(static_cast<size_t>(T) * Hkv * 2, 2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int grp = static_cast<int>(it.get_group(0)), sub = static_cast<int>(it.get_local_id(0));
    const int r = grp / Hkv, g = grp % Hkv;
    const int p = p0 + r;
    if (sub == 0) {
      const size_t cell = static_cast<size_t>(global ? p : p % ring);
      for (int which = 0; which < 2; ++which) {  // 0: K, 1: V
        const float *yall = which ? vproj : kproj;
        const float *taps = which ? conv_v : conv_k;
        float *hist = which ? hist_v : hist_k;
        half *cache = which ? vcache : kcache;
        const float *yrow = yall + static_cast<size_t>(r) * ldkv;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (global) {
          a0 = yrow[off_taps + g * kTaps + 0];
          a1 = yrow[off_taps + g * kTaps + 1];
          a2 = yrow[off_taps + g * kTaps + 2];
          a3 = yrow[off_taps + g * kTaps + 3];
        }
        vd val(0.f);
        vf ss(0.f);
        for (int i = 0; i < kD / kW; ++i) {
          const size_t c0 = static_cast<size_t>(g) * kD + static_cast<size_t>(i) * kW;
          esimd::simd<float, kTaps * kW> tv = esimd::block_load<float, kTaps * kW>(taps + c0 * kTaps);  // [16 columns][4 taps]
          const vf x0 = esimd::block_load<float, kW>(yrow + c0);
          vf acc(0.f);
          for (int j = 0; j < kTaps; ++j) {
            vf xj(0.f);
            if (j == 0) {
              xj = x0;
            } else if (r - j >= 0) {
              xj = esimd::block_load<float, kW>(yall + static_cast<size_t>(r - j) * ldkv + c0);
            } else if (p - j >= 0) {
              xj = esimd::block_load<float, kW>(hist + static_cast<size_t>((p - j) % kI2ConvSlots) * kvw + c0);
            }
            vf t = tv.template select<kW, kTaps>(kTaps - 1 - j);
            t += (j == 0 ? a0 : j == 1 ? a1 : j == 2 ? a2 : a3);
            acc += t * xj;
          }
          const vf v = (acc + x0) * inv_k;
          val.template select<kW, 1>(i * kW) = v;
          ss += v * v;
          if (store_here) esimd::block_store<float, kW>(hist + static_cast<size_t>(p % kI2ConvSlots) * kvw + c0, x0);
        }
        const float s = esimd::reduce<float>(ss, std::plus<>());
        float f;
        if (which == 0) {
          f = clip_factor(s, kI2QkClip);
        } else {
          const esimd::simd<float, 1> m(s * (1.f / kD) + kI2RmsEps);
          f = esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(m))[0];
        }
        const vd scaled = val * f;
        esimd::block_store<half, kD>(cache + (cell * Hkv + g) * kD, esimd::simd<half, kD>(scaled));
      }
    } else {
      const float *yq = qproj + static_cast<size_t>(r) * ldq;
      float tau = 1.f;
      if (global && p + 1 > 8192) {
        const esimd::simd<float, 1> ratio(static_cast<float>(p + 1) * (1.f / 8192.f));
        tau = 1.f + 0.1f * esimd::log(ratio)[0];
      }
      for (int k = 0; k < kG; ++k) {
        const size_t h = static_cast<size_t>(g) * kG + k;
        const vd qv = esimd::block_load<float, kD>(yq + h * kD) * esimd::block_load<float, kD>(q_clip + h * kD);
        const float fq = clip_factor(esimd::reduce<float>(qv * qv, std::plus<>()), kI2QkClip) * tau;
        const vd qs = qv * fq;
        esimd::block_store<float, kD>(qout + (static_cast<size_t>(r) * Hq + h) * kD, qs);
        const vf rv = esimd::block_load<float, kR>(yq + off_r + h * kR) * esimd::block_load<float, kR>(rel_clip + h * kR);
        const float fr = clip_factor(esimd::reduce<float>(rv * rv, std::plus<>()), kI2RelClip) * tau;
        const vf rs = rv * fr;
        esimd::block_store<float, kR>(rout + (static_cast<size_t>(r) * Hq + h) * kR, rs);
      }
    }
  });
  if (!store_here) {
    i2_conv_store(q, T, pos0, kvw, kproj, hist_k, ldkv);
    ev = i2_conv_store(q, T, pos0, kvw, vproj, hist_v, ldkv);
  }
  return ev;
}

size_t i2_attn_scratch_floats(const I2AttnShape &shape, int T) {
  int splits = kI2AttnMaxSplits;
  if (!shape.global) {
    splits = (shape.window + kI2AttnSplitKeys - 1) / kI2AttnSplitKeys;
    if (splits > kI2AttnMaxSplits) splits = kI2AttnMaxSplits;
  }
  return static_cast<size_t>(T) * shape.Hq * splits * kI2AttnPartFloats;
}

sycl::event i2_attn(sycl::queue &q, const I2AttnShape &shape, int T, int64_t pos0, const float *qout, const float *rout,
                    const float *qproj, const float *rel_table, const sycl::half *kcache, const sycl::half *vcache, float *out,
                    float *scratch) {
  check_shape(shape, T, pos0);
  const int Hq = shape.Hq, Hkv = shape.Hkv, ring = shape.ring, rel = shape.rel, window = shape.window;
  const bool global = shape.global;
  const int ldq = shape.q_cols();
  const int off_gate = Hq * kD + Hq * kR, off_sink = off_gate + Hq * kD;
  const int p0 = static_cast<int>(pos0);
  const int S = split_count(shape, T, p0);
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  float *part = scratch;

  // The pieces. A row with fewer pieces than the launch's largest row leaves its last pieces empty.
  q.parallel_for<I2AttnPartK>(sycl::nd_range<1>(static_cast<size_t>(T) * Hkv * S, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int s = static_cast<int>(gid % S);
    const int g = static_cast<int>((gid / S) % Hkv);
    const int r = static_cast<int>(gid / (static_cast<size_t>(S) * Hkv));
    const int p = p0 + r;
    const int lo = global ? 0 : (p - window + 1 > 0 ? p - window + 1 : 0);
    const int nk = p - lo + 1;
    // The row's own piece count, as a call of this row alone has it: a row's bits do not depend on the call's other
    // rows. S (the call's largest row) is not less; the pieces past the row's count stay empty and merge as zeros.
    const int nr = (nk + kI2AttnSplitKeys - 1) / kI2AttnSplitKeys;
    const int Sr = nr < 1 ? 1 : nr > S ? S : nr;
    const int len = (nk + Sr - 1) / Sr;
    const int t0 = s < Sr ? lo + s * len : p + 1;
    const int t1 = t0 + len < p + 1 ? t0 + len : p + 1;
    const size_t hrow = static_cast<size_t>(r) * Hq + static_cast<size_t>(g) * kG;
    const vd q0 = esimd::block_load<float, kD>(qout + hrow * kD);
    const vd q1 = esimd::block_load<float, kD>(qout + (hrow + 1) * kD);
    const vd q2 = esimd::block_load<float, kD>(qout + (hrow + 2) * kD);
    const vf r0 = esimd::block_load<float, kR>(rout + hrow * kR);
    const vf r1 = esimd::block_load<float, kR>(rout + (hrow + 1) * kR);
    const vf r2 = esimd::block_load<float, kR>(rout + (hrow + 2) * kR);
    const esimd::simd<uint32_t, kR> toff = esimd::simd<uint32_t, kR>(0, 1) * static_cast<uint32_t>(rel * 4);  // bytes between table rows
    esimd::simd<float, 8> mv(kEmpty), lv(0.f);  // lanes 0..2: the running maximum and denominator of the three heads
    vd acc0(0.f), acc1(0.f), acc2(0.f);
    for (int t = t0; t < t1; ++t) {
      const size_t cell = static_cast<size_t>(global ? t : t % ring);
      const size_t at = (cell * Hkv + g) * kD;
      const vd kf = esimd::simd<half, kD>(esimd::block_load<half, kD>(kcache + at));
      esimd::simd<float, 8> sv(kEmpty);
      sv[0] = esimd::reduce<float>(q0 * kf, std::plus<>()) * scale;
      sv[1] = esimd::reduce<float>(q1 * kf, std::plus<>()) * scale;
      sv[2] = esimd::reduce<float>(q2 * kf, std::plus<>()) * scale;
      const int dist = p - t;
      if (dist < rel) {
        const vf tv = esimd::gather<float, kR>(rel_table + dist, toff);
        esimd::simd<float, 8> bv(0.f);
        bv[0] = esimd::reduce<float>(r0 * tv, std::plus<>());
        bv[1] = esimd::reduce<float>(r1 * tv, std::plus<>());
        bv[2] = esimd::reduce<float>(r2 * tv, std::plus<>());
        sv += bv;
      }
      const esimd::simd<float, 8> mn = esimd::max(mv, sv);
      const esimd::simd<float, 8> corr = expdev::exp_cw<8>(mv - mn);  // 0 for the first key (the maximum was kEmpty)
      const esimd::simd<float, 8> pe = expdev::exp_cw<8>(sv - mn);
      lv = lv * corr + pe;
      mv = mn;
      const vd vfv = esimd::simd<half, kD>(esimd::block_load<half, kD>(vcache + at));
      const float c0 = corr[0], c1 = corr[1], c2 = corr[2];
      const float e0 = pe[0], e1 = pe[1], e2 = pe[2];
      acc0 = acc0 * c0 + vfv * e0;
      acc1 = acc1 * c1 + vfv * e1;
      acc2 = acc2 * c2 + vfv * e2;
    }
    float *pb = part + (hrow * S + s) * kI2AttnPartFloats;
    const size_t step = static_cast<size_t>(S) * kI2AttnPartFloats;  // floats between the heads' partials of one piece
    pb[0] = mv[0];
    pb[1] = lv[0];
    esimd::block_store<float, kD>(pb + kW, acc0);
    pb[step] = mv[1];
    pb[step + 1] = lv[1];
    esimd::block_store<float, kD>(pb + step + kW, acc1);
    pb[2 * step] = mv[2];
    pb[2 * step + 1] = lv[2];
    esimd::block_store<float, kD>(pb + 2 * step + kW, acc2);
  });

  // The merge with the sink, then the gate.
  return q.parallel_for<I2AttnMergeK>(sycl::nd_range<1>(static_cast<size_t>(T) * Hq, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const size_t r = gid / Hq, h = gid % Hq;
    const float *yq = qproj + r * ldq;
    const float *pb = part + gid * S * kI2AttnPartFloats;
    const float sink = yq[off_sink + h];
    float m = sink;
    for (int s = 0; s < S; ++s) {
      const float ms = pb[static_cast<size_t>(s) * kI2AttnPartFloats];
      m = ms > m ? ms : m;
    }
    float ll = exp1(sink - m);
    vd aa(0.f);
    for (int s = 0; s < S; ++s) {
      const float *ps = pb + static_cast<size_t>(s) * kI2AttnPartFloats;
      const float f = exp1(ps[0] - m);
      ll += ps[1] * f;
      aa += esimd::block_load<float, kD>(ps + kW) * f;
    }
    const float *gate = yq + off_gate + h * kD;
    float *o = out + gid * kD;
    for (int i = 0; i < kD / kW; ++i) {
      const vf a = aa.template select<kW, 1>(i * kW);
      const vf av = esimd::div_ieee(a, vf(ll));
      const vf gt = esimd::block_load<float, kW>(gate + i * kW);
      const vf sg = esimd::div_ieee(vf(1.f), vf(1.f) + expdev::exp_cw<kW>(-gt));
      esimd::block_store<float, kW>(o + i * kW, av * sg);
    }
  });
}

}  // namespace xenithium::kernels
