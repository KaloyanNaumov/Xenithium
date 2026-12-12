// Xenithium · Inkling 2 attention kernels (attention/inkling2.hpp): ESIMD, 128 GRF.
//
// Decode/verify uses one work-group per (row, query head) for the short convolution, cache update and relative attention.
// Prefill uses the same cache epilogue, then 8-query x 16-key XMX tiles and a sink/gate merge over the key ranges.
#include "xenithium/kernels/inkling2_trace.hpp"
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

// Apply the four causal taps, clip K or normalize V, and round the cache entry once.
inline esimd::simd<half, kD> prepare_kv(bool value, bool global, int r, int p, int g, int kvw, int ldkv, const float *yall,
                                       const float *taps, float *hist, bool store_here) SYCL_ESIMD_FUNCTION {
  const int off_taps = kvw;
  const float inv_k = global ? 1.f / 3.f : 0.44721359549995794f;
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
  if (!value) {
    f = clip_factor(s, kI2QkClip);
  } else {
    const esimd::simd<float, 1> m(s * (1.f / kD) + kI2RmsEps);
    f = esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(m))[0];
  }
  const vd scaled = val * f;
  return esimd::simd<half, kD>(scaled);
}

inline float query_temperature(bool global, int p) SYCL_ESIMD_FUNCTION {
  if (global && p + 1 > 8192) {
    const esimd::simd<float, 1> ratio(static_cast<float>(p + 1) * (1.f / 8192.f));
    return 1.f + 0.1f * esimd::log(ratio)[0];
  }
  return 1.f;
}

template <int N>
inline esimd::simd<float, N> prepare_query(const float *src, const float *weight, float limit, float tau) SYCL_ESIMD_FUNCTION {
  const auto v = esimd::block_load<float, N>(src) * esimd::block_load<float, N>(weight);
  return v * (clip_factor(esimd::reduce<float>(v * v, std::plus<>()), limit) * tau);
}

class I2AttnDecodeK;
class I2AttnPrefillK;

// Eight items cover the 128 dimensions. The group streams a key range for eight query rows.
// SLM exchanges one 8 x 16 tile of scores between the QK dot and the online softmax.
void prefill_parts(sycl::queue &q, const I2AttnShape &shape, int T, int p0, int splits, const float *queries,
                   const float *relative, const float *table, const half *keys, const half *values, float *parts) {
  constexpr int rows = 8, width = 16, items = kD / width;
  constexpr int tile_values = rows * width;
  constexpr int prob_at = items * tile_values, correction_at = prob_at + tile_values;
  const int hq = shape.Hq, hkv = shape.Hkv, ring = shape.ring, window = shape.window, rel = shape.rel;
  const int *device_pos = shape.device_pos;
  const bool global = shape.global;
  const size_t groups = static_cast<size_t>((T + rows - 1) / rows) * hq * splits;
  i2_trace_queue(q, "I2AttnPrefillK").parallel_for<I2AttnPrefillK>(sycl::nd_range<1>(groups * items, items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<(correction_at + rows) * sizeof(float)>();
    const int group = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const int split = group % splits, h = (group / splits) % hq, kvh = h / kG;
    const int r0 = group / (hq * splits) * rows, live = T - r0 < rows ? T - r0 : rows;
    const int pos = (device_pos ? *device_pos : p0) + r0;
    const int lo = !global && pos + 1 > window ? pos + 1 - window : 0, end = pos + live;
    const int ntiles = (end - lo + width - 1) / width;
    const int begin_tile = ntiles * split / splits, end_tile = ntiles * (split + 1) / splits;
    const size_t head0 = static_cast<size_t>(r0) * hq + h;
    const int own = i < live ? i : live - 1;
    const vf relq = esimd::block_load<float, width>(relative + (head0 + own * hq) * kR);
    esimd::simd<float, tile_values> qv;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      const size_t at = (head0 + (r < live ? r : live - 1) * hq) * kD + i * width;
      qv.template select<width, 1>(r * width) = esimd::block_load<float, width>(queries + at);
    }
    const esimd::simd<half, tile_values> qa(qv), qlo(qv - esimd::simd<float, tile_values>(qa));
    esimd::simd<float, tile_values> out(0.f);
    float maximum = kEmpty, denom = 0.f;
    for (int tile = begin_tile; tile < end_tile; ++tile) {
      const int t0 = lo + tile * width;
      esimd::simd<uint32_t, tile_values> kb;
      esimd::simd<half, width * width> vb;
#pragma unroll
      for (int j = 0; j < width; ++j) {
        const int t = t0 + j < end ? t0 + j : end - 1;
        const size_t cell = static_cast<size_t>(global ? t : t % ring);
        const size_t off = (cell * hkv + kvh) * kD + i * width;
        auto k = esimd::block_load<half, width>(keys + off);
        kb.template select<8, width>(j) = k.template bit_cast_view<uint32_t>();
        vb.template select<width, 2>((j / 2) * 32 + j % 2) = esimd::block_load<half, width>(values + off);
      }
      const esimd::simd<half, 256> bk = kb.template bit_cast_view<half>();
      esimd::simd<float, tile_values> dot(0.f);
      dot = esimd::xmx::dpas<8, rows, float, float, half, half>(dot, bk, qa);
      dot = esimd::xmx::dpas<8, rows, float, float, half, half>(dot, bk, qlo);
      esimd::slm_block_store<float, tile_values>(i * tile_values * sizeof(float), dot);
      esimd::barrier();
      vf score(0.f);
#pragma unroll
      for (int d = 0; d < items; ++d) score += esimd::slm_block_load<float, width>((d * tile_values + i * width) * sizeof(float));
      score *= 0.08838834764831845f;
      const esimd::simd<int32_t, width> dist(pos + own - t0, -1);
      if (dist[0] >= 0 && dist[width - 1] < rel) {
        const esimd::simd<uint32_t, width> offsets = esimd::max(esimd::min(dist, rel - 1), 0) * sizeof(float);
        vf bias(0.f);
#pragma unroll
        for (int d = 0; d < kR; ++d) bias += esimd::gather<float, width>(table + d * rel, offsets) * static_cast<float>(relq[d]);
        bias.merge(vf(0.f), dist >= rel);
        score += bias;
      }
      auto mask = dist < 0;
      if (!global) mask |= dist >= window;
      score.merge(vf(kEmpty), mask);
      const float tile_max = esimd::hmax<float>(score);
      const float next_max = maximum > tile_max ? maximum : tile_max;
      const float correction = exp1(maximum - next_max);
      vf weights = expdev::exp_cw<width>(score - next_max);
      weights.merge(vf(0.f), mask);
      maximum = next_max;
      denom = denom * correction + esimd::reduce<float>(weights, std::plus<>());
      esimd::slm_scalar_store<float>((correction_at + i) * sizeof(float), correction);
      esimd::slm_block_store<float, width>((prob_at + i * width) * sizeof(float), weights);
      esimd::barrier();
      const auto corrections = esimd::slm_block_load<float, rows>(correction_at * sizeof(float));
#pragma unroll
      for (int r = 0; r < rows; ++r) out.template select<width, 1>(r * width) *= static_cast<float>(corrections[r]);
      const auto pw = esimd::slm_block_load<float, tile_values>(prob_at * sizeof(float));
      const esimd::simd<half, tile_values> ph(pw), pl(pw - esimd::simd<float, tile_values>(ph));
      out = esimd::xmx::dpas<8, rows, float, float, half, half>(out, vb, ph);
      out = esimd::xmx::dpas<8, rows, float, float, half, half>(out, vb, pl);
      esimd::barrier();
    }
    if (i < live) {
      float *own_part = parts + ((head0 + i * hq) * splits + split) * kI2AttnPartFloats;
      own_part[0] = maximum;
      own_part[1] = denom;
    }
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      if (r >= live) break;
      float *part = parts + ((head0 + r * hq) * splits + split) * kI2AttnPartFloats;
      const vf ov = out.template select<width, 1>(r * width);
      esimd::block_store<float, width>(part + kW + i * width, ov);
    }
  });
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
  const int p0 = static_cast<int>(pos0);
  const int *device_pos = shape.device_pos;
  // The items read ring slots of positions pos0 - 3 .. pos0 - 1 and the rows write slots of pos0 .. pos0 + T - 1: with
  // at most 13 rows the two sets are disjoint and the items store their own raw rows.
  const bool store_here = T <= kI2ConvSlots - (kTaps - 1);
  sycl::event ev = i2_trace_queue(q, "I2AttnPrepK").parallel_for<I2AttnPrepK>(sycl::nd_range<1>(static_cast<size_t>(T) * Hkv * 2, 2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int grp = static_cast<int>(it.get_group(0)), sub = static_cast<int>(it.get_local_id(0));
    const int r = grp / Hkv, g = grp % Hkv;
    const int p = (device_pos ? *device_pos : p0) + r;
    if (sub == 0) {
      const size_t cell = static_cast<size_t>(global ? p : p % ring);
      for (int which = 0; which < 2; ++which) {  // 0: K, 1: V
        const float *yall = which ? vproj : kproj;
        const float *taps = which ? conv_v : conv_k;
        float *hist = which ? hist_v : hist_k;
        half *cache = which ? vcache : kcache;
        const auto kv = prepare_kv(which == 1, global, r, p, g, kvw, ldkv, yall, taps, hist, store_here);
        esimd::block_store<half, kD>(cache + (cell * Hkv + g) * kD, kv);
      }
    } else {
      const float *yq = qproj + static_cast<size_t>(r) * ldq;
      const float tau = query_temperature(global, p);
      for (int k = 0; k < kG; ++k) {
        const size_t h = static_cast<size_t>(g) * kG + k;
        const vd qs = prepare_query<kD>(yq + h * kD, q_clip + h * kD, kI2QkClip, tau);
        esimd::block_store<float, kD>(qout + (static_cast<size_t>(r) * Hq + h) * kD, qs);
        const vf rs = prepare_query<kR>(yq + off_r + h * kR, rel_clip + h * kR, kI2RelClip, tau);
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

// A group owns one query head at one position. The live K/V rows stay in SLM so no group reads a
// cache entry being written by another group. The first query head of each KV head commits its own row.
sycl::event i2_attn_decode(sycl::queue &q, const I2AttnShape &shape, int T, int64_t pos0, const float *qproj,
                          const float *kproj, const float *vproj, const float *q_clip, const float *rel_clip,
                          const float *conv_k, const float *conv_v, float *hist_k, float *hist_v, half *kcache,
                          half *vcache, const float *table, float *out) {
  check_shape(shape, T, pos0);
  need(T <= 8, "fused decode takes at most eight rows");
  constexpr int WG = kI2AttnMaxSplits, max_rows = 8;
  constexpr uint32_t kv_bytes = max_rows * kD * sizeof(half), partial_at = 2 * kv_bytes;
  constexpr uint32_t max_at = partial_at + WG * kD * sizeof(float), denom_at = max_at + WG * sizeof(float);
  const int hq = shape.Hq, hkv = shape.Hkv, ring = shape.ring, window = shape.window, rel = shape.rel;
  const int ldkv = shape.kv_cols(), ldq = shape.q_cols(), p0 = static_cast<int>(pos0);
  const bool global = shape.global;
  const int *device_pos = shape.device_pos;
  return i2_trace_queue(q, "I2AttnDecodeK").parallel_for<I2AttnDecodeK>(sycl::nd_range<1>(static_cast<size_t>(T) * hq * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<denom_at + WG * sizeof(float)>();
    const int group = static_cast<int>(it.get_group(0)), lane = static_cast<int>(it.get_local_id(0));
    const int r = group / hq, h = group % hq, g = h / kG, first = device_pos ? *device_pos : p0, p = first + r;
    const int load_row = lane / 2;
    if (load_row <= r) {
      const bool value = (lane % 2) != 0;
      const bool commit = h % kG == 0 && load_row == r;
      const auto kv = prepare_kv(value, global, load_row, first + load_row, g, hkv * kD, ldkv, value ? vproj : kproj,
                                 value ? conv_v : conv_k, value ? hist_v : hist_k, commit);
      esimd::slm_block_store<half, kD>((value ? kv_bytes : 0) + load_row * kD * sizeof(half), kv);
      if (commit) {
        const size_t cell = static_cast<size_t>(global ? p : p % ring);
        esimd::block_store<half, kD>((value ? vcache : kcache) + (cell * hkv + g) * kD, kv);
      }
    }
    const float *query_row = qproj + static_cast<size_t>(r) * ldq;
    const auto keys = i2_attn_split(p + 1, window, global, kI2DecodePieceKeys);
    esimd::barrier();
    float maximum = kEmpty, denom = 0.f;
    vd sum(0.f);
    if (lane < keys.count) {
      const float tau = query_temperature(global, p);
      const vd query = prepare_query<kD>(query_row + h * kD, q_clip + h * kD, kI2QkClip, tau);
      const vf qr = prepare_query<kR>(query_row + hq * kD + h * kR, rel_clip + h * kR, kI2RelClip, tau);
      const esimd::simd<uint32_t, kR> rel_offsets(0, static_cast<uint32_t>(rel) * sizeof(float));
      const int next = keys.begin(lane + 1);
      for (int t = keys.begin(lane); t < next && t < keys.end; ++t) {
        const size_t cell = static_cast<size_t>(global ? t : t % ring), off = (cell * hkv + g) * kD;
        vd key, value;
        if (t >= first) {
          const uint32_t at = static_cast<uint32_t>((t - first) * kD * sizeof(half));
          key = esimd::slm_block_load<half, kD>(at);
          value = esimd::slm_block_load<half, kD>(kv_bytes + at);
        } else {
          key = esimd::block_load<half, kD>(kcache + off);
          value = esimd::block_load<half, kD>(vcache + off);
        }
        float score = esimd::reduce<float>(query * key, std::plus<>()) * 0.08838834764831845f;
        if (p - t < rel) score += esimd::reduce<float>(qr * esimd::gather<float, kR>(table + (p - t), rel_offsets), std::plus<>());
        const float m = maximum > score ? maximum : score;
        const float corr = exp1(maximum - m), weight = exp1(score - m);
        denom = denom * corr + weight;
        sum = sum * corr + value * weight;
        maximum = m;
      }
    }
    esimd::slm_scalar_store<float>(max_at + lane * sizeof(float), maximum);
    esimd::slm_scalar_store<float>(denom_at + lane * sizeof(float), denom);
    esimd::slm_block_store<float, kD>(partial_at + lane * kD * sizeof(float), sum);
    esimd::barrier();
    if (lane < kD / kW) {
      const int off_gate = hq * (kD + kR), off_sink = off_gate + hq * kD;
      const float sink = query_row[off_sink + h];
      const auto maxima = esimd::slm_block_load<float, WG>(max_at);
      const float max_key = esimd::hmax<float>(maxima);
      const float m = sink > max_key ? sink : max_key;
      auto weights = expdev::exp_cw<WG>(maxima - m);
      const auto denoms = esimd::slm_block_load<float, WG>(denom_at);
      const float den = exp1(sink - m) + esimd::reduce<float>(weights * denoms, std::plus<>());
      vf context(0.f);
      for (int s = 0; s < keys.count; ++s)
        context += esimd::slm_block_load<float, kW>(partial_at + (s * kD + lane * kW) * sizeof(float)) * static_cast<float>(weights[s]);
      const auto gate = esimd::block_load<float, kW>(query_row + off_gate + h * kD + lane * kW);
      const vf sigmoid = esimd::div_ieee(vf(1.f), vf(1.f) + expdev::exp_cw<kW>(-gate));
      esimd::block_store<float, kW>(out + static_cast<size_t>(group) * kD + lane * kW, esimd::div_ieee(context, vf(den)) * sigmoid);
    }
  });
}

size_t i2_attn_scratch_floats(const I2AttnShape &shape, int T) {
  const int splits = i2_attn_split(shape.ring, shape.window, shape.global).count;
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
  const int *device_pos = shape.device_pos;
  const int S = i2_attn_split(device_pos ? ring : p0 + T, window, global).count;
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  float *part = scratch;

  // The pieces. A row with fewer pieces than the launch's largest row leaves its last pieces empty.
  if (T >= 16) prefill_parts(q, shape, T, p0, S, qout, rout, rel_table, kcache, vcache, part);
  else i2_trace_queue(q, "I2AttnPartK").parallel_for<I2AttnPartK>(sycl::nd_range<1>(static_cast<size_t>(T) * Hkv * S, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int s = static_cast<int>(gid % S);
    const int g = static_cast<int>((gid / S) % Hkv);
    const int r = static_cast<int>(gid / (static_cast<size_t>(S) * Hkv));
    const int p = (device_pos ? *device_pos : p0) + r;
    const auto keys = i2_attn_split(p + 1, window, global);
    if (s >= keys.count) return;
    const int t0 = keys.begin(s);
    const int next = keys.begin(s + 1);
    const int t1 = next < keys.end ? next : keys.end;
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
  return i2_trace_queue(q, "I2AttnMergeK").parallel_for<I2AttnMergeK>(sycl::nd_range<1>(static_cast<size_t>(T) * Hq, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const size_t r = gid / Hq, h = gid % Hq;
    const float *yq = qproj + r * ldq;
    const float *pb = part + gid * S * kI2AttnPartFloats;
    const int end = (device_pos ? *device_pos : p0) + static_cast<int>(r) + 1;
    const int Sr = T >= 16 ? S : i2_attn_split(end, window, global).count;
    const float sink = yq[off_sink + h];
    float m = sink;
    for (int s = 0; s < Sr; ++s) {
      const float ms = pb[static_cast<size_t>(s) * kI2AttnPartFloats];
      m = ms > m ? ms : m;
    }
    float ll = exp1(sink - m);
    vd aa(0.f);
    for (int s = 0; s < Sr; ++s) {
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
