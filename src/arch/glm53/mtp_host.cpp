// Xenithium · glm53 MTP drafter, host part: the expert repack (Q2_K / Q3_K / Q4_K -> IQ4_XS / Q6_K) and the fp32
// reference of one draft pass. Semantics and the sidecar format: xenithium/arch/glm53/mtp_drafter.hpp.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#include "xenithium/arch/glm53/mtp_drafter.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

namespace {

float half_to_float(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

// The smallest positive fp16 >= f (f > 0, below the fp16 maximum).
uint16_t half_at_least(float f) {
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  if (half_to_float(bits) < f) ++bits;
  return bits ? bits : 1;
}

// ---- Q6_K ------------------------------------------------------------------------------------------------------------
// Sub-block j (16 weights) is exact with block scale d: its int8 scale and codes, such that (d x scale) x code == v in
// fp32 (the decoder's order). The candidates come from the largest weight as code +-1 .. +-32.
bool q6k_exact_sub(const float *v, float d, int8_t *scale, int8_t *code) {
  int big = 0;
  for (int i = 1; i < 16; ++i)
    if (std::fabs(v[i]) > std::fabs(v[big])) big = i;
  if (v[big] == 0.f) {
    *scale = 0;
    std::memset(code, 0, 16);
    return true;
  }
  if (d == 0.f) return false;
  for (int c = 1; c <= 32; ++c) {
    for (const int sign : {1, -1}) {
      const float s = std::nearbyint(v[big] / (d * static_cast<float>(sign * c)));
      if (s == 0.f || s < -128.f || s > 127.f) continue;
      const float step = d * s;
      bool ok = true;
      for (int i = 0; i < 16 && ok; ++i) {
        const float q = std::nearbyint(v[i] / step);
        ok = q >= -32.f && q <= 31.f && step * q == v[i];
        code[i] = static_cast<int8_t>(q);
      }
      if (ok) {
        *scale = static_cast<int8_t>(s);
        return true;
      }
    }
  }
  return false;
}

void q6k_lossy(const float *v, uint16_t *d_bits, int8_t *scale, int8_t *code) {
  float pos[16], neg[16], gmax = 0;
  for (int j = 0; j < 16; ++j) {
    pos[j] = neg[j] = 0;
    for (int i = 0; i < 16; ++i) {
      pos[j] = std::max(pos[j], v[j * 16 + i]);
      neg[j] = std::max(neg[j], -v[j * 16 + i]);
    }
    gmax = std::max(gmax, std::max(pos[j] / 31.f, neg[j] / 32.f));
  }
  std::memset(code, 0, 256);
  std::memset(scale, 0, 16);
  *d_bits = 0;
  if (!(gmax > 0.f)) return;
  *d_bits = half_at_least(gmax / 127.f);
  const float d = half_to_float(*d_bits);
  for (int j = 0; j < 16; ++j) {
    if (pos[j] == 0.f && neg[j] == 0.f) continue;
    int lo = 1;  // the smallest scale whose codes reach the sub-block's extremes
    while (lo < 127 && (d * static_cast<float>(lo) * 31.f < pos[j] || d * static_cast<float>(lo) * 32.f < neg[j])) ++lo;
    double best = -1;
    for (int s = lo; s <= std::min(127, lo + 7); ++s) {
      const float step = d * static_cast<float>(s);
      int8_t c[16];
      double err = 0;
      for (int i = 0; i < 16; ++i) {
        const float q = std::clamp(std::nearbyint(v[j * 16 + i] / step), -32.f, 31.f);
        c[i] = static_cast<int8_t>(q);
        const double e = static_cast<double>(step * q) - v[j * 16 + i];
        err += e * e;
      }
      if (best < 0 || err < best) {
        best = err;
        scale[j] = static_cast<int8_t>(s);
        std::memcpy(code + j * 16, c, 16);
      }
    }
  }
}

// ---- IQ4_XS ----------------------------------------------------------------------------------------------------------
constexpr int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// The code whose value is nearest to t.
int iq4_nearest(float t) {
  int lo = 0, hi = 15;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (t < static_cast<float>(kIq4nl[mid])) hi = mid;
    else lo = mid;
  }
  return t - static_cast<float>(kIq4nl[lo]) <= static_cast<float>(kIq4nl[hi]) - t ? lo : hi;
}

// Codes of 32 weights at scale dl, and their squared error.
double iq4_assign(const float *v, float dl, uint8_t *idx) {
  double err = 0;
  const float inv = dl != 0.f ? 1.f / dl : 0.f;
  for (int i = 0; i < 32; ++i) {
    idx[i] = static_cast<uint8_t>(dl != 0.f ? iq4_nearest(v[i] * inv) : 8);
    const double e = static_cast<double>(dl * static_cast<float>(kIq4nl[idx[i]])) - v[i];
    err += e * e;
  }
  return err;
}

}  // namespace

void mtp_q6k_encode(const float *v, uint16_t d_hint, uint8_t *out) {
  int8_t scale[16], code[256];
  uint16_t d_bits = d_hint;
  bool exact = d_hint != 0;
  for (int j = 0; j < 16 && exact; ++j) exact = q6k_exact_sub(v + j * 16, half_to_float(d_hint), &scale[j], code + j * 16);
  if (!exact) q6k_lossy(v, &d_bits, scale, code);
  std::memset(out, 0, 210);
  for (int i = 0; i < 256; ++i) {
    const int q = code[i] + 32, half = i / 128, quarter = i % 128 / 32, l = i % 32;
    out[half * 64 + l + (quarter & 1 ? 32 : 0)] |= static_cast<uint8_t>((q & 15) << (quarter >= 2 ? 4 : 0));
    out[128 + half * 32 + l] |= static_cast<uint8_t>((q >> 4) << (2 * quarter));
  }
  std::memcpy(out + 192, scale, 16);
  std::memcpy(out + 208, &d_bits, 2);
}

void mtp_iq4xs_encode(const float *v, uint8_t *out) {
  // each sub-block's best real scale: candidates put the largest |weight| at code magnitude 92 .. 136, both signs;
  // the scale of a candidate's codes is the least-squares one
  float r[8];
  float rmax = 0;
  bool rmax_neg = false;
  for (int b = 0; b < 8; ++b) {
    const float *s = v + b * 32;
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(s[i]));
    r[b] = 0;
    if (amax == 0.f) continue;
    double best = -1;
    for (const float sign : {1.f, -1.f})
      for (int m = 92; m <= 136; m += 4) {
        const float inv = sign * static_cast<float>(m) / amax;
        double qx = 0, q2 = 0;
        for (int i = 0; i < 32; ++i) {
          const double c = kIq4nl[iq4_nearest(s[i] * inv)];
          qx += s[i] * c, q2 += c * c;
        }
        if (q2 > 0 && qx * qx / q2 > best) best = qx * qx / q2, r[b] = static_cast<float>(qx / q2);
      }
    if (std::fabs(r[b]) > rmax) rmax = std::fabs(r[b]), rmax_neg = r[b] < 0;
  }
  std::memset(out, 0, 136);
  if (rmax == 0.f) {  // all zero: d = 0, any codes
    std::memset(out + 8, 0x88, 128);
    return;
  }
  const uint16_t d_bits = half_at_least(rmax / (rmax_neg ? 32.f : 31.f));
  const float d = half_to_float(d_bits);
  uint16_t scales_h = 0;
  for (int b = 0; b < 8; ++b) {
    const float *s = v + b * 32;
    const int l0 = static_cast<int>(std::nearbyint(r[b] / d));
    double best = -1;
    int ls = 32;
    uint8_t idx[32], cand[32];
    for (int l = std::max(-32, l0 - 1); l <= std::min(31, l0 + 1); ++l) {
      const double err = iq4_assign(s, d * static_cast<float>(l), cand);
      if (best < 0 || err < best) best = err, ls = l + 32, std::memcpy(idx, cand, 32);
    }
    scales_h |= static_cast<uint16_t>((ls >> 4) << (2 * b));
    out[4 + b / 2] |= static_cast<uint8_t>((ls & 15) << (4 * (b % 2)));
    for (int i = 0; i < 16; ++i) out[8 + b * 16 + i] = static_cast<uint8_t>(idx[i] | (idx[i + 16] << 4));
  }
  std::memcpy(out, &d_bits, 2);
  std::memcpy(out + 2, &scales_h, 2);
}

void mtp_repack_row(model::GgmlType src, const uint8_t *row, int n, k::IqType dst, uint8_t *out, MtpRepackStats *st) {
  using model::GgmlType;
  if (src != GgmlType::q2_k && src != GgmlType::q3_k && src != GgmlType::q4_k)
    throw std::invalid_argument(std::string("mtp_repack_row: source type ") + model::ggml_type_name(src) + " (q2_k, q3_k, q4_k)");
  if (dst != k::IqType::iq4_xs && dst != k::IqType::q6_k) throw std::invalid_argument("mtp_repack_row: target type (iq4_xs, q6_k)");
  if (n <= 0 || n % 256) throw std::invalid_argument("mtp_repack_row: n % 256");
  const int sb = model::ggml_block_bytes(src), db = k::iq_block_bytes(dst);
  float v[256], back[256];
  for (int b = 0; b < n / 256; ++b, row += sb, out += db) {
    model::gguf_dequant_row(src, row, v, 256);
    if (dst == k::IqType::q6_k) {
      uint16_t hint = 0;
      if (src == GgmlType::q3_k) std::memcpy(&hint, row + 108, 2);  // block_q3_K's d: the same grid
      mtp_q6k_encode(v, hint, out);
    } else {
      mtp_iq4xs_encode(v, out);
    }
    if (!st) continue;
    k::iq_dequant_row(dst, out, back, 256);
    for (int i = 0; i < 256; ++i) {
      if (!std::isfinite(back[i])) {
        ++st->bad;
        continue;
      }
      const double e = static_cast<double>(back[i]) - v[i];
      st->err2 += e * e, st->val2 += static_cast<double>(v[i]) * v[i];
      st->max_abs = std::max(st->max_abs, std::fabs(e));
      st->max_val = std::max<double>(st->max_val, std::fabs(v[i]));
    }
    st->n += 256;
  }
}

// ---- the reference pass ------------------------------------------------------------------------------------------------
namespace {

void rmsnorm(const float *x, const float *w, int n, float eps, float *out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double inv = 1.0 / std::sqrt(ss / n + static_cast<double>(eps));
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(x[i] * inv * w[i]);
}

double dot(const float *a, const float *b, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
  return s;
}

// h = silu(min(g, c)) x clamp(u, -c, c); c = 0: no clamp.
float swiglu(double g, double u, float c) {
  if (c > 0) g = std::min<double>(g, c), u = std::clamp<double>(u, -c, c);
  return static_cast<float>(g / (1.0 + std::exp(-g)) * u);
}

void moe_ref(const MtpRefWeights &w, const float *x, float *y) {
  const int H = w.hidden, E = w.experts, I = w.inter, S = w.shared_inter;
  std::vector<double> acc(static_cast<size_t>(H), 0.0);
  std::vector<float> p(static_cast<size_t>(E)), key(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    p[static_cast<size_t>(e)] = static_cast<float>(1.0 / (1.0 + std::exp(-dot(w.router + static_cast<size_t>(e) * H, x, H))));
    key[static_cast<size_t>(e)] = p[static_cast<size_t>(e)] + (w.route_bias ? w.route_bias[e] : 0.f);
  }
  std::vector<int> id(static_cast<size_t>(E));
  std::iota(id.begin(), id.end(), 0);
  std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return key[static_cast<size_t>(a)] > key[static_cast<size_t>(b)]; });
  float sum = 0;
  for (int t = 0; t < w.topk; ++t) sum += p[static_cast<size_t>(id[static_cast<size_t>(t)])];
  const size_t gu_row = static_cast<size_t>(H) / 256 * k::iq_block_bytes(w.gu), dn_row = static_cast<size_t>(I) / 256 * k::iq_block_bytes(w.dn);
  std::vector<float> wr(static_cast<size_t>(std::max(H, I))), h(static_cast<size_t>(std::max(I, S)));
  for (int t = 0; t < w.topk; ++t) {
    const size_t e = static_cast<size_t>(id[static_cast<size_t>(t)]);
    const float weight = p[e] / std::max(sum, w.route_floor) * w.route_scale;
    for (int j = 0; j < I; ++j) {
      k::iq_dequant_row(w.gu, w.gate + (e * I + j) * gu_row, wr.data(), H);
      const double g = dot(wr.data(), x, H);
      k::iq_dequant_row(w.gu, w.up + (e * I + j) * gu_row, wr.data(), H);
      h[static_cast<size_t>(j)] = swiglu(g, dot(wr.data(), x, H), w.act_clamp);
    }
    for (int n = 0; n < H; ++n) {
      k::iq_dequant_row(w.dn, w.down + (e * H + n) * dn_row, wr.data(), I);
      acc[static_cast<size_t>(n)] += weight * dot(wr.data(), h.data(), I);
    }
  }
  for (int j = 0; j < S; ++j)
    h[static_cast<size_t>(j)] = swiglu(dot(w.sh_gate + static_cast<size_t>(j) * H, x, H), dot(w.sh_up + static_cast<size_t>(j) * H, x, H), w.act_clamp);
  for (int n = 0; n < H; ++n) y[n] = static_cast<float>(acc[static_cast<size_t>(n)] + dot(w.sh_down + static_cast<size_t>(n) * S, h.data(), S));
}

}  // namespace

void mtp_ref_step(const MtpRefWeights &w, const float *embed, const float *hidden, MtpRefState &st, float *x_out, float *head_in) {
  const int H = w.hidden;
  const size_t Hs = static_cast<size_t>(H);
  std::vector<float> eh(2 * Hs), x(Hs), xn(Hs), y(Hs);
  rmsnorm(embed, w.enorm, H, w.eps, eh.data());
  rmsnorm(hidden, w.hnorm, H, w.eps, eh.data() + H);
  for (int n = 0; n < H; ++n) x[static_cast<size_t>(n)] = static_cast<float>(dot(w.eh_proj + static_cast<size_t>(n) * 2 * H, eh.data(), 2 * H));
  rmsnorm(x.data(), w.attn_norm, H, w.eps, xn.data());
  k::mla_ref_step(w.mla, xn.data(), st.mla, y.data());
  for (size_t i = 0; i < Hs; ++i) x[i] += y[i];
  rmsnorm(x.data(), w.ffn_norm, H, w.eps, xn.data());
  moe_ref(w, xn.data(), y.data());
  for (size_t i = 0; i < Hs; ++i) x_out[i] = x[i] + y[i];
  rmsnorm(x_out, w.head_norm, H, w.eps, head_in);
}

void mtp_ref_rollback(MtpRefState &st, int pos) {
  if (pos < 0 || pos > st.mla.n) throw std::invalid_argument("mtp_ref_rollback: pos outside [0, position]");
  st.mla.lat.resize(static_cast<size_t>(pos) * k::kMlaLat);
  st.mla.key.resize(static_cast<size_t>(pos) * k::kMlaIdxDim);
  st.mla.gate.resize(static_cast<size_t>(pos) * k::kMlaIdxDim);
  st.mla.pooled.resize(static_cast<size_t>(pos / k::kMlaPool) * k::kMlaIdxDim);
  st.mla.n = pos;
}

}  // namespace xenithium::arch::glm53
