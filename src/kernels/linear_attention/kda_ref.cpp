// Xenithium · KDA host reference (host only, precise floating point). The semantics are in kda.hpp.
#include "xenithium/kernels/linear_attention/kda_ref.hpp"

#include <cmath>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {
namespace {
double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
double dot(const float *a, const float *x, int n) {
  double acc = 0;
  for (int k = 0; k < n; ++k) acc += static_cast<double>(a[k]) * x[k];
  return acc;
}
}  // namespace

void KdaRefState::reset(const KdaShape &s) {
  S.assign(kda_S_elems(s), 0.0);
  win.assign(kda_win_elems(s), 0.0);
}

void kda_ref_proj(const KdaShape &s, const KdaRefWeights &w, const float *x, float *qkv, float *lr) {
  const int H = s.hidden;
  for (int n = 0; n < s.qkv_n(); ++n) qkv[n] = static_cast<float>(dot(&w.qkv[static_cast<size_t>(n) * H], x, H));
  for (int n = 0; n < 2 * s.rank + s.hc(); ++n) lr[n] = static_cast<float>(dot(&w.lr[static_cast<size_t>(n) * H], x, H));
}

void kda_ref_core(const KdaShape &s, const KdaRefWeights &w, KdaRefState &st, const float *qkv, const float *lr, float *o, float *y, bool round_y) {
  const int CC = s.qkv_n(), W = s.width(), D = s.dim, R = s.rank, T = s.taps;
  // conv: taps oldest first over the tail and this input, then silu; the tail moves by one
  std::vector<double> c(CC);
  for (int ch = 0; ch < CC; ++ch) {
    const float *wt = &w.conv[static_cast<size_t>(ch) * T];
    double acc = 0;
    for (int j = 0; j < T - 1; ++j) acc += wt[j] * st.win[static_cast<size_t>(j) * CC + ch];
    acc += wt[T - 1] * static_cast<double>(qkv[ch]);
    c[ch] = acc * sigmoid(acc);
    for (int j = 0; j + 1 < T - 1; ++j) st.win[static_cast<size_t>(j) * CC + ch] = st.win[static_cast<size_t>(j + 1) * CC + ch];
    st.win[static_cast<size_t>(T - 2) * CC + ch] = qkv[ch];
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  const float *fa = lr, *ga = lr + R, *bl = lr + 2 * R;
  std::vector<double> qn(D), kn(D), dec(D), ov(D);
  for (int h = 0; h < s.hc(); ++h) {
    const double *q = &c[h * D], *k = &c[W + h * D], *v = &c[2 * W + h * D];
    double sq = 0, sk = 0;
    for (int d = 0; d < D; ++d) {
      sq += q[d] * q[d];
      sk += k[d] * k[d];
    }
    for (int d = 0; d < D; ++d) {
      qn[d] = q[d] / std::sqrt(sq + kKdaL2Eps) * scale;
      kn[d] = k[d] / std::sqrt(sk + kKdaL2Eps);
    }
    for (int i = 0; i < D; ++i) {
      const double g1 = (dot(&w.fb[static_cast<size_t>(h * D + i) * R], fa, R) + w.dt_bias[h * D + i]) * w.a[h];
      dec[i] = std::exp(s.gate_lower_bound * sigmoid(-g1));
    }
    const double beta = sigmoid(bl[h]);
    double *Sh = &st.S[static_cast<size_t>(h) * D * D];
    double ss = 0;
    for (int vi = 0; vi < D; ++vi) {
      double *row = Sh + static_cast<size_t>(vi) * D;
      double kv = 0;
      for (int i = 0; i < D; ++i) {
        row[i] *= dec[i];
        kv += row[i] * kn[i];
      }
      const double d = (v[vi] - kv) * beta;
      double oo = 0;
      for (int i = 0; i < D; ++i) {
        row[i] += d * kn[i];
        oo += row[i] * qn[i];
      }
      ov[vi] = oo;
      o[h * D + vi] = static_cast<float>(oo);
      ss += oo * oo;
    }
    const double rr = 1.0 / std::sqrt(ss / D + kKdaNormEps);
    for (int vi = 0; vi < D; ++vi) {
      const double gate = sigmoid(dot(&w.gb[static_cast<size_t>(h * D + vi) * R], ga, R));
      const double yv = ov[vi] * rr * w.norm[vi] * gate;
      y[h * D + vi] = round_y ? bf16_value(bf16_bits(static_cast<float>(yv))) : static_cast<float>(yv);
    }
  }
}

void kda_ref_out(const KdaShape &s, const KdaRefWeights &w, const float *y, double *part) {
  const int W = s.width();
  for (int n = 0; n < s.hidden; ++n) part[n] = dot(&w.out[static_cast<size_t>(n) * W], y, W);
}

}  // namespace xenithium::kernels
