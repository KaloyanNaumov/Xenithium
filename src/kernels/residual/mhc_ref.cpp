#include "xenithium/kernels/residual/mhc_ref.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace xenithium::kernels {
namespace {

double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// c[d + 4 s] (llama.cpp's layout) -> comb, ggml_compute_forward_dsv4_hc_comb's order of operations in fp64.
void sinkhorn(double *c, int iters, double eps) {
  constexpr int S = kMhcStreams;
  auto norm_d = [&] {  // for each d: divide by eps + sum over s
    for (int d = 0; d < S; ++d) {
      double sum = eps;
      for (int s = 0; s < S; ++s) sum += c[d + S * s];
      for (int s = 0; s < S; ++s) c[d + S * s] /= sum;
    }
  };
  auto norm_s = [&] {  // for each s: divide by eps + sum over d
    for (int s = 0; s < S; ++s) {
      double sum = eps;
      for (int d = 0; d < S; ++d) sum += c[d + S * s];
      for (int d = 0; d < S; ++d) c[d + S * s] /= sum;
    }
  };
  for (int s = 0; s < S; ++s) {
    double mx = -INFINITY, sum = 0;
    for (int d = 0; d < S; ++d) mx = std::max(mx, c[d + S * s]);
    for (int d = 0; d < S; ++d) sum += (c[d + S * s] = std::exp(c[d + S * s] - mx));
    for (int d = 0; d < S; ++d) c[d + S * s] = c[d + S * s] / sum + eps;
  }
  norm_d();
  for (int i = 1; i < iters; ++i) {
    norm_s();
    norm_d();
  }
}

}  // namespace

void mhc_pre_ref(const MhcShape &sh, int rows, const float *res, const float *fn, const float *base, const float *scale, const float *norm_w,
                 float *x, MhcMix *mix, float *mixes) {
  if (sh.streams != kMhcStreams) throw std::invalid_argument("mhc_pre_ref: 4 streams only");
  constexpr int S = kMhcStreams;
  const int H = sh.hidden, K = sh.width();
  for (int r = 0; r < rows; ++r) {
    const float *flat = res + static_cast<size_t>(r) * K;
    double ss = 0;
    for (int k = 0; k < K; ++k) ss += static_cast<double>(flat[k]) * flat[k];
    const double rinv = 1.0 / std::sqrt(ss / K + sh.norm_eps);
    double m[kMhcMixes];
    for (int j = 0; j < kMhcMixes; ++j) {
      double dot = 0;
      const float *w = fn + static_cast<size_t>(j) * K;
      for (int k = 0; k < K; ++k) dot += static_cast<double>(w[k]) * flat[k];
      m[j] = dot * rinv;
      if (mixes) mixes[static_cast<size_t>(r) * kMhcMixes + j] = static_cast<float>(m[j]);
    }
    double pre[S];
    for (int s = 0; s < S; ++s) {
      pre[s] = sigmoid(m[s] * scale[0] + base[s]) + sh.eps;
      mix[r].post[s] = static_cast<float>(2.0 * sigmoid(m[S + s] * scale[1] + base[S + s]));
    }
    double c[S * S];
    for (int i = 0; i < S * S; ++i) c[i] = m[2 * S + i] * scale[2] + base[2 * S + i];
    sinkhorn(c, sh.sinkhorn, sh.eps);
    for (int d = 0; d < S; ++d)
      for (int s = 0; s < S; ++s) mix[r].comb[d * S + s] = static_cast<float>(c[d + S * s]);

    std::vector<double> xs(H);
    double xss = 0;
    for (int h = 0; h < H; ++h) {
      double v = 0;
      for (int s = 0; s < S; ++s) v += pre[s] * flat[static_cast<size_t>(s) * H + h];
      xs[h] = v;
      xss += v * v;
    }
    const double xr = 1.0 / std::sqrt(xss / H + sh.norm_eps);
    float *out = x + static_cast<size_t>(r) * H;
    for (int h = 0; h < H; ++h) out[h] = static_cast<float>(norm_w ? xs[h] * xr * norm_w[h] : xs[h]);
  }
}

void mhc_post_ref(const MhcShape &sh, int rows, float *res, const float *block, const MhcMix *mix) {
  constexpr int S = kMhcStreams;
  const int H = sh.hidden;
  for (int r = 0; r < rows; ++r) {
    float *st = res + static_cast<size_t>(r) * S * H;
    const float *b = block + static_cast<size_t>(r) * H;
    for (int h = 0; h < H; ++h) {
      double src[S], dst[S];
      for (int s = 0; s < S; ++s) src[s] = st[static_cast<size_t>(s) * H + h];
      for (int d = 0; d < S; ++d) {
        double v = static_cast<double>(b[h]) * mix[r].post[d];
        for (int s = 0; s < S; ++s) v += static_cast<double>(mix[r].comb[d * S + s]) * src[s];
        dst[d] = v;
      }
      for (int d = 0; d < S; ++d) st[static_cast<size_t>(d) * H + h] = static_cast<float>(dst[d]);
    }
  }
}

}  // namespace xenithium::kernels
