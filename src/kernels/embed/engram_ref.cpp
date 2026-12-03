#include "xenithium/kernels/embed/engram_ref.hpp"

#include <cmath>
#include <cstddef>

namespace xenithium::kernels {

void engram_ref_add(int H, int S, const float *key, const float *v, const float *gate, double eps, double *x, double *g_out) {
  for (int s = 0; s < S; ++s) {
    const float *k = key + static_cast<size_t>(s) * H;
    double *xs = x + static_cast<size_t>(s) * H;
    double sk = 0, sx = 0;
    for (int i = 0; i < H; ++i) {
      sk += static_cast<double>(k[i]) * k[i];
      sx += xs[i] * xs[i];
    }
    const double rk = 1.0 / std::sqrt(sk / H + eps), rx = 1.0 / std::sqrt(sx / H + eps);
    double d = 0;
    for (int i = 0; i < H; ++i) d += xs[i] * rx * (k[i] * rk) * gate[static_cast<size_t>(s) * H + i];
    d /= std::sqrt(static_cast<double>(H));
    const double g = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::fmax(std::fabs(d), 1e-6)), d)));
    if (g_out) g_out[s] = g;
    for (int i = 0; i < H; ++i) xs[i] += v[i] * g;
  }
}

}  // namespace xenithium::kernels
