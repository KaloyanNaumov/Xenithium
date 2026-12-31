// Expected values computed independently with Python (f64 math + explicit bf16 round-to-nearest-even).
// This is the host contract for the phase-3 SYCL kernels: norms, weightless q/k norm + query scale,
// NEOX RoPE, the sigmoid attention-output gate and the head softcap.
#include <cmath>
#include <cstdio>
#include <vector>

#include "muse_math_ref.hpp"

namespace {
int fails = 0;
void near(const char *what, std::vector<float> got, std::vector<float> want, float atol = 1e-5f) {
  bool ok = got.size() == want.size();
  if (ok)
    for (size_t i = 0; i < got.size(); ++i)
      if (std::fabs(got[i] - want[i]) > atol) ok = false;
  std::printf("[%s] %-22s got ", ok ? "PASS" : "FAIL", what);
  for (float g : got) std::printf("%.9g ", g);
  std::printf("\n");
  if (!ok) ++fails;
}
}  // namespace

int main() {
  {
    const std::vector<float> x = {3, 4}, w = {2, 2};
    std::vector<float> y(2);
    muse_ref::rms_norm(x, w, y, 0.0f, 1.0f);
    near("norm centered", y, {2.546875f, 3.390625f});
    muse_ref::rms_norm(x, w, y, 0.0f, 0.0f, 0.19611613513818404f);
    near("norm final", y, {0.33203125f, 0.443359375f});
    muse_ref::rms_norm(x, {}, y, 0.0f);
    near("norm weightless", y, {0.84765625f, 1.1328125f});
  }
  {
    std::vector<float> q(256), k(256);
    for (int i = 0; i < 256; ++i) { q[i] = float(i + 1); k[i] = float(256 - i); }
    muse_ref::qk_norm_query_scale(q, k, 1e-6f, 3.87f, 2);
    near("qk q head0", {q[0], q[1], q[127], q[128], q[255]},
         {0.0520019531f, 0.104003906f, 6.65625f, 2.546875f, 5.0625f});
    near("qk k head0", {k[0], k[1], k[127], k[128], k[255]},
         {1.3046875f, 1.3046875f, 0.65625f, 1.71875f, 0.0134277344f});
  }
  {
    std::vector<float> v(256, 1.0f);
    for (int i = 128; i < 256; ++i) v[i] = 2.0f;
    muse_ref::rope_neox(v, 2, 1, 500000.0);
    near("rope neox", {v[0], v[1], v[63], v[64], v[127], v[128], v[131], v[255]},
         {-0.30078125f, -0.0390625f, 1.0f, 1.375f, 1.0f, -0.6015625f, 0.6796875f, 2.0f});
  }
  {
    std::vector<float> a = {1, 2, 3}, g = {-1, 0, 1};
    muse_ref::output_gate(a, g);
    near("output gate", a, {0.26953125f, 1.0f, 2.1875f});
  }
  {
    std::vector<float> l = {100, -100, 0, 10};
    muse_ref::logit_softcap(l, 20.0f, 0.19611613513818404f);
    near("logit softcap", l, {15.0663433f, -15.0663433f, 0.0f, 1.95489966f});
  }
  std::printf("\n%s (%d failure(s))\n", fails ? "FAILED" : "OK", fails);
  return fails ? 1 : 0;
}
