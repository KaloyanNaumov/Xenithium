// Host gate for the KDA reference (kernels/linear_attention/kda_ref.hpp) on real GLM-5.3-Flash layers.
// Weights: the KDA tensors of layer L dequantised to fp32 (kda_dump.py; $XEN_KDA_DATA/L<L>/<gguf name>.f32, [out][in]). Checks, each skipped when its files are absent:
// - numpy: the reference against an independent float64 numpy reading of the llama.cpp code ($XEN_KDA_DATA/L<L>/ref_s1:
//   x, out and intermediates for 32 tokens from a zero state; seed 3 has a 30 times larger x). Both are fp64 math:
//   relative L2 error <= 1e-5.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/kernels/linear_attention/kda_ref.hpp"

namespace {
namespace k = xenithium::kernels;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string data_dir() {
  const char *e = std::getenv("XEN_KDA_DATA");
  return e && *e ? e : "/srv/storage4b/coordinator-data/xen-glm-950c8047/data";
}
bool exists(const std::string &p) { return std::ifstream(p).good(); }
std::vector<float> read_f32(const std::string &p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  std::vector<float> v(n);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 4));
  if (!f || f.peek() != EOF) throw std::runtime_error("read_f32: " + p + " does not hold " + std::to_string(n) + " floats");
  return v;
}
void append(std::vector<float> &dst, const std::vector<float> &src) { dst.insert(dst.end(), src.begin(), src.end()); }

// The whole layer (cards = 1) from the fp32 dump.
k::KdaRefWeights load_layer(const k::KdaShape &s, const std::string &dir, int layer) {
  const size_t H = s.hidden, W = s.width(), R = s.rank;
  const std::string pre = dir + "/blk." + std::to_string(layer) + ".";
  auto t = [&](const char *name, size_t n) { return read_f32(pre + name + ".f32", n); };
  k::KdaRefWeights w;
  append(w.qkv, t("attn_q.weight", W * H));
  append(w.qkv, t("attn_k.weight", W * H));
  append(w.qkv, t("attn_v.weight", W * H));
  append(w.lr, t("ssm_f_a.weight", R * H));
  append(w.lr, t("ssm_g_a.weight", R * H));
  append(w.lr, t("ssm_beta.weight", s.hc() * H));
  w.fb = t("ssm_f_b.weight", W * R);
  w.gb = t("ssm_g_b.weight", W * R);
  w.out = t("attn_output.weight", H * W);
  append(w.conv, t("ssm_conv1d_q.weight", W * s.taps));
  append(w.conv, t("ssm_conv1d_k.weight", W * s.taps));
  append(w.conv, t("ssm_conv1d_v.weight", W * s.taps));
  w.a = t("ssm_a", s.hc());
  w.dt_bias = t("ssm_dt.bias", W);
  w.norm = t("ssm_norm.weight", s.dim);
  return w;
}

struct RelErr {
  double d2 = 0, r2 = 0;
  void add(const float *dev, const float *ref, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      d2 += (static_cast<double>(dev[i]) - ref[i]) * (static_cast<double>(dev[i]) - ref[i]);
      r2 += static_cast<double>(ref[i]) * ref[i];
    }
  }
  double value() const { return std::sqrt(d2 / (r2 > 0 ? r2 : 1)); }
};

// The reference through T tokens from a zero state; o, y, out per token.
struct Run {
  std::vector<float> o, y, out;
};
Run run_ref(const k::KdaShape &s, const k::KdaRefWeights &w, const std::vector<float> &x, int T) {
  const int H = s.hidden, W = s.width();
  Run r;
  r.o.resize(static_cast<size_t>(T) * W);
  r.y.resize(static_cast<size_t>(T) * W);
  r.out.resize(static_cast<size_t>(T) * H);
  k::KdaRefState st;
  st.reset(s);
  std::vector<float> qkv(s.qkv_n()), lr(2 * s.rank + s.hc());
  std::vector<double> part(H);
  for (int t = 0; t < T; ++t) {
    k::kda_ref_proj(s, w, &x[static_cast<size_t>(t) * H], qkv.data(), lr.data());
    k::kda_ref_core(s, w, st, qkv.data(), lr.data(), &r.o[static_cast<size_t>(t) * W], &r.y[static_cast<size_t>(t) * W], false);
    k::kda_ref_out(s, w, &r.y[static_cast<size_t>(t) * W], part.data());
    for (int n = 0; n < H; ++n) r.out[static_cast<size_t>(t) * H + n] = static_cast<float>(part[n]);
  }
  return r;
}

void test_numpy(const k::KdaShape &s, int layer, int seed) {
  const std::string dir = data_dir() + "/L" + std::to_string(layer), ref = dir + "/ref_s" + std::to_string(seed);
  if (!exists(dir + "/blk." + std::to_string(layer) + ".attn_q.weight.f32") || !exists(ref + "/x.f32")) {
    std::printf("[SKIP] numpy check of layer %d: no files in %s\n", layer, ref.c_str());
    return;
  }
  constexpr int T = 32;
  const int H = s.hidden, W = s.width();
  const auto w = load_layer(s, dir, layer);
  const auto x = read_f32(ref + "/x.f32", static_cast<size_t>(T) * H);
  const Run r = run_ref(s, w, x, T);
  RelErr eo, ey, eout;
  eo.add(r.o.data(), read_f32(ref + "/o.f32", static_cast<size_t>(T) * W).data(), static_cast<size_t>(T) * W);
  ey.add(r.y.data(), read_f32(ref + "/gated.f32", static_cast<size_t>(T) * W).data(), static_cast<size_t>(T) * W);
  eout.add(r.out.data(), read_f32(ref + "/out.f32", static_cast<size_t>(T) * H).data(), static_cast<size_t>(T) * H);
  char what[256];
  std::snprintf(what, sizeof what, "layer %d seed %d, 32 tokens vs numpy: relative L2 error o %.2e, y %.2e, out %.2e (bound 1e-5)", layer, seed, eo.value(),
                ey.value(), eout.value());
  expect(eo.value() <= 1e-5 && ey.value() <= 1e-5 && eout.value() <= 1e-5, what);
}

}  // namespace

int main() {
  const k::KdaShape s{4096, 64, 128, 4, 128, -5.0f, 1, 0};
  // seed 3: x 30 times larger, so the output norm's sum and the saturated decay / beta ends count
  for (int layer : {0, 1, 2}) test_numpy(s, layer, 1);
  test_numpy(s, 0, 2);
  test_numpy(s, 0, 3);
  std::printf("%s\n", g_failures ? "FAILED" : "ALL PASS");
  return g_failures ? 1 : 0;
}
