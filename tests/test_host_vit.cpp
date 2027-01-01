// Xenithium · the vision tower on the host CPU (kernels/encoder/vit_host.hpp, arch/common/host_vit.hpp): every op's bits
// equal over the instruction sets and over any split of its work, and a small random tower against the same tower in
// fp64. The served tower against the reference's fp32 rows is a case of tests/test_vision.cpp (it needs the checkpoint).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "xenithium/arch/common/host_vit.hpp"
#include "xenithium/kernels/pack.hpp"

namespace {
namespace k = xenithium::kernels;
namespace m = xenithium::model;
using xenithium::arch::HostVit;
using xenithium::util::Workers;

int g_checks = 0, g_failures = 0;
void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

std::vector<k::VitHostIsa> isas() {
  std::vector<k::VitHostIsa> v{k::VitHostIsa::scalar};
  if (k::vit_host_isa() != k::VitHostIsa::scalar) v.push_back(k::VitHostIsa::avx2);
  if (k::vit_host_isa() == k::VitHostIsa::avx512) v.push_back(k::VitHostIsa::avx512);
  return v;
}

std::mt19937 g_rng(7);
std::vector<float> randoms(size_t n, float sd) {
  std::normal_distribution<float> d(0.f, sd);
  std::vector<float> v(n);
  for (float &x : v) x = d(g_rng);
  return v;
}
std::vector<uint16_t> bf16s(size_t n, float sd) {
  std::vector<uint16_t> v;
  for (const float x : randoms(n, sd)) v.push_back(k::bf16_bits(x));
  return v;
}

// ---- the ops: one result whatever the instruction set and the split ----

void test_ops() {
  const int rows = 101, n = 77, kk = 400;  // a last strip, a last panel and a second inner block, each part full
  const k::VitHostLinear l(n, kk, bf16s(static_cast<size_t>(n) * kk, 0.05f), bf16s(static_cast<size_t>(n), 0.1f));
  const auto a = randoms(static_cast<size_t>(rows) * kk, 1.f), res = randoms(static_cast<size_t>(rows) * n, 1.f);
  const int seq = 101, heads = 2, hd = 20;
  const auto qkv = randoms(static_cast<size_t>(seq) * 3 * heads * hd, 1.5f);
  const auto gamma = randoms(static_cast<size_t>(kk), 1.f), beta = randoms(static_cast<size_t>(kk), 1.f);
  std::map<std::string, std::vector<float>> want;
  for (const k::VitHostIsa isa : isas()) {
    std::map<std::string, std::vector<float>> whole, cut;
    for (const auto &[act, name] : {std::pair{k::VitHostAct::none, "linear"}, {k::VitHostAct::gelu_tanh, "linear + gelu (tanh)"}, {k::VitHostAct::gelu_erf, "linear + gelu (erf)"}}) {
      auto &w = whole[name] = std::vector<float>(static_cast<size_t>(rows) * n, NAN), &c = cut[name] = w;
      const float *add = act == k::VitHostAct::none ? res.data() : nullptr;
      k::vit_host_linear(isa, l, act, a.data(), add, w.data(), 0, rows, 0, l.panels());
      for (const auto &[r0, r1] : {std::pair{0, 1}, {1, 50}, {50, rows}})
        for (int p = 0; p < l.panels(); ++p) k::vit_host_linear(isa, l, act, a.data(), add, c.data(), r0, r1, p, p + 1);
    }
    auto &nw = whole["layer norm"] = std::vector<float>(a.size(), NAN), &nc = cut["layer norm"] = nw;
    k::vit_host_layer_norm(isa, kk, a.data(), gamma.data(), beta.data(), 1e-6f, nw.data(), 0, rows);
    for (int r = 0; r < rows; ++r) k::vit_host_layer_norm(isa, kk, a.data(), gamma.data(), beta.data(), 1e-6f, nc.data(), r, r + 1);
    k::VitHostAttention at;
    at.resize(seq, heads, hd);
    at.pack(qkv.data(), 0, heads);
    auto &aw = whole["attention"] = std::vector<float>(static_cast<size_t>(seq) * heads * hd, NAN), &ac = cut["attention"] = aw;
    for (int h = 0; h < heads; ++h) {
      at.attend(isa, qkv.data(), aw.data(), h, 0, seq);
      for (const auto &[r0, r1] : {std::pair{0, 7}, {7, 60}, {60, seq}}) at.attend(isa, qkv.data(), ac.data(), h, r0, r1);
    }
    for (const auto &[name, v] : whole) {
      const bool finite = std::ranges::all_of(v, [](float x) { return std::isfinite(x); });
      expect(finite && v == cut[name], std::string(k::vit_host_isa_name(isa)) + ": " + name + ": the same bits however its rows and columns are cut");
      if (isa == k::VitHostIsa::scalar) want[name] = v;
      else expect(v == want[name], std::string(k::vit_host_isa_name(isa)) + ": " + name + ": the scalar code's bits");
    }
  }
}

double gelu_tanh(double x) { return 0.5 * x * (1 + std::tanh(std::sqrt(2 / M_PI) * (x + 0.044715 * x * x * x))); }
double gelu_erf(double x) { return 0.5 * x * std::erfc(-x / std::sqrt(2.0)); }

// The ops against fp64 over the values a trained tower has: its MLP inputs reach -60 and some of its channels are
// hundreds of times the others, far past what random weights give.
void test_range() {
  std::vector<uint16_t> x;  // every bf16 value of both signs from 2^-10 to 2^10
  for (const uint32_t sign : {0u, 0x8000u})
    for (uint32_t b = k::bf16_bits(0x1p-10f); b <= k::bf16_bits(0x1p10f); ++b) x.push_back(static_cast<uint16_t>(sign | b));
  const int n = static_cast<int>(x.size());
  const k::VitHostLinear bias(n, 1, std::vector<uint16_t>(x.size(), 0), x);  // its rows are the bias: act(x)
  constexpr int kSeq = 40, kHd = 16, kWide = 160;
  auto qkv = randoms(static_cast<size_t>(kSeq) * 3 * kHd, 20.f), row = randoms(kWide, 1.f);  // scores of hundreds
  row[3] = 3000.f, row[90] = -700.f;
  const std::vector<float> one(kWide, 1.f), zero(kWide, 0.f);
  for (const k::VitHostIsa isa : isas()) {
    const std::string tag = std::string(k::vit_host_isa_name(isa)) + ": ";
    for (const auto &[act, name, exact] : {std::tuple{k::VitHostAct::gelu_tanh, "gelu (tanh)", &gelu_tanh}, {k::VitHostAct::gelu_erf, "gelu (erf)", &gelu_erf}}) {
      std::vector<float> y(x.size());
      const float a = 0;
      k::vit_host_linear(isa, bias, act, &a, nullptr, y.data(), 0, 1, 0, bias.panels());
      double far = 0, where = 0;
      for (size_t i = 0; i < x.size(); ++i) {
        const double v = k::bf16_value(x[i]), d = std::abs(y[i] - exact(v)) / std::max(1.0, std::abs(v));
        if (!(d <= far)) far = d, where = v;
      }
      expect(far < 1e-6, tag + name + " is fp64's from -1024 to 1024 (at most " + std::to_string(far) + " away, at " + std::to_string(where) + ")");
    }
    k::VitHostAttention at;
    at.resize(kSeq, 1, kHd);
    at.pack(qkv.data(), 0, 1);
    std::vector<float> o(static_cast<size_t>(kSeq) * kHd), y(kWide);
    at.attend(isa, qkv.data(), o.data(), 0, 0, kSeq);
    double far = 0;
    for (size_t r = 0; r < kSeq; ++r) {
      std::vector<double> s(kSeq), want(kHd);
      for (size_t c = 0; c < kSeq; ++c)
        for (size_t i = 0; i < kHd; ++i) s[c] += static_cast<double>(qkv[r * 3 * kHd + i]) * qkv[c * 3 * kHd + kHd + i] / std::sqrt(static_cast<double>(kHd));
      const double top = *std::ranges::max_element(s);
      double sum = 0;
      for (double &e : s) sum += e = std::exp(e - top);
      for (size_t c = 0; c < kSeq; ++c)
        for (size_t i = 0; i < kHd; ++i) want[i] += s[c] / sum * qkv[c * 3 * kHd + 2 * kHd + i];
      for (size_t i = 0; i < kHd; ++i) far = std::max(far, std::abs(o[r * kHd + i] - want[i]));
    }
    expect(far < 0.01, tag + "attention over scores hundreds apart is fp64's (values of 20, at most " + std::to_string(far) + " away)");
    k::vit_host_layer_norm(isa, kWide, row.data(), one.data(), zero.data(), 1e-6f, y.data(), 0, 1);
    double mean = 0, var = 0;
    for (const float v : row) mean += static_cast<double>(v) / kWide;
    for (const float v : row) var += (v - mean) * (v - mean) / kWide;
    far = 0;
    for (size_t i = 0; i < kWide; ++i) far = std::max(far, std::abs(y[i] - (row[i] - mean) / std::sqrt(var + 1e-6)));
    expect(far < 1e-5, tag + "layer norm of a row with two huge channels is fp64's (at most " + std::to_string(far) + " away)");
  }
}

// ---- a small tower against fp64 ----

struct Tower {
  m::VisionConfig vc;
  std::map<std::string, std::vector<uint16_t>> t;
  [[nodiscard]] HostVit::Read read() const {
    return [this](const std::string &name, int64_t n) {
      const auto &v = t.at(name);
      if (static_cast<int64_t>(v.size()) != n) throw std::runtime_error(name + ": " + std::to_string(v.size()) + " values, " + std::to_string(n) + " asked");
      return std::span<const uint16_t>(v);
    };
  }
};

Tower small_tower() {
  Tower w;
  m::VisionConfig &v = w.vc;
  v.present = true, v.depth = 2, v.hidden = 96, v.heads = 4, v.inter = 160, v.out_hidden = 64, v.num_pos = 64, v.merge = 2;
  const auto H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter), M = static_cast<size_t>(v.merged_dim()), O = static_cast<size_t>(v.out_hidden);
  const auto linear = [&](const std::string &name, size_t n, size_t kk) {
    w.t[name + ".weight"] = bf16s(n * kk, 1.f / std::sqrt(static_cast<float>(kk)));
    w.t[name + ".bias"] = bf16s(n, 0.1f);
  };
  const auto norm = [&](const std::string &name) {
    auto g = randoms(H, 0.1f);
    auto &to = w.t[name + ".weight"];
    for (const float x : g) to.push_back(k::bf16_bits(1.f + x));
    w.t[name + ".bias"] = bf16s(H, 0.1f);
  };
  linear("patch_embed.proj", H, static_cast<size_t>(v.patch_dim()));
  w.t["pos_embed.weight"] = bf16s(static_cast<size_t>(v.num_pos) * H, 0.3f);
  for (int b = 0; b < v.depth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    norm(p + "norm1"), norm(p + "norm2");
    linear(p + "attn.qkv", 3 * H, H), linear(p + "attn.proj", H, H), linear(p + "mlp.linear_fc1", I, H), linear(p + "mlp.linear_fc2", H, I);
  }
  for (size_t i = 0; i < I; i += 5) w.t["blocks.1.mlp.linear_fc1.bias"][i] = k::bf16_bits(-12.f - static_cast<float>(i));  // as a trained tower's units that stay off
  norm("merger.norm");
  linear("merger.linear_fc1", M, M), linear("merger.linear_fc2", O, M);
  return w;
}

m::VisionInput image_of(const m::VisionConfig &v, int gh, int gw) {
  m::VisionInput in;
  in.gh = gh, in.gw = gw, in.height = gh * v.patch, in.width = gw * v.patch;
  const auto n = static_cast<size_t>(gh) * static_cast<size_t>(gw), half = static_cast<size_t>(v.head_dim() / 2);
  const auto px = bf16s(n * static_cast<size_t>(v.patch_dim()), 1.f);
  in.patches.assign(px.begin(), px.end());
  for (size_t i = 0; i < n * 4; ++i) in.pos_idx.push_back(static_cast<int32_t>(g_rng() % static_cast<unsigned>(v.num_pos)));
  in.pos_w = bf16s(n * 4, 0.3f);
  for (const float x : randoms(n * half, 3.f)) in.rope_cos.push_back(std::cos(x)), in.rope_sin.push_back(std::sin(x));
  return in;
}

using D = std::vector<double>;

// The tower in fp64, straight from its definition.
D exact(const Tower &w, const m::VisionInput &in) {
  const m::VisionConfig &v = w.vc;
  const size_t N = static_cast<size_t>(in.patches_n()), H = static_cast<size_t>(v.hidden), heads = static_cast<size_t>(v.heads), hd = H / heads, half = hd / 2;
  const auto at = [&](const std::string &name, size_t i) { return static_cast<double>(k::bf16_value(w.t.at(name)[i])); };
  const auto linear = [&](const std::string &name, const D &a, size_t n, size_t kk, auto &&act) {
    D y(a.size() / kk * n);
    for (size_t r = 0; r < a.size() / kk; ++r)
      for (size_t c = 0; c < n; ++c) {
        double s = at(name + ".bias", c);
        for (size_t i = 0; i < kk; ++i) s += a[r * kk + i] * at(name + ".weight", c * kk + i);
        y[r * n + c] = act(s);
      }
    return y;
  };
  const auto norm = [&](const std::string &name, const D &x) {
    D y(x.size());
    for (size_t r = 0; r < N; ++r) {
      double mean = 0, var = 0;
      for (size_t c = 0; c < H; ++c) mean += x[r * H + c] / static_cast<double>(H);
      for (size_t c = 0; c < H; ++c) var += (x[r * H + c] - mean) * (x[r * H + c] - mean) / static_cast<double>(H);
      for (size_t c = 0; c < H; ++c) y[r * H + c] = (x[r * H + c] - mean) / std::sqrt(var + 1e-6) * at(name + ".weight", c) + at(name + ".bias", c);
    }
    return y;
  };
  const auto same = [](double x) { return x; };
  D a;
  for (const uint16_t p : in.patches) a.push_back(k::bf16_value(p));
  D x = linear("patch_embed.proj", a, H, static_cast<size_t>(v.patch_dim()), same);
  for (size_t r = 0; r < N; ++r)
    for (size_t c = 0; c < H; ++c)
      for (size_t j = 0; j < 4; ++j) x[r * H + c] += at("pos_embed.weight", static_cast<size_t>(in.pos_idx[r * 4 + j]) * H + c) * k::bf16_value(in.pos_w[r * 4 + j]);
  for (int b = 0; b < v.depth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    D q = linear(p + "attn.qkv", norm(p + "norm1", x), 3 * H, H, same), o(N * H);
    for (size_t r = 0; r < N; ++r)
      for (size_t h = 0; h < 2 * heads; ++h)
        for (size_t i = 0; i < half; ++i) {
          double &s = q[r * 3 * H + h * hd + i], &t = q[r * 3 * H + h * hd + half + i];
          const double c = in.rope_cos[r * half + i], sn = in.rope_sin[r * half + i], u = s, w2 = t;
          s = u * c - w2 * sn, t = w2 * c + u * sn;
        }
    for (size_t h = 0; h < heads; ++h)
      for (size_t r = 0; r < N; ++r) {
        D s(N);
        for (size_t c = 0; c < N; ++c)
          for (size_t i = 0; i < hd; ++i) s[c] += q[r * 3 * H + h * hd + i] * q[c * 3 * H + H + h * hd + i] / std::sqrt(static_cast<double>(hd));
        const double top = *std::ranges::max_element(s);
        double sum = 0;
        for (double &e : s) sum += e = std::exp(e - top);
        for (size_t c = 0; c < N; ++c)
          for (size_t i = 0; i < hd; ++i) o[r * H + h * hd + i] += s[c] / sum * q[c * 3 * H + 2 * H + h * hd + i];
      }
    D y = linear(p + "attn.proj", o, H, H, same);
    for (size_t i = 0; i < y.size(); ++i) y[i] += x[i];
    x = linear(p + "mlp.linear_fc2", linear(p + "mlp.linear_fc1", norm(p + "norm2", y), static_cast<size_t>(v.inter), H, gelu_tanh), H, static_cast<size_t>(v.inter), same);
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
  }
  const size_t M = static_cast<size_t>(v.merged_dim());
  return linear("merger.linear_fc2", linear("merger.linear_fc1", norm("merger.norm", x), M, M, gelu_erf), static_cast<size_t>(v.out_hidden), M, same);
}

void test_tower() {
  const Tower w = small_tower();
  const std::atomic<bool> go{false}, stop{true};
  Workers one(1), three(3);
  for (const auto &[gh, gw] : {std::pair{2, 2}, {8, 14}, {20, 22}}) {
    const m::VisionInput in = image_of(w.vc, gh, gw);
    const std::string what = std::to_string(gh) + " x " + std::to_string(gw) + " patches: ";
    const size_t values = static_cast<size_t>(in.tokens(2)) * static_cast<size_t>(w.vc.out_hidden);
    std::vector<uint16_t> want;
    for (const k::VitHostIsa isa : isas()) {
      HostVit t(w.vc, w.read(), isa);
      std::vector<uint16_t> a(values), b(values);
      const bool ok = t.encode(in, a.data(), one, go) && t.encode(in, b.data(), three, go);
      if (want.empty()) want = a;
      expect(ok && a == b && a == want, what + k::vit_host_isa_name(isa) + ": the same rows on one thread and on three, and as the scalar code's");
    }
    const D truth = exact(w, in);
    double far = 0;  // in units of bf16's last place at the value, or at 2^-6 of the largest below that
    double top = 0;
    for (const double x : truth) top = std::max(top, std::abs(x));
    for (size_t i = 0; i < values; ++i) far = std::max(far, std::abs(k::bf16_value(want[i]) - truth[i]) / (std::max(std::abs(truth[i]), top / 64) / 128));
    expect(far <= 0.51, what + "the rows are the fp64 tower's, rounded to bf16 (at most " + std::to_string(far) + " of a last place away)");
  }
  HostVit t(w.vc, w.read());
  const m::VisionInput in = image_of(w.vc, 4, 4);
  std::vector<uint16_t> r(4 * 64);
  expect(!t.encode(in, r.data(), one, stop), "a cancelled encode says so");
  expect(HostVit::bytes(w.vc, 64) > 2 * w.t.size() && HostVit::bytes(w.vc, 128) > HostVit::bytes(w.vc, 64), "its host RAM grows with the largest image");
}

}  // namespace

int main() {
  test_ops();
  test_range();
  test_tower();
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
