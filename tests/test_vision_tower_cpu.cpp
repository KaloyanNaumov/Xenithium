// Gate for the vision tower on the host CPU (kernels/encoder/vit_host.hpp; --vision-tower host). No GPU. The CPU engine of oneDNN here is
// a SYCL CPU device: the gate needs /proc and /sys (a chroot without them skips it: the OpenCL CPU runtime hangs there).
//
// A small tower (2 blocks, 4 heads of 24, hidden 96, MLP 160, 64 position rows, merge 2) with random bf16 weights, three ways:
//   truth   fp64 loops over the bf16 weights and inputs, nothing rounded between the ops;
//   card    the cards' pipeline as its host references give it: bf16 between every op (vit_pos_add_ref, vit_rope_ref, vit_layer_norm_ref,
//           which the card kernels match bit for bit; the linears with fp32-exact sums and one rounding to bf16 after bias / activation /
//           residual; the attention rows of vit_attention_ref rounded to bf16, which the card's kernel is bounded against);
//   host    VitHostTower, fp32 (encode_f32), and its bf16 rows (encode).
// The statements, all in relative rms over every merged token (and the cosine of every token's row):
//   1. host vs truth is fp32 rounding: <= kHostVsTruth;
//   2. card vs truth is the bf16 pipeline's own error (printed: the bound below is what the host adds to it);
//   3. host vs card <= card vs truth x (1 + kSlack) + kHostVsTruth: the host rows differ from the cards' by the cards' own rounding error
//      against the exact tower, not by more. (The real tower, 27 blocks: tests/test_vision.cpp measures the same on the cards against
//      the HF fp32 goldens.)
// Also: the same bits run to run, and for another thread count (to kThreadMoves); an image of more than one attention block of query rows
// (1,032 patches); the encode cancelled between blocks; encode() = the fp32 rows rounded to bf16; the refusals. XEN_VIT_HOST_BENCH=<patches>
// times the real tower's shape (27 blocks, 1,152 hidden, random weights) at XEN_VIT_HOST_THREADS threads and a bf16 matmul against an fp32 one.
#include <oneapi/dnnl/dnnl.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/kernels/encoder/vit_host.hpp"
#include "xenithium/kernels/encoder/vit_ref.hpp"
#include "xenithium/kernels/pack.hpp"

namespace {
namespace k = xenithium::kernels;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr double kHostVsTruth = 5e-6;  // fp32 sums over K <= 1,536 products and a few dozen ops (measured 4e-7: a ten-fold margin)
constexpr double kSlack = 0.05;
constexpr double kThreadMoves = 1e-6;

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Tower {
  k::VitHostShape s;
  std::map<std::string, std::vector<uint16_t>> bf;  // bf16 bits
  std::map<std::string, std::vector<float>> f32;   // the norms
};

Tower make_tower(int depth, int hidden, int heads, int inter, int out_hidden, int num_pos, unsigned seed) {
  Tower t;
  t.s = {.depth = depth, .hidden = hidden, .heads = heads, .inter = inter, .out_hidden = out_hidden, .patch_dim = 1536, .merge = 2, .num_pos = num_pos};
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int H = hidden, M = t.s.merged_dim();
  auto mat = [&](const std::string &name, int n, int kk) {
    std::vector<uint16_t> v(static_cast<size_t>(n) * kk);
    const float sd = 1.f / std::sqrt(static_cast<float>(kk));
    for (auto &x : v) x = k::bf16_bits(nd(rng) * sd);
    t.bf[name + ".weight"] = std::move(v);
    std::vector<uint16_t> b(static_cast<size_t>(n));
    for (auto &x : b) x = k::bf16_bits(nd(rng) * 0.1f);
    t.bf[name + ".bias"] = std::move(b);
  };
  auto norm = [&](const std::string &name, int n) {
    std::vector<float> g(static_cast<size_t>(n)), b(static_cast<size_t>(n));
    for (auto &x : g) x = k::bf16_value(k::bf16_bits(1.f + 0.1f * nd(rng)));
    for (auto &x : b) x = k::bf16_value(k::bf16_bits(0.1f * nd(rng)));
    t.f32[name + ".weight"] = std::move(g);
    t.f32[name + ".bias"] = std::move(b);
  };
  mat("patch_embed.proj", H, t.s.patch_dim);
  std::vector<uint16_t> pos(static_cast<size_t>(num_pos) * H);
  for (auto &x : pos) x = k::bf16_bits(nd(rng) * 0.3f);
  t.bf["pos_embed.weight"] = std::move(pos);
  for (int b = 0; b < depth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    norm(p + "norm1", H);
    mat(p + "attn.qkv", 3 * H, H);
    mat(p + "attn.proj", H, H);
    norm(p + "norm2", H);
    mat(p + "mlp.linear_fc1", inter, H);
    mat(p + "mlp.linear_fc2", H, inter);
  }
  norm("merger.norm", H);
  mat("merger.linear_fc1", M, M);
  mat("merger.linear_fc2", out_hidden, M);
  return t;
}

k::VitHostWeights weights_of(const Tower &t) {
  return [&t](const std::string &name, int64_t n) {
    k::VitHostTensor r;
    if (const auto it = t.f32.find(name); it != t.f32.end()) {
      CHECK(static_cast<int64_t>(it->second.size()) == n, "%s: %zu elements, %lld asked", name.c_str(), it->second.size(), static_cast<long long>(n));
      r.f32 = it->second.data();
    } else if (const auto jt = t.bf.find(name); jt != t.bf.end()) {
      CHECK(static_cast<int64_t>(jt->second.size()) == n, "%s: %zu elements, %lld asked", name.c_str(), jt->second.size(), static_cast<long long>(n));
      r.bf16 = jt->second.data();
    }
    return r;
  };
}

struct Image {
  int n = 0;
  std::vector<uint16_t> patches, pos_w;
  std::vector<int32_t> pos_idx;
  std::vector<float> cs, sn;
  [[nodiscard]] k::VitHostInput view() const {
    return {.n = n, .patches = patches.data(), .pos_idx = pos_idx.data(), .pos_w = pos_w.data(), .rope_cos = cs.data(), .rope_sin = sn.data()};
  }
};

Image make_image(const k::VitHostShape &s, int n, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  Image im;
  im.n = n;
  im.patches.resize(static_cast<size_t>(n) * s.patch_dim);
  for (auto &x : im.patches) x = k::bf16_bits(nd(rng));
  im.pos_idx.resize(static_cast<size_t>(n) * 4);
  im.pos_w.resize(static_cast<size_t>(n) * 4);
  for (int p = 0; p < n; ++p)
    for (int j = 0; j < 4; ++j) {
      im.pos_idx[static_cast<size_t>(p) * 4 + j] = static_cast<int32_t>(rng() % static_cast<unsigned>(s.num_pos));
      im.pos_w[static_cast<size_t>(p) * 4 + j] = k::bf16_bits(std::fabs(nd(rng)) * 0.3f);
    }
  const int half = s.head_dim() / 2;
  im.cs.resize(static_cast<size_t>(n) * half), im.sn.resize(static_cast<size_t>(n) * half);
  for (size_t i = 0; i < im.cs.size(); ++i) {
    const float a = (static_cast<float>(rng() % 1000) / 1000.f) * 6.28f;
    im.cs[i] = std::cos(a), im.sn[i] = std::sin(a);
  }
  return im;
}

double gelu_tanh(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
double gelu_erf(double x) { return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865476)); }

// y[m][n] = sum_k a[m][k] w[n][k] (+ bias), in double
void lin_d(int m, int n, int kk, const std::vector<double> &a, const std::vector<uint16_t> &w, const std::vector<uint16_t> &b, std::vector<double> &y) {
  y.assign(static_cast<size_t>(m) * n, 0.0);
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < n; ++c) {
      double acc = k::bf16_value(b[static_cast<size_t>(c)]);
      for (int i = 0; i < kk; ++i) acc += a[static_cast<size_t>(r) * kk + i] * static_cast<double>(k::bf16_value(w[static_cast<size_t>(c) * kk + i]));
      y[static_cast<size_t>(r) * n + c] = acc;
    }
}

void ln_d(int rows, int n, const std::vector<double> &x, const std::vector<float> &g, const std::vector<float> &b, std::vector<double> &y) {
  y.resize(x.size());
  for (int r = 0; r < rows; ++r) {
    double mean = 0;
    for (int c = 0; c < n; ++c) mean += x[static_cast<size_t>(r) * n + c];
    mean /= n;
    double var = 0;
    for (int c = 0; c < n; ++c) var += (x[static_cast<size_t>(r) * n + c] - mean) * (x[static_cast<size_t>(r) * n + c] - mean);
    const double rstd = 1.0 / std::sqrt(var / n + 1e-6);
    for (int c = 0; c < n; ++c) y[static_cast<size_t>(r) * n + c] = (x[static_cast<size_t>(r) * n + c] - mean) * rstd * g[static_cast<size_t>(c)] + b[static_cast<size_t>(c)];
  }
}

// the exact tower, in double
std::vector<double> truth(const Tower &t, const Image &im) {
  const k::VitHostShape &s = t.s;
  const int N = im.n, H = s.hidden, I = s.inter, hd = s.head_dim(), half = hd / 2, heads = s.heads, G = s.merge * s.merge, T = N / G, M = s.merged_dim();
  std::vector<double> a(static_cast<size_t>(N) * s.patch_dim), x, xn, qkv, o(static_cast<size_t>(N) * H), y, h;
  for (size_t i = 0; i < a.size(); ++i) a[i] = k::bf16_value(im.patches[i]);
  lin_d(N, H, s.patch_dim, a, t.bf.at("patch_embed.proj.weight"), t.bf.at("patch_embed.proj.bias"), x);
  const auto &pos = t.bf.at("pos_embed.weight");
  for (int p = 0; p < N; ++p)
    for (int c = 0; c < H; ++c) {
      double e = 0;
      for (int j = 0; j < 4; ++j)
        e += static_cast<double>(k::bf16_value(pos[static_cast<size_t>(im.pos_idx[static_cast<size_t>(p) * 4 + j]) * H + c])) * k::bf16_value(im.pos_w[static_cast<size_t>(p) * 4 + j]);
      x[static_cast<size_t>(p) * H + c] += e;
    }
  for (int b = 0; b < s.depth; ++b) {
    const std::string pr = "blocks." + std::to_string(b) + ".";
    ln_d(N, H, x, t.f32.at(pr + "norm1.weight"), t.f32.at(pr + "norm1.bias"), xn);
    lin_d(N, 3 * H, H, xn, t.bf.at(pr + "attn.qkv.weight"), t.bf.at(pr + "attn.qkv.bias"), qkv);
    for (int p = 0; p < N; ++p)
      for (int hh = 0; hh < 2 * heads; ++hh) {
        double *base = &qkv[static_cast<size_t>(p) * 3 * H + static_cast<size_t>(hh) * hd];
        for (int i = 0; i < half; ++i) {
          const double c = im.cs[static_cast<size_t>(p) * half + i], sn = im.sn[static_cast<size_t>(p) * half + i], x1 = base[i], x2 = base[i + half];
          base[i] = x1 * c - x2 * sn;
          base[i + half] = x2 * c + x1 * sn;
        }
      }
    std::vector<double> pr_(static_cast<size_t>(N));
    for (int hh = 0; hh < heads; ++hh)
      for (int r = 0; r < N; ++r) {
        double mx = -1e300;
        for (int c = 0; c < N; ++c) {
          double d = 0;
          for (int i = 0; i < hd; ++i) d += qkv[static_cast<size_t>(r) * 3 * H + static_cast<size_t>(hh) * hd + i] * qkv[static_cast<size_t>(c) * 3 * H + H + static_cast<size_t>(hh) * hd + i];
          pr_[static_cast<size_t>(c)] = d / std::sqrt(static_cast<double>(hd));
          mx = std::max(mx, pr_[static_cast<size_t>(c)]);
        }
        double sum = 0;
        for (double &v : pr_) sum += (v = std::exp(v - mx));
        for (int i = 0; i < hd; ++i) {
          double acc = 0;
          for (int c = 0; c < N; ++c) acc += pr_[static_cast<size_t>(c)] * qkv[static_cast<size_t>(c) * 3 * H + 2 * H + static_cast<size_t>(hh) * hd + i];
          o[static_cast<size_t>(r) * H + static_cast<size_t>(hh) * hd + i] = acc / sum;
        }
      }
    lin_d(N, H, H, o, t.bf.at(pr + "attn.proj.weight"), t.bf.at(pr + "attn.proj.bias"), y);
    for (size_t i = 0; i < y.size(); ++i) y[i] += x[i];
    ln_d(N, H, y, t.f32.at(pr + "norm2.weight"), t.f32.at(pr + "norm2.bias"), xn);
    lin_d(N, I, H, xn, t.bf.at(pr + "mlp.linear_fc1.weight"), t.bf.at(pr + "mlp.linear_fc1.bias"), h);
    for (double &v : h) v = gelu_tanh(v);
    lin_d(N, H, I, h, t.bf.at(pr + "mlp.linear_fc2.weight"), t.bf.at(pr + "mlp.linear_fc2.bias"), x);
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
  }
  ln_d(N, H, x, t.f32.at("merger.norm.weight"), t.f32.at("merger.norm.bias"), xn);
  std::vector<double> m1;
  lin_d(T, M, M, xn, t.bf.at("merger.linear_fc1.weight"), t.bf.at("merger.linear_fc1.bias"), m1);
  for (double &v : m1) v = gelu_erf(v);
  std::vector<double> out;
  lin_d(T, s.out_hidden, M, m1, t.bf.at("merger.linear_fc2.weight"), t.bf.at("merger.linear_fc2.bias"), out);
  return out;
}

// the cards' pipeline: bf16 between the ops, the encoder's own kernels as their host references
std::vector<double> card_chain(const Tower &t, const Image &im) {
  const k::VitHostShape &s = t.s;
  const int N = im.n, H = s.hidden, I = s.inter, hd = s.head_dim(), heads = s.heads, G = s.merge * s.merge, T = N / G, M = s.merged_dim();
  // linear with fp32-exact (double) sums over the bf16 operands, bias, activation, residual, one rounding
  auto lin = [&](int m, int n, int kk, const std::vector<uint16_t> &a, const std::string &name, int act, const std::vector<uint16_t> *res) {
    std::vector<uint16_t> out(static_cast<size_t>(m) * n);
    const auto &w = t.bf.at(name + ".weight"), &b = t.bf.at(name + ".bias");
    for (int r = 0; r < m; ++r)
      for (int c = 0; c < n; ++c) {
        double acc = k::bf16_value(b[static_cast<size_t>(c)]);
        for (int i = 0; i < kk; ++i) acc += static_cast<double>(k::bf16_value(a[static_cast<size_t>(r) * kk + i])) * k::bf16_value(w[static_cast<size_t>(c) * kk + i]);
        if (act == 1) acc = gelu_tanh(acc);
        if (act == 2) acc = gelu_erf(acc);
        if (res) acc += k::bf16_value((*res)[static_cast<size_t>(r) * n + c]);
        out[static_cast<size_t>(r) * n + c] = k::bf16_bits(static_cast<float>(acc));
      }
    return out;
  };
  std::vector<uint16_t> x = lin(N, H, s.patch_dim, im.patches, "patch_embed.proj", 0, nullptr), xn(static_cast<size_t>(N) * H), qkv, o(static_cast<size_t>(N) * H), y, h;
  k::vit_pos_add_ref(N, H, t.bf.at("pos_embed.weight").data(), im.pos_idx.data(), im.pos_w.data(), x.data());
  for (int b = 0; b < s.depth; ++b) {
    const std::string pr = "blocks." + std::to_string(b) + ".";
    k::vit_layer_norm_ref(N, H, x.data(), t.f32.at(pr + "norm1.weight").data(), t.f32.at(pr + "norm1.bias").data(), 1e-6f, xn.data());
    qkv = lin(N, 3 * H, H, xn, pr + "attn.qkv", 0, nullptr);
    k::vit_rope_ref(N, heads, hd, im.cs.data(), im.sn.data(), qkv.data());
    std::vector<double> row(static_cast<size_t>(H));
    for (int r = 0; r < N; ++r) {
      k::vit_attention_ref(N, heads, hd, qkv.data(), r, row.data());
      for (int c = 0; c < H; ++c) o[static_cast<size_t>(r) * H + c] = k::bf16_bits(static_cast<float>(row[static_cast<size_t>(c)]));
    }
    y = lin(N, H, H, o, pr + "attn.proj", 0, &x);
    k::vit_layer_norm_ref(N, H, y.data(), t.f32.at(pr + "norm2.weight").data(), t.f32.at(pr + "norm2.bias").data(), 1e-6f, xn.data());
    h = lin(N, I, H, xn, pr + "mlp.linear_fc1", 1, nullptr);
    x = lin(N, H, I, h, pr + "mlp.linear_fc2", 0, &y);
  }
  k::vit_layer_norm_ref(N, H, x.data(), t.f32.at("merger.norm.weight").data(), t.f32.at("merger.norm.bias").data(), 1e-6f, xn.data());
  const std::vector<uint16_t> m1 = lin(T, M, M, xn, "merger.linear_fc1", 2, nullptr);
  const std::vector<uint16_t> out = lin(T, s.out_hidden, M, m1, "merger.linear_fc2", 0, nullptr);
  std::vector<double> r(out.size());
  for (size_t i = 0; i < out.size(); ++i) r[i] = k::bf16_value(out[i]);
  return r;
}

double rel_rms(const std::vector<double> &a, const std::vector<double> &b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) num += (a[i] - b[i]) * (a[i] - b[i]), den += b[i] * b[i];
  return std::sqrt(num / den);
}
double min_cos(const std::vector<double> &a, const std::vector<double> &b, int width) {
  double lo = 1;
  for (size_t t0 = 0; t0 + static_cast<size_t>(width) <= a.size(); t0 += static_cast<size_t>(width)) {
    double dot = 0, a2 = 0, b2 = 0;
    for (int j = 0; j < width; ++j) dot += a[t0 + static_cast<size_t>(j)] * b[t0 + static_cast<size_t>(j)], a2 += a[t0 + static_cast<size_t>(j)] * a[t0 + static_cast<size_t>(j)], b2 += b[t0 + static_cast<size_t>(j)] * b[t0 + static_cast<size_t>(j)];
    lo = std::min(lo, dot / std::sqrt(a2 * b2 + 1e-300));
  }
  return lo;
}
std::vector<double> widen(const std::vector<float> &f) { return {f.begin(), f.end()}; }

void parity(int n, const char *what) {
  const Tower t = make_tower(2, 96, 4, 160, 64, 64, 11);
  const Image im = make_image(t.s, n, 5);
  const int T = n / 4;
  const std::vector<double> tr = truth(t, im), ch = card_chain(t, im);
  k::VitHostTower host(t.s, 2, weights_of(t));
  std::vector<float> f(static_cast<size_t>(T) * 64), f2(f.size());
  CHECK(host.encode_f32(im.view(), f.data()), "%s: encode finished", what);
  const std::vector<double> hf = widen(f);
  const double h_t = rel_rms(hf, tr), c_t = rel_rms(ch, tr), h_c = rel_rms(hf, ch);
  std::printf("  %-22s %5d patches: host vs truth %.2e | card vs truth %.2e | host vs card %.2e (cos min %.5f) | %.0f ms, oneDNN builds %.0f ms\n", what, n, h_t, c_t, h_c,
              min_cos(hf, ch, 64), host.last().total_ms, host.last().build_ms);
  CHECK(h_t <= kHostVsTruth, "%s: host vs truth %.3e > %.1e", what, h_t, kHostVsTruth);
  CHECK(h_c <= c_t * (1 + kSlack) + kHostVsTruth, "%s: host vs card %.3e > card vs truth %.3e x %.2f + %.1e", what, h_c, c_t, 1 + kSlack, kHostVsTruth);
  CHECK(c_t > 100 * h_t, "%s: the card chain (%.2e) is a bf16 pipeline, far from truth next to the host (%.2e)", what, c_t, h_t);
  // run to run, and the bf16 rows are the fp32 rows rounded
  CHECK(host.encode_f32(im.view(), f2.data()) && f2 == f, "%s: the same bits run to run", what);
  std::vector<uint16_t> bits(f.size());
  CHECK(host.encode(im.view(), bits.data()), "%s: encode (bf16) finished", what);
  size_t bad = 0;
  for (size_t i = 0; i < f.size(); ++i) bad += bits[i] != k::bf16_bits(f[i]);
  CHECK(bad == 0, "%s: %zu bf16 rows differ from the fp32 rows rounded", what, bad);
  // another thread count
  k::VitHostTower host1(t.s, 1, weights_of(t));
  std::vector<float> f1(f.size());
  CHECK(host1.encode_f32(im.view(), f1.data()), "%s: one thread finished", what);
  const double thr = rel_rms(widen(f1), hf);
  CHECK(thr <= kThreadMoves, "%s: 1 thread vs 2 moves the rows by %.2e", what, thr);
  CHECK(host.threads() == 2 && host1.threads() == 1, "%s: threads reported", what);
  CHECK(host.weight_bytes() > 0 && host.weights_ms() >= 0, "%s: weight bytes %zu", what, host.weight_bytes());
}

void cancel_case() {
  const Tower t = make_tower(2, 96, 4, 160, 64, 64, 11);
  const Image im = make_image(t.s, 48, 5);
  k::VitHostTower host(t.s, 2, weights_of(t));
  std::vector<float> f(static_cast<size_t>(12) * 64);
  std::atomic<bool> stop{true};
  CHECK(!host.encode_f32(im.view(), f.data(), &stop), "a cancelled encode returns false");
  stop = false;
  CHECK(host.encode_f32(im.view(), f.data(), &stop), "an encode with the flag clear finishes");
  // refusals
  bool threw = false;
  try {
    const Image odd = make_image(t.s, 6, 5);  // 6 patches: not a multiple of 4
    host.encode_f32(odd.view(), f.data());
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw, "a patch count that is not a multiple of the merge group is refused");
  threw = false;
  try {
    k::VitHostTower bad(t.s, 1, [](const std::string &, int64_t) { return k::VitHostTensor{}; });
  } catch (const std::runtime_error &) {
    threw = true;
  }
  CHECK(threw, "a missing tensor is refused by name");
}

// the real tower's shape with random weights: wall time at N patches, and what bf16 would have cost on this CPU
void bench(int n) {
  const char *th = std::getenv("XEN_VIT_HOST_THREADS");
  const int threads = th ? std::atoi(th) : static_cast<int>(std::thread::hardware_concurrency());
  Tower t = make_tower(27, 1152, 16, 4304, 2560, 2304, 3);
  const Image im = make_image(t.s, n, 9);
  const auto t0 = Clock::now();
  k::VitHostTower host(t.s, threads, weights_of(t));
  std::printf("  bench: tower of %d blocks on %d threads: weights widened to fp32 in %.0f ms (%.2f GB)\n", t.s.depth, threads, host.weights_ms(),
              static_cast<double>(host.weight_bytes()) / 1e9);
  (void)t0;
  std::vector<float> out(static_cast<size_t>(n / 4) * 2560);
  if (const char *qb = std::getenv("XEN_VIT_HOST_QB")) host.set_attention_rows(std::atoi(qb));
  for (int r = 0; r < 3; ++r) {
    host.encode_f32(im.view(), out.data());
    const double lin = 2.0 * n * (1536.0 * 1152 + 27.0 * (3.0 * 1152 * 1152 + 1152.0 * 1152 + 2.0 * 1152 * 4304)) + 2.0 * (n / 4) * (4608.0 * 4608 + 4608.0 * 2560);
    const double att = 27.0 * 4.0 * n * n * 1152;
    const k::VitHostTimes &w = host.last();
    std::printf("  bench: %d patches, run %d: %.0f ms (oneDNN builds %.0f ms): %.0f GFLOPS over the linears and the attention (%.2f TFLOP); linears %.0f ms (%.0f GFLOPS), "
                "attention %.0f ms (%.0f GFLOPS), norms / rope / position grid %.0f ms\n",
                n, r, w.total_ms, w.build_ms, (lin + att) / w.total_ms / 1e6, (lin + att) / 1e12, w.linear_ms, lin / w.linear_ms / 1e6, w.attention_ms, att / w.attention_ms / 1e6,
                w.other_ms);
  }
  // every implementation oneDNN offers for the tower's matmul shapes, timed (XEN_VIT_HOST_IMPLS=1)
  if (std::getenv("XEN_VIT_HOST_IMPLS")) {
    dnnl::engine eng2(dnnl::engine::kind::cpu, 0);
    dnnl::stream strm2(eng2);
    using dt = dnnl::memory::data_type;
    using md = dnnl::memory::desc;
    auto time_impls = [&](const char *label, const md &sd, const md &wd, const md &dd, double flops) {
      std::vector<char> sb(sd.get_size()), wb(wd.get_size()), db(dd.get_size());
      dnnl::matmul::primitive_desc pd(eng2, sd, wd, dd);
      do {
        dnnl::matmul mm(pd);
        dnnl::memory sm(sd, eng2, sb.data()), wm(wd, eng2, wb.data()), dm(dd, eng2, db.data());
        double best = 1e18;
        for (int r = 0; r < 4; ++r) {
          const auto s0 = Clock::now();
          mm.execute(strm2, {{DNNL_ARG_SRC, sm}, {DNNL_ARG_WEIGHTS, wm}, {DNNL_ARG_DST, dm}});
          strm2.wait();
          best = std::min(best, ms_since(s0));
        }
        std::printf("  impls: %-34s %-28s %8.2f ms %6.0f GFLOPS\n", label, pd.impl_info_str(), best, flops / best / 1e6);
      } while (pd.next_impl());
    };
    const int m2 = std::min(n, 1536);
    for (const auto &[nn2, kk2] : {std::pair{3456, 1152}, std::pair{4304, 1152}, std::pair{1152, 4304}}) {
      char l[64];
      std::snprintf(l, sizeof l, "linear %dx%dx%d", m2, nn2, kk2);
      time_impls(l, md({m2, kk2}, dt::f32, dnnl::memory::format_tag::ab), md({kk2, nn2}, dt::f32, dnnl::memory::format_tag::ba), md({m2, nn2}, dt::f32, dnnl::memory::format_tag::ab),
                 2.0 * m2 * nn2 * kk2);
    }
    const int B = 128, nk = n, hd2 = 72, H3 = 3 * 1152;
    time_impls("attention q.k^T 16x128x72x n", md({16, B, hd2}, dt::f32, {hd2, H3, 1}), md({16, hd2, nk}, dt::f32, {hd2, 1, H3}), md({16, B, nk}, dt::f32, dnnl::memory::format_tag::abc),
               2.0 * 16 * B * nk * hd2);
    time_impls("attention p.v 16x128xnx72", md({16, B, nk}, dt::f32, dnnl::memory::format_tag::abc), md({16, nk, hd2}, dt::f32, {hd2, H3, 1}), md({16, B, hd2}, dt::f32, {hd2, 1152, 1}),
               2.0 * 16 * B * nk * hd2);
  }
  // a matmul of the qkv shape in fp32 and in bf16 (fp32 sums): is there a bf16 kernel on this CPU?
  dnnl::engine eng(dnnl::engine::kind::cpu, 0);
  dnnl::stream strm(eng);
  const int m = 1024, nn = 3456, kk = 1152;
  for (const bool bf : {false, true}) {
    using dt = dnnl::memory::data_type;
    const dt in = bf ? dt::bf16 : dt::f32;
    const size_t eb = bf ? 2 : 4;
    std::vector<char> a(static_cast<size_t>(m) * kk * eb), w(static_cast<size_t>(kk) * nn * eb);
    std::vector<float> d(static_cast<size_t>(m) * nn);
    dnnl::memory::desc ad({m, kk}, in, dnnl::memory::format_tag::ab), wd({kk, nn}, in, dnnl::memory::format_tag::ba), dd({m, nn}, dt::f32, dnnl::memory::format_tag::ab);
    try {
      dnnl::matmul::primitive_desc pd(eng, ad, wd, dd);
      dnnl::matmul mm(pd);
      dnnl::memory am(ad, eng, a.data()), wm(wd, eng, w.data()), dm(dd, eng, d.data());
      double best = 1e18;
      for (int r = 0; r < 4; ++r) {
        const auto s0 = Clock::now();
        mm.execute(strm, {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, wm}, {DNNL_ARG_DST, dm}});
        strm.wait();
        best = std::min(best, ms_since(s0));
      }
      std::printf("  bench: matmul %dx%dx%d %s: %.2f ms (%.0f GFLOPS), implementation %s\n", m, nn, kk, bf ? "bf16" : "fp32", best, 2.0 * m * nn * kk / best / 1e6, pd.impl_info_str());
    } catch (const dnnl::error &e) {
      std::printf("  bench: matmul %dx%dx%d %s: no primitive (%s)\n", m, nn, kk, bf ? "bf16" : "fp32", e.what());
    }
  }
}

}  // namespace

int main() {
  if (!std::filesystem::exists("/sys/devices/system/cpu") || !std::filesystem::exists("/proc/cpuinfo")) {
    std::printf("[SKIP] no /proc or /sys: oneDNN's SYCL CPU engine cannot start here\n");
    return 0;
  }
  const std::string why = k::VitHostTower::probe();
  if (!why.empty()) {
    std::printf("[SKIP] %s\n", why.c_str());
    return 0;
  }
  parity(48, "small image");
  parity(1032, "three attention blocks");
  cancel_case();
  if (const char *b = std::getenv("XEN_VIT_HOST_BENCH")) bench(std::atoi(b));
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
