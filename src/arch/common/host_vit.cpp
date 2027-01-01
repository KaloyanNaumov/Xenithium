// Xenithium · HostVit (arch/common/host_vit.hpp): the tower's blocks over the CPU ops, split over worker threads.
#include "xenithium/arch/common/host_vit.hpp"

#include <algorithm>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch {

namespace k = xenithium::kernels;

namespace {

constexpr float kLnEps = 1e-6f;
// A product's piece of work: rows x weight panels small enough that both stay in a core's L2, large enough (about 40
// M products at the 27-block tower's widths) that handing it out costs nothing.
constexpr int kTaskRows = 96, kTaskPanels = 8;

std::vector<float> widened(std::span<const uint16_t> b) {
  std::vector<float> f(b.size());
  std::ranges::transform(b, f.begin(), k::bf16_value);
  return f;
}

int64_t pieces(int n, int of) { return (n + of - 1) / of; }

}  // namespace

HostVit::HostVit(const model::VisionConfig &vc, const Read &read, k::VitHostIsa isa) : vc_(vc), isa_(isa) {
  if (!vc.present || vc.hidden % vc.heads || vc.head_dim() % 4) throw std::invalid_argument("vision tower on the CPU: no usable vision_config");
  const int H = vc.hidden, I = vc.inter, M = vc.merged_dim(), O = vc.out_hidden;
  const auto linear_of = [&](const std::string &name, int n, int kk) {
    const auto b = read(name + ".bias", n);
    const std::vector<uint16_t> bias(b.begin(), b.end());  // (the weight's read reuses the buffer)
    return k::VitHostLinear(n, kk, read(name + ".weight", static_cast<int64_t>(n) * kk), bias);
  };
  patch_ = linear_of("patch_embed.proj", H, vc.patch_dim());
  pos_ = widened(read("pos_embed.weight", static_cast<int64_t>(vc.num_pos) * H));
  for (int b = 0; b < vc.depth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    Block &B = blocks_.emplace_back();
    B.n1g = widened(read(p + "norm1.weight", H)), B.n1b = widened(read(p + "norm1.bias", H));
    B.n2g = widened(read(p + "norm2.weight", H)), B.n2b = widened(read(p + "norm2.bias", H));
    B.qkv = linear_of(p + "attn.qkv", 3 * H, H), B.proj = linear_of(p + "attn.proj", H, H);
    B.fc1 = linear_of(p + "mlp.linear_fc1", I, H), B.fc2 = linear_of(p + "mlp.linear_fc2", H, I);
  }
  mn_g_ = widened(read("merger.norm.weight", H)), mn_b_ = widened(read("merger.norm.bias", H));
  m1_ = linear_of("merger.linear_fc1", M, M), m2_ = linear_of("merger.linear_fc2", O, M);
}

size_t HostVit::bytes(const model::VisionConfig &v, int max_patches) {
  using L = k::VitHostLinear;
  const size_t H = static_cast<size_t>(v.hidden), N = static_cast<size_t>(max_patches), merged = N / static_cast<size_t>(v.merge * v.merge);
  const size_t block = L::bytes(3 * v.hidden, v.hidden) + L::bytes(v.hidden, v.hidden) + L::bytes(v.inter, v.hidden) + L::bytes(v.hidden, v.inter);
  const size_t ends = L::bytes(v.hidden, v.patch_dim()) + L::bytes(v.merged_dim(), v.merged_dim()) + L::bytes(v.out_hidden, v.merged_dim()) +
                      static_cast<size_t>(v.num_pos) * H * sizeof(float);
  // x, y, the norm's and the attention's rows; q / k / v and their packed copies of k and v; the MLP's hidden; the rows out
  const size_t rows = N * (4 * H + 3 * H + 2 * H + static_cast<size_t>(v.inter)) * sizeof(float) + merged * static_cast<size_t>(v.out_hidden) * (sizeof(float) + 2);
  return static_cast<size_t>(v.depth) * block + ends + rows;
}

void HostVit::linear(util::Workers &w, const k::VitHostLinear &l, k::VitHostAct act, int rows, const float *a, const float *residual, float *out) const {
  const int64_t across = pieces(l.panels(), kTaskPanels);
  w.for_ranges(pieces(rows, kTaskRows) * across, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int r = static_cast<int>(t / across) * kTaskRows, p = static_cast<int>(t % across) * kTaskPanels;
      k::vit_host_linear(isa_, l, act, a, residual, out, r, std::min(rows, r + kTaskRows), p, std::min(l.panels(), p + kTaskPanels));
    }
  });
}

void HostVit::norm(util::Workers &w, int rows, const float *x, const std::vector<float> &gamma, const std::vector<float> &beta, float *y) const {
  w.for_ranges(rows, 16, [&](int64_t begin, int64_t end) {
    k::vit_host_layer_norm(isa_, vc_.hidden, x, gamma.data(), beta.data(), kLnEps, y, static_cast<int>(begin), static_cast<int>(end));
  });
}

// The patches through their projection, plus the position grid sampled at four of its rows per patch.
void HostVit::embed(util::Workers &w, const model::VisionInput &in) {
  const size_t N = static_cast<size_t>(in.patches_n()), H = static_cast<size_t>(vc_.hidden), P = static_cast<size_t>(vc_.patch_dim());
  util::UninitVector<float> a(N * P);
  w.for_ranges(static_cast<int64_t>(N), 16, [&](int64_t begin, int64_t end) {
    for (size_t i = static_cast<size_t>(begin) * P; i < static_cast<size_t>(end) * P; ++i) a[i] = k::bf16_value(in.patches[i]);
  });
  linear(w, patch_, k::VitHostAct::none, static_cast<int>(N), a.data(), nullptr, x_.data());
  w.for_ranges(static_cast<int64_t>(N), 16, [&](int64_t begin, int64_t end) {
    for (size_t r = static_cast<size_t>(begin); r < static_cast<size_t>(end); ++r)
      for (size_t c = 0; c < H; ++c) {
        float add = 0;
        for (size_t j = 0; j < 4; ++j) add += pos_[static_cast<size_t>(in.pos_idx[r * 4 + j]) * H + c] * k::bf16_value(in.pos_w[r * 4 + j]);
        x_[r * H + c] += add;
      }
  });
}

// q and k of every row turned by its position's angles (the halves of a head are the pairs' two sides)
void HostVit::rotate(util::Workers &w, const model::VisionInput &in) {
  const size_t H = static_cast<size_t>(vc_.hidden), hd = static_cast<size_t>(vc_.head_dim()), half = hd / 2;
  w.for_ranges(in.patches_n(), 16, [&](int64_t begin, int64_t end) {
    for (size_t r = static_cast<size_t>(begin); r < static_cast<size_t>(end); ++r) {
      const float *cs = in.rope_cos.data() + r * half, *sn = in.rope_sin.data() + r * half;
      for (float *b = qkv_.data() + r * 3 * H, *stop = b + 2 * H; b < stop; b += hd)
        for (size_t i = 0; i < half; ++i) {
          const float u = b[i], v = b[i + half];
          b[i] = u * cs[i] - v * sn[i];
          b[i + half] = v * cs[i] + u * sn[i];
        }
    }
  });
}

bool HostVit::encode(const model::VisionInput &in, uint16_t *rows, util::Workers &w, const std::atomic<bool> &cancel) {
  const int N = in.patches_n(), H = vc_.hidden, T = in.tokens(vc_.merge), M = vc_.merged_dim();
  const size_t n = static_cast<size_t>(N), hidden = static_cast<size_t>(H);
  for (auto *b : {&x_, &y_, &xn_, &o_}) b->resize(n * hidden);
  qkv_.resize(n * 3 * hidden);
  h_.resize(std::max(n * static_cast<size_t>(vc_.inter), static_cast<size_t>(T) * static_cast<size_t>(M)));
  attention_.resize(N, vc_.heads, vc_.head_dim());
  embed(w, in);
  for (const Block &B : blocks_) {
    if (cancel.load(std::memory_order_relaxed)) return false;
    norm(w, N, x_.data(), B.n1g, B.n1b, xn_.data());
    linear(w, B.qkv, k::VitHostAct::none, N, xn_.data(), nullptr, qkv_.data());
    rotate(w, in);
    w.for_ranges(vc_.heads, 1, [&](int64_t begin, int64_t end) { attention_.pack(qkv_.data(), static_cast<int>(begin), static_cast<int>(end)); });
    const int64_t cuts = pieces(N, kTaskRows);
    w.for_ranges(vc_.heads * cuts, 1, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        const int r = static_cast<int>(t % cuts) * kTaskRows;
        attention_.attend(isa_, qkv_.data(), o_.data(), static_cast<int>(t / cuts), r, std::min(N, r + kTaskRows));
      }
    });
    linear(w, B.proj, k::VitHostAct::none, N, o_.data(), x_.data(), y_.data());
    norm(w, N, y_.data(), B.n2g, B.n2b, xn_.data());
    linear(w, B.fc1, k::VitHostAct::gelu_tanh, N, xn_.data(), nullptr, h_.data());
    linear(w, B.fc2, k::VitHostAct::none, N, h_.data(), y_.data(), x_.data());
  }
  norm(w, N, x_.data(), mn_g_, mn_b_, xn_.data());  // per patch, then merge x merge patches are one row of the merger
  linear(w, m1_, k::VitHostAct::gelu_erf, T, xn_.data(), nullptr, h_.data());
  util::UninitVector<float> out(static_cast<size_t>(T) * static_cast<size_t>(vc_.out_hidden));
  linear(w, m2_, k::VitHostAct::none, T, h_.data(), nullptr, out.data());
  std::ranges::transform(out, rows, k::bf16_bits);
  return true;
}

}  // namespace xenithium::arch
