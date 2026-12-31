// Xenithium · NemoChonk's Pixtral vision tower on the cards: weights sharded by contiguous layer
// ranges, cooperative stage-wise encoding, and the batch of projected image rows copied to every card.
#include "xenithium/arch/nemochonk/vision_device.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "xenithium/kernels/residual/rmsnorm.hpp"

namespace xenithium::arch::nemochonk {

namespace k = kernels;
using Clock = std::chrono::steady_clock;

namespace {

constexpr size_t kScratchSlackBytes = 16 * 1024 * 1024;
double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// The released Q/K rows hold adjacent rotary pairs; vit_rope rotates (i, i + head_dim / 2), so move each head's
// even rows to the first half and odd rows to the second half before uploading (the Pixtral layout conversion).
void half_split_pairs(std::vector<uint16_t> &w, int heads, int hd, int cols) {
  std::vector<uint16_t> out(w.size());
  for (int h = 0; h < heads; ++h)
    for (int p = 0; p < hd / 2; ++p) {
      const int dst0 = h * hd + p, dst1 = h * hd + p + hd / 2;
      const int src0 = h * hd + 2 * p, src1 = src0 + 1;
      std::memcpy(out.data() + static_cast<size_t>(dst0) * cols, w.data() + static_cast<size_t>(src0) * cols,
                  static_cast<size_t>(cols) * 2);
      std::memcpy(out.data() + static_cast<size_t>(dst1) * cols, w.data() + static_cast<size_t>(src1) * cols,
                  static_cast<size_t>(cols) * 2);
    }
  w.swap(out);
}

class SiluMulK;
class MergeK;

sycl::event silu_mul(sycl::queue &q, int n, const kBf16 *gate, const kBf16 *up, kBf16 *out) {
  return q.parallel_for<SiluMulK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
    const float x = static_cast<float>(gate[i]), y = static_cast<float>(up[i]);
    const float a = static_cast<float>(static_cast<kBf16>(x / (1.0f + sycl::exp(-x))));
    out[i] = static_cast<kBf16>(a * y);
  });
}

// F.unfold's channel-major 2x2 window order: for each merged token, all four window positions of channel 0,
// then channel 1, etc. Input rows are row-major [patch][hidden].
sycl::event merge_windows(sycl::queue &q, int gh, int gw, int hidden, int merge, const kBf16 *x, kBf16 *out) {
  const int mw = gw / merge, groups = (gh / merge) * mw, width = hidden * merge * merge;
  return q.parallel_for<MergeK>(sycl::range<2>(static_cast<size_t>(groups), static_cast<size_t>(width)), [=](sycl::id<2> id) {
    const int t = static_cast<int>(id[0]), at = static_cast<int>(id[1]);
    const int h = at / (merge * merge), pos = at % (merge * merge), i = pos / merge, j = pos % merge;
    const int bh = t / mw, bw = t % mw;
    const int r = bh * merge + i, c = bw * merge + j;
    out[static_cast<size_t>(t) * width + at] = x[(static_cast<size_t>(r) * gw + c) * hidden + h];
  });
}

size_t layer_bytes(const VisionConfig &v) {
  const size_t H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter);
  return (4 * H * H + 3 * I * H + 2 * H) * 2;
}

size_t top_bytes(const VisionConfig &v) {
  const size_t H = static_cast<size_t>(v.hidden), O = static_cast<size_t>(v.out_hidden), M = static_cast<size_t>(v.merge * v.merge);
  return (H * static_cast<size_t>(v.patch_dim()) + H + H + H * M * H + O * H + O * O) * 2;
}

int layer_card(int l, int depth, int cards) { return std::min(cards - 1, l * cards / depth); }

size_t scratch_base_bytes(const VisionConfig &v, int max_patches) {
  const size_t N = static_cast<size_t>(max_patches), H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter);
  const size_t hd = static_cast<size_t>(v.head_dim());
  return (2 * N * H + N * H + 3 * N * H + N * H + 2 * N * H + N * H + 2 * N * I) * 2 +
         2 * N * (hd / 2) * 4 + sizeof(float) + kScratchSlackBytes;
}

size_t scratch_card0_bytes(const VisionConfig &v, int max_patches) {
  const size_t N = static_cast<size_t>(max_patches), H = static_cast<size_t>(v.hidden), O = static_cast<size_t>(v.out_hidden);
  const size_t M = static_cast<size_t>(v.merge * v.merge), T = N / M;
  return N * static_cast<size_t>(v.patch_dim()) * 2 + T * H * M * 2 + T * O * 2;
}

}  // namespace

struct NemoVisionTower::Card {
  int c = 0;
  // weights for the layers assigned to this card and, on card 0, the top tensors
  kBf16 *patch_w = nullptr, *ln_pre = nullptr, *pre_norm = nullptr, *merger_w = nullptr, *w_in = nullptr, *w_out = nullptr;
  struct Layer {
    kBf16 *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    kBf16 *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    kBf16 *attention_norm = nullptr, *ffn_norm = nullptr;
  };
  std::vector<Layer> layers;  // indexed by global layer; only its own entries are loaded
  bool has_layers = false;
  // scratch, sized at max_patches
  kBf16 *x[2] = {}, *xn = nullptr, *qkv = nullptr, *q = nullptr, *kv = nullptr, *attn = nullptr;
  kBf16 *mlp[2] = {};
  float *cs = nullptr, *sn = nullptr, *scale = nullptr;
  kBf16 *patches = nullptr, *merged = nullptr, *projected = nullptr;  // card 0 only
};

struct NemoVisionTower::Job {
  const VisionInput *in = nullptr;
  std::vector<void *> dst;
  uint64_t tag = 0;
  int N = 0;
  int stage = 0;  // 0 embed, 1 + 2*l attention, 2 + 2*l mlp, 2*depth + 1 merge
  int cur_card = 0, cur_idx = 1;
  int last_card = 0;
  int parts = 0;
  double total_ms = 0;
  double exchange_ms = 0, gather_ms = 0;
  double built0_ms = 0;
};

size_t NemoVisionTower::bytes_on(const VisionConfig &vc, int max_patches, int cards, int c) {
  if (cards <= 0 || c < 0 || c >= cards || max_patches <= 0) return 0;
  size_t bytes = scratch_base_bytes(vc, max_patches);
  if (c == 0) bytes += top_bytes(vc) + scratch_card0_bytes(vc, max_patches);
  for (int l = 0; l < vc.depth; ++l)
    if (layer_card(l, vc.depth, cards) == c) bytes += layer_bytes(vc);
  return bytes;
}

NemoVisionTower::NemoVisionTower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches)
    : fab_(fab), vc_(vc), max_patches_(max_patches) {
  if (!vc_.present) throw std::invalid_argument("nemochonk vision tower: the checkpoint has no vision_encoder");
  if (max_patches_ <= 0 || max_patches_ % (vc_.merge * vc_.merge))
    throw std::invalid_argument("nemochonk vision tower: max patches must be positive and divisible by merge^2");
  if (fab_.size() < 1) throw std::invalid_argument("nemochonk vision tower: no cards");
  for (size_t c = 0; c < fab_.size(); ++c) {
    cards_.push_back(std::make_unique<Card>());
    cards_.back()->c = static_cast<int>(c);
  }
  try {
    load_weights(ck);
    alloc_scratch();
    prepare_linears();
  } catch (...) {
    wait_all();
    for (void *p : owned_) fab_.release(p);
    throw;
  }
}

NemoVisionTower::~NemoVisionTower() {
  wait_all();
  for (void *p : owned_) fab_.release(p);
}

void *NemoVisionTower::device_alloc(int c, size_t bytes) {
  void *p = fab_.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096));
  if (!p) throw std::runtime_error("nemochonk vision: out of device memory on card " + std::to_string(c));
  owned_.push_back(p);
  return p;
}

void NemoVisionTower::wait(int c) const { fab_.compute(static_cast<size_t>(c)).wait(); }
void NemoVisionTower::wait_all() const {
  for (size_t c = 0; c < cards_.size(); ++c) wait(static_cast<int>(c));
}

void NemoVisionTower::load_weights(const model::Checkpoint &ck) {
  const int H = vc_.hidden, I = vc_.inter, O = vc_.out_hidden, M = vc_.merge * vc_.merge;
  std::vector<int> fds;
  for (const auto &s : ck.shards()) {
    const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      for (int open_fd : fds) ::close(open_fd);
      throw std::runtime_error("nemochonk vision: cannot open " + s.path);
    }
    fds.push_back(fd);
  }
  auto close_fds = [&] {
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
    fds.clear();
  };
  try {
    auto read_tensor = [&](const std::string &name, int64_t expected, bool rotate = false) {
      const model::TensorInfo &t = ck.at(name);
      if (t.dtype != model::DType::bf16)
        throw std::runtime_error("nemochonk vision: " + name + " is " + t.dtype_str + " (bf16 expected)");
      if (t.numel() != expected)
        throw std::runtime_error("nemochonk vision: " + name + " has " + std::to_string(t.numel()) + " elements, " +
                                 std::to_string(expected) + " expected");
      std::vector<uint16_t> out(static_cast<size_t>(t.numel()));
      size_t done = 0;
      while (done < t.bytes) {
        const ssize_t n = ::pread(fds[static_cast<size_t>(t.shard)], reinterpret_cast<char *>(out.data()) + done,
                                  t.bytes - done, static_cast<off_t>(t.offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("nemochonk vision: read failed for " + name);
        done += static_cast<size_t>(n);
      }
      if (rotate) half_split_pairs(out, vc_.heads, vc_.head_dim(), H);
      return out;
    };
    auto upload = [&](int c, const std::string &name, int64_t expected, bool rotate = false) -> kBf16 * {
      std::vector<uint16_t> host = read_tensor(name, expected, rotate);
      auto *p = static_cast<kBf16 *>(device_alloc(c, host.size() * 2));
      fab_.compute(static_cast<size_t>(c)).memcpy(p, host.data(), host.size() * 2).wait();
      return p;
    };

    Card &C0 = *cards_[0];
    C0.patch_w = upload(0, "vision_encoder.patch_conv.weight", static_cast<int64_t>(H) * vc_.patch_dim());
    C0.ln_pre = upload(0, "vision_encoder.ln_pre.weight", H);
    C0.pre_norm = upload(0, "pre_mm_projector_norm.weight", H);
    C0.merger_w = upload(0, "patch_merger.merging_layer.weight", static_cast<int64_t>(H) * H * M);
    C0.w_in = upload(0, "vision_language_adapter.w_in.weight", static_cast<int64_t>(O) * H);
    C0.w_out = upload(0, "vision_language_adapter.w_out.weight", static_cast<int64_t>(O) * O);

    for (int l = 0; l < vc_.depth; ++l) {
      const int c = layer_card(l, vc_.depth, static_cast<int>(cards_.size()));
      const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      auto &C = *cards_[static_cast<size_t>(c)];
      C.has_layers = true;
      if (C.layers.empty()) C.layers.resize(static_cast<size_t>(vc_.depth));
      Card::Layer &L = C.layers[static_cast<size_t>(l)];
      L.wq = upload(c, p + "attention.wq.weight", static_cast<int64_t>(H) * H, true);
      L.wk = upload(c, p + "attention.wk.weight", static_cast<int64_t>(H) * H, true);
      L.wv = upload(c, p + "attention.wv.weight", static_cast<int64_t>(H) * H);
      L.wo = upload(c, p + "attention.wo.weight", static_cast<int64_t>(H) * H);
      L.w1 = upload(c, p + "feed_forward.w1.weight", static_cast<int64_t>(I) * H);
      L.w2 = upload(c, p + "feed_forward.w2.weight", static_cast<int64_t>(H) * I);
      L.w3 = upload(c, p + "feed_forward.w3.weight", static_cast<int64_t>(I) * H);
      L.attention_norm = upload(c, p + "attention_norm.weight", H);
      L.ffn_norm = upload(c, p + "ffn_norm.weight", H);
    }
  } catch (...) {
    close_fds();
    throw;
  }
  close_fds();
}

void NemoVisionTower::alloc_scratch() {
  const int H = vc_.hidden, I = vc_.inter, O = vc_.out_hidden, M = vc_.merge * vc_.merge, N = max_patches_, T = N / M;
  const size_t angles = static_cast<size_t>(vc_.head_dim() / 2);
  for (auto &Cp : cards_) {
    Card &C = *Cp;
    const int c = C.c;
    for (auto &x : C.x) x = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * H * 2));
    C.xn = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * H * 2));
    C.qkv = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * 3 * H * 2));
    C.q = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * H * 2));
    C.kv = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * 2 * H * 2));
    C.attn = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * H * 2));
    for (auto &m : C.mlp) m = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * I * 2));
    C.cs = static_cast<float *>(device_alloc(c, static_cast<size_t>(N) * angles * 4));
    C.sn = static_cast<float *>(device_alloc(c, static_cast<size_t>(N) * angles * 4));
    C.scale = static_cast<float *>(device_alloc(c, sizeof(float)));
    if (c == 0) {
      C.patches = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(N) * vc_.patch_dim() * 2));
      C.merged = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(T) * H * M * 2));
      C.projected = static_cast<kBf16 *>(device_alloc(c, static_cast<size_t>(T) * O * 2));
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(vc_.head_dim()));
    fab_.compute(static_cast<size_t>(c)).memcpy(C.scale, &scale, sizeof scale).wait();
    if (cards_.size() > 1) {
      fab_.ready_for_peer_copies(static_cast<size_t>(c), C.x[0]);
      fab_.ready_for_peer_copies(static_cast<size_t>(c), C.x[1]);
    }
  }
}

void NemoVisionTower::prepare_linears() {
  const int H = vc_.hidden, I = vc_.inter, O = vc_.out_hidden, M = vc_.merge * vc_.merge;
  const auto lin = [](int n, int k, int lda, int ldo, bool residual, k::VitAct act) {
    return k::VitLinearShape{.n = n, .k = k, .lda = lda, .ldo = ldo, .act = act, .bias = false, .residual = residual};
  };
  const k::VitLinearShape embed = lin(H, vc_.patch_dim(), vc_.patch_dim(), H, false, k::VitAct::none);
  const k::VitLinearShape qkv = lin(H, H, H, 3 * H, false, k::VitAct::none);
  const k::VitLinearShape proj = lin(H, H, H, H, true, k::VitAct::none);
  const k::VitLinearShape fc1 = lin(I, H, H, I, false, k::VitAct::none);
  const k::VitLinearShape fc2 = lin(H, I, I, H, true, k::VitAct::none);
  const k::VitLinearShape merger = lin(H, H * M, H * M, H, false, k::VitAct::none);
  const k::VitLinearShape w_in = lin(O, H, H, O, false, vc_.projector_gelu_tanh ? k::VitAct::gelu_tanh : k::VitAct::gelu_erf);
  const k::VitLinearShape w_out = lin(O, O, O, O, false, k::VitAct::none);

  const int merged = max_patches_ / M;
  const auto t0 = Clock::now();
  std::vector<std::exception_ptr> errors(cards_.size());
  {
    std::vector<std::jthread> threads;
    for (size_t i = 0; i < cards_.size(); ++i)
      threads.emplace_back([&, i] {
        try {
          const Card &C = *cards_[i];
          sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
          std::vector<k::VitLinearShape> trunk, top;
          if (C.has_layers) trunk = {qkv, proj, fc1, fc2};
          if (C.c == 0) top = {embed};
          if (!top.empty()) k::vit_linear_prepare(q, top, max_patches_);
          if (!trunk.empty()) k::vit_linear_prepare(q, trunk, max_patches_);
          if (C.c == 0) {
            const std::array<k::VitLinearShape, 3> merge_shapes{merger, w_in, w_out};
            k::vit_linear_prepare(q, merge_shapes, merged);
          }
        } catch (...) {
          errors[i] = std::current_exception();
        }
      });
  }
  for (const auto &e : errors)
    if (e) std::rethrow_exception(e);
  std::fprintf(stderr, "nemochonk vision: oneDNN kernels of the tower's linears for 1 .. %d patches made on %zu card(s) in %.0f ms\n",
               max_patches_, cards_.size(), ms_between(t0, Clock::now()));
}

void NemoVisionTower::transfer(int from, int to, int src_idx, Job &j, double &exchange_ms) {
  if (from == to) return;
  const auto t0 = Clock::now();
  wait(from);
  wait(to);
  const size_t bytes = static_cast<size_t>(j.N) * static_cast<size_t>(vc_.hidden) * 2;
  fab_.compute(static_cast<size_t>(from)).memcpy(cards_[static_cast<size_t>(to)]->x[0],
                                                cards_[static_cast<size_t>(from)]->x[src_idx], bytes);
  wait(from);
  wait(to);
  exchange_ms += ms_between(t0, Clock::now());
}

void NemoVisionTower::run_unit(Job &j) {
  const int N = j.N, H = vc_.hidden, I = vc_.inter, O = vc_.out_hidden, M = vc_.merge * vc_.merge;
  const int heads = vc_.heads, hd = vc_.head_dim();
  const auto lin = [](int n, int k, int lda, int ldo, bool residual = false, k::VitAct act = k::VitAct::none) {
    return k::VitLinearShape{.n = n, .k = k, .lda = lda, .ldo = ldo, .act = act, .bias = false, .residual = residual};
  };
  const int merge_stage = 2 * vc_.depth + 1;
  if (j.stage == 0) {
    // The image's RoPE tables go to every card: each card's layers rotate their own rows.
    for (size_t c = 0; c < cards_.size(); ++c) {
      Card &C = *cards_[c];
      sycl::queue &q = fab_.compute(c);
      q.memcpy(C.cs, j.in->rope_cos.data(), static_cast<size_t>(N) * (hd / 2) * 4);
      q.memcpy(C.sn, j.in->rope_sin.data(), static_cast<size_t>(N) * (hd / 2) * 4);
    }
    Card &C = *cards_[0];
    sycl::queue &q = fab_.compute(0);
    q.memcpy(C.patches, j.in->patches.data(), static_cast<size_t>(N) * vc_.patch_dim() * 2);
    k::vit_linear(q, N, lin(H, vc_.patch_dim(), vc_.patch_dim(), H), C.patches, C.patch_w, nullptr, nullptr, C.x[0]);
    k::rms_norm(q, N, H, C.x[0], nullptr, nullptr, C.ln_pre, 1e-5f, C.x[1], 2);
    j.cur_card = 0;
    j.cur_idx = 1;
    j.last_card = 0;
    j.stage = 1;
    return;
  }
  if (j.stage == merge_stage) {
    if (j.cur_card != 0) {
      transfer(j.cur_card, 0, j.cur_idx, j, j.exchange_ms);
      j.cur_card = 0;
      j.cur_idx = 0;
    }
    Card &C = *cards_[0];
    sycl::queue &q = fab_.compute(0);
    const int T = N / M;
    kBf16 *cur = C.x[j.cur_idx];
    k::rms_norm(q, N, H, cur, nullptr, nullptr, C.pre_norm, 1e-5f, C.xn, 2);
    merge_windows(q, j.in->gh, j.in->gw, H, vc_.merge, C.xn, C.merged);
    k::vit_linear(q, T, lin(H, H * M, H * M, H), C.merged, C.merger_w, nullptr, nullptr, C.x[0]);
    k::vit_linear(q, T, lin(O, H, H, O, false, vc_.projector_gelu_tanh ? k::VitAct::gelu_tanh : k::VitAct::gelu_erf),
                  C.x[0], C.w_in, nullptr, nullptr, C.projected);
    k::vit_linear(q, T, lin(O, O, O, O), C.projected, C.w_out, nullptr, nullptr, static_cast<kBf16 *>(j.dst[0]));
    wait(0);
    const auto t0 = Clock::now();
    const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(O) * 2;
    for (size_t c = 1; c < j.dst.size(); ++c) fab_.compute(0).memcpy(j.dst[c], j.dst[0], bytes);
    wait_all();
    j.gather_ms += ms_between(t0, Clock::now());
    j.last_card = 0;
    j.stage = merge_stage + 1;
    return;
  }
  const int l = (j.stage - 1) / 2;
  const int phase = (j.stage - 1) % 2;
  const int tc = layer_card(l, vc_.depth, static_cast<int>(cards_.size()));
  if (phase == 0 && tc != j.cur_card) {
    transfer(j.cur_card, tc, j.cur_idx, j, j.exchange_ms);
    j.cur_card = tc;
    j.cur_idx = 0;
  }
  Card &C = *cards_[static_cast<size_t>(tc)];
  const auto &L = C.layers[static_cast<size_t>(l)];
  sycl::queue &q = fab_.compute(static_cast<size_t>(tc));
  kBf16 *cur = C.x[j.cur_idx];
  kBf16 *tmp = C.x[j.cur_idx ^ 1];
  if (phase == 0) {
    k::rms_norm(q, N, H, cur, nullptr, nullptr, L.attention_norm, 1e-5f, C.xn, 2);
    const auto qkv_shape = lin(H, H, H, 3 * H);
    k::vit_linear(q, N, qkv_shape, C.xn, L.wq, nullptr, nullptr, C.qkv);
    k::vit_linear(q, N, qkv_shape, C.xn, L.wk, nullptr, nullptr, C.qkv + H);
    k::vit_linear(q, N, qkv_shape, C.xn, L.wv, nullptr, nullptr, C.qkv + 2 * H);
    k::vit_rope(q, N, heads, hd, C.cs, C.sn, {.data = C.qkv, .row_words = 3 * H},
                {.data = C.q, .row_words = H}, {.data = C.kv, .row_words = 2 * H});
    k::vit_attention(q, N, heads, hd, {.data = C.q, .row_words = H}, {.data = C.kv, .row_words = 2 * H}, C.scale, C.attn);
    k::vit_linear(q, N, lin(H, H, H, H, true), C.attn, L.wo, nullptr, cur, tmp);
  } else {
    k::rms_norm(q, N, H, cur, nullptr, nullptr, L.ffn_norm, 1e-5f, C.xn, 2);
    const auto up_shape = lin(I, H, H, I);
    k::vit_linear(q, N, up_shape, C.xn, L.w1, nullptr, nullptr, C.mlp[0]);
    k::vit_linear(q, N, up_shape, C.xn, L.w3, nullptr, nullptr, C.mlp[1]);
    silu_mul(q, N * I, C.mlp[0], C.mlp[1], C.mlp[0]);
    k::vit_linear(q, N, lin(H, I, I, H, true), C.mlp[0], L.w2, nullptr, cur, tmp);
  }
  j.cur_idx ^= 1;
  j.last_card = tc;
  ++j.stage;
}

void NemoVisionTower::encode_begin(const VisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  if (job_) throw std::logic_error("nemochonk vision tower: an encode is under way");
  const int N = in.patches_n(), group = vc_.merge * vc_.merge;
  if (N <= 0 || N > max_patches_ || N % group)
    throw std::invalid_argument("nemochonk vision tower: image patches do not fit the tower capacity");
  if (dst.size() != fab_.size())
    throw std::invalid_argument("nemochonk vision tower: image rows do not cover the fabric");
  auto j = std::make_unique<Job>();
  j->in = &in, j->dst = dst, j->tag = tag, j->N = N;
  j->built0_ms = k::vit_build_totals().ms;
  job_ = std::move(j);
}

bool NemoVisionTower::encode_advance(double budget_ms) {
  if (!job_) throw std::logic_error("nemochonk vision tower: encode_advance without an encode under way");
  const auto t0 = Clock::now();
  bool ran = false;
  for (;;) {
    run_unit(*job_);
    ran = true;
    const int merge_done = 2 * vc_.depth + 2;
    if (job_->stage >= merge_done) {
      wait_all();
      job_->total_ms += ms_between(t0, Clock::now());
      ++job_->parts;
      EncodeTimes t;
      t.total_ms = job_->total_ms;
      t.cards = static_cast<int>(cards_.size());
      t.parts = job_->parts;
      t.exchange_ms = job_->exchange_ms;
      t.gather_ms = job_->gather_ms;
      t.build_ms = k::vit_build_totals().ms - job_->built0_ms;
      const uint64_t tag = job_->tag;
      finished_.push_back({.tag = tag, .times = t});
      job_.reset();
      return true;
    }
    if (budget_ms > 0) {
      wait(job_->last_card);
      if (ms_between(t0, Clock::now()) >= budget_ms) break;
    }
  }
  if (ran) {
    job_->total_ms += ms_between(t0, Clock::now());
    ++job_->parts;
    if (budget_ms > 0) wait(job_->last_card);
  }
  return false;
}

std::vector<NemoVisionTower::Finished> NemoVisionTower::take_finished() { return std::exchange(finished_, {}); }

void NemoVisionTower::encode_drop() {
  if (!job_) return;
  wait_all();  // queued work finishes before the scratch and host input are free
  job_.reset();
}

}  // namespace xenithium::arch::nemochonk
