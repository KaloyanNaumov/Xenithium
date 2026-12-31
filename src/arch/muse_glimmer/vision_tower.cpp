// Muse Glimmer vision tower, DEVICE side: load model.vision_tower.* / model.vision_adapter.* /
// model.vision_projection.* from the BF16 checkpoint and run the 50-block tower in the exact order of the spec.
// Host tables come from arch/muse_glimmer/vision.hpp (muse_grid_embed / muse_window_permute / muse_rope /
// muse_merge_indices); the shared linears / LayerNorm / SDPA / gelu-erf come from kernels/encoder/vit.hpp.
#include "xenithium/arch/muse_glimmer/vision_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/vision.hpp"

namespace xenithium::arch::muse_glimmer {

namespace {

namespace k = kernels;
using kB = kBf16;

const std::string kTower = "model.vision_tower.";
constexpr double kLnEps = 1e-5;
constexpr double kRmsEps = 1e-5;

// Checkpoint tensors are stored at absolute file offsets; read one BF16 tensor into host raw bits.
void read_tensor(const model::Checkpoint &ck, const std::string &name, std::vector<uint16_t> &out, int64_t expect) {
  const model::TensorInfo &t = ck.at(name);
  if (t.dtype != model::DType::bf16) throw std::runtime_error("muse vision tower: " + name + " is " + t.dtype_str + " (bf16 expected)");
  if (t.numel() != expect)
    throw std::runtime_error("muse vision tower: " + name + " has " + std::to_string(t.numel()) + " elements, " +
                             std::to_string(expect) + " expected");
  out.resize(static_cast<size_t>(t.numel()));
  const int fd = ::open(ck.shards()[static_cast<size_t>(t.shard)].path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("muse vision tower: cannot open " + ck.shards()[static_cast<size_t>(t.shard)].path);
  size_t done = 0;
  while (done < t.bytes) {
    const ssize_t r = ::pread(fd, reinterpret_cast<char *>(out.data()) + done, t.bytes - done, static_cast<off_t>(t.offset + done));
    if (r <= 0) {
      ::close(fd);
      throw std::runtime_error("muse vision tower: read failed for " + name);
    }
    done += static_cast<size_t>(r);
  }
  ::close(fd);
}

int64_t dim(const model::Checkpoint &ck, const std::string &name, size_t axis) {
  const model::TensorInfo &t = ck.at(name);
  if (axis >= t.shape.size()) throw std::runtime_error("muse vision tower: " + name + " has no axis " + std::to_string(axis));
  return t.shape[axis];
}

// The tower's linear layers: over every patch, and over the merged rows. One definition for the encode and for the kernels
// made at load.
struct Linears {
  k::VitLinearShape embed, qkv, proj, fc1, fc2;  // rows = patches
  k::VitLinearShape a1, a2, out;                 // rows = merged tokens
};
Linears linears_of(const MuseVisionConfig &vc) {
  const int H = vc.hidden, P = vc.projector_hidden, patch = vc.temporal * vc.patch * vc.patch * 3;
  using A = k::VitAct;
  return {.embed = {.n = H, .k = patch, .lda = patch, .ldo = H, .act = A::none, .bias = false, .residual = false},
          .qkv = {.n = H, .k = H, .lda = H, .ldo = 3 * H, .act = A::none, .bias = true, .residual = false},
          .proj = {.n = H, .k = H, .lda = H, .ldo = H, .act = A::none, .bias = true, .residual = true},
          .fc1 = {.n = vc.inter, .k = H, .lda = H, .ldo = vc.inter, .act = A::gelu_erf, .bias = true, .residual = false},
          .fc2 = {.n = H, .k = vc.inter, .lda = vc.inter, .ldo = H, .act = A::none, .bias = true, .residual = true},
          .a1 = {.n = P, .k = vc.merged_dim(), .lda = vc.merged_dim(), .ldo = P, .act = A::gelu_erf, .bias = false, .residual = false},
          .a2 = {.n = P, .k = P, .lda = P, .ldo = P, .act = A::gelu_erf, .bias = false, .residual = false},
          .out = {.n = kMuseVisionProjectionOut, .k = P, .lda = P, .ldo = kMuseVisionProjectionOut, .act = A::none, .bias = false, .residual = false}};
}

}  // namespace

struct MuseVisionTower::Card {
  int c = 0;
  // weights (device, card-local) — the linear weights stay in the checkpoint's own [n][k] layout.
  kB *patch_w = nullptr;
  float *ln_pre_g = nullptr, *ln_pre_b = nullptr, *ln_post_g = nullptr, *ln_post_b = nullptr;
  struct Block {
    float *n1g = nullptr, *n1b = nullptr, *n2g = nullptr, *n2b = nullptr;
    kB *qw = nullptr, *qb = nullptr, *kw = nullptr, *kb = nullptr, *vw = nullptr, *vb = nullptr;
    kB *pw = nullptr, *pb = nullptr, *fc1w = nullptr, *fc1b = nullptr, *fc2w = nullptr, *fc2b = nullptr;
  };
  std::vector<Block> blocks;
  kB *adapter_fc1 = nullptr, *adapter_fc2 = nullptr, *projection = nullptr;
  // scratch (sized at max_patches); the tables are uploaded per encode.
  kB *patches = nullptr, *x[2] = {nullptr, nullptr}, *xn = nullptr, *xsrc = nullptr;
  kB *qkv = nullptr, *attn_o = nullptr, *mlp = nullptr, *merged = nullptr;
  kB *a1 = nullptr, *a2 = nullptr, *proj_out = nullptr;
  float *pos_table = nullptr;  // the [1024][1536] position grid in f32
  float *grid = nullptr;       // [slots][1536] bilinear sample from muse_grid_embed
  float *cs[2] = {nullptr, nullptr}, *sn[2] = {nullptr, nullptr};  // 0: window, 1: full
  int32_t *idx[2] = {nullptr, nullptr}, *inv[2] = {nullptr, nullptr}, *cuw[2] = {nullptr, nullptr};
  int32_t *merge_idx = nullptr;
  float *attn_scale = nullptr;
};

// One encode under way: its tables and the next unit (-1 the embedding, 0 .. layers - 1 the blocks, layers the merge).
struct MuseVisionTower::Job {
  const MuseVisionInput *in = nullptr;
  std::vector<void *> dst;
  int slots = 0, merged = 0;
  MusePermute perm[2];  // 0: window, 1: full
  int prev_perm = -1;
  int next = -1;
  uint64_t tag = 0;   // the store's name for it (take_finished)
  EncodeTimes times{};  // its wall time over its parts so far
};

size_t MuseVisionTower::bytes_on(const MuseVisionConfig &vc, int max_patches, int cards, int c,
                                 const MuseVisionTowerOptions &) {
  (void)cards;
  if (c < 0 || max_patches <= 0) return 0;
  const int64_t H = vc.hidden, I = vc.inter, P = vc.projector_hidden, M = vc.merged_dim();
  const int64_t O = kMuseVisionProjectionOut;
  const int64_t patch_k = static_cast<int64_t>(vc.temporal) * vc.patch * vc.patch * 3;
  // Weights, in bytes, matching load_weights(): bf16 matrices/biases, f32 LayerNorm gains/biases and the f32 grid table.
  size_t weights = static_cast<size_t>(H * patch_k) * 2 +
                   static_cast<size_t>(vc.pos_height) * vc.pos_width * H * 4 + 16 * H;  // patch + pos + ln_pre/post
  for (int l = 0; l < vc.layers; ++l) {
    (void)l;
    weights += 16 * H + 8 * H * H + 8 * H + static_cast<size_t>(I * H + I) * 2 + static_cast<size_t>(H * I + H) * 2;
  }
  weights += static_cast<size_t>(2 * P * M + O * P) * 2;  // adapter fc1/fc2 + biasless projection
  // Scratch, in bytes, matching alloc_scratch() exactly (rows = max_patches temporal groups).
  const size_t rows = static_cast<size_t>(max_patches), rh = rows * H, rp = rows * patch_k;
  size_t scratch = rp * 2 + 2 * rh * 2 + rh * 2 + rh * 2 + rh * 3 * 2 + rh * 2 +
                   rows * static_cast<size_t>(I) * 2 + rows * static_cast<size_t>(M) * 2 +
                   rows * static_cast<size_t>(P) * 2 * 2 + rows * static_cast<size_t>(O) * 2 + rh * 4 +
                   4 * rh * 4 + 4 * rows * 4 + 2 * (rows + 2) * 4 + rows * 4 + 4;
  return weights + scratch;
}

size_t MuseVisionTower::bytes(int c) const { return bytes_on(vc_, max_patches_, static_cast<int>(fab_.size()), c, opts_); }

MuseVisionTower::MuseVisionTower(Fabric &fab, const model::Checkpoint &ck, const MuseVisionConfig &vc, int max_patches,
                                 MuseVisionTowerOptions opts)
    : fab_(fab), vc_(vc), max_patches_(max_patches), opts_(opts) {
  if (max_patches <= 0) throw std::invalid_argument("muse vision tower: max_patches must be positive");
  // One card runs the tower; the merged rows are copied to every card's pool. Holding the weights on every card
  // keeps the load uniform with the other vision archs (and makes a future row split cheap).
  for (size_t c = 0; c < fab.size(); ++c) {
    cards_.push_back(std::make_unique<Card>());
    cards_.back()->c = static_cast<int>(c);
  }
  out_proj_ = static_cast<int>(dim(ck, "model.vision_projection.weight", 0));
  load_weights(ck);
  alloc_scratch();
  prepare_linears();
}

// The kernels of the linears for every row count an image can have, made now and not at the first image of a new size,
// when the KV pool has taken what was free.
void MuseVisionTower::prepare_linears() {
  const Linears l = linears_of(vc_);
  const k::VitLinearShape trunk[] = {l.embed, l.qkv, l.proj, l.fc1, l.fc2}, merger[] = {l.a1, l.a2, l.out};
  const double ms = k::vit_linear_prepare(fab_.compute(0), trunk, max_patches_) +
                    k::vit_linear_prepare(fab_.compute(0), merger, max_patches_ / (vc_.merge * vc_.merge));
  std::fprintf(stderr, "muse vision: oneDNN kernels of the tower's linears for 1 .. %d patches made in %.0f ms\n", max_patches_, ms);
}

MuseVisionTower::~MuseVisionTower() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (void *p : owned_) fab_.release(p);
}

void *MuseVisionTower::device_alloc(int c, size_t bytes) {
  void *p = fab_.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096));
  if (!p) throw std::runtime_error("muse vision tower: out of device memory on card " + std::to_string(c));
  owned_.push_back(p);
  return p;
}

void MuseVisionTower::wait(int c) const { fab_.compute(static_cast<size_t>(c)).wait(); }

void MuseVisionTower::load_weights(const model::Checkpoint &ck) {
  const int64_t H = vc_.hidden, I = vc_.inter;
  const int64_t patch_k = static_cast<int64_t>(vc_.temporal) * vc_.patch * vc_.patch * 3;
  std::vector<uint16_t> buf;
  auto bf16_on_cards = [&](const std::string &name, int64_t n) {
    read_tensor(ck, name, buf, n);
    std::vector<kB *> out;
    for (const auto &Cp : cards_) {
      kB *p = static_cast<kB *>(device_alloc(Cp->c, buf.size() * 2));
      fab_.compute(static_cast<size_t>(Cp->c)).memcpy(p, buf.data(), buf.size() * 2);
      out.push_back(p);
    }
    for (size_t c = 0; c < cards_.size(); ++c) wait(static_cast<int>(c));
    return out;
  };
  auto f32_on_cards = [&](const std::string &name, int64_t n) {
    read_tensor(ck, name, buf, n);
    std::vector<float> f(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) f[i] = k::bf16_value(buf[i]);
    std::vector<float *> out;
    for (const auto &Cp : cards_) {
      float *p = static_cast<float *>(device_alloc(Cp->c, f.size() * 4));
      fab_.compute(static_cast<size_t>(Cp->c)).memcpy(p, f.data(), f.size() * 4);
      out.push_back(p);
    }
    for (size_t c = 0; c < cards_.size(); ++c) wait(static_cast<int>(c));
    return out;
  };

  const auto patch_w = bf16_on_cards(kTower + "patch_embedder.patch_embedding.weight", H * patch_k);
  const auto lpre_g = f32_on_cards(kTower + "ln_pre.weight", H), lpre_b = f32_on_cards(kTower + "ln_pre.bias", H);
  const auto lpost_g = f32_on_cards(kTower + "ln_post.weight", H), lpost_b = f32_on_cards(kTower + "ln_post.bias", H);
  const int64_t pos_n = static_cast<int64_t>(vc_.pos_height) * vc_.pos_width * H;
  host_pos_.resize(static_cast<size_t>(pos_n));
  {
    const auto &t = ck.at(kTower + "patch_embedder.position_embedding_table.weight");
    if (t.dtype != model::DType::bf16 || t.numel() != pos_n)
      throw std::runtime_error("muse vision tower: position_embedding_table.weight is not [pos_h][pos_w][hidden] bf16");
    // widened to f32 once for both the card and the host muse_grid_embed call.
    read_tensor(ck, kTower + "patch_embedder.position_embedding_table.weight", buf, pos_n);
    for (size_t i = 0; i < buf.size(); ++i) host_pos_[i] = k::bf16_value(buf[i]);
  }
  const auto pos = [&] {
    std::vector<float *> out;
    for (const auto &Cp : cards_) {
      float *p = static_cast<float *>(device_alloc(Cp->c, host_pos_.size() * 4));
      fab_.compute(static_cast<size_t>(Cp->c)).memcpy(p, host_pos_.data(), host_pos_.size() * 4);
      out.push_back(p);
    }
    for (size_t c = 0; c < cards_.size(); ++c) wait(static_cast<int>(c));
    return out;
  }();

  std::vector<std::vector<Card::Block>> all(cards_.size());
  for (int l = 0; l < vc_.layers; ++l) {
    const std::string p = kTower + "layers." + std::to_string(l) + ".";
    const auto n1g = f32_on_cards(p + "norm1.weight", H), n1b = f32_on_cards(p + "norm1.bias", H);
    const auto n2g = f32_on_cards(p + "norm2.weight", H), n2b = f32_on_cards(p + "norm2.bias", H);
    const auto qw = bf16_on_cards(p + "attn.q_proj.weight", H * H), qb = bf16_on_cards(p + "attn.q_proj.bias", H);
    const auto kw = bf16_on_cards(p + "attn.k_proj.weight", H * H), kb = bf16_on_cards(p + "attn.k_proj.bias", H);
    const auto vw = bf16_on_cards(p + "attn.v_proj.weight", H * H), vb = bf16_on_cards(p + "attn.v_proj.bias", H);
    const auto pw = bf16_on_cards(p + "attn.proj.weight", H * H), pb = bf16_on_cards(p + "attn.proj.bias", H);
    const auto f1w = bf16_on_cards(p + "mlp.fc1.weight", I * H), f1b = bf16_on_cards(p + "mlp.fc1.bias", I);
    const auto f2w = bf16_on_cards(p + "mlp.fc2.weight", H * I), f2b = bf16_on_cards(p + "mlp.fc2.bias", H);
    for (size_t c = 0; c < cards_.size(); ++c)
      all[c].push_back({.n1g = n1g[c], .n1b = n1b[c], .n2g = n2g[c], .n2b = n2b[c],
                        .qw = qw[c], .qb = qb[c], .kw = kw[c], .kb = kb[c], .vw = vw[c], .vb = vb[c],
                        .pw = pw[c], .pb = pb[c], .fc1w = f1w[c], .fc1b = f1b[c], .fc2w = f2w[c], .fc2b = f2b[c]});
  }
  const auto a1 = bf16_on_cards("model.vision_adapter.fc1.weight", static_cast<int64_t>(vc_.projector_hidden) * vc_.merged_dim());
  const auto a2 = bf16_on_cards("model.vision_adapter.fc2.weight", static_cast<int64_t>(vc_.projector_hidden) * vc_.projector_hidden);
  const auto proj = bf16_on_cards("model.vision_projection.weight", static_cast<int64_t>(out_proj_) * vc_.projector_hidden);
  // model.perception_emb_norm carries NO tensors: the final RMS norm is weightless (eps 1e-5).

  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &C = *cards_[c];
    C.patch_w = patch_w[c];
    C.ln_pre_g = lpre_g[c]; C.ln_pre_b = lpre_b[c];
    C.ln_post_g = lpost_g[c]; C.ln_post_b = lpost_b[c];
    C.pos_table = pos[c];
    C.blocks = std::move(all[c]);
    C.adapter_fc1 = a1[c]; C.adapter_fc2 = a2[c]; C.projection = proj[c];
  }
}

void MuseVisionTower::alloc_scratch() {
  const size_t rows = static_cast<size_t>(max_patches_);
  const int H = vc_.hidden, P = vc_.temporal * vc_.patch * vc_.patch * 3;
  const size_t rh = rows * static_cast<size_t>(H), rp = rows * static_cast<size_t>(P);
  const float scale = 1.f / std::sqrt(static_cast<float>(vc_.head_dim()));
  for (auto &Cp : cards_) {
    Card &C = *Cp;
    C.patches = static_cast<kB *>(device_alloc(C.c, rp * 2));
    for (auto &x : C.x) x = static_cast<kB *>(device_alloc(C.c, rh * 2));
    C.xn = static_cast<kB *>(device_alloc(C.c, rh * 2));
    C.xsrc = static_cast<kB *>(device_alloc(C.c, rh * 2));
    C.qkv = static_cast<kB *>(device_alloc(C.c, rh * 3 * 2));
    C.attn_o = static_cast<kB *>(device_alloc(C.c, rh * 2));
    C.mlp = static_cast<kB *>(device_alloc(C.c, rows * static_cast<size_t>(vc_.inter) * 2));
    C.merged = static_cast<kB *>(device_alloc(C.c, rows * static_cast<size_t>(vc_.merged_dim()) * 2));
    C.a1 = static_cast<kB *>(device_alloc(C.c, rows * static_cast<size_t>(vc_.projector_hidden) * 2));
    C.a2 = static_cast<kB *>(device_alloc(C.c, rows * static_cast<size_t>(vc_.projector_hidden) * 2));
    C.proj_out = static_cast<kB *>(device_alloc(C.c, rows * static_cast<size_t>(out_proj_) * 2));
    C.grid = static_cast<float *>(device_alloc(C.c, rh * 4));
    for (int k = 0; k < 2; ++k) {
      C.cs[k] = static_cast<float *>(device_alloc(C.c, rh * 4));
      C.sn[k] = static_cast<float *>(device_alloc(C.c, rh * 4));
      C.idx[k] = static_cast<int32_t *>(device_alloc(C.c, rows * 4));
      C.inv[k] = static_cast<int32_t *>(device_alloc(C.c, rows * 4));
      C.cuw[k] = static_cast<int32_t *>(device_alloc(C.c, (rows + 2) * 4));
    }
    C.merge_idx = static_cast<int32_t *>(device_alloc(C.c, rows * 4));
    C.attn_scale = static_cast<float *>(device_alloc(C.c, sizeof(float)));
    fab_.compute(static_cast<size_t>(C.c)).memcpy(C.attn_scale, &scale, sizeof scale);
  }
  for (size_t c = 0; c < cards_.size(); ++c) wait(static_cast<int>(c));
}

uint64_t MuseVisionInput::content_key() const { return model::content_hash(patches, gh, gw, video); }

void MuseVisionTower::encode_begin(const MuseVisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  if (job_) throw std::logic_error("muse vision tower: an encode is under way");
  if (dst.size() != fab_.size()) throw std::invalid_argument("muse vision tower: rows on " + std::to_string(dst.size()) + " cards, the fabric has " +
                                                             std::to_string(fab_.size()));
  const int gh = in.gh, gw = in.gw, frames = in.frames;
  const int per = gh * gw, slots = per * frames;
  if (frames <= 0 || per <= 0 || (gh % vc_.merge) || (gw % vc_.merge) || slots > max_patches_)
    throw std::invalid_argument("muse vision tower: an image does not fit the tower's scratch");
  job_ = std::make_unique<Job>();
  job_->in = &in, job_->dst = dst, job_->slots = slots, job_->merged = slots / (vc_.merge * vc_.merge);
  job_->tag = tag;
  job_->times.cards = 1;
}

bool MuseVisionTower::encode_advance(double budget_ms) {
  if (!job_) throw std::logic_error("muse vision tower: encode_advance without an encode under way");
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  Job &j = *job_;
  ++j.times.parts;
  const auto part_ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
  for (double unit_ms = 0;;) {
    const auto u0 = Clock::now();
    if (j.next < 0) embed_part(j);
    else if (j.next < vc_.layers) block_part(j);
    else merge_part(j);
    if (++j.next > vc_.layers) {
      j.times.total_ms += part_ms();
      finished_.push_back({.tag = j.tag, .times = j.times});
      job_.reset();
      return true;
    }
    if (budget_ms <= 0) continue;
    wait(0);  // a part ends with the card idle, and the unit's time says whether another fits
    const auto now = Clock::now();
    unit_ms = std::chrono::duration<double, std::milli>(now - u0).count();
    if (std::chrono::duration<double, std::milli>(now - t0).count() + unit_ms > budget_ms) {
      j.times.total_ms += part_ms();
      return false;
    }
  }
}

void MuseVisionTower::encode_drop() {
  if (!job_) return;
  wait(0);  // the units queued finish before the scratch is free
  job_.reset();
}

// The host tables, the upload, the patch embedding.
void MuseVisionTower::embed_part(Job &j) {
  const MuseVisionInput &in = *j.in;
  const int H = vc_.hidden, hd = vc_.head_dim();
  const int gh = in.gh, gw = in.gw, frames = in.frames, per = gh * gw, slots = j.slots, merged = j.merged;
  Card &C = *cards_[0];
  sycl::queue &q = fab_.compute(0);
  const size_t rh = static_cast<size_t>(slots) * static_cast<size_t>(H);

  // ---- consume the host tables ------------------------------------------------------------------------------
  // host_pos_ was widened to f32 once at load; the card copy is kept for parity with the other towers but the
  // bilinear sample itself is a host table (muse_grid_embed), uploaded as f32 for the grid-add kernel.
  if (host_pos_.empty()) throw std::logic_error("muse vision tower: the host position table was not cached at load");
  std::vector<float> grid_one(static_cast<size_t>(per) * static_cast<size_t>(H));
  muse_grid_embed(gh, gw, host_pos_, vc_.pos_width, H, grid_one);
  std::vector<float> grid_all(rh);
  for (int f = 0; f < frames; ++f)
    std::copy(grid_one.begin(), grid_one.end(), grid_all.begin() + static_cast<size_t>(f) * per * static_cast<size_t>(H));

  MusePermute &pw = j.perm[0], &pf = j.perm[1];
  pw = muse_window_permute(frames, gh, gw, kMuseVisionWindow, false);
  pf = muse_window_permute(frames, gh, gw, kMuseVisionWindow, true);
  const MuseRope rw = muse_rope(pw.pos, vc_.rope_theta, hd);
  const MuseRope rf = muse_rope(pf.pos, vc_.rope_theta, hd);
  const std::vector<int> mi = muse_merge_indices(gh, gw);
  if (pw.idx.size() != static_cast<size_t>(slots) || pf.idx.size() != static_cast<size_t>(slots) ||
      rw.cos.size() != static_cast<size_t>(slots) * hd || rf.cos.size() != static_cast<size_t>(slots) * hd ||
      mi.size() != static_cast<size_t>(per))
    throw std::logic_error("muse vision tower: the host tables have the wrong size");

  std::vector<int32_t> merge_all(static_cast<size_t>(merged) * 4);
  for (int f = 0; f < frames; ++f)
    for (size_t j = 0; j < mi.size(); ++j) merge_all[static_cast<size_t>(f) * mi.size() + j] = static_cast<int32_t>(mi[j] + f * per);

  auto up = [&](void *dev, const void *host, size_t bytes) { q.memcpy(dev, host, bytes); };
  up(C.patches, in.patches.data(), in.patches.size() * 2);
  up(C.grid, grid_all.data(), grid_all.size() * 4);
  for (int k = 0; k < 2; ++k) {
    const MusePermute &p = k == 0 ? pw : pf;
    const MuseRope &r = k == 0 ? rw : rf;
    up(C.idx[k], p.idx.data(), p.idx.size() * 4);
    up(C.inv[k], p.inv.data(), p.inv.size() * 4);
    up(C.cuw[k], p.cuw.data(), p.cuw.size() * 4);
    up(C.cs[k], r.cos.data(), r.cos.size() * 4);
    up(C.sn[k], r.sin.data(), r.sin.size() * 4);
  }
  up(C.merge_idx, merge_all.data(), merge_all.size() * 4);
  wait(0);

  // ---- patch linear -> grid add -> biased ln_pre -----------------------------------------------------------
  k::vit_linear(q, slots, linears_of(vc_).embed, reinterpret_cast<const kB *>(C.patches), C.patch_w, nullptr, nullptr, C.x[0]);
  muse_grid_add(q, slots, H, C.grid, C.x[0]);
  k::vit_layer_norm(q, slots, H, C.x[0], C.ln_pre_g, C.ln_pre_b, static_cast<float>(kLnEps), C.xsrc);

}

void MuseVisionTower::block_part(Job &j) {
  Card &C = *cards_[0];
  sycl::queue &q = fab_.compute(0);
  const int H = vc_.hidden, heads = vc_.heads, hd = vc_.head_dim(), slots = j.slots, l = j.next;
  // Q, K and V write disjoint slices of each packed [Q | K | V] row.
  const int qkv_stride = 3 * H;
  const Linears lin = linears_of(vc_);
  kB *const xp = C.x[0], *const attn_residual = C.x[1];
  const int perm = vc_.full[l] ? 1 : 0;
  if (perm != j.prev_perm) {
    if (j.prev_perm >= 0) muse_inverse_gather(q, slots, H, C.inv[j.prev_perm], xp, C.xsrc);
    muse_gather(q, slots, H, C.idx[perm], C.xsrc, xp);
    j.prev_perm = perm;
  }
  const Card::Block &B = C.blocks[static_cast<size_t>(l)];
  k::vit_layer_norm(q, slots, H, xp, B.n1g, B.n1b, static_cast<float>(kLnEps), C.xn);
  const k::VitRows<kB> qkv{.data = C.qkv, .row_words = qkv_stride};
  k::vit_linear(q, slots, lin.qkv, C.xn, B.qw, B.qb, nullptr, C.qkv);
  k::vit_linear(q, slots, lin.qkv, C.xn, B.kw, B.kb, nullptr, C.qkv + H);
  k::vit_linear(q, slots, lin.qkv, C.xn, B.vw, B.vb, nullptr, C.qkv + 2 * H);
  muse_rope_apply(q, slots, heads, hd, C.cs[perm], C.sn[perm], qkv);
  const MusePermute &p = j.perm[perm];
  for (size_t w = 0; w + 1 < p.cuw.size(); ++w) {
    const int first = p.cuw[w], rows = p.cuw[w + 1] - first;
    if (rows <= 0) continue;
    const k::VitRows<const kB> q_rows{.data = C.qkv + static_cast<size_t>(first) * qkv_stride, .row_words = qkv_stride};
    const k::VitRows<const kB> kv_rows{.data = C.qkv + H + static_cast<size_t>(first) * qkv_stride, .row_words = qkv_stride};
    k::vit_attention(q, rows, heads, hd, q_rows, kv_rows, C.attn_scale, C.attn_o + static_cast<size_t>(first) * H);
  }
  k::vit_linear(q, slots, lin.proj, C.attn_o, B.pw, B.pb, xp, attn_residual);
  k::vit_layer_norm(q, slots, H, attn_residual, B.n2g, B.n2b, static_cast<float>(kLnEps), C.xn);
  k::vit_linear(q, slots, lin.fc1, C.xn, B.fc1w, B.fc1b, nullptr, C.mlp);
  k::vit_linear(q, slots, lin.fc2, C.mlp, B.fc2w, B.fc2b, attn_residual, xp);
}

void MuseVisionTower::merge_part(Job &j) {
  Card &C = *cards_[0];
  sycl::queue &q = fab_.compute(0);
  const int H = vc_.hidden, slots = j.slots, merged = j.merged;
  const std::vector<void *> &dst = j.dst;
  // ---- inverse gather -> ln_post -> pixel-shuffle merge -----------------------------------------------------
  muse_inverse_gather(q, slots, H, C.inv[j.prev_perm], C.x[0], C.xsrc);
  k::vit_layer_norm(q, slots, H, C.xsrc, C.ln_post_g, C.ln_post_b, static_cast<float>(kLnEps), C.xn);
  muse_merge_shuffle(q, merged, H, C.merge_idx, C.xn, C.merged);

  // ---- adapter -> projection -> weightless RMS norm --------------------------------------------------------
  const Linears lin = linears_of(vc_);
  k::vit_linear(q, merged, lin.a1, C.merged, C.adapter_fc1, nullptr, nullptr, C.a1);
  k::vit_linear(q, merged, lin.a2, C.a1, C.adapter_fc2, nullptr, nullptr, C.a2);
  k::vit_linear(q, merged, lin.out, C.a2, C.projection, nullptr, nullptr, C.proj_out);
  muse_rmsnorm(q, merged, out_proj_, static_cast<float>(kRmsEps), C.proj_out, reinterpret_cast<kB *>(dst[0]));
  wait(0);

  // ---- copy card 0's merged rows into every other card's pool ------------------------------------------------
  const size_t bytes = static_cast<size_t>(merged) * static_cast<size_t>(out_proj_) * 2;
  for (size_t c = 1; c < dst.size(); ++c) fab_.compute(c).memcpy(dst[c], dst[0], bytes);
  for (size_t c = 0; c < dst.size(); ++c) wait(static_cast<int>(c));
}

}  // namespace xenithium::arch::muse_glimmer