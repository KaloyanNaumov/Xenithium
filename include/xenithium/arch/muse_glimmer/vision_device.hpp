// Muse Glimmer vision tower, DEVICE side. The host contract (config parse and the preprocessing tables) is
// `arch/muse_glimmer/vision.hpp`; this file adds only the Muse-specific card ops and the tower/store that consume
// those tables. Everything else (biased LayerNorm, the linears, the SDPA attention, gelu-erf) is reused from
// `kernels/encoder/vit.hpp`.
//
// Layout conventions (all bf16 in device memory unless a signature says f32):
//   x[n][dim]            contiguous rows of `dim` bf16 (row_words == dim).
//   qkv[n][3*hidden]     q = {qkv, hidden} at heads*head_dim == hidden, k at +hidden, v at +2*hidden; the VitRows
//                        views handed to vit_attention are {qkv, 3*hidden} and {qkv + hidden, 3*hidden}.
//   grid[n][dim]         f32, the dense bilinear sample produced by muse_grid_embed() (one row per source patch,
//                        repeated per temporal frame by the caller).
//   cos/sin[n][dim]      f32 tables produced by muse_rope(); rotate_half pairs (i, i + dim/2), shared by all heads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::muse_glimmer {

// The projection is [6656, 4096]: out_hidden_size (6144) is the *merged* width, not the final embedding width.
inline constexpr int kMuseVisionProjectionOut = 6656;

using kBf16 = kernels::vit_bf16;  // sycl::ext::oneapi::bfloat16

// ---- Muse-only card ops ---------------------------------------------------------------------------------------

// Zero-padded bilinear grid add: x[p][d] = bf16(x[p][d] + bf16(grid[p][d])). `grid` is the f32 table from
// muse_grid_embed(); the caller pads it with zero rows for temporal frames that have no position sample.
sycl::event muse_grid_add(sycl::queue &q, int n, int dim, const float *grid, kBf16 *x);

// Flipped axial RoPE over the 96-dim heads. `cs`/`sn` are the f32 tables from muse_rope(), in slot (permuted)
// order and shared by every head (the host table is [slot][dim]). For every head h and dim i < dim/2:
//   q'[i]        = bf16(fma(q[i], c[i], -(q[i + dim/2] * s[i])))
//   q'[i+dim/2]  = bf16(fma(q[i+dim/2], c[i], q[i] * s[i]))
// and likewise for k.
sycl::event muse_rope_apply(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn,
                            kernels::VitRows<kBf16> qkv);

// Inverse gather of a window permutation: out[src][d] = in[inv[src]][d]. `inv` is MusePermute::inv.
sycl::event muse_inverse_gather(sycl::queue &q, int n, int dim, const int32_t *inv, const kBf16 *in, kBf16 *out);

// Forward gather of a window permutation: out[slot][d] = in[idx[slot]][d]. `idx` is MusePermute::idx.
sycl::event muse_gather(sycl::queue &q, int n, int dim, const int32_t *idx, const kBf16 *in, kBf16 *out);

// Pixel-shuffle merge after ln_post, using the host table from muse_merge_indices():
//   out[n][d*4 + dy*2+dx] = in[idx[n*4 + dy*2+dx]][d]; out has R*4*hidden entries (R = n/4).
sycl::event muse_merge_shuffle(sycl::queue &q, int merged_tokens, int hidden, const int32_t *idx,
                               const kBf16 *in, kBf16 *out);

// Weightless RMS norm (perception_emb_norm): out = bf16(x / sqrt(mean(x^2) + eps)), eps = 1e-5. No gain / bias.
sycl::event muse_rmsnorm(sycl::queue &q, int n, int dim, float eps, const kBf16 *x, kBf16 *out);

// ---- One preprocessed Muse vision input -----------------------------------------------------------------------

struct MuseVisionInput {
  int frames = 1;
  int gh = 0, gw = 0;  // merged-grid patch counts (both even)
  int height = 0, width = 0;
  bool video = false;
  std::vector<uint16_t> patches;  // bf16 [frames * gh * gw][patch_dim], raster order (NOT Qwen's merge order)
};

// ---- The tower (weights + scratch on the fabric, one image encoded on card 0) --------------------------------

struct MuseVisionTowerOptions {
  bool profile = false;  // accepted for parity; the Muse tower does not (yet) expose a per-op split
};

class MuseVisionTower {
 public:
  MuseVisionTower(Fabric &fab, const model::Checkpoint &ck, const MuseVisionConfig &vc, int max_patches,
                  MuseVisionTowerOptions opts = {});
  MuseVisionTower(const MuseVisionTower &) = delete;
  MuseVisionTower &operator=(const MuseVisionTower &) = delete;
  ~MuseVisionTower();

  // Bytes held on card c (weights + scratch). The tower is replicated on every card; card c holds the same.
  static size_t bytes_on(const MuseVisionConfig &vc, int max_patches, int cards, int c,
                         const MuseVisionTowerOptions &opts = {});
  size_t bytes(int c) const;
  int max_patches() const { return max_patches_; }
  int out_dim() const { return out_proj_; }

  // Encode one image/video temporal patch in parts. `dst` is a device buffer [R][out_proj=6656] bf16 on every card; the
  // tower writes card 0's copy and broadcasts it to the other cards' pools. encode_begin only records the work (`in`
  // stays valid until the end); encode_advance runs about budget_ms of it in whole units (the upload and patch
  // embedding, each block, the merge and projection), at least one, <= 0 = the rest; true once written. Between parts
  // the cards are idle: the engine runs its steps there.
  void encode_begin(const MuseVisionInput &in, const std::vector<void *> &dst);
  [[nodiscard]] bool encode_advance(double budget_ms);
  void encode_drop();

 private:
  struct Card;
  struct Job;
  void embed_part(Job &j);
  void block_part(Job &j);
  void merge_part(Job &j);
  void load_weights(const model::Checkpoint &ck);
  void alloc_scratch();
  void prepare_linears();
  void *device_alloc(int c, size_t bytes);
  void wait(int c) const;

  Fabric &fab_;
  MuseVisionConfig vc_;
  int max_patches_ = 0;
  MuseVisionTowerOptions opts_{};
  int out_proj_ = 0;  // model.vision_projection.weight's first dimension (6656)
  std::vector<float> host_pos_;  // f32 [pos_height][pos_width][hidden] for the host muse_grid_embed
  std::vector<std::unique_ptr<Card>> cards_;
  std::unique_ptr<Job> job_;  // the encode under way
  std::vector<void *> owned_;
};

// ---- The store (virtual image ids, pool rows, leases, prepare) ------------------------------------------------

class MuseVisionStore {
 public:
  MuseVisionStore(Fabric &fab, std::unique_ptr<MuseVisionTower> tower, const MuseVisionConfig &vc, int64_t vocab,
                  int64_t rows);
  MuseVisionStore(const MuseVisionStore &) = delete;
  MuseVisionStore &operator=(const MuseVisionStore &) = delete;
  ~MuseVisionStore();

  static size_t pool_bytes(const MuseVisionConfig &vc, int64_t rows, int out_dim) {
    return static_cast<size_t>(rows) * static_cast<size_t>(out_dim) * 2 + 4096;
  }

  struct Lease {
    int64_t base = 0;
    int tokens = 0;
    MuseVisionStore *store = nullptr;
    uint64_t key = 0;
    ~Lease();
  };

  // Any thread. The image under its content hash: one already held keeps its ids and rows (a chat sends its images again
  // every turn). nullptr + err when the pool cannot hold it now.
  std::shared_ptr<Lease> add(MuseVisionInput &&in, std::string &err);
  // Engine thread, as arch::VisionStore's: the encodes ahead of the prefill calls, in parts between other streams' steps;
  // prepare() maps the ids and encodes what is still missing.
  bool encode_ahead(const int32_t *tokens, int m);
  [[nodiscard]] bool encode_advance(double budget_ms);
  void encode_drop();
  void prepare(const int32_t *tokens, int m, int32_t *out);
  int32_t image_token() const { return vc_.image_token; }
  int32_t video_token() const { return vc_.video_token; }
  int32_t pad_token(int64_t id) const;
  int64_t vocab() const { return vocab_; }
  const void *pool(int c) const { return pool_.at(static_cast<size_t>(c)); }
  int cards() const { return static_cast<int>(pool_.size()); }
  int64_t rows() const { return rows_; }
  const MuseVisionConfig &config() const { return vc_; }
  int64_t max_pixels = 0;

 private:
  struct Entry {
    int64_t base = 0, row = -1;
    int tokens = 0;
    bool video = false;
    int refs = 0;
    bool encoded = false;
    uint64_t used = 0;
    std::unique_ptr<MuseVisionInput> input;
  };
  int64_t alloc_rows(int tokens) const;  // first fit between the held images; -1 = no room (the caller evicts)
  void collect_unencoded(const int32_t *tokens, int m);
  uint64_t key_of(int64_t id) const;  // the image a virtual id names (mu_ held); 0 = none
  void release(uint64_t key);
  std::vector<void *> rows_of(int64_t row) const;

  Fabric &fab_;
  std::unique_ptr<MuseVisionTower> tower_;
  MuseVisionConfig vc_;
  int64_t vocab_ = 0, rows_ = 0;
  std::vector<void *> pool_;
  mutable std::mutex mu_;
  std::vector<uint64_t> queue_;  // engine thread: images to encode, in order, each holding a reference
  uint64_t in_tower_ = 0;        // engine thread: the one under way (it holds its reference too); 0 = none
  std::unordered_map<uint64_t, Entry> by_key_;
  std::map<int64_t, uint64_t> by_base_;
  int64_t next_base_ = 0;
  uint64_t tick_ = 0;
};

}  // namespace xenithium::arch::muse_glimmer
