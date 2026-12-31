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
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/common/encode_times.hpp"
#include "xenithium/arch/common/image_store.hpp"
#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::muse_glimmer {

// The projection is [6656, 4096]: out_hidden_size (6144) is the *merged* width, not the final embedding width.
inline constexpr int kMuseVisionProjectionOut = 6656;
// A patch row holds temporal x patch x patch RGB values (muse_pack_patches).
inline constexpr int kRgbChannels = 3;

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
  int patches_n() const { return gh * gw * frames; }
  int tokens(int merge) const { return patches_n() / (merge * merge); }
  // model::content_hash of the patches and grid: the same pixels at the same size give the same key.
  [[nodiscard]] uint64_t content_key() const;
};

// ---- The tower (weights + scratch on the fabric, one image encoded on card 0) --------------------------------

struct MuseVisionTowerOptions {
  bool profile = false;  // accepted for parity; the Muse tower does not (yet) expose a per-op split
};

class MuseVisionTower {
 public:
  using Input = MuseVisionInput;
  using Config = MuseVisionConfig;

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
  size_t values_per_patch() const { return static_cast<size_t>(vc_.temporal) * vc_.patch * vc_.patch * kRgbChannels; }
  int out_dim() const { return out_proj_; }

  // Encode one image/video temporal patch in parts. `dst` is a device buffer [R][out_proj=6656] bf16 on every card; the
  // tower writes card 0's copy and broadcasts it to the other cards' pools. encode_begin only records the work (`in`
  // stays valid until the end); encode_advance runs about budget_ms of it in whole units (the upload and patch
  // embedding, each block, the merge and projection), at least one, <= 0 = the rest; true once written. Between parts
  // the cards are idle: the engine runs its steps there. One encode at a time (can_begin: none under way); tag names
  // it in take_finished(), with its wall time over its parts (on card 0; the copies to the other cards are not split
  // out).
  [[nodiscard]] bool can_begin(int /*patches*/) const { return !job_; }
  void encode_begin(const MuseVisionInput &in, const std::vector<void *> &dst, uint64_t tag = 0);
  [[nodiscard]] bool encode_advance(double budget_ms);
  struct Finished {
    uint64_t tag = 0;
    EncodeTimes times{};
  };
  [[nodiscard]] std::vector<Finished> take_finished() { return std::exchange(finished_, {}); }
  void encode_drop();
  [[nodiscard]] bool encoding() const { return job_ != nullptr; }
  [[nodiscard]] int encodes_under_way() const { return job_ ? 1 : 0; }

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
  std::vector<Finished> finished_;  // ended since the last take_finished()
  std::vector<void *> owned_;
};

// The image rows of this tower's images (arch/common/image_store.hpp).
using MuseVisionStore = ImageStore<MuseVisionTower>;

}  // namespace xenithium::arch::muse_glimmer