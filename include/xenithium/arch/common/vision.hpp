// Xenithium · image input on the cards, for any arch whose checkpoint carries a Qwen3-VL-family vision tower
// (model::VisionConfig, kernels/encoder/vit.hpp).
//
// VisionTower: the whole tower (model.visual.*, bf16, the checkpoint's own layouts) on every card of the fabric, and
// one image's patches split by rows over the cards (sequence parallel); images too small to split run one per card,
// several at once. encode() runs one image: each card uploads its
// rows' patches + tables and runs the patch embedding (a linear over [C][T][P][P]), the position grid, the blocks
// (pre-norm attention + MLP) and the merger (LayerNorm per patch, 2 x 2 patches concatenated, fc1 + GELU(erf), fc2) on
// its own rows; in each block the cards copy their rows' k / v into the other cards' kv buffers, so each card's
// attention reads every key and value of the image for its own query rows; at the end each card copies its merged
// tokens into every other card's image rows. A card's rows are whole 2 x 2 merge groups, so the merger never needs
// another card's patches. The norms, the rope, the position grid and the attention give a row the same bits however
// the rows are cut, but oneDNN's linear layers sum in an order that depends on the rows per call: an image's rows differ
// by bf16 rounding between card counts (bounded against the one-card rows in tests/test_vision.cpp), and are the same
// run to run for one count.
//
// The tower can also encode on the host CPU (--vision-tower host; set_host_encode): kernels/encoder/vit_host.hpp runs the same tower in fp32
// on oneDNN's CPU engine from the pinned host copy of the weights (keep_host), on a worker thread of its own, and the merged rows
// then go to every card's image rows exactly where a card encode's go. An encode begun on the CPU finishes there; one begun on the cards
// finishes on the cards, whichever placement the tower is switched to meanwhile. The CPU encodes one image at a time (it uses its threads).
//
// The image rows (VisionStore = ImageStore<VisionTower>, image_store.hpp) live on EVERY card of the fabric, because
// every card's embedding gather reads them (a four-card model gathers on all four).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "xenithium/kernels/encoder/vit_host.hpp"
#include "xenithium/arch/common/encode_times.hpp"
#include "xenithium/arch/common/image_store.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::model {
class Checkpoint;
}

namespace xenithium::arch {

struct VisionTowerOptions {
  bool profile = false;  // EncodeTimes::op_ms: a host wait after every op (slows the encode)
  // The fewest patches a card takes when an image is split over the cards (VisionTower::cards_for): below it a card's
  // share of a block is shorter than the block's copies and waits between the cards (measured on B70s: 1,024 patches
  // take 14.6 ms on one card, 17.9 ms on two; 4,096 patches 67.0 ms on one, 42.5 ms on four). Tests lower it to split
  // small images.
  int min_patches_per_card = 1024;
  // --vision-tower dynamic: the weights are also kept in pinned host memory (read from the checkpoint once, at the first
  // upload), so the cards' copy can be released (release_cards) and uploaded again (upload_cards) without the checkpoint.
  bool keep_host = false;
};

class VisionTower {
 public:
  using Input = model::VisionInput;
  using Config = model::VisionConfig;

  // max_patches: the largest image's patches (scratch sizing; preprocess() never exceeds it at the server's cap). Also
  // makes oneDNN's kernels for the linears at every row count an encode can give them (the cards at once, on the host:
  // ~0.7-1.4 s at 4,096-49,152 patches per card on B70s), so no encode generates one.
  VisionTower(Fabric &fab, const model::Checkpoint &ck, const model::VisionConfig &vc, int max_patches, VisionTowerOptions opts = {});
  VisionTower(const VisionTower &) = delete;
  VisionTower &operator=(const VisionTower &) = delete;
  ~VisionTower();

  // Bytes the tower would hold on card c of a `cards`-card fabric (weights + scratch), without loading: the serving
  // backend reserves them before the hot experts fill the VRAM. The same on every card the tower runs on; 0 past them.
  static size_t bytes_on(const model::VisionConfig &vc, int max_patches, int cards, int c, const VisionTowerOptions &opts = {});
  size_t bytes(int c) const;
  int max_patches() const { return max_patches_; }
  size_t values_per_patch() const { return static_cast<size_t>(vc_.patch_dim()); }
  int out_dim() const { return vc_.out_hidden; }  // a projected row's width

  // The cards an image of `patches` patches is split over: fewer than the tower's for a small image, where a card's
  // share of the work would be shorter than the copies between the cards.
  [[nodiscard]] int cards_for(int patches) const;

  // One image -> dst[c] (device rows [tokens][out_hidden] bf16 on card c, every card of the fabric). Blocks until
  // written. The tower must be idle.
  void encode(const model::VisionInput &in, const std::vector<void *> &dst);
  // Encodes in parts, so other work can run on the cards between them, and several at once on the tower's cards: an
  // image takes the lowest cards_for() free cards, so small images run one per card side by side (a card gives an
  // image the same rows as any other card: the same kernels on the same shapes).
  //   can_begin: whether the free cards can take an image of `patches` patches now.
  //   encode_begin starts one (nothing runs yet; `in` must live until it ends; tag names it in take_finished()).
  //   encode_advance runs about budget_ms of every encode under way in whole units (the upload and patch embedding; per
  //   block the q / k / v with their copies, the attention by query rows, the projection and MLP; the merger with its
  //   copies), at least one unit each (<= 0: all of them), the cards' units queued in turn; true once none is under way.
  //   take_finished: the encodes that ended since the last call (their rows are in dst).
  //   encode_drop discards every started encode.
  // The parts run the kernels of one encode on the same rows (only the attention is launched per range of query rows,
  // which keeps each row's bits), so the rows do not depend on the cut nor on what ran beside them.
  [[nodiscard]] bool can_begin(int patches) const;
  // The CPU placement. set_host_encode(true, threads): encodes that begin from now run on the host CPU with `threads` threads (needs
  // keep_host: the weights come from the pinned host copy; "" or why not: no host copy, no oneDNN CPU engine in the process). The fp32
  // weights (4 bytes per parameter) and the oneDNN primitives are made by the first encode, or now with build_now. (false): later encodes
  // run on the cards again (the CPU copy of the weights is freed once the CPU encodes under way end). host_encode(): where the next one runs.
  // host_probe(): "" when the process can run a CPU encode at all.
  [[nodiscard]] std::string set_host_encode(bool on, int threads, bool build_now = false);
  [[nodiscard]] bool host_encode() const { return host_encode_.load(std::memory_order_acquire); }
  [[nodiscard]] int host_threads() const { return host_threads_.load(std::memory_order_acquire); }
  [[nodiscard]] static std::string host_probe() { return kernels::VitHostTower::probe(); }
  // host RAM the CPU encode's fp32 weights take now (0 when not built)
  [[nodiscard]] size_t host_weight_bytes() const;
  void encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag = 0);
  [[nodiscard]] bool encode_advance(double budget_ms);
  struct Finished {
    uint64_t tag = 0;
    EncodeTimes times{};
  };
  [[nodiscard]] std::vector<Finished> take_finished();
  void encode_drop();
  [[nodiscard]] bool encoding() const { return !jobs_.empty() || !host_jobs_.empty(); }
  // Placement (VisionTowerOptions::keep_host): whether the weights and scratch are on the cards. Not resident, an encode is a
  // logic_error (the engine uploads first: core::TowerPlacement). release_cards() frees every card allocation of the tower (the
  // cards' work ends first; refused with an encode under way); upload_cards() allocates and fills them again from the host
  // copy (the oneDNN kernels of the linears were made at the load and stay in oneDNN's per-engine cache). Both on the engine thread.
  // A failed upload leaves the tower released. host_bytes(): the pinned host copy (0 without keep_host).
  [[nodiscard]] bool resident() const { return resident_.load(std::memory_order_acquire); }
  void release_cards();
  void upload_cards();
  [[nodiscard]] size_t host_bytes() const { return host_bytes_; }
  [[nodiscard]] int encodes_under_way() const { return static_cast<int>(jobs_.size() + host_jobs_.size()); }
  double last_ms() const { return last_.total_ms; }
  const EncodeTimes &last_times() const { return last_; }  // the encode that ended last

 private:
  struct Block;
  struct Card;
  class OpClock;
  struct RowSlice {  // one card's rows of an image: patches [begin, begin + rows), whole merge groups
    int begin = 0, rows = 0;
  };
  struct QkvViews;
  struct Job;
  struct HostJob;
  void load_weights(const model::Checkpoint *ck);  // ck null: from the host copy (every tensor was read by an earlier call)
  void reset_cards();                              // every card allocation freed, the card structs empty
  void alloc_scratch();
  void prepare_linears();
  void *device_alloc(int c, size_t bytes);
  void wait_cards(size_t used);
  void wait_job(const Job &j);
  [[nodiscard]] std::vector<size_t> free_cards() const;  // tower card indices no encode under way runs on, lowest first
  Card &card_of(const Job &j, size_t slice);
  void upload_rows(Card &C, const model::VisionInput &in, RowSlice s, OpClock &ops);
  void embed_rows(Card &C, RowSlice s, OpClock &ops);
  QkvViews qkv_views(const Card &C, bool split) const;
  void qkv_rows(Card &C, const Block &B, RowSlice s, const QkvViews &at, OpClock &ops);
  void exchange_kv(Job &j);
  // q of the card's rows [first, first + rows) (counted from its slice's start), k / v of every row -> o of those rows
  void attend_rows(Card &C, int N, RowSlice s, int first, int rows, const QkvViews &at, OpClock &ops);
  void proj_mlp_rows(Card &C, const Block &B, RowSlice s, OpClock &ops);
  void merge_rows(Card &C, RowSlice s, void *tokens, OpClock &ops);
  void gather_tokens(Job &j);
  // the job's next unit (an attention unit: query rows [attn_row, attn_row + attn_rows) of every card's slice)
  void run_unit(Job &j, int attn_rows);
  // One part of the job (budget_ms <= 0: the rest of it): its next units, whichever fit; false once it cannot take
  // another this part. Called for every job in turn, so units of jobs on other cards are queued between its own.
  bool step_job(Job &j, double budget_ms);
  bool advance_parts(double budget_ms);  // encode_advance's work; encode_advance waits every queue when it throws
  bool advance_all(double budget_ms);
  void advance_host(double budget_ms, bool may_wait);
  void begin_host(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag);
  kernels::VitHostTower &host_tower();  // the CPU tower, made on first use (any thread; under host_mu_)
  void drop_host_jobs();
  void finish_job(std::unique_ptr<Job> j);

  Fabric &fab_;
  model::VisionConfig vc_;
  int max_patches_ = 0;
  VisionTowerOptions opts_{};
  // The attention kernel, chosen once from the tower's heads: the matrix-unit kernel where it is built for them,
  // else oneDNN's fused SDPA (any heads, at under half the rate, with a build per image size, and every query row in
  // one launch: such a tower runs on one card).
  bool xmx_attention_ = false;
  std::vector<std::unique_ptr<Card>> cards_;  // the cards the tower runs on: the fabric's first ones
  std::vector<void *> owned_;  // device allocations (released in the destructor)
  struct HostTensor {  // keep_host: one checkpoint tensor in pinned host memory (bf16 as stored; the norms widened to fp32)
    void *p = nullptr;
    size_t bytes = 0;
  };
  std::map<std::string, HostTensor> host_;
  size_t host_bytes_ = 0;
  std::atomic<bool> resident_{true};
  bool prepared_ = false;  // prepare_linears ran (the kernels live in oneDNN's per-engine cache, they outlive the tower's buffers)
  const HostTensor &host_tensor(const model::Checkpoint *ck, const std::string &name, int64_t n, bool widen);
  std::vector<std::unique_ptr<HostJob>> host_jobs_;  // the encodes under way on the CPU (at most one)
  std::atomic<bool> host_encode_{false};
  std::atomic<int> host_threads_{1};
  std::mutex host_mu_;
  std::unique_ptr<kernels::VitHostTower> host_tower_;  // under host_mu_
  std::atomic<size_t> host_weight_bytes_{0};
  std::vector<std::unique_ptr<Job>> jobs_;  // the encodes under way, in the order they began
  std::vector<Finished> finished_;          // ended since the last take_finished()
  EncodeTimes last_{};
};

// The image rows of this tower's images (image_store.hpp).
using VisionStore = ImageStore<VisionTower>;

}  // namespace xenithium::arch
