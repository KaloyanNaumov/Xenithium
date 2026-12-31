// Xenithium · qwen38: running sequences whose old KV pages are in host memory (ModelOptions::kv_tier).
//
// An index-only page (kernels::QsaTier) keeps its compressed keys in VRAM and its K / V in the host pool; the decode
// attention reads a selected block there in place. KvTier keeps copies of the blocks the sequences select most in pool
// pages set aside for it (model::KvBlockCache). Each round takes four step boundaries, and no step waits for it:
//   1. a step's selections, left in card 0's VRAM by its select stages, go to the host beside the next step;
//   2. the worker thread looks them up, picks the copies to make and gathers the blocks into pinned staging while the
//      next step runs;
//   3. the staging goes to every card on the copy queues, beside the next step;
//   4. the copies have landed: one launch per card moves the blocks to their places and changes their entries
//      (kernels::kv_block_fill), ahead of the next step.
// A step therefore reads a block whole from one place or the other, and its bits do not depend on which.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/kv_block_copy.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/model/kv_block_cache.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen38 {

class KvTier {
 public:
  // One card's QSA layers: their shape, their caches (the pool's buffers allocated; `tier` is set here) and the host
  // copy's buffers of the same layers.
  struct CardLayers {
    kernels::QsaShape shape;
    std::vector<kernels::QsaCache *> caches;
    std::vector<kernels::KvBlockBufs> host;
  };
  struct Sizes {
    int pool_pages = 0;   // the first index-only page id
    int host_pages = 0;   // index-only page pool_pages + n has its K / V on host page n
    int step_rows = 0;    // the most rows of a step
  };
  // cache_pages: the pool pages the block copies live in.
  KvTier(Fabric &fab, std::vector<CardLayers> cards, const Sizes &sizes, std::vector<int32_t> cache_pages);
  ~KvTier();
  KvTier(const KvTier &) = delete;
  KvTier &operator=(const KvTier &) = delete;

  [[nodiscard]] int32_t index_page(int32_t host_page) const { return sizes_.pool_pages + host_page; }

  // Before layer `layer` (the QSA layers' order) of a step of `rows` rows is submitted on card 0: its select stage writes
  // the selection to a buffer of the layer's own, where it stays until the step has ended. No launch: writing it to host
  // memory inside the step cost about 0.1 ms a layer. Steps alternate `parity`, so one step's selections are copied out
  // while the next one's are written.
  void keep_selection(int layer, int parity, int rows, kernels::QsaScratch &sc) const;

  // The step boundary (no kernel runs): moves the round on. row_pages[r]: the host pages of row r's slot, from logical page
  // 0 (empty: all of its pages are in the pool); they must stay as they are until the next boundary or settle().
  void step_done(int parity, std::span<const std::span<const int32_t>> row_pages);

  // Ends the round under way (its copies land first). Before any change to the host pages a step's rows were given with.
  void settle();
  // The host pages get another content: their blocks are read from host memory again. At a step boundary.
  void forget(std::span<const int32_t> host_pages);

  struct Stats {
    uint64_t hits = 0, misses = 0;    // selected old blocks read from VRAM / from host memory (every row's)
    uint64_t fills = 0, rounds = 0;   // blocks copied, rounds that copied some
    uint64_t skipped = 0;             // steps whose selections were not looked at (the worker or a copy was busy)
    double worker_ms = 0;
  };
  [[nodiscard]] Stats stats() const { return stats_; }

 private:
  enum class Stage : uint8_t { idle, reading, picking, copying };
  // Pinned, then copied to the card in one piece: the blocks, then their fills.
  struct Staging {
    uint8_t *pinned = nullptr, *card = nullptr;
  };
  void work();
  void start_worker();  // step 2
  void pick_fills();    // the worker's part of a round
  void land();          // step 4
  [[nodiscard]] size_t staged_bytes(int card, size_t fills) const;
  // A step's selections, packed by its rows: per layer [rows][kQsaTopBlocks] blocks, then the [rows] counts.
  [[nodiscard]] size_t selection_words(int layers, int rows) const;  // of the first `layers` layers
  [[nodiscard]] int32_t *step_selections(int parity) const;          // on card 0

  Fabric &fab_;
  std::vector<CardLayers> cards_;
  Sizes sizes_;
  std::vector<int32_t> cache_pages_;
  model::KvBlockCache cache_;
  std::vector<kernels::KvBlockLayout> layout_;     // [card]
  std::vector<kernels::KvBlockLayer *> layers_;    // [card] on the card
  std::vector<Staging> staging_;                   // [card]
  std::vector<int32_t *> entries_;                 // [card] QsaTier::blocks of every layer, one after another
  int32_t *forget_pages_ = nullptr;                // pinned: forget's list
  int32_t *card_selected_ = nullptr;               // card 0: [parity] a step's selections (selection_words)
  int32_t *selected_ = nullptr;                    // pinned: the copy of the round's step
  std::vector<void *> mem_;
  Stats stats_;

  // A round. The engine thread owns it but while stage_ is picking and picked_ is false.
  Stage stage_ = Stage::idle;
  std::vector<std::span<const int32_t>> row_pages_;
  std::vector<model::KvBlockCache::Fill> fills_;
  double picking_ms_ = 0;

  std::mutex mu_;
  std::condition_variable cv_;
  bool job_ = false, picked_ = false, stop_ = false;
  std::thread worker_;
};

}  // namespace xenithium::arch::qwen38
