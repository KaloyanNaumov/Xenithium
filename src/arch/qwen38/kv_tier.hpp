// Xenithium · qwen38: running sequences whose old KV pages are in host memory (ModelOptions::kv_tier).
//
// An index-only page (kernels::QsaTier) keeps its compressed keys in VRAM and its K / V in the host pool; the decode
// attention reads a selected block there in place. KvTier keeps copies of the blocks the sequences select most in pool
// pages set aside for it (model::KvBlockCache). Each round takes three step boundaries, and no step waits for it:
//   1. a step's selections are on the host (its graph copied them out): the worker thread looks them up, picks the copies
//      to make and gathers the blocks into pinned staging while the next step runs;
//   2. the staging goes to every card on the copy queues, beside the next step;
//   3. the copies have landed: one launch per card moves the blocks to their places and changes their entries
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

  // Part of a step on card 0, after layer `layer`'s attention (the QSA layers' order): its selections to the host. Steps
  // alternate `parity`, so the worker reads one step's while the next one's are written.
  void record_selection(sycl::queue &q, int layer, int parity, int rows, const kernels::QsaScratch &sc);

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
  enum class Stage : uint8_t { idle, picking, copying };
  // Pinned, then copied to the card in one piece: the blocks, then their fills.
  struct Staging {
    uint8_t *pinned = nullptr, *card = nullptr;
  };
  void work();
  void pick_fills();  // the worker's part of a round
  void land();        // step 3
  [[nodiscard]] size_t staged_bytes(int card, size_t fills) const;
  [[nodiscard]] const int32_t *selections(int parity, int layer) const;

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
  int32_t *selected_ = nullptr;                    // pinned: [parity][layer][step_rows][count, then the blocks]
  std::vector<void *> mem_;
  Stats stats_;

  // A round. The engine thread owns it but while stage_ is picking and picked_ is false.
  Stage stage_ = Stage::idle;
  int parity_ = 0;
  std::vector<std::span<const int32_t>> row_pages_;
  std::vector<model::KvBlockCache::Fill> fills_;
  double picking_ms_ = 0;

  std::mutex mu_;
  std::condition_variable cv_;
  bool job_ = false, picked_ = false, stop_ = false;
  std::thread worker_;
};

}  // namespace xenithium::arch::qwen38
