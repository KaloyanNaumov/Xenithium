// Xenithium · a slot's KV image saved to the CPU tier off the scheduler thread.
//
// The synchronous save (Model::spill_kv) copies a slot's pages off the cards through a bounce, one card after the other,
// on the engine thread: a 250K-token slot (5.8 GB over four cards) held the scheduler for about a second, and every
// running request waited. This is the same record, written by a worker while the engine goes on:
//
//   - start() (engine thread) opens the record on the pool and takes every slot it needs now (Out::reserve: room is made
//     once, a record that cannot fit evicts nothing). Until finish() the record is in no catalog: a lookup does not see
//     it, and the pool's eviction cannot take its slots (they are out of the free list and not yet in the catalog).
//   - run() (worker) copies the image in blocks of logical pages. A block is every card's and every buffer's bytes of the
//     same page range, through one bounce, written at the record offsets the synchronous save would have used (card-major,
//     buffer-major, logical page order: the record is byte-identical to the synchronous one). After each block the pages
//     it covers are copied: pages_done() says how many, so the caller can give those physical pages back to the pool
//     while the rest are still being copied (a request that needs pages waits for the first block, not the whole image).
//   - The record commits at the end (Out::finish): a reader waits for finished(), or finds nothing.
//   - cancel() makes run() stop at the next block and the record never commits (a record the engine dropped meanwhile,
//     a snapshot partner that went away: the Out's companion and abandon checks at the catalog insert).
//
// The device is behind two callbacks, so the whole mechanism runs on the host in a test: `copy` queues the copy of
// `bytes` at byte offset `src_off` of card c's buffer b into `dst` (pinned host memory), `sync` waits for the copies
// queued on card c (false = a device error). The caller keeps the source pages alive (and unwritten) until pages_done()
// covers them or finished() is true, and has settled what wrote them (the engine thread waits for its compute queues before
// it queues the save): the worker never touches a compute queue, which may be recording a command graph on the engine thread
// (a copy submitted there is recorded into the graph, a wait on it throws). KvCopyBatch below is the callbacks' device side:
// the copies of a block collected per card and submitted as one batch on a Level Zero copy queue the save owns.
//
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/model/kv_spill.hpp"

namespace xenithium::model {

struct KvSavePlan {
  std::vector<std::vector<size_t>> per;  // [card][buffer]: bytes of one page of that buffer (0 = no such buffer)
  std::vector<int32_t> phys;             // logical page -> physical page, for the pages to copy
  int pages() const { return static_cast<int>(phys.size()); }
  // the record's payload: for every card, every buffer, `pages` pages
  uint64_t total_bytes() const {
    uint64_t t = 0;
    for (const auto &c : per)
      for (size_t b : c) t += static_cast<uint64_t>(b) * static_cast<uint64_t>(pages());
    return t;
  }
  // bytes of one logical page over every card and buffer (what a block of one page needs in the bounce)
  size_t page_bytes() const {
    size_t t = 0;
    for (const auto &c : per)
      for (size_t b : c) t += b;
    return t;
  }
};

// The copies of a block, per card, collected by `add` (any thread that owns the batch) and submitted by `flush(c)` as ONE batch to
// `submit(c, ops)`, which returns when they are done: the device side of KvAsyncSave's `copy` and `sync` callbacks. A copy longer than
// kChunk is split (the engine's other copy-queue users split at the same 64 MiB). `flush` clears the card's ops whether `submit`
// returns false or throws, so a failed block leaves nothing behind for the next one; an empty card submits nothing.
class KvCopyBatch {
 public:
  struct Op {
    void *dst;
    const void *src;
    size_t bytes;
  };
  using SubmitFn = std::function<bool(int card, const std::vector<Op> &ops)>;
  static constexpr size_t kChunk = 64ull << 20;

  KvCopyBatch(int cards, SubmitFn submit) : ops_(static_cast<size_t>(std::max(cards, 0))), submit_(std::move(submit)) {}

  void add(int card, void *dst, const void *src, size_t bytes) {
    auto &v = ops_.at(static_cast<size_t>(card));
    for (size_t off = 0; off < bytes; off += kChunk)
      v.push_back({static_cast<unsigned char *>(dst) + off, static_cast<const unsigned char *>(src) + off, std::min(kChunk, bytes - off)});
  }
  size_t pending(int card) const { return ops_.at(static_cast<size_t>(card)).size(); }
  bool flush(int card) {
    auto &v = ops_.at(static_cast<size_t>(card));
    if (v.empty()) return true;
    std::vector<Op> ops;
    ops.swap(v);
    return submit_(card, ops);
  }

 private:
  std::vector<std::vector<Op>> ops_;
  SubmitFn submit_;
};

class KvAsyncSave {
 public:
  using CopyFn = std::function<void(int card, size_t buf, uint64_t src_off, size_t bytes, unsigned char *dst)>;
  using SyncFn = std::function<bool(int card)>;

  // sync(c): the copies this save queued on card c are done (false = a device error).
  KvAsyncSave(KvSpill &store, KvSpill::Meta meta, KvSavePlan plan, unsigned char *bounce, size_t bounce_bytes, CopyFn copy, SyncFn sync)
      : store_(store),
        meta_(std::move(meta)),
        plan_(std::move(plan)),
        bounce_(bounce),
        cap_(bounce_bytes),
        copy_(std::move(copy)),
        sync_(std::move(sync)) {}
  KvAsyncSave(const KvAsyncSave &) = delete;
  KvAsyncSave &operator=(const KvAsyncSave &) = delete;

  // whether the image fits a block at all (one page over every card and buffer in the bounce)
  bool plannable() const { return plan_.pages() > 0 && plan_.page_bytes() > 0 && plan_.page_bytes() <= cap_ && bounce_ != nullptr; }

  // Engine thread, before run() is queued. false: the pool cannot hold the record (nothing was evicted for it, nothing is open).
  bool start() {
    if (!plannable()) return false;
    std::string err;
    if (!out_.open(store_, meta_, &err) || !out_.reserve(plan_.total_bytes())) {
      out_.close();
      return false;
    }
    t0_ = std::chrono::steady_clock::now();
    started_ = true;
    return true;
  }

  // The worker: the whole image, then the commit. Sets finished() last; ok() says whether the record is in the catalog.
  void run() {
    bool ok = started_;
    std::string err;
    try {
      ok = copy_all(ok, &err);
    } catch (const std::exception &e) {  // a device error thrown by a queue: the record is dropped, the worker lives on
      ok = false;
      err = std::string("exception: ") + e.what();
    } catch (...) {
      ok = false;
      err = "exception";
    }
    if (ok) {
      out_.set_payload(plan_.total_bytes(), 0);
      ok = out_.finish(&err, &cancelled_);  // companion gone, or dropped meanwhile: not committed
    }
    if (!ok) {
      out_.close();
      std::lock_guard<std::mutex> lk(mu_);
      err_ = err;
    }
    wall_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count(), std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu_);
      ok_ = ok;
      finished_ = true;
    }
    cv_.notify_all();
  }

  void cancel() { cancelled_.store(true, std::memory_order_release); }
  bool cancelled() const { return cancelled_.load(std::memory_order_acquire); }
  uint64_t key() const { return meta_.key; }
  int pages() const { return plan_.pages(); }
  uint64_t bytes() const { return bytes_.load(std::memory_order_relaxed); }
  double wall_ms() const { return wall_ms_.load(std::memory_order_relaxed); }
  int pages_done() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pages_done_;
  }
  bool finished() const {
    std::lock_guard<std::mutex> lk(mu_);
    return finished_;
  }
  // finished and committed to the catalog
  bool ok() const {
    std::lock_guard<std::mutex> lk(mu_);
    return finished_ && ok_;
  }
  std::string error() const {
    std::lock_guard<std::mutex> lk(mu_);
    return err_;
  }
  // Until the copies cover more than `seen` pages, the save finished, or `timeout` passed. true: something changed.
  bool wait_progress(int seen, std::chrono::milliseconds timeout) const {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, timeout, [&] { return finished_ || pages_done_ > seen; });
  }
  void wait_finished() const {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return finished_; });
  }

 private:
  // The blocks. false: the record is not whole (*err says why); the caller closes it.
  bool copy_all(bool ok, std::string *errp) {
    std::string &err = *errp;
    const int n = plan_.pages();
    const size_t P = std::max<size_t>(1, cap_ / std::max<size_t>(1, plan_.page_bytes()));  // pages of a block
    const int cards = static_cast<int>(plan_.per.size());
    // the record offset of card c's buffer b, page 0
    std::vector<std::vector<uint64_t>> base(plan_.per.size());
    {
      uint64_t off = 0;
      for (size_t c = 0; c < plan_.per.size(); ++c)
        for (size_t b : plan_.per[c]) {
          base[c].push_back(off);
          off += static_cast<uint64_t>(b) * static_cast<uint64_t>(n);
        }
    }
    struct Seg {
      uint64_t rec;
      size_t boff, len;
    };
    std::vector<Seg> segs;
    for (int j0 = 0; ok && j0 < n; j0 += static_cast<int>(P)) {
      if (cancelled_.load(std::memory_order_acquire)) {
        ok = false;
        err = "cancelled";
        break;
      }
      const int j1 = std::min<int>(n, j0 + static_cast<int>(P));
      segs.clear();
      size_t fill = 0;
      for (int c = 0; c < cards; ++c) {
        for (size_t b = 0; b < plan_.per[static_cast<size_t>(c)].size(); ++b) {
          const size_t per = plan_.per[static_cast<size_t>(c)][b];
          if (per == 0) continue;
          const size_t seg0 = fill;
          // logical pages [j0, j1) as runs of consecutive physical pages: one copy per run
          for (int i = j0; i < j1;) {
            int k = i + 1;
            while (k < j1 && plan_.phys[static_cast<size_t>(k)] == plan_.phys[static_cast<size_t>(k - 1)] + 1) ++k;
            const size_t len = static_cast<size_t>(k - i) * per;
            copy_(c, b, static_cast<uint64_t>(plan_.phys[static_cast<size_t>(i)]) * per, len, bounce_ + fill);
            fill += len;
            i = k;
          }
          segs.push_back({base[static_cast<size_t>(c)][b] + static_cast<uint64_t>(j0) * per, seg0, fill - seg0});
        }
      }
      for (int c = 0; c < cards && ok; ++c) ok = sync_(c);
      if (!ok) {
        err = "a device copy failed";
        break;
      }
      for (const Seg &s : segs)
        if (!out_.write_at(s.rec, bounce_ + s.boff, s.len)) {
          ok = false;
          err = "a pool write failed";
          break;
        }
      if (!ok) break;
      bytes_.fetch_add(fill, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(mu_);
        pages_done_ = j1;
      }
      cv_.notify_all();
    }
    return ok;
  }

  KvSpill &store_;
  KvSpill::Meta meta_;
  KvSavePlan plan_;
  unsigned char *bounce_ = nullptr;
  size_t cap_ = 0;
  CopyFn copy_;
  SyncFn sync_;
  KvSpill::Out out_;
  bool started_ = false;
  std::chrono::steady_clock::time_point t0_{};
  std::atomic<bool> cancelled_{false};
  std::atomic<uint64_t> bytes_{0};
  std::atomic<double> wall_ms_{0};
  mutable std::mutex mu_;
  mutable std::condition_variable cv_;
  int pages_done_ = 0;
  bool finished_ = false, ok_ = false;
  std::string err_;
};

}  // namespace xenithium::model
