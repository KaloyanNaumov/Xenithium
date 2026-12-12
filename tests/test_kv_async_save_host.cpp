// Host-only gate for a slot's KV image saved to the CPU tier off the scheduler thread (include/xenithium/model/kv_async_save.hpp,
// KvPages::hold / unhold, Out::write_at on a pool record). The device is a fake: cards with page buffers filled from a seed, and a copy
// callback that memcpys from them (with a gate the test closes mid-save).
//   1. the record a worker writes block by block is byte-identical to the one the synchronous save writes (card-major, buffer-major,
//      logical page order), whatever the physical page order (runs of consecutive pages are one copy)
//   2. publish on completion: while the copy is in flight the key is in no catalog (has() false, In::open refuses: no reader sees half a
//      record); it appears whole at the end, and pages_done() rises monotonically to the page count
//   3. eviction while in flight: other saves into the same pool evict other records, never the in-flight one's slots; the record
//      commits intact
//   4. cancel mid-flight: no record, the slots go back to the pool, the copy stopped at a block; a companion that went away mid-flight:
//      not committed; a device error and an exception from the copy: not committed, the worker lives on
//   5. pages go back as they are copied: with the slot released (its pages held by KvPages::hold) the pool does not hand a page to
//      another slot before the copy covered it, and does hand it over as blocks complete (a request that needs pages waits for the
//      next block, not the whole image)
//   6. the device side (KvCopyBatch): the copies of a block are collected per card and submitted as one batch on a queue the save owns, from
//      the worker thread only (KvAsyncSave has no hook to a compute queue: the worker's wait on it threw while the engine thread recorded a
//      command graph, and large images were lost); the save through the batch is byte-identical; a long copy is split at 64 MiB; a failed
//      or throwing batch leaves nothing behind
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/model/kv_async_save.hpp"
#include "xenithium/model/kv_pages.hpp"
#include "xenithium/model/kv_spill.hpp"

namespace sp = xenithium::model;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

constexpr size_t kSlot = 4096;
constexpr int kPhysPages = 48;  // the fake cards' pool
const std::vector<std::vector<size_t>> kPer = {{300, 100, 0, 77}, {300, 100, 55, 77}};  // [card][buffer] bytes per page (0 = no such buffer)

struct Arena {
  std::vector<void *> blocks;
  std::vector<sp::KvSpill::RamRegion> regions;
  explicit Arena(size_t slots) {
    void *p = std::aligned_alloc(4096, slots * kSlot);
    std::memset(p, 0xEE, slots * kSlot);
    blocks.push_back(p);
    regions.push_back({p, slots * kSlot});
  }
  ~Arena() {
    for (void *p : blocks) std::free(p);
  }
};

// the fake cards: card c's buffer b holds kPhysPages pages of kPer[c][b] bytes, every byte a function of (card, buffer, physical page, offset)
struct Device {
  std::vector<std::vector<std::vector<uint8_t>>> mem;
  Device() {
    mem.resize(kPer.size());
    for (size_t c = 0; c < kPer.size(); ++c) {
      mem[c].resize(kPer[c].size());
      for (size_t b = 0; b < kPer[c].size(); ++b) {
        mem[c][b].resize(kPer[c][b] * kPhysPages);
        for (int p = 0; p < kPhysPages; ++p)
          for (size_t o = 0; o < kPer[c][b]; ++o) mem[c][b][static_cast<size_t>(p) * kPer[c][b] + o] = static_cast<uint8_t>(c * 61 + b * 17 + p * 7 + o * 3 + 1);
      }
    }
  }
};

// the bytes the synchronous save writes: for every card, every buffer, the logical pages in order
std::vector<uint8_t> reference(const Device &d, const std::vector<int32_t> &phys) {
  std::vector<uint8_t> v;
  for (size_t c = 0; c < kPer.size(); ++c)
    for (size_t b = 0; b < kPer[c].size(); ++b)
      for (int32_t p : phys) v.insert(v.end(), d.mem[c][b].begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(p) * kPer[c][b]),
                                      d.mem[c][b].begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(p) + 1) * kPer[c][b]));
  return v;
}

// logical pages [0, n) on scrambled physical pages with some consecutive runs
std::vector<int32_t> scrambled(int n, uint32_t seed) {
  std::vector<int32_t> pool(kPhysPages);
  for (int i = 0; i < kPhysPages; ++i) pool[static_cast<size_t>(i)] = i;
  std::mt19937 g(seed);
  std::vector<int32_t> out;
  // runs of 1..5 consecutive pages from random places, without repeating a page
  std::vector<bool> used(kPhysPages, false);
  while (static_cast<int>(out.size()) < n) {
    const int start = static_cast<int>(g() % kPhysPages), len = 1 + static_cast<int>(g() % 5);
    for (int k = 0; k < len && static_cast<int>(out.size()) < n; ++k) {
      const int p = (start + k) % kPhysPages;
      if (used[static_cast<size_t>(p)]) break;
      used[static_cast<size_t>(p)] = true;
      out.push_back(p);
    }
  }
  return out;
}

// A gate the copy waits at: closed for the block `at` (1-based) until open().
struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  int at = 0, blocks = 0;
  bool open_ = true, reached = false;
  void arrange(int at_block) {
    std::lock_guard<std::mutex> lk(mu);
    at = at_block;
    open_ = false;
    reached = false;
    blocks = 0;
  }
  void pass_block() {  // the worker, once per block after its copies
    std::unique_lock<std::mutex> lk(mu);
    if (++blocks == at) {
      reached = true;
      cv.notify_all();
      cv.wait(lk, [&] { return open_; });
    }
  }
  bool wait_reached(int ms = 5000) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return reached; });
  }
  void open() {
    std::lock_guard<std::mutex> lk(mu);
    open_ = true;
    cv.notify_all();
  }
};

// every block waits for the test to let it go: reached() counts the blocks whose copy is done, step() lets the next one on
struct Stepper {
  std::mutex mu;
  std::condition_variable cv;
  int reached = 0, allowed = 0;
  void pass_block() {
    std::unique_lock<std::mutex> lk(mu);
    ++reached;
    cv.notify_all();
    cv.wait(lk, [&] { return allowed >= reached; });
  }
  bool wait_reached(int n, int ms = 5000) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return reached >= n; });
  }
  void allow(int n) {
    std::lock_guard<std::mutex> lk(mu);
    allowed = n;
    cv.notify_all();
  }
};

struct Job {
  std::shared_ptr<sp::KvAsyncSave> save;
  std::thread worker;
  std::vector<int32_t> phys;
  ~Job() {
    if (worker.joinable()) worker.join();
  }
};

constexpr size_t kBounce = 4 * 1009;  // one page over every card and buffer is 1009 bytes: blocks of 4 pages

std::unique_ptr<Job> make_job(sp::KvSpill &store, const Device &dev, int n, uint32_t seed, uint64_t companion, std::function<void()> on_block,
                              std::vector<unsigned char> *bounce, int fail_block = 0, bool throw_in_copy = false, const std::vector<int32_t> *phys = nullptr) {
  auto j = std::make_unique<Job>();
  j->phys = phys ? *phys : scrambled(n, seed);
  sp::KvSavePlan plan;
  plan.per = kPer;
  plan.phys = j->phys;
  sp::KvSpill::Meta m;
  m.key = store.next_key();
  m.kind = sp::KvSpill::kSlotKv;
  m.pos = n * 64;
  m.aux[0] = 7;
  m.companion = companion;
  auto blocks = std::make_shared<int>(0);
  auto copy = [&dev, throw_in_copy](int c, size_t b, uint64_t off, size_t bytes, unsigned char *dst) {
    if (throw_in_copy) throw std::runtime_error("device lost");
    std::memcpy(dst, dev.mem[static_cast<size_t>(c)][b].data() + off, bytes);
  };
  auto sync = [on_block, blocks, fail_block](int c) {
    if (c == 0) {  // once per block
      ++*blocks;
      if (fail_block > 0 && *blocks == fail_block) return false;
      if (on_block) on_block();
    }
    return true;
  };
  j->save = std::make_shared<sp::KvAsyncSave>(store, m, std::move(plan), bounce->data(), bounce->size(), copy, sync);
  return j;
}

bool read_record(sp::KvSpill &s, uint64_t key, std::vector<uint8_t> *out) {
  sp::KvSpill::In in;
  sp::KvSpill::Meta m;
  std::string e;
  if (!in.open(s, key, &m, &e)) return false;
  out->assign(m.bytes, 0);
  size_t off = 0;
  while (off < out->size()) {
    const size_t n = in.read(out->data() + off, std::min<size_t>(1111, out->size() - off));
    if (n == 0) break;
    off += n;
  }
  return off == out->size() && in.finish(&e);
}

bool save_plain(sp::KvSpill &s, uint64_t seed, size_t bytes, uint64_t *key, uint64_t companion = 0) {
  sp::KvSpill::Meta m;
  m.key = s.next_key();
  m.kind = companion ? sp::KvSpill::kSlotKv : sp::KvSpill::kSnapshot;
  m.pos = 100;
  m.companion = companion;
  sp::KvSpill::Out out;
  std::string e;
  if (!out.open(s, m, &e) || !out.reserve(bytes)) return false;
  std::vector<uint8_t> v(bytes, static_cast<uint8_t>(seed));
  if (!out.write(v.data(), v.size()) || !out.finish(&e)) return false;
  *key = m.key;
  return true;
}

}  // namespace

int main() {
  Device dev;
  std::vector<unsigned char> bounce(kBounce);
  const int n = 20;  // pages: 5 blocks of 4
  const size_t total = (300 + 100 + 77 + 300 + 100 + 55 + 77) * static_cast<size_t>(n);  // 1009 per page over both cards: 20180 bytes: 5 slots

  // 1 + 2. byte-identical, nothing visible before the commit, progress
  {
    Arena ar(16);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, std::string(), 0, &e), "a 16-slot pool opens");
    Gate gate;
    gate.arrange(3);
    auto j = make_job(s, dev, n, 5, 0, [&] { gate.pass_block(); }, &bounce);
    expect(j->save->plannable() && j->save->start(), "start() opens the record and takes its slots");
    const uint64_t key = j->save->key();
    j->worker = std::thread([&] { j->save->run(); });
    expect(gate.wait_reached(), "the copy reached its third block");
    std::vector<uint8_t> got;
    expect(!s.has(key) && !read_record(s, key, &got), "in flight: the key is in no catalog, a reader finds nothing (no half record)");
    expect(!j->save->finished() && j->save->pages_done() == 8, "in flight: two blocks (8 pages) are covered (" + std::to_string(j->save->pages_done()) + ")");
    gate.open();
    j->worker.join();
    expect(j->save->finished() && j->save->ok(), "the save commits (" + j->save->error() + ")");
    expect(j->save->pages_done() == n, "every page is covered at the end");
    expect(s.has(key) && read_record(s, key, &got), "after the commit the record reads");
    expect(got.size() == total && got == reference(dev, j->phys), "the record is byte-identical to the synchronous save's, over scrambled physical pages");
    sp::KvSpill::Meta m;
    expect(s.meta(key, &m) && m.pos == n * 64 && m.kind == sp::KvSpill::kSlotKv && m.aux[0] == 7 && m.bytes == total, "its meta and size are the record's");
  }

  // 3. eviction while in flight: the pool is 16 slots, the job takes 5, two older records take 10; a further save evicts the oldest
  {
    Arena ar(16);
    sp::KvSpill s;
    std::string e;
    s.open_ram(ar.regions, kSlot, std::string(), 0, &e);
    uint64_t r1 = 0, r2 = 0, r3 = 0, r4 = 0;
    expect(save_plain(s, 1, 5 * kSlot, &r1) && save_plain(s, 2, 5 * kSlot, &r2), "two older records (10 slots)");
    Gate gate;
    gate.arrange(2);
    auto j = make_job(s, dev, n, 9, 0, [&] { gate.pass_block(); }, &bounce);
    expect(j->save->start(), "the job takes its 5 slots (15 of 16 in use)");
    j->worker = std::thread([&] { j->save->run(); });
    gate.wait_reached();
    expect(save_plain(s, 3, 5 * kSlot, &r3), "a save of 5 slots while the job is in flight evicts the oldest record");
    expect(!s.has(r1) && s.has(r2) && s.has(r3), "the oldest-written record went, the in-flight one's slots were not taken");
    expect(save_plain(s, 4, 5 * kSlot, &r4) && !s.has(r2), "another save evicts the next oldest");
    uint64_t big = 0;
    expect(!save_plain(s, 5, 12 * kSlot, &big), "a record bigger than what the in-flight one leaves is refused (nothing evicted for it)");
    expect(s.has(r3) && s.has(r4), "the refused save evicted nothing");
    gate.open();
    j->worker.join();
    std::vector<uint8_t> got;
    expect(j->save->ok() && read_record(s, j->save->key(), &got) && got == reference(dev, j->phys), "the record committed intact after the evictions around it");
  }

  // 4. cancel, companion gone, device error, exception
  {
    Arena ar(16);
    sp::KvSpill s;
    std::string e;
    s.open_ram(ar.regions, kSlot, std::string(), 0, &e);
    const auto resident0 = s.cpu_stats().resident_chunks;
    {
      Gate gate;
      gate.arrange(2);
      auto j = make_job(s, dev, n, 11, 0, [&] { gate.pass_block(); }, &bounce);
      j->save->start();
      j->worker = std::thread([&] { j->save->run(); });
      gate.wait_reached();
      j->save->cancel();
      gate.open();
      j->worker.join();
      expect(j->save->finished() && !j->save->ok() && !s.has(j->save->key()), "cancel: the record never commits");
      expect(j->save->pages_done() <= 8, "cancel: the copy stopped at a block (" + std::to_string(j->save->pages_done()) + " pages)");
      expect(s.cpu_stats().resident_chunks == resident0, "cancel: the slots went back to the pool");
    }
    {
      uint64_t snap = 0;
      expect(save_plain(s, 6, 3 * kSlot, &snap), "a snapshot record to be the image's companion");
      Gate gate;
      gate.arrange(2);
      auto j = make_job(s, dev, n, 12, snap, [&] { gate.pass_block(); }, &bounce);
      j->save->start();
      j->worker = std::thread([&] { j->save->run(); });
      gate.wait_reached();
      s.erase(snap);  // its partner left meanwhile
      gate.open();
      j->worker.join();
      expect(j->save->finished() && !j->save->ok() && !s.has(j->save->key()), "companion gone mid-flight: the image is not committed");
      expect(s.cpu_stats().resident_chunks == resident0, "companion gone: its slots went back");
    }
    {
      auto j = make_job(s, dev, n, 13, 0, nullptr, &bounce, /*fail_block=*/2);
      j->save->start();
      j->worker = std::thread([&] { j->save->run(); });
      j->worker.join();
      expect(j->save->finished() && !j->save->ok() && !s.has(j->save->key()) && !j->save->error().empty(), "a device error at a block: not committed, an error text (" + j->save->error() + ")");
      expect(s.cpu_stats().resident_chunks == resident0, "device error: the slots went back");
    }
    {
      auto j = make_job(s, dev, n, 14, 0, nullptr, &bounce, 0, /*throw_in_copy=*/true);
      j->save->start();
      j->worker = std::thread([&] { j->save->run(); });
      j->worker.join();
      expect(j->save->finished() && !j->save->ok() && !s.has(j->save->key()), "an exception from the copy: finished, not committed, the worker returned");
      expect(s.cpu_stats().resident_chunks == resident0, "exception: the slots went back");
    }
    {
      // an image the pool cannot hold: start() refuses, nothing is open, nothing evicted
      Arena small(3);
      sp::KvSpill t;
      t.open_ram(small.regions, kSlot, std::string(), 0, &e);
      auto j = make_job(t, dev, n, 15, 0, nullptr, &bounce);
      expect(!j->save->start() && t.cpu_stats().resident_chunks == 0, "a 3-slot pool refuses a 5-slot image at start()");
    }
    {
      // a block that does not fit the bounce: not plannable (the model keeps the synchronous save)
      std::vector<unsigned char> tiny(500);
      auto j = make_job(s, dev, n, 16, 0, nullptr, &tiny);
      expect(!j->save->plannable() && !j->save->start(), "a bounce smaller than one page over every buffer: not plannable");
    }
  }

  // 5. pages go back as the copy covers them
  {
    Arena ar(16);
    sp::KvSpill s;
    std::string e;
    s.open_ram(ar.regions, kSlot, std::string(), 0, &e);
    sp::KvPages kv(2, 24, 40, /*shared=*/true);
    expect(kv.reserve(0, n * 64), "slot 0 holds 20 pages");
    std::vector<int32_t> phys;
    for (int i = 0; i < n; ++i) phys.push_back(kv.page(0, i));
    const auto held = kv.hold(0, n);
    expect(held == phys && kv.holders(phys[0]) == 2, "hold returns the slot's pages and gives each a second holder");
    Stepper st;
    auto j = make_job(s, dev, n, 1, 0, [&] { st.pass_block(); }, &bounce, 0, false, &phys);
    expect(j->save->start(), "the save starts");
    kv.release(0);  // what pc_evict does right after the save is queued
    expect(kv.free_tokens() / 64 == 20, "after the slot's release its 20 pages are still held, not free (" + std::to_string(kv.free_tokens() / 64) + " of 40 free)");
    expect(!kv.reserve(1, 24 * 64) && kv.held_pages(1) == 0, "slot 1's request for 24 pages fails while the held pages are out (20 are free)");
    j->worker = std::thread([&] { j->save->run(); });
    int released = 0, grew_at = -1;
    bool leak = false;
    for (int step = 1; step <= 5; ++step) {
      st.wait_reached(step);  // block `step`'s copy is done; blocks 1 .. step-1 are covered
      const int done = j->save->pages_done();
      if (done != (step - 1) * 4) expect(false, "pages_done after " + std::to_string(step - 1) + " blocks is " + std::to_string((step - 1) * 4) + " (got " + std::to_string(done) + ")");
      if (done > released) {
        kv.unhold(held.data() + released, done - released);
        released = done;
      }
      if (grew_at < 0 && kv.reserve(1, 24 * 64)) {
        grew_at = step;
        for (int i = 0; i < kv.held_pages(1); ++i)
          for (int k = 0; k < n; ++k)
            if (phys[static_cast<size_t>(k)] == kv.page(1, i) && k >= done) leak = true;  // a page the copy has not covered went to another slot
      }
      st.allow(step);
    }
    j->worker.join();
    expect(j->save->ok() && j->save->pages_done() == n, "the save finished");
    expect(grew_at == 2, "slot 1 got its 24 pages once the first block was covered, not at the end (step " + std::to_string(grew_at) + ")");
    expect(!leak, "no page the copy had not covered was handed to another slot");
    kv.unhold(held.data() + released, n - released);
    kv.release(1);
    expect(kv.free_tokens() == 40 * 64, "every page is free again once the copy covered it and the holders let go");
    // the fixed layout holds nothing
    sp::KvPages fixed(2, 4, 8, /*shared=*/false);
    expect(fixed.hold(0, 4).empty(), "the fixed layout has no pages to hold");
  }


  // 6. the device side: one batch per card on the save's own queue, the worker thread only, the compute queue (recording) untouched
  {
    // KvCopyBatch alone
    int submits = 0;
    std::vector<std::vector<sp::KvCopyBatch::Op>> seen;
    bool fail = false, boom = false;
    sp::KvCopyBatch b(2, [&](int c, const std::vector<sp::KvCopyBatch::Op> &ops) {
      ++submits;
      seen.resize(static_cast<size_t>(c) + 1);
      seen[static_cast<size_t>(c)] = ops;
      if (boom) throw std::runtime_error("queue lost");
      return !fail;
    });
    unsigned char a[16], d[16];
    expect(b.flush(0) && submits == 0, "an empty card submits nothing");
    b.add(0, d, a, 4);
    b.add(0, d + 4, a + 4, 4);
    b.add(1, d + 8, a + 8, 8);
    expect(b.pending(0) == 2 && b.pending(1) == 1 && submits == 0, "copies are only collected until the flush");
    expect(b.flush(1) && submits == 1 && seen[1].size() == 1 && seen[1][0].bytes == 8 && seen[1][0].dst == d + 8 && seen[1][0].src == a + 8, "a flush submits that card's ops, and only that card's");
    expect(b.pending(1) == 0 && b.pending(0) == 2, "the flushed card is empty, the other keeps its ops");
    expect(b.flush(0) && seen[0].size() == 2 && seen[0][1].dst == d + 4, "the ops go in the order they were added");
    b.add(0, d, a, 4);
    fail = true;
    expect(!b.flush(0) && b.pending(0) == 0, "a batch the queue reports failed is false and leaves nothing for the next block");
    b.add(0, d, a, 4);
    boom = true;
    bool threw = false;
    try {
      b.flush(0);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    expect(threw && b.pending(0) == 0, "a throwing queue propagates and leaves nothing behind");
    boom = fail = false;
    const size_t big = 2 * sp::KvCopyBatch::kChunk + 5;  // addresses only, nothing is touched
    auto *fd = reinterpret_cast<unsigned char *>(0x10000000000ull);
    const auto *fs = reinterpret_cast<const unsigned char *>(0x20000000000ull);
    b.add(0, fd, fs, big);
    expect(b.pending(0) == 3, "a copy over 64 MiB is split in 64 MiB pieces");
    b.flush(0);
    expect(seen[0].size() == 3 && seen[0][0].bytes == sp::KvCopyBatch::kChunk && seen[0][2].bytes == 5 && seen[0][2].dst == fd + 2 * sp::KvCopyBatch::kChunk &&
               seen[0][2].src == fs + 2 * sp::KvCopyBatch::kChunk,
           "the pieces cover the copy exactly, at the right offsets");
  }
  {
    // a whole save through the batch: the device side is the batch's submit alone, called from the worker thread only (the model's submit
    // is a Level Zero copy queue of its own; KvAsyncSave has no hook to a compute queue)
    Arena ar(16);
    sp::KvSpill s;
    std::string e;
    s.open_ram(ar.regions, kSlot, std::string(), 0, &e);
    const std::thread::id main_id = std::this_thread::get_id();
    std::atomic<int> off_thread_submits{0}, on_main{0}, batches{0};
    auto j = std::make_unique<Job>();
    j->phys = scrambled(n, 31);
    sp::KvSavePlan plan;
    plan.per = kPer;
    plan.phys = j->phys;
    sp::KvSpill::Meta m;
    m.key = s.next_key();
    m.kind = sp::KvSpill::kSlotKv;
    m.pos = n * 64;
    m.aux[0] = 7;
    auto batch = std::make_shared<sp::KvCopyBatch>(2, [&](int c, const std::vector<sp::KvCopyBatch::Op> &ops) {
      ++batches;
      if (std::this_thread::get_id() == main_id) ++on_main;
      else ++off_thread_submits;
      for (const auto &o : ops) std::memcpy(o.dst, o.src, o.bytes);  // "the copy engine"
      (void)c;
      return true;
    });
    auto copy = [&dev, batch](int c, size_t b, uint64_t off, size_t bytes, unsigned char *dst) {
      batch->add(c, dst, dev.mem[static_cast<size_t>(c)][b].data() + off, bytes);
    };
    auto sync = [batch](int c) { return batch->flush(c); };
    j->save = std::make_shared<sp::KvAsyncSave>(s, m, std::move(plan), bounce.data(), bounce.size(), copy, sync);
    expect(j->save->start(), "start() on the engine thread");
    j->worker = std::thread([&] { j->save->run(); });
    j->worker.join();
    std::vector<uint8_t> got;
    expect(j->save->ok() && read_record(s, j->save->key(), &got) && got == reference(dev, j->phys),
           "the save through the batch commits byte-identical (" + j->save->error() + ")");
    expect(on_main == 0 && off_thread_submits == batches && batches == 2 * 5, "every batch was submitted from the worker thread: 5 blocks x 2 cards (" + std::to_string(batches.load()) + ")");
  }

  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
