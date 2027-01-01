// Host-only gate: a request continued from a Tier-2 (NVMe) record gets THAT record's state, never another sequence's.
//
// place() picks the record (pc_find) and reloads it (pc_tier2_in) after evicting the parked sequences it needs room from;
// each eviction writes the evicted sequence to Tier-2 first, and once the index holds --kv-spill-records records every
// write drops the least recently used one: the records behind it move down by one. The reload used the position pc_find
// had seen, so it restored the NEXT record: another conversation's state on the slot. When that record's position was
// past the end of the prompt, the request's prefill read past its prompt (r.prompt.data() + r.prefilled) until its slot
// reached the KV capacity (the 10 Dec "prompt outgrew the KV capacity" exit) or the read left mapped memory (the 11 Dec
// SIGSEGV in Model::pf_start), every loop spending its prefill call on it (the quarter-speed minutes); when it was
// inside the prompt, the answer was computed over the wrong conversation, silently.
//
// A scripted StepModel keeps each slot's whole token history as its "state" (snapshots, Tier-2 records and KV images are
// copies of it) and picks every token from a hash of that history, so a request continued from any other sequence's
// state answers differently; the reference answer is that pure function of the prompt. Its prefill copies the engine's
// rows the way the real model does (R.tokens.assign(tokens, tokens + m)), so a read past the prompt shows under
// AddressSanitizer, and it reserves the pages it writes as the real kv_need does.
//   1. the shift itself (no shared pool): A's record is chosen, the eviction for it writes C and the record bound drops
//      the oldest; the reload must be A's (or, when A itself was dropped, another record that continues the prompt, or a
//      cold prefill), never B's. Once with B's position past the end of the prompt, once inside it.
//   1c. a KV image the model copies off the engine thread (StepModel::kv_spill_async): the record is in flight for a number of loops,
//      its pages are held back from the pool and come back block by block; the request that continues it waits for that record alone
//      and then reloads it (answer = a cold prefill's, cached = the record's position); nothing reads a record that is not committed.
//   2. a soak with a shared pool small enough to preempt: multi-turn conversations over a common system prefix on 4 slots,
//      3 Tier-2 records; every answer equals the reference, no request is cached past its prompt, the model never
//      refuses a call (Stats::kv_state_retries 0), and preemptions + Tier-2 reloads both happen.
//   3. what the engine counts for each request alone (core::RequestFacts, on its last event): a reload from the file-system tier or
//      from memory is told by the tier's read counter, with its bytes and wait; the prefill rows are the rows the prefix cache did not
//      serve; the decode steps and their rows; and, over the soak, the requests' preemptions, reloads and save waits add up to the
//      engine's totals.
//   4. the store policy (BatchConfig::store_policy fast | ahead | evict, store_after_requests; kv.set): a one-shot prompt is never copied under
//      ahead; the 2nd request of a sequence is copied while parked, off the engine thread with its pages kept, and the copy never races a
//      write (a request that continues below it waits for it); fast copies nothing and never waits; a reload of a write-ahead copy gives the
//      same snapshot, KV positions and answer as a reload of a copy made at eviction; the keys switch live; a soak under fast and under ahead.
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/kv_capacity_error.hpp"

namespace core = xenithium::core;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

constexpr int32_t kEos = 0;
constexpr int kVocab = 64;

// The next token after a history: a function of every token in it.
int32_t pick_of(const std::vector<int32_t> &h) {
  uint64_t x = 1469598103934665603ull;
  for (int32_t t : h) x = (x ^ static_cast<uint64_t>(t)) * 1099511628211ull;
  x ^= x >> 29;
  if (x % 61 == 0) return kEos;
  return static_cast<int32_t>(10 + x % 50);
}

// What a correct engine answers: the prompt's pick, then each pick after feeding the previous one.
std::vector<int32_t> reference(const std::vector<int32_t> &prompt, int max_tokens) {
  std::vector<int32_t> h = prompt, out;
  while (static_cast<int>(out.size()) < max_tokens) {
    const int32_t t = pick_of(h);
    out.push_back(t);
    if (t == kEos) break;
    h.push_back(t);
  }
  return out;
}

class SpillModel final : public core::StepModel {
 public:
  SpillModel(int slots, int64_t cap, int64_t pool) : hist_(static_cast<size_t>(slots)), held_(static_cast<size_t>(slots), 0), cap_(cap), pool_(pool) {}

  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return cap_; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return chunk_; }
  int snap_align() const override { return align_; }
  // before the engine starts: snapshots at multiples of `align`, calls of up to `chunk` rows, a store of `snaps`
  void set_shape(int align, int chunk, int snaps) { align_ = align, chunk_ = chunk, snap_cap_ = snaps; }

  void begin(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(s)).clear();
    held_.at(static_cast<size_t>(s)) = 0;
    release_saves_locked(s, true);
  }
  void prefill(int s, const int32_t *t, int n, int32_t next) override {
    (void)next;
    std::lock_guard<std::mutex> lk(mu_);
    auto &h = hist_.at(static_cast<size_t>(s));
    note_write_locked(s, static_cast<int64_t>(h.size()));
    if (n < 1) throw std::invalid_argument("spill model: prefill of no tokens");
    if (static_cast<int64_t>(h.size()) + n > cap_) throw xenithium::util::KvCapacityError(static_cast<int64_t>(h.size()), n, cap_);
    // the real model's kv_need: the call's pages, from the pool (a runtime_error when it is out ends the server)
    if (!reserve_locked(s, static_cast<int64_t>(h.size()) + n)) throw std::runtime_error("spill model: the KV pool is out of pages");
    std::vector<int32_t> rows;
    rows.assign(t, t + n);  // as Model::pf_start copies the call's tokens (R.tokens.assign)
    for (int32_t v : rows)
      if (v < 0 || v >= kVocab) ++bad_tokens_;  // a row that is not a prompt token: read from past the prompt
    h.insert(h.end(), rows.begin(), rows.end());
    pf_slot_ = s;
    ++prefill_calls_;
  }
  int32_t prefill_pick() override {
    std::lock_guard<std::mutex> lk(mu_);
    return pick_of(hist_.at(static_cast<size_t>(pf_slot_)));
  }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(static_cast<size_t>(kVocab), 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    std::lock_guard<std::mutex> lk(mu_);
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(sl[i]));
      note_write_locked(sl[i], static_cast<int64_t>(h.size()));
      h.push_back(t[i]);
      if (pool_ > 0 && static_cast<int64_t>(h.size()) > held_.at(static_cast<size_t>(sl[i]))) ++unreserved_writes_;
      picks_.push_back(pick_of(h));
    }
  }
  void picks(int rows, int32_t *out) override {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    std::lock_guard<std::mutex> lk(mu_);
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  // shared pool (pool > 0): pages of 64 tokens, all or nothing
  int64_t kv_pool_tokens() const override { return pool_; }
  int64_t kv_free_tokens() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return free_locked();
  }
  bool kv_reserve(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    return reserve_locked(s, tokens);
  }
  void kv_release(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    held_.at(static_cast<size_t>(s)) = 0;
    release_saves_locked(s, true);
  }
  int64_t kv_held_tokens(int s) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return held_.at(static_cast<size_t>(s));
  }
  void kv_trim(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t &h = held_.at(static_cast<size_t>(s));
    h = std::min(h, up(tokens));
    release_saves_locked(s, false, tokens);
  }

  // the prefix cache: a snapshot is a copy of the slot's history
  int snap_capacity() const override { return snap_cap_; }
  int snap_save(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (static_cast<int>(snaps_.size()) >= snap_cap_) return -1;
    const int id = next_snap_++;
    snaps_[id] = hist_.at(static_cast<size_t>(s));
    return id;
  }
  void snap_restore(int s, int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(s)) = snaps_.at(id);
  }
  void snap_fork(int dst, int src, int id) override {
    (void)src;
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(dst)) = snaps_.at(id);
  }
  void snap_free(int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    snaps_.erase(id);
  }

  // Tier-2: records keyed like the real store; a snapshot record holds the history, a KV record the positions it covers
  bool spill_on() const override { return true; }
  uint64_t snap_spill(int s, int id) override {
    (void)s;
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = snaps_.find(id);
    if (it == snaps_.end()) return 0;
    const uint64_t key = ++next_key_;
    disk_snap_[key] = it->second;
    io_.tier_write_bytes += it->second.size() * 512;  // the real model counts a snapshot record's file write in the tier counters only
    return key;
  }
  // the copy off the engine thread: the record is in flight for `delay` polls; the slot's pages stay held (pinned) and go back
  // 128 tokens (two pages) per poll, as the real worker's blocks cover them; it commits when both are done
  // keep: a write-ahead copy of a parked sequence: the slot keeps its pages, so nothing is pinned away from the pool until the slot lets them
  // go (release_saves_locked); it commits after `delay` polls like the others. Every write into pages a copy still reads is counted.
  uint64_t kv_spill_async(int s, int64_t tokens, uint64_t snap_key, bool keep) override {
    (void)snap_key;
    std::lock_guard<std::mutex> lk(mu_);
    if (!async_) return spill_kv_locked(s, tokens);
    if (pool_ > 0 && held_.at(static_cast<size_t>(s)) < up(tokens)) return 0;
    const uint64_t key = ++next_key_;
    Save sv;
    sv.tokens = tokens;
    sv.keep = keep;
    sv.slot = s;
    sv.safe_from = tokens;
    sv.pinned = pool_ > 0 && !keep ? up(tokens) : 0;
    sv.delay = delay_polls_;
    saves_[key] = sv;
    pinned_total_ += sv.pinned;
    ++async_saves_;
    if (keep) ++keep_saves_;
    return key;
  }
  bool kv_save_pending() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return pinned_total_ > 0;
  }
  bool kv_save_wait() override {
    std::unique_lock<std::mutex> lk(mu_);
    if (pinned_total_ <= 0) return false;
    const auto t0 = std::chrono::steady_clock::now();
    lk.unlock();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    lk.lock();
    poll_locked();
    io_.save_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
  void spill_poll() override {
    std::lock_guard<std::mutex> lk(mu_);
    poll_locked();
  }
  // the live expert exchange: every read finds a round more (3 swaps, 2 ms of host time), as the real model's counters move over steps
  core::ExpertExchangeInfo expert_exchange() const override {
    std::lock_guard<std::mutex> lk(mu_);
    if (xchg_) {
      ++xr_.rounds;
      xr_.swaps += 3;
      xr_.host_s += 0.002;
    }
    return xr_;
  }
  void set_exchange(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    xchg_ = on;
    xr_.on = on;
  }
  void set_ram(bool on) {  // the records live in the CPU tier: a reload reads no file
    std::lock_guard<std::mutex> lk(mu_);
    ram_ = on;
  }
  void set_async(bool on, int delay_polls) {
    std::lock_guard<std::mutex> lk(mu_);
    async_ = on;
    delay_polls_ = delay_polls;
  }
  int async_saves() const {
    std::lock_guard<std::mutex> lk(mu_);
    return async_saves_;
  }
  int bad_reads() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bad_reads_;
  }
  int64_t pinned_now() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pinned_total_;
  }
  uint64_t kv_spill(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    return spill_kv_locked(s, tokens);
  }
  uint64_t spill_kv_locked(int s, int64_t tokens) {
    if (held_.at(static_cast<size_t>(s)) < up(tokens) && pool_ > 0) return 0;
    const uint64_t key = ++next_key_;
    disk_kv_[key] = tokens;
    io_.store_bytes += static_cast<uint64_t>(tokens) * 512;  // the offloading counters, as the real model keeps them
    io_.tier_write_bytes += static_cast<uint64_t>(tokens) * 512;
    return key;
  }
  bool kv_restore(int s, uint64_t key, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (saves_.count(key)) {  // a record still in flight is read by no one
      ++bad_reads_;
      return false;
    }
    const auto it = disk_kv_.find(key);
    if (it == disk_kv_.end() || it->second != tokens) return false;
    restored_kv_tokens_ = tokens;
    if (pool_ > 0 && held_.at(static_cast<size_t>(s)) < up(tokens)) ++unreserved_writes_;  // the caller reserves them first
    io_.load_bytes += static_cast<uint64_t>(tokens) * 512;
    if (!ram_) io_.tier_read_bytes += static_cast<uint64_t>(tokens) * 512;  // the CPU tier's reload is a copy out of memory: no file read
    return true;
  }
  bool snap_restore_disk(int s, uint64_t key) override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = disk_snap_.find(key);
    if (it == disk_snap_.end()) return false;
    hist_.at(static_cast<size_t>(s)) = it->second;
    restored_snap_ = it->second;  // what came back, for a comparison between two ways of writing the same state
    if (!ram_) io_.tier_read_bytes += it->second.size() * 512;  // ... and its read as a tier read plus a host-to-device load
    io_.load_bytes += it->second.size() * 512;
    ++disk_reloads_;
    return true;
  }
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (const auto it = saves_.find(kv_key); it != saves_.end()) it->second.dropped = true;  // it never commits
    disk_kv_.erase(kv_key);
    disk_snap_.erase(snap_key);
  }
  bool spill_has(uint64_t key) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_snap_.count(key) > 0 || disk_kv_.count(key) > 0 || (saves_.count(key) > 0 && !saves_.at(key).dropped);
  }

  // read-ahead (the NVMe tier's reader threads): the engine asks for the records of the sequence it picked, and leaves the request
  // waiting while the model says the record is not ready (the test makes it unready for a number of asks)
  void spill_prefetch(uint64_t kv_key, uint64_t snap_key) override {
    std::lock_guard<std::mutex> lk(mu_);
    ++prefetches_;
    last_pf_kv_ = kv_key;
    last_pf_snap_ = snap_key;
  }
  bool spill_ready(uint64_t kv_key, uint64_t snap_key) const override {
    (void)snap_key;
    std::lock_guard<std::mutex> lk(mu_);
    ++ready_asks_;
    if (saves_.count(kv_key)) return false;  // still being copied
    if (not_ready_ > 0) {
      --not_ready_;
      return false;
    }
    return true;
  }
  void set_not_ready(int asks) {
    std::lock_guard<std::mutex> lk(mu_);
    not_ready_ = asks;
  }
  int prefetches() const {
    std::lock_guard<std::mutex> lk(mu_);
    return prefetches_;
  }
  int ready_asks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_asks_;
  }
  uint64_t last_prefetch_snap() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_pf_snap_;
  }

  core::KvOffloadIo spill_io() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return io_;
  }
  int bad_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bad_tokens_;
  }
  int unreserved_writes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return unreserved_writes_;
  }
  int disk_reloads() const {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_reloads_;
  }
  // writes into pages a copy still read (a write-ahead copy of the slot's pages must not see its slot's pages change under it)
  int copy_races() const {
    std::lock_guard<std::mutex> lk(mu_);
    return copy_races_;
  }
  int keep_saves() const {
    std::lock_guard<std::mutex> lk(mu_);
    return keep_saves_;
  }
  int records() const {  // the snapshot records the tier holds now, in flight ones too
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int>(disk_snap_.size());
  }
  std::vector<int32_t> restored_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return restored_snap_;
  }
  int64_t restored_kv_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return restored_kv_tokens_;
  }

 private:
  static int64_t up(int64_t t) { return (t + 63) / 64 * 64; }
  int64_t free_locked() const {
    int64_t used = pinned_total_;  // pages held for saves in flight are not free
    for (int64_t h : held_) used += h;
    return pool_ - used;
  }
  struct Save {
    int64_t tokens = 0, pinned = 0;
    int delay = 0;
    bool dropped = false;
    bool keep = false;       // a write-ahead copy: its slot keeps the pages
    int slot = -1;           // the slot whose pages it reads (-1: they are held by the copy alone)
    int64_t safe_from = 0;   // positions from here on are in pages the slot no longer shares with the copy
  };
  // The slot lets its pages go (release, a fresh sequence) or gives back the ones past `from` (trim): a write-ahead copy that still reads them
  // holds them back from now on, as any save does (the real model's hold). A trim leaves the page the cut falls in shared.
  void release_saves_locked(int s, bool all, int64_t from = 0) {
    for (auto &[k, sv] : saves_) {
      if (sv.slot != s) continue;
      if (all) {
        if (sv.keep) {
          sv.keep = false;
          sv.pinned = pool_ > 0 ? up(sv.tokens) : 0;
          pinned_total_ += sv.pinned;
        }
        sv.slot = -1;
      } else {
        sv.safe_from = std::min(sv.safe_from, up(from));
      }
    }
  }
  // a row is written at position `at` of slot s: into a page a copy of the slot still reads?
  void note_write_locked(int s, int64_t at) {
    for (const auto &[k, sv] : saves_)
      if (sv.slot == s && !sv.dropped && at < std::min(sv.tokens, sv.safe_from)) ++copy_races_;
  }
  void poll_locked() {
    for (auto it = saves_.begin(); it != saves_.end();) {
      Save &sv = it->second;
      const int64_t give = std::min<int64_t>(sv.pinned, 128);
      sv.pinned -= give;
      pinned_total_ -= give;
      if (sv.delay > 0) --sv.delay;
      if (sv.pinned > 0 || sv.delay > 0) {
        ++it;
        continue;
      }
      if (!sv.dropped) {
        disk_kv_[it->first] = sv.tokens;
        io_.store_bytes += static_cast<uint64_t>(sv.tokens) * 512;
        io_.tier_write_bytes += static_cast<uint64_t>(sv.tokens) * 512;
        ++io_.saves_async;
      }
      it = saves_.erase(it);
    }
    io_.saves_inflight = saves_.size();
  }
  bool reserve_locked(int s, int64_t tokens) {
    if (pool_ <= 0) return true;
    if (tokens > cap_) return false;
    int64_t &h = held_.at(static_cast<size_t>(s));
    if (up(tokens) <= h) return true;
    if (up(tokens) - h > free_locked()) return false;
    h = up(tokens);
    return true;
  }

  mutable std::mutex mu_;
  std::vector<std::vector<int32_t>> hist_;
  std::vector<int64_t> held_;
  int64_t cap_, pool_;
  int align_ = 1, chunk_ = 64, snap_cap_ = 64;
  int pf_slot_ = 0;
  std::vector<int32_t> picks_;
  std::map<int, std::vector<int32_t>> snaps_;
  int next_snap_ = 0;
  std::map<uint64_t, std::vector<int32_t>> disk_snap_;
  std::map<uint64_t, int64_t> disk_kv_;
  uint64_t next_key_ = 0;
  core::KvOffloadIo io_;
  int bad_tokens_ = 0, unreserved_writes_ = 0, disk_reloads_ = 0, prefill_calls_ = 0;
  int prefetches_ = 0;
  uint64_t last_pf_kv_ = 0, last_pf_snap_ = 0;
  mutable int not_ready_ = 0, ready_asks_ = 0;
  bool async_ = false, ram_ = false, xchg_ = false;
  mutable core::ExpertExchangeInfo xr_;
  int delay_polls_ = 0, async_saves_ = 0, bad_reads_ = 0, copy_races_ = 0, keep_saves_ = 0;
  std::vector<int32_t> restored_snap_;
  int64_t restored_kv_tokens_ = -1;
  int64_t pinned_total_ = 0;
  std::map<uint64_t, Save> saves_;
};

struct Got {
  std::vector<int32_t> toks;
  core::Finish fin = core::Finish::none;
  int32_t cached = -1;
  std::shared_ptr<const core::RequestFacts> facts;  // the last event's
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Got> by;
  int stray_facts = 0;  // events other than a request's last that carried facts
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      Got &g = by[e[i].id];
      g.toks.insert(g.toks.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].cached_tokens >= 0) g.cached = e[i].cached_tokens;
      if (e[i].finish != core::Finish::none) g.fin = e[i].finish, g.facts = e[i].facts;
      else if (e[i].facts) ++stray_facts;
    }
    cv.notify_all();
  }
  bool wait_all(const std::vector<uint64_t> &ids, double s) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] {
      for (uint64_t id : ids)
        if (by[id].fin == core::Finish::none) return false;
      return true;
    });
  }
};

core::SamplingParams greedy(int max_tokens) {
  core::SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = max_tokens;
  return p;
}

struct TmpDir {
  std::string path;
  TmpDir() {
    char tpl[] = "/tmp/xen-spill-reload-XXXXXX";
    const char *d = ::mkdtemp(tpl);
    if (!d) throw std::runtime_error("mkdtemp");
    path = d;
  }
  ~TmpDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

core::BatchConfig cfg(const std::string &dir, int records) {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.prefix_min_tokens = 16;
  bc.kv_spill_dir = dir;
  bc.kv_spill_records = records;
  bc.kv_spill_min_tokens = 16;
  return bc;
}

// a prompt of len tokens in 10..59 that starts with `tag` (distinct tags: no common prefix)
std::vector<int32_t> prompt_of(int len, int32_t tag, uint32_t seed) {
  std::mt19937 g(seed);
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (auto &t : p) t = static_cast<int32_t>(10 + g() % 50);
  p[0] = tag;
  return p;
}

// One request alone; its answer.
Got run_one(core::BatchEngine &e, Collect &sink, uint64_t id, const std::vector<int32_t> &prompt, int max_tokens) {
  e.submit(id, prompt, greedy(max_tokens));
  if (!sink.wait_all({id}, 20)) return Got{};
  std::lock_guard<std::mutex> lk(sink.mu);
  return sink.by[id];
}

// What the engine counted for the request that continued from a record: one reload from the tier the model's read counter says, with
// the bytes the load counter moved over the request, the prefill rows past the cached tokens, and plain decode steps alone in the batch.
void check_reload_facts(const char *what, const Got &g, uint64_t load_delta, size_t prompt, bool ram, const Collect &sink) {
  const std::string w = std::string("facts (") + what + (ram ? ", CPU tier" : ", file-system tier") + "): ";
  const auto &fx = g.facts;
  expect(fx && sink.stray_facts == 0, w + "the request's last event carries its facts, no other event does");
  if (!fx) return;
  const uint32_t here = ram ? fx->kv_reloads_ram : fx->kv_reloads_nvme, other = ram ? fx->kv_reloads_nvme : fx->kv_reloads_ram;
  const uint64_t bytes = ram ? fx->kv_reload_ram_bytes : fx->kv_reload_nvme_bytes, bytes_other = ram ? fx->kv_reload_nvme_bytes : fx->kv_reload_ram_bytes;
  expect(here == 1 && other == 0 && bytes > 0 && bytes_other == 0 && bytes == load_delta,
         w + "one reload, from that tier, with the bytes the load counter moved (" + std::to_string(bytes) + " of " + std::to_string(load_delta) + ")");
  expect((ram ? fx->kv_reload_ram_s : fx->kv_reload_nvme_s) >= 0.0 && (ram ? fx->kv_reload_nvme_s : fx->kv_reload_ram_s) == 0.0, w + "its wait is on that tier alone");
  expect(fx->prefill_calls >= 1 && fx->prefill_rows == prompt - static_cast<size_t>(g.cached) && fx->prefill_s >= 0.0,
         w + "the prefill rows are the prompt past the cached " + std::to_string(g.cached) + " tokens (" + std::to_string(fx->prefill_rows) + ")");
  expect(fx->decode_steps >= 1 && fx->decode_rows_own == fx->decode_steps && fx->decode_rows_batch == fx->decode_steps && fx->preemptions == 0 && (ram || fx->exchange_rounds == 0) &&
             fx->save_waits == 0 && fx->save_defers == 0,
         w + "plain decode steps of one row, alone in the batch (" + std::to_string(fx->decode_steps) + " steps), no preemption, exchange or save wait");
}

// 1. The shift, deterministically: two slots, a record bound of 2. A, B, C, D run one after the other (each later one
// evicts the least recently parked slot to Tier-2: records A, B), then A's next turn E: the record pc_find picks is A's, and
// the eviction that frees a slot for E writes C, which pushes the oldest record out of the bound.
void test_shift(bool b_past_end) {
  const char *what = b_past_end ? "record B ends past the prompt" : "record B ends inside the prompt";
  TmpDir dir;
  SpillModel fm(2, 4096, 0);
  core::BatchEngine e(fm, cfg(dir.path, 2));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 11), PB = prompt_of(b_past_end ? 300 : 110, 2, 12), PC = prompt_of(100, 3, 13), PD = prompt_of(100, 4, 14);
  const Got a = run_one(e, sink, 1, PA, out_n);
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);
  run_one(e, sink, 4, PD, out_n);
  std::vector<int32_t> PE = PA;  // A's next turn: A's prompt, A's answer, five new tokens
  PE.insert(PE.end(), a.toks.begin(), a.toks.end());
  for (int k = 0; k < 5; ++k) PE.push_back(static_cast<int32_t>(20 + k));
  const auto s0 = e.stats();
  const Got g = run_one(e, sink, 5, PE, out_n);
  const auto s1 = e.stats();
  e.stop();
  expect(a.toks == reference(PA, out_n), std::string("shift (") + what + "): A answers as the reference");
  expect(g.fin != core::Finish::none, std::string("shift (") + what + "): A's next turn finishes");
  expect(g.toks == reference(PE, out_n), std::string("shift (") + what + "): A's next turn answers as a cold prefill would (not over B's state)");
  expect(g.cached >= 0 && g.cached < static_cast<int32_t>(PE.size()), std::string("shift (") + what + "): it continues from a position inside its prompt (cached " +
                                                                    std::to_string(g.cached) + " of " + std::to_string(PE.size()) + ")");
  expect(g.cached == 0 || g.cached == static_cast<int32_t>(PA.size()), std::string("shift (") + what + "): from A's record or from token 0, nothing else (cached " +
                                                                         std::to_string(g.cached) + ")");
  expect(s1.kv_state_retries == 0 && s1.kv_capacity_errors == 0, std::string("shift (") + what + "): the model never refused a call (" +
                                                                       std::to_string(s1.kv_state_retries) + " reruns)");
  expect(fm.bad_tokens() == 0, std::string("shift (") + what + "): every prefilled row was a prompt token (" + std::to_string(fm.bad_tokens()) + " were not)");
  expect(s1.spill_saves >= 3, std::string("shift (") + what + "): Tier-2 wrote the evicted sequences (" + std::to_string(s1.spill_saves) + " saves)");
  expect(s1.spill_restores - s0.spill_restores == 1 && g.cached == static_cast<int32_t>(PA.size()),
         std::string("shift (") + what + "): A's record is the one reloaded (it is kept over the records the eviction writes)");
  // the offloading counters (vllm:external_prefix_cache_*, vllm:kv_offload_tiering_chunk_*, the transfer sizes)
  expect(s1.spill_queries > s0.spill_queries && s1.spill_hits - s0.spill_hits == 1,
         std::string("shift (") + what + "): one chunk hit of the tier's queries (" + std::to_string(s1.spill_hits - s0.spill_hits) + " hits)");
  expect(s1.external_prefix_hits - s0.external_prefix_hits == static_cast<uint64_t>(PA.size()) &&
             s1.external_prefix_queries > s0.external_prefix_queries,
         std::string("shift (") + what + "): the external prefix cache counted A's tokens as hits, and queried the prompt");
  expect(s1.prefix_hits == s0.prefix_hits, std::string("shift (") + what + "): the tier's tokens are not local prefix cache hits");
  // No shared pool here, so the records are snapshots only. The real model counts a snapshot's file write and read in the tier
  // counters, its host-to-device application as a load, and no store: the device-to-host copy of a snapshot is the prefix
  // cache's (snap_save), not the offload store's. The store histogram moves with KV page images, in the soak below.
  expect(s1.kv_offload_io.tier_write_bytes > 0 && s1.kv_offload_io.tier_read_bytes > 0 && s1.kv_offload_io.load_bytes > 0 && s1.kv_offload_load_size.count > 0 &&
             s1.kv_offload_store_size.count == 0,
         std::string("shift (") + what + "): snapshot-only records move the tier counters and the load histogram, not the store histogram");
  check_reload_facts(what, g, s1.kv_offload_io.load_bytes - s0.kv_offload_io.load_bytes, PE.size(), false, sink);
}

// 1a. The same scenario with the records in the CPU tier (the model's reloads read no file): the facts count the reload as RAM.
void test_shift_ram() {
  TmpDir dir;
  SpillModel fm(2, 4096, 0);
  fm.set_ram(true);
  fm.set_exchange(true);
  core::BatchEngine e(fm, cfg(dir.path, 8));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 41), PB = prompt_of(100, 2, 42), PC = prompt_of(100, 3, 43);
  const Got a = run_one(e, sink, 1, PA, out_n);
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);  // 2 slots: A's slot is evicted to the tier for C
  std::vector<int32_t> PE = PA;
  PE.insert(PE.end(), a.toks.begin(), a.toks.end());
  for (int k = 0; k < 5; ++k) PE.push_back(static_cast<int32_t>(20 + k));
  const auto s0 = e.stats();
  const Got g = run_one(e, sink, 5, PE, out_n);
  const auto s1 = e.stats();
  e.stop();
  expect(g.toks == reference(PE, out_n) && g.cached == static_cast<int32_t>(PA.size()), "facts (CPU tier): the request continued from A's record and answers as a cold prefill would");
  check_reload_facts("records in memory", g, s1.kv_offload_io.load_bytes - s0.kv_offload_io.load_bytes, PE.size(), true, sink);
  // the exchange's rounds in the loops the request ran: each is a round of 3 swaps and 2 ms of host time in the model's counters
  if (g.facts)
    expect(g.facts->exchange_rounds >= g.facts->decode_steps && g.facts->exchange_swaps == 3 * g.facts->exchange_rounds &&
               std::abs(g.facts->exchange_stall_s - 0.002 * g.facts->exchange_rounds) < 1e-9,
           "facts (CPU tier): the exchange's rounds, swaps and host time while the request ran (" + std::to_string(g.facts->exchange_rounds) + " rounds over " +
               std::to_string(g.facts->decode_steps) + " decode steps)");
  expect(s1.kv_offload_io.tier_read_bytes == 0, "facts (CPU tier): the model read no file");
  std::lock_guard<std::mutex> lk(sink.mu);
  expect(sink.by[1].facts && sink.by[1].facts->kv_reloads_ram + sink.by[1].facts->kv_reloads_nvme == 0 && sink.by[1].facts->prefill_rows == PA.size(),
         "facts (CPU tier): a request that reloaded nothing says so, and its prefill rows are its whole prompt");
}

// 1b. A record still being read ahead (or written back): the request that continues it is read-ahead started at admission, waits for
// its own record (the model says not ready for a number of asks) while another request keeps decoding, and then reloads: its answer is
// a cold prefill's and it continues from the record.
void test_deferred() {
  TmpDir dir;
  SpillModel fm(3, 4096, 0);
  core::BatchEngine e(fm, cfg(dir.path, 8));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 21), PB = prompt_of(100, 2, 22), PC = prompt_of(100, 3, 23), PD = prompt_of(100, 4, 24), PF = prompt_of(60, 5, 25);
  const Got a = run_one(e, sink, 1, PA, out_n);
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);
  run_one(e, sink, 4, PD, out_n);  // 3 slots: A's slot is evicted to the tier for D
  std::vector<int32_t> PE = PA;
  PE.insert(PE.end(), a.toks.begin(), a.toks.end());
  for (int k = 0; k < 5; ++k) PE.push_back(static_cast<int32_t>(20 + k));
  const int asks0 = fm.ready_asks(), pf0 = fm.prefetches();
  fm.set_not_ready(40);
  e.submit(6, PF, greedy(200));  // a long request that keeps the engine stepping
  e.submit(5, PE, greedy(out_n));
  const bool done = sink.wait_all({5, 6}, 30);
  const auto s1 = e.stats();
  e.stop();
  Got g, f;
  {
    std::lock_guard<std::mutex> lk(sink.mu);
    g = sink.by[5];
    f = sink.by[6];
  }
  expect(done, "deferred: both requests finish");
  expect(fm.prefetches() > pf0 && fm.last_prefetch_snap() != 0, "deferred: the engine asked the model to read the record ahead (" + std::to_string(fm.prefetches() - pf0) + " asks)");
  expect(fm.ready_asks() - asks0 >= 40, "deferred: the request waited through the 40 'not ready' answers (" + std::to_string(fm.ready_asks() - asks0) + " asks)");
  expect(g.toks == reference(PE, out_n) && f.toks == reference(PF, 200), "deferred: both answer as a cold prefill would");
  expect(g.cached == static_cast<int32_t>(PA.size()) && s1.spill_restores >= 1, "deferred: the waiting request continued from its record once it was ready (cached " + std::to_string(g.cached) + ")");
}

// 1c. A KV image copied off the engine thread (kv_spill_async): D evicts A's parked slot, A's image is in flight for 150 loops (its pages
// held back from the shared pool, 128 tokens a loop); A's next turn E, submitted meanwhile beside a long request that keeps the
// engine stepping, waits for A's record alone, then reloads it: nothing read a half-written record, E's answer is a cold prefill's and it
// continues from A's position, the long request is not held up by it, and the scheduler never waited for the save (no pool pressure).
void test_async_inflight() {
  TmpDir dir;
  SpillModel fm(3, 4096, 3 * 4096);
  fm.set_async(true, 150);
  core::BatchEngine e(fm, cfg(dir.path, 8));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 31), PB = prompt_of(100, 2, 32), PC = prompt_of(100, 3, 33), PD = prompt_of(100, 4, 34), PF = prompt_of(60, 5, 35);
  const Got a = run_one(e, sink, 1, PA, out_n);
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);
  run_one(e, sink, 4, PD, out_n);  // 3 slots: A's slot is evicted for D, its image copied in the background
  std::vector<int32_t> PE = PA;
  PE.insert(PE.end(), a.toks.begin(), a.toks.end());
  for (int k = 0; k < 5; ++k) PE.push_back(static_cast<int32_t>(20 + k));
  const int asks0 = fm.ready_asks();
  e.submit(6, PF, greedy(400));  // keeps the engine stepping while E waits for its record
  e.submit(5, PE, greedy(out_n));
  const bool done = sink.wait_all({5, 6}, 30);
  const auto s1 = e.stats();
  e.stop();
  Got g, f;
  {
    std::lock_guard<std::mutex> lk(sink.mu);
    g = sink.by[5];
    f = sink.by[6];
  }
  expect(done, "async save: both requests finish");
  expect(fm.async_saves() >= 1, "async save: evictions went through kv_spill_async (" + std::to_string(fm.async_saves()) + ")");
  expect(fm.bad_reads() == 0, "async save: no one read a record that was still in flight (" + std::to_string(fm.bad_reads()) + ")");
  expect(fm.ready_asks() - asks0 >= 2, "async save: the request waited for its record while it was in flight (" + std::to_string(fm.ready_asks() - asks0) + " asks)");
  expect(g.toks == reference(PE, out_n) && f.toks == reference(PF, 400), "async save: both answer as a cold prefill would");
  expect(g.cached == static_cast<int32_t>(PA.size()) && s1.spill_restores >= 1, "async save: E continued from A's record once it committed (cached " + std::to_string(g.cached) + ")");
  expect(s1.kv_offload_io.save_wait_s == 0.0, "async save: the scheduler never waited for a save (no pool pressure)");
  expect(s1.kv_state_retries == 0 && fm.unreserved_writes() == 0 && fm.bad_tokens() == 0, "async save: the model never refused a call, no write past a reserved page");
}

// 2. A soak: conversations over a common system prefix, several turns each, on 4 slots whose shared pool holds about two
// requests' worth, 3 Tier-2 records. Every answer must be the reference answer.
// Returns whether the run covered what it is for (preemptions and Tier-2 reloads both happened): the schedule depends on
// thread timing, so main() runs it again (another seed, up to 3 times) when it did not; every run's answers are checked.
bool test_soak(int attempt, bool async = false, const char *policy = "evict", int after = 2) {
  const std::string pol = policy;
  TmpDir dir;
  const int slots = 4;
  SpillModel fm(slots, 4096, 1536);
  if (async) fm.set_async(true, 3);  // every image in flight for 3 loops, its pages held back and returned 128 tokens a loop
  core::BatchConfig bc = cfg(dir.path, 3);
  bc.store_policy = pol;  // evict: today's copy at eviction and preemption; fast: none; ahead: a copy of a parked sequence from its 2nd request
  bc.store_after_requests = after;  // (ahead) from its `after`-th request
  core::BatchEngine e(fm, bc);
  Collect sink;
  e.start(&sink);
  std::mt19937 rng(558u + static_cast<uint32_t>(attempt));
  const auto sys = prompt_of(160, 5, 99);  // the common system prefix (policy + tools)
  struct Conv {
    std::vector<int32_t> prompt;
    int turns_left = 0;
    uint64_t id = 0;
    int max_tokens = 0;
  };
  const int nconv = 24;
  std::vector<Conv> conv(static_cast<size_t>(nconv));
  uint64_t next_id = 100;
  std::vector<uint64_t> all;
  std::map<uint64_t, std::pair<std::vector<int32_t>, int>> asked;  // id -> (prompt, max_tokens)
  auto submit = [&](Conv &c) {
    c.id = next_id++;
    c.max_tokens = 8 + static_cast<int>(rng() % 120);
    asked[c.id] = {c.prompt, c.max_tokens};
    all.push_back(c.id);
    e.submit(c.id, c.prompt, greedy(c.max_tokens));
  };
  for (int i = 0; i < nconv; ++i) {
    Conv &c = conv[static_cast<size_t>(i)];
    c.prompt = sys;
    const auto user = prompt_of(20 + static_cast<int>(rng() % 200), static_cast<int32_t>(10 + i), 1000u + static_cast<uint32_t>(i));
    c.prompt.insert(c.prompt.end(), user.begin(), user.end());
    c.turns_left = 2 + static_cast<int>(rng() % 4);
  }
  // 8 conversations at a time (twice the slots), each next turn once the last one finished
  size_t started = 0;
  std::vector<size_t> live;
  while (started < conv.size() && live.size() < 8) {
    submit(conv[started]);
    live.push_back(started++);
  }
  const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  bool timed_out = false;
  while (!live.empty()) {
    if (std::chrono::steady_clock::now() > t_end) {
      timed_out = true;
      break;
    }
    std::vector<size_t> next_live;
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, std::chrono::milliseconds(200));
    }
    for (size_t k : live) {
      Conv &c = conv[k];
      Got g;
      {
        std::lock_guard<std::mutex> lk(sink.mu);
        g = sink.by[c.id];
      }
      if (g.fin == core::Finish::none) {
        next_live.push_back(k);
        continue;
      }
      if (--c.turns_left > 0 && g.fin != core::Finish::error) {
        c.prompt.insert(c.prompt.end(), g.toks.begin(), g.toks.end());
        const auto user = prompt_of(5 + static_cast<int>(rng() % 60), static_cast<int32_t>(10 + rng() % 50), static_cast<uint32_t>(rng()));
        c.prompt.insert(c.prompt.end(), user.begin(), user.end());
        submit(c);
        next_live.push_back(k);
      } else if (started < conv.size()) {
        submit(conv[started]);
        next_live.push_back(started++);
      }
    }
    live.swap(next_live);
  }
  const auto st = e.stats();
  e.stop();
  expect(!timed_out, "soak: every conversation finished within 120 s (" + std::to_string(all.size()) + " requests)");
  int wrong = 0, past = 0, unfinished = 0;
  std::string first_wrong;
  {
    std::lock_guard<std::mutex> lk(sink.mu);
    for (uint64_t id : all) {
      const Got &g = sink.by[id];
      const auto &[p, mt] = asked[id];
      if (g.fin == core::Finish::none) {
        ++unfinished;
        continue;
      }
      if (g.toks != reference(p, mt)) {
        if (first_wrong.empty())
          first_wrong = " (first: request " + std::to_string(id) + ", prompt " + std::to_string(p.size()) + ", cached " + std::to_string(g.cached) + ")";
        ++wrong;
      }
      if (g.cached >= static_cast<int32_t>(p.size())) ++past;
    }
  }
  expect(unfinished == 0, "soak: no request left unfinished (" + std::to_string(unfinished) + ")");
  expect(wrong == 0, "soak: every answer is the reference answer (" + std::to_string(wrong) + " of " + std::to_string(all.size()) + " differ)" + first_wrong);
  expect(past == 0, "soak: no request was continued from past its prompt's end (" + std::to_string(past) + ")");
  {  // what the requests saw adds up to what the engine did
    uint64_t pre = 0, reloads = 0, saves = 0, missing = 0;
    double wait = 0;
    std::lock_guard<std::mutex> lk(sink.mu);
    for (uint64_t id : all) {
      const Got &g = sink.by[id];
      if (!g.facts) {
        ++missing;
        continue;
      }
      pre += g.facts->preemptions;
      reloads += g.facts->kv_reloads_ram + g.facts->kv_reloads_nvme;
      saves += g.facts->save_waits;
      wait += g.facts->save_wait_s;
    }
    expect(missing == 0 && sink.stray_facts == 0, "soak facts: every request's last event carries facts (" + std::to_string(missing) + " without)");
    expect(pre == st.preemptions, "soak facts: the requests' preemptions add up to the engine's (" + std::to_string(pre) + " of " + std::to_string(st.preemptions) + ")");
    expect(reloads == st.spill_restores, "soak facts: the requests' tier reloads add up to the engine's (" + std::to_string(reloads) + " of " + std::to_string(st.spill_restores) + ")");
    expect((saves > 0 || st.kv_offload_io.save_wait_s == 0) && wait + 1e-9 >= st.kv_offload_io.save_wait_s,
           "soak facts: the requests' waits for pages a save held (" + std::to_string(saves) + " waits, " + std::to_string(wait) + " s) cover the model's own count (" +
               std::to_string(st.kv_offload_io.save_wait_s) + " s)");
  }
  expect(st.kv_state_retries == 0 && st.kv_capacity_errors == 0, "soak: the model never refused a call (" + std::to_string(st.kv_state_retries) + " reruns, " +
                                                                    std::to_string(st.kv_capacity_errors) + " failures)");
  expect(fm.bad_tokens() == 0, "soak: every prefilled row was a prompt token (" + std::to_string(fm.bad_tokens()) + " were not)");
  expect(fm.unreserved_writes() == 0, "soak: nothing was written past a slot's reserved pages (" + std::to_string(fm.unreserved_writes()) + ")");
  if (pol == "fast") {  // nothing is ever copied, so nothing is waited for or reloaded
    expect(st.spill_saves == 0 && st.spill_restores == 0 && st.store_copies_ahead == 0 && st.store_copies_evict == 0 && st.kv_offload_io.save_wait_s == 0.0,
           "soak fast: no copy, no reload and no wait for a save (" + std::to_string(st.spill_saves) + " saves, " + std::to_string(st.spill_restores) + " reloads)");
    expect(st.evictions_without_copy > 0 && st.evictions_with_copy == 0, "soak fast: every eviction dropped its sequence with no copy (" +
                                                                              std::to_string(st.evictions_without_copy) + " evictions)");
  } else if (pol == "ahead") {  // the copies are few and a run may reload none: the load side is checked when a reload happened
    expect(st.kv_offload_store_size.count > 0 && st.kv_offload_io.store_bytes > 0 && st.kv_offload_io.tier_write_bytes >= st.kv_offload_io.store_bytes &&
               (st.spill_restores == 0 || (st.kv_offload_load_size.count > 0 && st.kv_offload_io.load_bytes > 0)),
           "soak ahead: KV page images moved the store histogram and the transfer counters, and a reload the load side");
  } else {
    expect(st.kv_offload_store_size.count > 0 && st.kv_offload_load_size.count > 0 && st.kv_offload_io.store_bytes > 0 && st.kv_offload_io.load_bytes > 0 &&
               st.kv_offload_io.tier_write_bytes >= st.kv_offload_io.store_bytes,
           "soak: KV page images moved the store and load histograms and the transfer counters");
  }
  if (pol == "ahead") {
    expect(st.store_copies_ahead > 0 && st.store_copies_evict == 0 && st.store_copies_ahead == st.spill_saves,
           "soak ahead: every copy was a write-ahead copy of a parked sequence, none at eviction (" + std::to_string(st.store_copies_ahead) + " copies)");
    expect(fm.copy_races() == 0, "soak ahead: nothing was written into pages a write-ahead copy still read (" + std::to_string(fm.copy_races()) + ")");
  }
  if (async) {
    expect(fm.async_saves() > 0, "async soak: the evictions and preemptions went through kv_spill_async (" + std::to_string(fm.async_saves()) + ")");
    expect(fm.bad_reads() == 0, "async soak: no record was read while it was in flight (" + std::to_string(fm.bad_reads()) + ")");
    std::printf("[INFO] async soak: %d images copied in the background, the scheduler waited %.4f s for pages a save held\n", fm.async_saves(),
                st.kv_offload_io.save_wait_s);
  }
  const bool covered = pol == "fast" ? st.preemptions > 0 && st.evictions_without_copy > 3 && st.prefix_hits > 0
                                      : st.preemptions > 0 && st.spill_saves > 3 && st.spill_restores > 0 && st.prefix_hits + st.external_prefix_hits > 0;
  std::printf("[%s] soak %s%s%s (run %d): %llu preemptions, %llu Tier-2 saves, %llu reloads, %llu RAM prefix-cache tokens\n", covered ? "PASS" : "INFO", policy,
              pol == "ahead" ? (" N=" + std::to_string(after)).c_str() : "", async ? " (async saves)" : "", attempt + 1, static_cast<unsigned long long>(st.preemptions), static_cast<unsigned long long>(st.spill_saves),
              static_cast<unsigned long long>(st.spill_restores), static_cast<unsigned long long>(st.prefix_hits));
  return covered;
}

// ---- the store policy (BatchConfig::store_policy / store_after_requests; kv.set store_policy, store_after_requests) ----

core::BatchConfig cfg_store(const std::string &dir, int records, const char *policy, int after = 2) {
  core::BatchConfig bc = cfg(dir, records);
  bc.store_policy = policy;
  bc.store_after_requests = after;
  return bc;
}

// a conversation's next request: its prompt, the reply it got, five new tokens
std::vector<int32_t> turn_of(const std::vector<int32_t> &prompt, const Got &g) {
  std::vector<int32_t> t = prompt;
  t.insert(t.end(), g.toks.begin(), g.toks.end());
  for (int k = 0; k < 5; ++k) t.push_back(static_cast<int32_t>(20 + k));
  return t;
}

// A model like the served ones: snapshots at multiples of 64, calls of up to 1,024 rows, the server's mark policy.
core::BatchConfig cfg_chat(const std::string &dir, const char *policy) {
  core::BatchConfig bc = cfg_store(dir, 32, policy);
  bc.prefix_min_tokens = 256;
  bc.prefix_mark_min = 256;
  bc.kv_spill_min_tokens = 256;
  bc.prefix_mark_last = bc.prefix_mark_head = bc.prefix_slot_reserve = true;
  return bc;
}

// A chat as the server renders it: the system head (the same in every chat), then user and assistant messages, the last of them the
// open header of the reply. The next turn renders everything before that header the same way and the reply in another form.
struct Chat {
  static constexpr int kHead = 320, kOpen = 6;
  std::vector<int32_t> body;  // everything before the open header
  explicit Chat(uint32_t seed, int user) {
    body = prompt_of(kHead, 1, 5);
    say(seed, user);
  }
  void say(uint32_t seed, int n) {
    const auto m = prompt_of(n, static_cast<int32_t>(3 + seed % 7), seed);
    body.insert(body.end(), m.begin(), m.end());
  }
  std::vector<int32_t> prompt() const {
    std::vector<int32_t> p = body;
    for (int k = 0; k < kOpen; ++k) p.push_back(2);
    return p;
  }
  core::SamplingParams params(int max_tokens) const {
    core::SamplingParams sp = greedy(max_tokens);
    sp.prefix_head = kHead;
    sp.prefix_mark = static_cast<int32_t>(body.size());
    return sp;
  }
};

core::CtlResult kv_set(core::BatchEngine &e, const char *key, core::CtlValue v) {
  core::CtlArgs a;
  a.emplace_back(key, std::move(v));
  return e.runtime_set("kv.set", a);
}

// K1. A one-shot prompt is never copied: under ahead with N = 2 the first request of a sequence parks without a write, and when it is
// evicted later the tier holds nothing of it (counted as an eviction without a copy).
void test_store_one_shot() {
  TmpDir dir;
  SpillModel fm(2, 4096, 0);
  fm.set_async(true, 2);
  core::BatchEngine e(fm, cfg_store(dir.path, 8, "ahead"));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 61), PB = prompt_of(100, 2, 62), PC = prompt_of(100, 3, 63);
  const Got a = run_one(e, sink, 1, PA, out_n);
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);  // 2 slots: A's slot is evicted for C
  const auto s1 = e.stats();
  e.stop();
  expect(a.toks == reference(PA, out_n), "store one-shot: A answers as the reference");
  expect(s1.spill_saves == 0 && fm.async_saves() == 0 && fm.records() == 0, "store one-shot: nothing was copied (" + std::to_string(s1.spill_saves) + " saves, " +
                                                                                 std::to_string(fm.records()) + " records)");
  expect(s1.store_skipped_one_shot >= 2, "store one-shot: the parked one-shot sequences were counted as skipped (" + std::to_string(s1.store_skipped_one_shot) + ")");
  expect(s1.evictions_without_copy >= 1 && s1.evictions_with_copy == 0, "store one-shot: A's eviction found no copy (" + std::to_string(s1.evictions_without_copy) + " without, " +
                                                                           std::to_string(s1.evictions_with_copy) + " with)");
  expect(s1.store_policy == "ahead" && s1.store_after_requests == 2, "store one-shot: the stats name the policy");
}

// K2. The 2nd request of a sequence triggers the write-ahead copy, the 3rd replaces it, and the copy is made off the engine thread with the
// slot's pages kept: the next request continues from the slot as before and never waits for it.
void test_store_ahead_second_request() {
  TmpDir dir;
  SpillModel fm(3, 4096, 3 * 4096);
  fm.set_async(true, 3);
  core::BatchEngine e(fm, cfg_store(dir.path, 8, "ahead"));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto P1 = prompt_of(100, 1, 71);
  const Got g1 = run_one(e, sink, 1, P1, out_n);
  const auto s1 = e.stats();
  const auto P2 = turn_of(P1, g1);
  const Got g2 = run_one(e, sink, 2, P2, out_n);
  const auto s2 = e.stats();
  const int kept2 = fm.keep_saves();
  const auto P3 = turn_of(P2, g2);
  const Got g3 = run_one(e, sink, 3, P3, out_n);  // its loops drive the 2nd copy's commit
  const auto s3 = e.stats();
  const Got g4 = run_one(e, sink, 4, turn_of(P3, g3), out_n);  // ... and the 3rd's
  const auto s4 = e.stats();
  e.stop();
  expect(g1.toks == reference(P1, out_n) && g2.toks == reference(P2, out_n) && g3.toks == reference(P3, out_n), "store ahead: every request answers as a cold prefill would");
  expect(s1.spill_saves == 0 && s1.store_skipped_one_shot == 1, "store ahead: the 1st request is not copied (skipped " + std::to_string(s1.store_skipped_one_shot) + ")");
  expect(g2.cached == static_cast<int32_t>(P1.size()), "store ahead: the 2nd request continued from the 1st's state (cached " + std::to_string(g2.cached) + ")");
  expect(s2.spill_saves == 1 && s2.store_copies_ahead == 1 && s2.store_copies_evict == 0 && kept2 == 1,
         "store ahead: the 2nd request's park made one write-ahead copy, the pages kept (" + std::to_string(s2.spill_saves) + " saves, " + std::to_string(kept2) + " kept)");
  expect(s3.store_copies_ahead == 2 && s4.store_copies_ahead == 3 && s4.store_copies_evict == 0, "store ahead: the 3rd and 4th requests were copied too (" +
                                                                                                     std::to_string(s4.store_copies_ahead) + " copies)");
  expect(g3.cached == static_cast<int32_t>(P2.size()) && g4.cached > g3.cached, "store ahead: later requests continue from the slot, not from the copy (cached " + std::to_string(g3.cached) +
                                                                                    ", " + std::to_string(g4.cached) + ")");
  expect(s4.kv_offload_io.save_wait_s == 0.0 && s4.spill_restores == 0, "store ahead: no request waited for a copy and none reloaded one (the slot still held its state)");
  expect(fm.records() <= 2 && fm.copy_races() == 0 && fm.bad_reads() == 0, "store ahead: a sequence's newer copy replaced its older one (" + std::to_string(fm.records()) +
                                                                          " records), no write into pages a copy read (" + std::to_string(fm.copy_races()) + ")");
}

// K2b. A request that continues in place from a snapshot below where the copy stands writes into pages the copy still reads: it waits for that
// copy alone (the other request keeps stepping) and its answer is a cold prefill's.
void test_store_ahead_rollback_waits() {
  TmpDir dir;
  SpillModel fm(3, 4096, 3 * 4096);
  fm.set_async(true, 40);  // the copy is in flight for 40 loops
  core::BatchEngine e(fm, cfg_store(dir.path, 8, "ahead"));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto P1 = prompt_of(100, 1, 81), PF = prompt_of(60, 5, 85);
  const Got g1 = run_one(e, sink, 1, P1, out_n);
  const auto P2 = turn_of(P1, g1);
  run_one(e, sink, 2, P2, out_n);  // the 2nd request: a copy at 100 + out + 5 tokens, in flight
  auto P3 = P1;  // an edit of the conversation: P1's tokens, then others: it continues from the snapshot at 100, below the copy
  for (int k = 0; k < 20; ++k) P3.push_back(static_cast<int32_t>(30 + (k + g1.toks[0]) % 7));
  if (P3.size() > P1.size() && !g1.toks.empty() && P3[P1.size()] == g1.toks[0]) P3[P1.size()] = static_cast<int32_t>(g1.toks[0] == 40 ? 41 : 40);
  e.submit(6, PF, greedy(300));  // keeps the engine stepping while the edit waits
  e.submit(3, P3, greedy(out_n));
  const bool done = sink.wait_all({3, 6}, 30);
  const auto s = e.stats();
  e.stop();
  Got g3, f;
  {
    std::lock_guard<std::mutex> lk(sink.mu);
    g3 = sink.by[3];
    f = sink.by[6];
  }
  expect(done, "store ahead rollback: both requests finish");
  expect(g3.toks == reference(P3, out_n) && f.toks == reference(PF, 300), "store ahead rollback: both answer as a cold prefill would");
  expect(fm.copy_races() == 0, "store ahead rollback: the edit wrote into no page the copy still read (" + std::to_string(fm.copy_races()) + ")");
  expect(g3.facts && g3.facts->save_defers >= 1, "store ahead rollback: the edit waited for the copy of its own slot (" + std::to_string(g3.facts ? g3.facts->save_defers : 0) + " deferrals)");
  expect(s.kv_state_retries == 0 && fm.bad_tokens() == 0, "store ahead rollback: the model never refused a call");
}

// K6. Chats as the server sends them: the snapshot a turn continues from sits 64 to 127 tokens before the last prompt's end, or further back
// when the turns between were short, and the next turn differs from the last prompt in its reply header. Each chat is copied from its second
// request on. A prompt that shares the system head alone is a chat of its own, whichever slot its head comes from.
void test_store_ahead_chats(int user, const char *what) {
  const std::string w = std::string("store chats (") + what + "): ";
  TmpDir dir;
  SpillModel fm(16, 8192, 0);
  fm.set_shape(64, 1024, 48);
  fm.set_async(true, 1);
  core::BatchEngine e(fm, cfg_chat(dir.path, "ahead"));
  Collect sink;
  e.start(&sink);
  uint64_t id = 0;
  bool right = true;
  auto ask = [&](const Chat &c) {
    e.submit(++id, c.prompt(), c.params(8));
    right &= sink.wait_all({id}, 20);
    std::lock_guard<std::mutex> lk(sink.mu);
    right &= sink.by[id].toks == reference(c.prompt(), 8);
  };
  std::vector<Chat> chats;
  for (uint32_t k = 0; k < 3; ++k) chats.emplace_back(100 + k, 150);
  for (const Chat &c : chats) ask(c);
  const auto first = e.stats();
  expect(first.store_copies_ahead == 0 && first.store_skipped_one_shot == 3, w + "no first request is copied (" + std::to_string(first.store_copies_ahead) + " copies, " +
                                                                                 std::to_string(first.store_skipped_one_shot) + " skipped)");
  auto turn = [&](uint32_t t) {
    for (uint32_t k = 0; k < chats.size(); ++k) {
      chats[k].say(200 + 10 * t + k, user);  // the reply as the template renders it back, and the new message
      ask(chats[k]);
    }
  };
  turn(0);
  const auto second = e.stats();
  expect(second.store_copies_ahead == 3 && second.store_skipped_one_shot == 3, w + "every chat's second request is copied (" + std::to_string(second.store_copies_ahead) + " copies, " +
                                                                                    std::to_string(second.store_skipped_one_shot) + " skipped)");
  for (uint32_t t = 1; t < 4; ++t) turn(t);
  const auto later = e.stats();
  expect(later.store_skipped_one_shot == 3, w + "no later turn counts as a first request (" + std::to_string(later.store_skipped_one_shot) + " skipped)");
  for (uint32_t k = 0; k < 6; ++k) ask(Chat(900 + k, 150));
  const auto shots = e.stats();
  expect(shots.store_copies_ahead == later.store_copies_ahead && shots.store_skipped_one_shot == 9, w + "six prompts that share the system head alone are not copied (" +
                                                                                                         std::to_string(shots.store_copies_ahead - later.store_copies_ahead) + " copies)");
  expect(right && fm.copy_races() == 0, w + "every answer is a cold prefill's");
  e.stop();
}

// S1. A store full of marks still keeps how far a long prompt was read (its newest chunk snapshot): marks that thinning would drop next make room, a slot's newest
// two stay. (The rule is b-line's, 43e7b70c; see NOTICE.)
void test_marks_make_room() {
  TmpDir dir;
  SpillModel fm(4, 8192, 0);
  fm.set_shape(64, 128, 6);
  core::BatchConfig bc = cfg_chat(dir.path, "fast");
  core::BatchEngine e(fm, bc);
  Collect sink;
  e.start(&sink);
  uint64_t id = 0;
  auto ask = [&](const std::vector<int32_t> &p, const core::SamplingParams &sp) {
    e.submit(++id, p, sp);
    sink.wait_all({id}, 20);
    std::lock_guard<std::mutex> lk(sink.mu);
    expect(sink.by[id].toks == reference(p, 4), "marks: request " + std::to_string(id) + " answers as a cold prefill would");
    return sink.by[id].cached;
  };
  Chat c(7, 130);
  for (uint32_t t = 0; t < 8; ++t) {
    ask(c.prompt(), c.params(4));
    c.say(300 + t, 130);
  }
  const Chat tip = c;
  const int32_t before = ask(tip.prompt(), tip.params(4));
  auto longer = tip.body;
  const auto more = prompt_of(900, 9, 77);
  longer.insert(longer.end(), more.begin(), more.end());
  ask(longer, greedy(4));  // no mark of its own: its chunks are plain snapshots
  auto other = longer;
  other.back() = other.back() == 20 ? 21 : 20;
  const int32_t shared = ask(other, greedy(4));
  expect(shared > static_cast<int32_t>(tip.body.size()) + 256, "marks: a prompt that shares the long one continues inside it (cached " + std::to_string(shared) + " of " +
                                                                     std::to_string(other.size()) + ", the last turn ended at " + std::to_string(tip.body.size()) + ")");
  expect(before > 256, "marks: the turns themselves were continued (cached " + std::to_string(before) + ")");
  e.stop();
}

// S2. A setting another one overrules says so, in the schema and in the answer that moves it; it says nothing once it acts again.
void test_overruled_keys() {
  TmpDir dir;
  SpillModel fm(2, 4096, 2 * 4096);
  core::BatchConfig bc = cfg_store(dir.path, 8, "fast");
  bc.max_decode_gap_ms = 55;
  core::BatchEngine e(fm, bc);
  Collect sink;
  e.start(&sink);
  auto note_of = [&](const std::string &name) {
    for (const auto &p : e.runtime_params())
      if (p.name == name) return p.no_effect;
    return std::string("missing");
  };
  auto set = [&](const char *verb, const char *key, core::CtlValue v) {
    core::CtlArgs a;
    a.emplace_back(key, std::move(v));
    return e.runtime_set(verb, a);
  };
  auto says = [](const core::CtlResult &r) { return r.ok && std::any_of(r.extra.begin(), r.extra.end(), [](const auto &x) { return x.first == "no_effect"; }); };
  for (const char *k : {"sched.prefill_stall_ms", "sched.prefill_part_ms", "sched.max_num_scheduled_tokens"})
    expect(note_of(k).find("max_decode_gap_ms") != std::string::npos, std::string("overruled: ") + k + " names the gap that replaces it");
  expect(says(set("sched.set", "prefill_stall_ms", core::CtlValue::real(80))), "overruled: sched.set answers that the value has no effect now");
  expect(note_of("sched.max_decode_gap_ms").empty() && !says(set("sched.set", "max_decode_gap_ms", core::CtlValue::real(40))), "overruled: the gap itself acts");
  expect(!says(set("sched.set", "max_decode_gap_ms", core::CtlValue::real(0))) && note_of("sched.prefill_stall_ms").empty() && note_of("sched.prefill_part_ms").empty(),
         "overruled: with the gap off the others act again");
  for (const char *k : {"kv.lend_park_s", "kv.lend_pressure", "kv.lend_grace_s"}) expect(note_of(k).find("lending is off") != std::string::npos, std::string("overruled: ") + k + " says that lending is off");
  expect(says(set("kv.set", "lend_park_s", core::CtlValue::real(10))), "overruled: kv.set answers that the value has no effect now");
  expect(note_of("kv.store_policy").empty(), "overruled: the store policy acts");
  e.stop();
}

// K3. fast never copies at eviction and never waits: the evicted sequence is prefilled again on its next request; its eviction counts without a copy.
void test_store_fast() {
  TmpDir dir;
  SpillModel fm(3, 4096, 3 * 4096);
  fm.set_async(true, 150);
  core::BatchEngine e(fm, cfg_store(dir.path, 8, "fast"));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 91), PB = prompt_of(100, 2, 92), PC = prompt_of(100, 3, 93), PD = prompt_of(100, 4, 94);
  const Got a = run_one(e, sink, 1, PA, out_n);
  const Got a2 = run_one(e, sink, 5, turn_of(PA, a), out_n);  // a 2nd request: fast copies nothing at any request count
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);
  run_one(e, sink, 4, PD, out_n);  // 3 slots: A's slot is evicted for D
  const auto PE = turn_of(turn_of(PA, a), a2);
  const auto s0 = e.stats();
  const Got g = run_one(e, sink, 6, PE, out_n);
  const auto s1 = e.stats();
  e.stop();
  expect(fm.async_saves() == 0 && s1.spill_saves == 0 && fm.records() == 0, "store fast: nothing was copied at any point (" + std::to_string(s1.spill_saves) + " saves)");
  expect(s1.evictions_without_copy >= 1 && s1.evictions_with_copy == 0, "store fast: A's eviction dropped it with no copy (" + std::to_string(s1.evictions_without_copy) + ")");
  expect(s1.kv_offload_io.save_wait_s == 0.0 && g.facts && g.facts->save_waits == 0 && s1.store_policy == "fast", "store fast: the scheduler never waited for a save");
  expect(g.toks == reference(PE, out_n) && g.cached == 0 && s1.spill_restores == s0.spill_restores, "store fast: A's next request is a whole prefill and answers as the reference (cached " +
                                                                                                       std::to_string(g.cached) + ")");
}

// K4. A reload of an ahead copy gives the state an eviction-time copy gives: the same snapshot, the same KV positions, the same continuation
// point and answer. The same conversation runs under evict (copy at eviction) and under ahead (copy at the 2nd request's park, then fast at
// eviction, switched live), and both reload on A's 3rd request.
struct Reload {
  Got g;
  std::vector<int32_t> snap;
  int64_t kv_tokens = -1;
  core::Stats st;
  std::vector<int32_t> prompt;
};
Reload run_reload(const char *policy) {
  TmpDir dir;
  SpillModel fm(2, 4096, 2 * 4096);  // a shared pool: the records carry a KV image as well as a snapshot
  fm.set_ram(true);
  fm.set_async(true, 2);
  core::BatchEngine e(fm, cfg_store(dir.path, 8, policy));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto P1 = prompt_of(100, 1, 101), PB = prompt_of(100, 2, 102), PC = prompt_of(100, 3, 103);
  const Got g1 = run_one(e, sink, 1, P1, out_n);
  const auto P2 = turn_of(P1, g1);
  const Got g2 = run_one(e, sink, 2, P2, out_n);
  run_one(e, sink, 5, prompt_of(60, 6, 104), 4);  // its loops commit the copy in flight
  if (std::string(policy) == "ahead") {
    const core::CtlResult r = kv_set(e, "store_policy", core::CtlValue::text("fast"));  // from here on an eviction copies nothing
    expect(r.ok && e.stats().store_policy == "fast", "store reload: kv.set store_policy fast while serving");
  }
  run_one(e, sink, 3, PB, out_n);
  run_one(e, sink, 4, PC, out_n);  // 2 slots: A's slot is evicted
  Reload out;
  out.prompt = turn_of(P2, g2);
  out.g = run_one(e, sink, 6, out.prompt, out_n);
  out.st = e.stats();
  e.stop();
  out.snap = fm.restored_snapshot();
  out.kv_tokens = fm.restored_kv_tokens();
  return out;
}

void test_store_reload_identical() {
  const Reload ev = run_reload("evict"), ah = run_reload("ahead");
  for (const Reload *r : {&ev, &ah}) {
    const char *w = r == &ev ? "evict" : "ahead";
    expect(r->g.toks == reference(r->prompt, 20), std::string("store reload (") + w + "): A's 3rd request answers as a cold prefill would");
    expect(r->st.spill_restores == 1 && r->g.cached > 0, std::string("store reload (") + w + "): it reloaded A's copy (cached " + std::to_string(r->g.cached) + ")");
  }
  expect(ev.g.cached == ah.g.cached, "store reload: the same continuation point under both (" + std::to_string(ev.g.cached) + ", " + std::to_string(ah.g.cached) + ")");
  expect(!ev.snap.empty() && ev.snap == ah.snap && ev.kv_tokens == ah.kv_tokens && ev.kv_tokens > 0,
         "store reload: the restored snapshot and the KV positions read back are the same as under an eviction-time copy (" + std::to_string(ev.snap.size()) + " tokens, " +
             std::to_string(ev.kv_tokens) + " KV positions)");
  expect(ev.g.toks == ah.g.toks, "store reload: the same answer");
  expect(ev.st.store_copies_evict >= 1 && ev.st.store_copies_ahead == 0, "store reload: the eviction-time run copied at eviction (" + std::to_string(ev.st.store_copies_evict) + ")");
  expect(ah.st.store_copies_ahead >= 1 && ah.st.store_copies_evict == 0 && ah.st.evictions_with_copy >= 1,
         "store reload: the ahead run copied while parked, and A's eviction found the copy in the tier (" + std::to_string(ah.st.evictions_with_copy) + " evictions with a copy)");
}

// K5. The runtime switch: store_policy and store_after_requests move live, are listed in the schema, and refuse a bad value.
void test_store_runtime_keys() {
  TmpDir dir;
  SpillModel fm(2, 4096, 0);
  core::BatchEngine e(fm, cfg_store(dir.path, 8, "fast"));
  Collect sink;
  e.start(&sink);
  bool schema_policy = false, schema_after = false;
  for (const auto &p : e.runtime_params()) {
    if (p.name == "kv.store_policy") schema_policy = p.live && p.value.s == "fast";
    if (p.name == "kv.store_after_requests") schema_after = p.live && p.value.num() == 2;
  }
  expect(schema_policy && schema_after, "store keys: both are in the schema, live, at their boot values");
  for (const char *pol : {"ahead", "evict", "fast"}) {
    const core::CtlResult r = kv_set(e, "store_policy", core::CtlValue::text(pol));
    expect(r.ok && e.stats().store_policy == pol, std::string("store keys: store_policy ") + pol);
  }
  const core::CtlResult r3 = kv_set(e, "store_after_requests", core::CtlValue::integer(3));
  expect(r3.ok && e.stats().store_after_requests == 3, "store keys: store_after_requests 3");
  expect(kv_set(e, "store_policy", core::CtlValue::text("always")).invalid && kv_set(e, "store_after_requests", core::CtlValue::integer(0)).invalid,
         "store keys: an unknown policy and a count below 1 are invalid");
  e.stop();
}

}  // namespace

int main() {
  try {
    test_shift(false);
    test_shift(true);
    test_shift_ram();
    test_deferred();
    bool covered = false;
    for (int attempt = 0; attempt < 3 && !covered; ++attempt) covered = test_soak(attempt);
    expect(covered, "soak: preemptions, Tier-2 reloads and the RAM prefix cache all happened in one run (up to 3 runs)");
    test_async_inflight();
    bool covered_async = false;
    for (int attempt = 0; attempt < 3 && !covered_async; ++attempt) covered_async = test_soak(attempt, true);
    expect(covered_async, "async soak: preemptions, Tier-2 reloads and the RAM prefix cache all happened with the saves off the engine thread (up to 3 runs)");
    // the store policy
    test_store_one_shot();
    test_store_ahead_second_request();
    test_store_ahead_rollback_waits();
    test_store_fast();
    test_store_reload_identical();
    test_store_runtime_keys();
    test_store_ahead_chats(150, "long turns");
    test_store_ahead_chats(30, "short turns");
    test_marks_make_room();
    test_overruled_keys();
    bool covered_fast = false, covered_ahead = false;
    for (int attempt = 0; attempt < 3 && !covered_fast; ++attempt) covered_fast = test_soak(attempt, false, "fast");
    expect(covered_fast, "soak fast: preemptions and evictions happened with no copy at all (up to 3 runs)");
    // ahead with N = 1: every parked sequence is copied, so evictions under pressure leave records the next turn reloads.
    // With N = 2 the soak's 2 to 5 turn conversations make 1 to 3 copies a run, and a reload needs one of those few
    // sequences evicted before its next turn: it rarely happens (0 of 60 runs on the line), so the coverage could not hold.
    // N = 2 itself is covered by store one-shot / store ahead second request above.
    for (int attempt = 0; attempt < 3 && !covered_ahead; ++attempt) covered_ahead = test_soak(attempt, true, "ahead", 1);
    expect(covered_ahead, "soak ahead: preemptions, write-ahead copies and reloads happened with the copies off the engine thread (up to 3 runs)");
  } catch (const std::exception &ex) {
    std::printf("[FAIL] exception: %s\n", ex.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
