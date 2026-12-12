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
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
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
  int prefill_chunk() const override { return 64; }

  void begin(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(s)).clear();
    held_.at(static_cast<size_t>(s)) = 0;
  }
  void prefill(int s, const int32_t *t, int n, int32_t next) override {
    (void)next;
    std::lock_guard<std::mutex> lk(mu_);
    auto &h = hist_.at(static_cast<size_t>(s));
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
  }
  int64_t kv_held_tokens(int s) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return held_.at(static_cast<size_t>(s));
  }
  void kv_trim(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t &h = held_.at(static_cast<size_t>(s));
    h = std::min(h, up(tokens));
  }

  // the prefix cache: a snapshot is a copy of the slot's history
  int snap_capacity() const override { return 64; }
  int snap_save(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (snaps_.size() >= 64) return -1;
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
  uint64_t kv_spill_async(int s, int64_t tokens, uint64_t snap_key) override {
    (void)snap_key;
    std::lock_guard<std::mutex> lk(mu_);
    if (!async_) return spill_kv_locked(s, tokens);
    if (pool_ > 0 && held_.at(static_cast<size_t>(s)) < up(tokens)) return 0;
    const uint64_t key = ++next_key_;
    Save sv;
    sv.tokens = tokens;
    sv.pinned = pool_ > 0 ? up(tokens) : 0;
    sv.delay = delay_polls_;
    saves_[key] = sv;
    pinned_total_ += sv.pinned;
    ++async_saves_;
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
    if (pool_ > 0 && held_.at(static_cast<size_t>(s)) < up(tokens)) ++unreserved_writes_;  // the caller reserves them first
    io_.load_bytes += static_cast<uint64_t>(tokens) * 512;
    io_.tier_read_bytes += static_cast<uint64_t>(tokens) * 512;
    return true;
  }
  bool snap_restore_disk(int s, uint64_t key) override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = disk_snap_.find(key);
    if (it == disk_snap_.end()) return false;
    hist_.at(static_cast<size_t>(s)) = it->second;
    io_.tier_read_bytes += it->second.size() * 512;  // ... and its read as a tier read plus a host-to-device load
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
  };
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
  bool async_ = false;
  int delay_polls_ = 0, async_saves_ = 0, bad_reads_ = 0;
  int64_t pinned_total_ = 0;
  std::map<uint64_t, Save> saves_;
};

struct Got {
  std::vector<int32_t> toks;
  core::Finish fin = core::Finish::none;
  int32_t cached = -1;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Got> by;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      Got &g = by[e[i].id];
      g.toks.insert(g.toks.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].cached_tokens >= 0) g.cached = e[i].cached_tokens;
      if (e[i].finish != core::Finish::none) g.fin = e[i].finish;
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
bool test_soak(int attempt, bool async = false) {
  TmpDir dir;
  const int slots = 4;
  SpillModel fm(slots, 4096, 1536);
  if (async) fm.set_async(true, 3);  // every image in flight for 3 loops, its pages held back and returned 128 tokens a loop
  core::BatchConfig bc = cfg(dir.path, 3);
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
  expect(st.kv_state_retries == 0 && st.kv_capacity_errors == 0, "soak: the model never refused a call (" + std::to_string(st.kv_state_retries) + " reruns, " +
                                                                    std::to_string(st.kv_capacity_errors) + " failures)");
  expect(fm.bad_tokens() == 0, "soak: every prefilled row was a prompt token (" + std::to_string(fm.bad_tokens()) + " were not)");
  expect(fm.unreserved_writes() == 0, "soak: nothing was written past a slot's reserved pages (" + std::to_string(fm.unreserved_writes()) + ")");
  expect(st.kv_offload_store_size.count > 0 && st.kv_offload_load_size.count > 0 && st.kv_offload_io.store_bytes > 0 && st.kv_offload_io.load_bytes > 0 &&
             st.kv_offload_io.tier_write_bytes >= st.kv_offload_io.store_bytes,
         "soak: KV page images moved the store and load histograms and the transfer counters");
  if (async) {
    expect(fm.async_saves() > 0, "async soak: the evictions and preemptions went through kv_spill_async (" + std::to_string(fm.async_saves()) + ")");
    expect(fm.bad_reads() == 0, "async soak: no record was read while it was in flight (" + std::to_string(fm.bad_reads()) + ")");
    std::printf("[INFO] async soak: %d images copied in the background, the scheduler waited %.4f s for pages a save held\n", fm.async_saves(),
                st.kv_offload_io.save_wait_s);
  }
  const bool covered = st.preemptions > 0&& st.spill_saves > 3 && st.spill_restores > 0 && st.prefix_hits + st.external_prefix_hits > 0;
  std::printf("[%s] soak%s (run %d): %llu preemptions, %llu Tier-2 saves, %llu reloads, %llu RAM prefix-cache tokens\n", covered ? "PASS" : "INFO", async ? " (async saves)" : "",
              attempt + 1, static_cast<unsigned long long>(st.preemptions), static_cast<unsigned long long>(st.spill_saves),
              static_cast<unsigned long long>(st.spill_restores), static_cast<unsigned long long>(st.prefix_hits));
  return covered;
}

}  // namespace

int main() {
  try {
    test_shift(false);
    test_shift(true);
    test_deferred();
    bool covered = false;
    for (int attempt = 0; attempt < 3 && !covered; ++attempt) covered = test_soak(attempt);
    expect(covered, "soak: preemptions, Tier-2 reloads and the RAM prefix cache all happened in one run (up to 3 runs)");
    test_async_inflight();
    bool covered_async = false;
    for (int attempt = 0; attempt < 3 && !covered_async; ++attempt) covered_async = test_soak(attempt, true);
    expect(covered_async, "async soak: preemptions, Tier-2 reloads and the RAM prefix cache all happened with the saves off the engine thread (up to 3 runs)");
  } catch (const std::exception &ex) {
    std::printf("[FAIL] exception: %s\n", ex.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
