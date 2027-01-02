// Xenithium · gate: a request cancelled while its prompt shares a prefill call leaves nothing another request continues from.
//
// A shared call in parts runs to its end when one of its requests leaves (an abort would break every member's slot), so the model
// moves the leaver's slot on by the call's rows. No later prompt with the same cached head may continue on that slot from the
// position the cancelled one was placed at.
//
// A scripted StepModel keeps each slot's token history as its state and picks every token from a hash of it, so an answer over any
// other history differs from the reference. The cancel comes from inside the call's first part: no timing decides the outcome.
//
// The same with a wait between the cards that expires in the rest of the call (util::WireTimeoutError): the requests that stay are
// computed again, no call runs on a lost slot before its begin(), and the answers are still the reference's.
// No GPU, no checkpoint, no network.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/wire_timeout_error.hpp"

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
constexpr int kHead = 320;  // the cached head: a multiple of snap_align, past BatchConfig::prefix_min_tokens (256)

int32_t pick_of(const std::vector<int32_t> &h) {
  uint64_t x = 1469598103934665603ull;
  for (int32_t t : h) x = (x ^ static_cast<uint64_t>(t)) * 1099511628211ull;
  x ^= x >> 29;
  return static_cast<int32_t>(10 + x % 50);
}

std::vector<int32_t> reference(std::vector<int32_t> h, int n) {
  std::vector<int32_t> out;
  for (int i = 0; i < n; ++i) {
    out.push_back(pick_of(h));
    h.push_back(out.back());
  }
  return out;
}

class SharedModel final : public core::StepModel {
 public:
  explicit SharedModel(int pad) : hist_(8), lost_(8), pad_(pad) {}

  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return 4096; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return 1024; }
  int prefill_layers() const override { return 8; }

  void begin(int s) override {
    lost_.at(static_cast<size_t>(s)) = false;
    at(s).clear();
  }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    work(prefill_layers());
    at(s).insert(at(s).end(), t, t + n);
    result_ = s;
  }
  void prefill_begin(int s, const int32_t *t, int n, int32_t) override { begin_call({core::StepModel::PrefillSeg{s, t, n}}); }
  void prefill_begin_many(const std::vector<PrefillSeg> &segs) override {
    begin_call(segs);
    ++shared_calls_;
    shared_members_ = static_cast<int>(segs.size());
    most_members_ = std::max(most_members_, shared_members_);
  }
  bool prefill_advance(int layers) override {
    if (call_.empty()) throw std::logic_error("shared model: no call pending");
    work(layers);
    left_ -= layers;
    if (std::exchange(lose_next, false)) lose_call();
    if (call_.size() > 1 && left_ > 0 && on_part) std::exchange(on_part, nullptr)();
    if (left_ > 0) return false;
    for (const auto &[s, rows] : call_) {
      at(s).insert(at(s).end(), rows.begin(), rows.end());
      result_ = s;
    }
    call_.clear();
    return true;
  }
  void prefill_abort() override {
    for (const auto &[s, rows] : call_) lost_.at(static_cast<size_t>(s)) = true;
    call_.clear();
  }
  int prefill_merge_max() const override { return 16; }
  int prefill_merge_rows() const override { return 1024; }
  int prefill_merge_pad() const override { return pad_; }
  bool prefill_mergeable(int, const int32_t *, int n) const override { return n >= 64 && n <= 512; }
  void prefill_result(int s) override { result_ = s; }
  int32_t prefill_pick() override { return pick_of(at(result_)); }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(kVocab, 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }

  void step(const std::vector<int> &sl, const int32_t *t) override {
    {
      std::unique_lock<std::mutex> lk(mu_);
      ++steps_;
      cv_.notify_all();
      cv_.wait_for(lk, std::chrono::seconds(20), [&] { return !held_; });
    }
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      at(sl[i]).push_back(t[i]);
      picks_.push_back(pick_of(at(sl[i])));
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[i] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * kVocab + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  int snap_align() const override { return 64; }
  int snap_capacity() const override { return 64; }
  int snap_save(int s) override {
    snaps_[next_snap_] = at(s);
    return next_snap_++;
  }
  void snap_restore(int s, int id) override { hold_again(s, id); }
  void snap_fork(int dst, int, int id) override { hold_again(dst, id); }
  void snap_free(int id) override { snaps_.erase(id); }
  // as the models: the slot can take a prefill call next, whatever its position, unless its last call was lost
  bool snap_live(int s) const override { return !lost_.at(static_cast<size_t>(s)); }

  // The decoding request's next step waits, so what is submitted meanwhile is admitted together.
  void hold() {
    std::unique_lock<std::mutex> lk(mu_);
    held_ = true;
    const int n = steps_;
    cv_.wait_for(lk, std::chrono::seconds(20), [&] { return steps_ > n; });
  }
  void release() {
    std::lock_guard<std::mutex> lk(mu_);
    held_ = false;
    cv_.notify_all();
  }

  std::function<void()> on_part;  // called once, on the engine thread, after the first part of a shared call that has more to come
  bool lose_next = false;         // set there: a wait between the cards expires in the call's next part
  int on_lost() const { return on_lost_; }  // calls and steps on a lost slot
  int most_members() const { return most_members_; }
  int shared_calls() const { return shared_calls_; }
  int shared_members() const { return shared_members_; }

 private:
  std::vector<int32_t> &at(int s) {
    on_lost_ += lost_.at(static_cast<size_t>(s));
    return hist_.at(static_cast<size_t>(s));
  }
  void hold_again(int s, int id) {
    lost_.at(static_cast<size_t>(s)) = false;
    at(s) = snaps_.at(id);
  }
  void lose_call() {  // every member's slot is broken, its state wrong
    std::vector<int> slots;
    for (const auto &[s, rows] : call_) {
      at(s).push_back(kVocab - 1);
      lost_.at(static_cast<size_t>(s)) = true;
      slots.push_back(s);
    }
    call_.clear();
    throw xenithium::util::WireTimeoutError("shared model: a wait expired", slots, true);
  }
  // the engine cuts a call into parts by what its earlier calls took
  static void work(int layers) { std::this_thread::sleep_for(std::chrono::milliseconds(5 * layers)); }
  void begin_call(const std::vector<PrefillSeg> &segs) {
    if (!call_.empty()) throw std::logic_error("shared model: a call is pending");
    for (const PrefillSeg &g : segs) call_.push_back({g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.n)});
    left_ = prefill_layers();
  }
  std::vector<std::vector<int32_t>> hist_;
  std::vector<bool> lost_;
  int pad_;
  std::vector<std::pair<int, std::vector<int32_t>>> call_;
  int left_ = 0, result_ = 0, shared_calls_ = 0, shared_members_ = 0, most_members_ = 0, on_lost_ = 0;
  std::vector<int32_t> picks_;
  std::map<int, std::vector<int32_t>> snaps_;
  int next_snap_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  bool held_ = false;
  int steps_ = 0;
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
  Got wait(uint64_t id) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait_for(lk, std::chrono::seconds(20), [&] { return by[id].fin != core::Finish::none; });
    return by[id];
  }
};

core::SamplingParams greedy(int n) {
  core::SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = n;
  return p;
}

std::vector<int32_t> text(int len, uint32_t seed) {
  std::mt19937 g(seed);
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (auto &t : p) t = static_cast<int32_t>(10 + g() % 50);
  return p;
}

std::vector<int32_t> with_head(int tail, uint32_t seed) {
  std::vector<int32_t> p = text(kHead, 1);
  const auto t = text(tail, seed);
  p.insert(p.end(), t.begin(), t.end());
  return p;
}

core::BatchConfig shared_config() {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.prefill_merge = 16;
  bc.prefill_stall_ms = 0;  // whole calls, so the prompts share one beside the running request
  bc.prefill_part_ms = 5;   // and in parts: a shared call never runs in one
  return bc;
}

// Three prompts (requests 10, 11, 12; two open with the cached head) in one call beside a decoding request (2).
std::vector<std::vector<int32_t>> share_call(core::BatchEngine &e, SharedModel &m, Collect &sink, int out) {
  e.submit(1, text(kHead, 1), greedy(1));  // leaves the head's snapshot
  sink.wait(1);
  auto other = text(90, 2);
  other[0] = 1;
  e.submit(2, other, greedy(2000));  // decodes beside the call
  m.hold();
  std::vector<std::vector<int32_t>> prompts{with_head(100, 11), with_head(130, 12), text(150, 13)};
  prompts[2][0] = 2;
  for (size_t i = 0; i < prompts.size(); ++i) e.submit(10 + i, prompts[i], greedy(out));
  m.release();
  return prompts;
}

// leaver: 0 = the call's first request (the shortest), 1 = a later one; retry: the cancelled prompt again, else another with its head.
void test_cancel(int pad, int leaver, bool retry) {
  const std::string w = "pad " + std::to_string(pad) + (leaver ? ", a later member leaves" : ", the first member leaves") + (retry ? ", the same prompt again: " : ", another prompt with the head: ");
  constexpr int kOut = 12;
  SharedModel m(pad);
  core::BatchEngine e(m, shared_config());
  Collect sink;
  e.start(&sink);
  const uint64_t gone = 10 + static_cast<uint64_t>(leaver);
  m.on_part = [&] { e.cancel(gone); };
  const auto prompts = share_call(e, m, sink, kOut);
  for (size_t i = 0; i < prompts.size(); ++i) {
    const Got g = sink.wait(10 + i);
    if (10 + i == gone) expect(g.fin == core::Finish::cancelled && g.toks.empty(), w + "the cancelled request ended without a token");
    else expect(g.fin == core::Finish::length && g.toks == reference(prompts[i], kOut), w + "member " + std::to_string(i) + " keeps its answer");
  }
  expect(m.shared_calls() == 1 && m.shared_members() == 3, w + "the three prompts shared one call (" + std::to_string(m.shared_calls()) + " calls, " + std::to_string(m.shared_members()) + " in the last)");
  // one after the other on every slot that could hold the state
  bool right = true, hit = true;
  for (uint64_t k = 0; k < 4; ++k) {
    const auto p = retry ? prompts[static_cast<size_t>(leaver)] : with_head(100, 50 + static_cast<uint32_t>(k));
    e.submit(20 + k, p, greedy(kOut));
    const Got g = sink.wait(20 + k);
    right &= g.fin == core::Finish::length && g.toks == reference(p, kOut);
    hit &= g.cached >= kHead;
  }
  expect(right, w + "the answers are a cold run's");
  expect(hit, w + "the head still comes from the cache");
  e.cancel(2);
  sink.wait(2);
  e.stop();
}

// leavers: the members cancelled (none, one or two, in one turn of the engine's loop) before the rest of the call is lost.
void test_lost(int pad, const std::vector<size_t> &leavers) {
  std::string w = "pad " + std::to_string(pad) + ", a wait expires in the call, members cancelled before it:";
  for (const size_t i : leavers) w += " " + std::to_string(i);
  w += leavers.empty() ? " none: " : ": ";
  constexpr int kOut = 12;
  SharedModel m(pad);
  core::BatchEngine e(m, shared_config());
  Collect sink;
  e.start(&sink);
  m.on_part = [&] {
    for (const size_t i : leavers) e.cancel(10 + i);
    m.lose_next = true;
  };
  const auto prompts = share_call(e, m, sink, kOut);
  for (size_t i = 0; i < prompts.size(); ++i) {
    const Got g = sink.wait(10 + i);
    if (std::find(leavers.begin(), leavers.end(), i) != leavers.end())
      expect(g.fin == core::Finish::cancelled && g.toks.empty(), w + "the cancelled member " + std::to_string(i) + " ended without a token");
    else expect(g.fin == core::Finish::length && g.toks == reference(prompts[i], kOut), w + "member " + std::to_string(i) + " keeps its answer");
  }
  const auto again = e.stats().wire_recomputed;
  expect(m.most_members() == 3 && again == prompts.size() - leavers.size(), w + "every member that stayed was computed again (" + std::to_string(again) + ")");
  bool right = true;
  for (uint64_t k = 0; k < 6; ++k) {
    const auto p = k < prompts.size() ? prompts[k] : with_head(100, 50 + static_cast<uint32_t>(k));
    e.submit(20 + k, p, greedy(kOut));
    const Got g = sink.wait(20 + k);
    right &= g.fin == core::Finish::length && g.toks == reference(p, kOut);
  }
  expect(right, w + "later answers are a cold run's");
  e.cancel(2);
  const Got beside = sink.wait(2);
  auto other = text(90, 2);
  other[0] = 1;
  expect(!beside.toks.empty() && beside.toks == reference(other, static_cast<int>(beside.toks.size())), w + "the answer beside the call is untouched");
  e.stop();
  expect(m.on_lost() == 0, w + "no call on a lost slot (" + std::to_string(m.on_lost()) + ")");
}

}  // namespace

int main() {
  try {
    for (const int pad : {1, 64})
      for (const int leaver : {0, 1})
        for (const bool retry : {true, false}) test_cancel(pad, leaver, retry);
    for (const int pad : {1, 64})
      for (const std::vector<size_t> &leavers : {std::vector<size_t>{}, {0}, {1}, {0, 1}, {1, 2}}) test_lost(pad, leavers);
  } catch (const std::exception &x) {
    std::printf("[FAIL] exception: %s\n", x.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
