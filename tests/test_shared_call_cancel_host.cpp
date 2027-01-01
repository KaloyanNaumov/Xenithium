// Host-only gate: a request cancelled while its prompt shares a prefill call leaves nothing another request continues from.
//
// A shared call in parts runs to its end when one of its requests leaves (an abort would break every member's slot), so the model
// moves the leaver's slot on by the call's rows. The engine still stood at the position the request was placed at, and parked that
// as a live state: with a cached head of prefix_min_tokens or more, the next prompt with the same head continued "from the head" on
// a slot that already held the cancelled prompt's tail. Its rows then went in behind another request's tokens.
//
// A scripted StepModel keeps each slot's token history as its state and picks every token from a hash of it, so an answer over any
// other history differs from the reference. The cancel comes from inside the call's first part: no timing decides the outcome.
// The path is the engine's, the same for every model that shares calls; the padding of both kinds of model (qwen38: none, qwen35:
// rows to a multiple) is run. No GPU, no checkpoint, no network.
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
  explicit SharedModel(int pad) : hist_(8), pad_(pad) {}

  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return 4096; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return 1024; }
  int prefill_layers() const override { return 8; }
  bool prefill_long_parts() const override { return true; }

  void begin(int s) override { at(s).clear(); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    work(prefill_layers());
    at(s).insert(at(s).end(), t, t + n);
    reads_.push_back(n);
    result_ = s;
  }
  void prefill_begin(int s, const int32_t *t, int n, int32_t) override { begin_call({core::StepModel::PrefillSeg{s, t, n}}); }
  void prefill_begin_many(const std::vector<PrefillSeg> &segs) override {
    begin_call(segs);
    ++shared_calls_;
    shared_members_ = static_cast<int>(segs.size());
  }
  bool prefill_advance(int layers) override {
    if (call_.empty()) throw std::logic_error("shared model: no call pending");
    work(layers);
    left_ -= layers;
    if (call_.size() > 1 && left_ > 0 && on_part) std::exchange(on_part, nullptr)();
    if (left_ > 0) return false;
    for (const auto &[s, rows] : call_) {
      at(s).insert(at(s).end(), rows.begin(), rows.end());
      reads_.push_back(static_cast<int>(rows.size()));
      result_ = s;
    }
    call_.clear();
    return true;
  }
  void prefill_abort() override { call_.clear(); }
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
  void snap_restore(int s, int id) override { at(s) = snaps_.at(id); }
  void snap_fork(int dst, int, int id) override { at(dst) = snaps_.at(id); }
  void snap_free(int id) override { snaps_.erase(id); }
  bool snap_live(int) const override { return true; }  // as the models: the slot can take a prefill call next, whatever its position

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
  const std::vector<int> &reads() const { return reads_; }  // the rows of every prompt read, in order (after the engine stopped)
  int shared_calls() const { return shared_calls_; }
  int shared_members() const { return shared_members_; }

 private:
  std::vector<int32_t> &at(int s) { return hist_.at(static_cast<size_t>(s)); }
  // the engine cuts a call into parts by what its earlier calls took
  static void work(int layers) { std::this_thread::sleep_for(std::chrono::milliseconds(5 * layers)); }
  void begin_call(const std::vector<PrefillSeg> &segs) {
    if (!call_.empty()) throw std::logic_error("shared model: a call is pending");
    for (const PrefillSeg &g : segs) call_.push_back({g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.n)});
    left_ = prefill_layers();
  }
  std::vector<std::vector<int32_t>> hist_;
  int pad_;
  std::vector<std::pair<int, std::vector<int32_t>>> call_;
  int left_ = 0, result_ = 0, shared_calls_ = 0, shared_members_ = 0;
  std::vector<int32_t> picks_;
  std::vector<int> reads_;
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
  bool ended(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    return by[id].fin != core::Finish::none;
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

// leaver: 0 = the call's first request (the shortest), 1 = a later one; retry: the cancelled prompt again, else another with its head.
void test_cancel(int pad, int leaver, bool retry) {
  const std::string w = "pad " + std::to_string(pad) + (leaver ? ", a later member leaves" : ", the first member leaves") + (retry ? ", the same prompt again: " : ", another prompt with the head: ");
  constexpr int kOut = 12;
  SharedModel m(pad);
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.prefill_merge = 16;
  bc.max_decode_gap_ms = 1;  // the smallest parts: a shared call never runs in one
  core::BatchEngine e(m, bc);
  Collect sink;
  e.start(&sink);
  e.submit(1, text(kHead, 1), greedy(1));  // leaves the head's snapshot
  sink.wait(1);
  auto other = text(90, 2);
  other[0] = 1;
  e.submit(2, other, greedy(2000));  // decodes beside the call
  m.hold();
  const std::vector<std::vector<int32_t>> prompts{with_head(100, 11), with_head(130, 12), [] {
                                                    auto p = text(150, 13);
                                                    p[0] = 2;
                                                    return p;
                                                  }()};
  const uint64_t gone = 10 + static_cast<uint64_t>(leaver);
  m.on_part = [&] { e.cancel(gone); };
  for (size_t i = 0; i < prompts.size(); ++i) e.submit(10 + i, prompts[i], greedy(kOut));
  m.release();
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

// Small prompts that wait together are read as they came, one call each: the longest of them first when it came first.
void test_small_prompts_by_arrival() {
  SharedModel m(1);
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  core::BatchEngine e(m, bc);
  Collect sink;
  e.start(&sink);
  e.submit(1, text(70, 2), greedy(2000));
  m.hold();
  const std::vector<int> lens{900, 450, 130, 100, 110};
  for (size_t i = 0; i < lens.size(); ++i) {
    auto p = text(lens[i], 60 + static_cast<uint32_t>(i));
    p[0] = static_cast<int32_t>(1 + i);
    e.submit(10 + i, p, greedy(4));
  }
  m.release();
  for (size_t i = 0; i < lens.size(); ++i) sink.wait(10 + i);
  e.cancel(1);
  sink.wait(1);
  e.stop();
  std::string got;
  for (const int n : m.reads()) got += " " + std::to_string(n);
  expect(m.reads() == std::vector<int>({70, 450, 130, 100, 110, 900}), "small prompts: read in the order they came, the 900-token one after them (" + got + " )");
}

// A prompt of more than 512 tokens under small ones that do not stop gets its call after about 2 s.
void test_long_prompt_among_small() {
  SharedModel m(1);
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  core::BatchEngine e(m, bc);
  Collect sink;
  e.start(&sink);
  uint64_t next = 100, done = 100;
  const auto small = [&] {
    auto p = text(100, static_cast<uint32_t>(next));
    e.submit(next++, p, greedy(1));
  };
  for (int i = 0; i < 5; ++i) small();
  e.submit(2, text(900, 7), greedy(1));
  const auto t0 = std::chrono::steady_clock::now();
  const auto since = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  double first = -1;
  while (since() < 8000) {  // one more each time one is read
    sink.wait(done++);
    small();
    if (first < 0 && sink.ended(2)) first = since();
  }
  while (done < next) sink.wait(done++);
  sink.wait(2);
  if (first < 0) first = since();
  e.stop();
  expect(first < 5000, "a 900-token prompt under a stream of small ones: read after " + std::to_string(static_cast<int>(first)) + " ms of an 8000 ms stream");
}

}  // namespace

int main() {
  try {
    test_small_prompts_by_arrival();
    test_long_prompt_among_small();
    for (const int pad : {1, 64})
      for (const int leaver : {0, 1})
        for (const bool retry : {true, false}) test_cancel(pad, leaver, retry);
  } catch (const std::exception &x) {
    std::printf("[FAIL] exception: %s\n", x.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
