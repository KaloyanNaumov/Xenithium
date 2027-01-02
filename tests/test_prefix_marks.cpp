// Xenithium · gate: a snapshot store full of marks still keeps how far a long prompt was read.
//
// Every chat turn leaves marked snapshots, and an unmarked one never displaced them: once old turns filled the store, a long prompt
// kept nothing of its own, and the same text sent again, or after a cancel, was read from the last turn on. A scripted StepModel
// keeps each slot's token history as its state and picks every token from a hash of it, so an answer over any other history differs
// from the reference. No GPU, no checkpoint, no network.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/core/batch_engine.hpp"

namespace core = xenithium::core;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr int32_t kEos = 0;
constexpr int kVocab = 64;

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

class HistoryModel final : public core::StepModel {
 public:
  explicit HistoryModel(int snaps) : hist_(4), snap_cap_(snaps) {}
  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return 8192; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return 128; }
  int snap_align() const override { return 64; }
  void begin(int s) override { at(s).clear(); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    at(s).insert(at(s).end(), t, t + n);
    last_ = s;
  }
  int32_t prefill_pick() override { return pick_of(at(last_)); }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(kVocab, 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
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
  int snap_capacity() const override { return snap_cap_; }
  int snap_save(int s) override {
    if (static_cast<int>(snaps_.size()) >= snap_cap_) return -1;
    snaps_[next_] = at(s);
    return next_++;
  }
  void snap_restore(int s, int id) override { at(s) = snaps_.at(id); }
  void snap_fork(int dst, int, int id) override { at(dst) = snaps_.at(id); }
  void snap_free(int id) override { snaps_.erase(id); }

 private:
  std::vector<int32_t> &at(int s) { return hist_.at(static_cast<size_t>(s)); }
  std::vector<std::vector<int32_t>> hist_;
  int snap_cap_, last_ = 0, next_ = 0;
  std::vector<int32_t> picks_;
  std::map<int, std::vector<int32_t>> snaps_;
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
};

void append(std::vector<int32_t> &p, int n, uint32_t seed) {
  std::mt19937 g(seed);
  for (int i = 0; i < n; ++i) p.push_back(static_cast<int32_t>(10 + g() % 50));
}

void test_full_of_marks() {
  constexpr int kOut = 4;
  HistoryModel m(6);
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.prefix_mark_min = 256;
  bc.prefix_mark_last = bc.prefix_slot_reserve = true;  // the server's defaults
  core::BatchEngine e(m, bc);
  Collect sink;
  e.start(&sink);
  uint64_t id = 0;
  auto ask = [&](const std::vector<int32_t> &p, int mark) {
    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = kOut;
    sp.prefix_mark = mark;
    e.submit(++id, p, sp);
    std::unique_lock<std::mutex> lk(sink.mu);
    sink.cv.wait_for(lk, std::chrono::seconds(20), [&] { return sink.by[id].fin != core::Finish::none; });
    expect(sink.by[id].toks == reference(p, kOut), "request " + std::to_string(id) + " answers as without the cache");
    return sink.by[id].cached;
  };
  std::vector<int32_t> chat;
  append(chat, 450, 1);
  for (uint32_t turn = 0; turn < 8; ++turn) {
    append(chat, 130, 10 + turn);
    auto p = chat;
    p.insert(p.end(), 6, 2);  // the header of the reply, which the next turn renders in another way
    ask(p, static_cast<int>(chat.size()));
  }
  const int32_t turns = static_cast<int32_t>(chat.size());
  auto longer = chat;
  append(longer, 900, 77);
  ask(longer, -1);
  auto again = longer;
  again.back() = again.back() == 20 ? 21 : 20;
  const int32_t cached = ask(again, -1);
  expect(cached > turns + 256, "the long prompt sent again continues inside it (cached " + std::to_string(cached) + " of " + std::to_string(again.size()) + ", the last turn ended at " +
                                   std::to_string(turns) + ")");
  auto next = chat;
  next.insert(next.end(), 6, 2);
  const int32_t turn = ask(next, turns);
  expect(turn > turns - 192, "the last turn's own mark is kept (cached " + std::to_string(turn) + " of " + std::to_string(next.size()) + ")");
  e.stop();
}

}  // namespace

int main() {
  try {
    test_full_of_marks();
  } catch (const std::exception &x) {
    std::printf("[FAIL] exception: %s\n", x.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
