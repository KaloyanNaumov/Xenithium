// Host-only gate: a request that cannot fit its slot fails ALONE (it used to end the whole server).
//
// "qwen38 model: the prompt outgrew the KV capacity" is thrown by the model's prefill when the slot's position + the call's
// rows pass the slot's KV. It escaped the engine thread (std::terminate -> the server's set_terminate handler -> exit 1), with
// every other request's device work in flight. A scripted StepModel throws exactly that error (util::KvCapacityError) for a
// poisoned prompt, as the real model does when a slot's position is ahead of what the engine thinks it is, and the gate
// drives the real BatchEngine over it:
//   a prompt as long as the slot: refused at admission, Finish::error, status 400, the token counts in the message;
//   a prompt whose prefill call the model refuses (poisoned): the same answer, its slot and pages freed, nothing leaked
//     (more requests than slots run afterwards), Stats::kv_capacity_errors counts it;
//   the neighbours that decode beside it finish with exactly the tokens they give without it (greedy), and the engine keeps
//     accepting requests after it;
//   a shared pool that is temporarily full: the request waits for pages and then runs (no error), as before.
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/kv_capacity_error.hpp"

namespace core = xenithium::core;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr int32_t kEos = 0, kStale = 61, kNever = 62;
constexpr int kVocab = 64;

// Every request's output is a function of its history length alone, so a neighbour's tokens do not depend on who else runs.
class CapModel final : public core::StepModel {
 public:
  CapModel(int slots, int64_t cap, int64_t pool = 0) : hist_(static_cast<size_t>(slots)), held_(static_cast<size_t>(slots), 0), cap_(cap), pool_(pool) {}

  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return cap_; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 4; }
  int prefill_chunk() const override { return 64; }

  static int32_t pick_at(size_t len) { return static_cast<int32_t>(10 + len % 40); }

  void begin(int s) override {
    hist_.at(static_cast<size_t>(s)).clear();
    held_.at(static_cast<size_t>(s)) = 0;
    begins_++;
  }
  void prefill(int s, const int32_t *t, int n, int32_t next) override {
    (void)next;
    auto &h = hist_.at(static_cast<size_t>(s));
    // kStale: the slot's position is ahead of the engine's (the live state of an earlier sequence, a bad cache entry); the
    // model's own check refuses the call before it touches anything; the engine places the request again from token 0 and
    // that run is fine. kNever: a prompt that does not fit however it starts.
    if ((t[0] == kStale && h.empty() && stale_seen_.insert(t[1]).second) || t[0] == kNever) {
      ++refusals_;
      throw xenithium::util::KvCapacityError(cap_ - 2, n, cap_);
    }
    if (static_cast<int64_t>(h.size()) + n > cap_) throw xenithium::util::KvCapacityError(static_cast<int64_t>(h.size()), n, cap_);
    h.insert(h.end(), t, t + n);
    pf_slot_ = s;
  }
  int32_t prefill_pick() override { return pick_at(hist_.at(static_cast<size_t>(pf_slot_)).size()); }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(static_cast<size_t>(kVocab), 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(sl[i]));
      h.push_back(t[i]);
      if (static_cast<int64_t>(h.size()) > cap_) ++errors_;
      picks_.push_back(pick_at(h.size()));
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  // A shared pool (pool > 0): pages in tokens, all or nothing.
  int64_t kv_pool_tokens() const override { return pool_; }
  int64_t kv_free_tokens() const override {
    int64_t used = 0;
    for (int64_t h : held_) used += h;
    return pool_ - used;
  }
  bool kv_reserve(int s, int64_t tokens) override {
    if (pool_ <= 0) return true;
    const int64_t up = (tokens + 63) / 64 * 64;
    int64_t &h = held_.at(static_cast<size_t>(s));
    if (up <= h) return true;
    if (up - h > kv_free_tokens()) return false;
    h = up;
    return true;
  }
  void kv_release(int s) override { held_.at(static_cast<size_t>(s)) = 0; }
  int64_t kv_held_tokens(int s) const override { return held_.at(static_cast<size_t>(s)); }

  int errors_ = 0, begins_ = 0, refusals_ = 0;

 private:
  std::vector<std::vector<int32_t>> hist_;
  std::vector<int64_t> held_;
  int64_t cap_, pool_;
  int pf_slot_ = 0;
  std::set<int32_t> stale_seen_;  // a kStale prompt (named by its second token) is refused once; its second try, from token 0, runs
  std::vector<int32_t> picks_;
};

struct Got {
  std::vector<int32_t> toks;
  core::Finish fin = core::Finish::none;
  std::string error;
  int status = 0;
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
      if (e[i].finish != core::Finish::none) {
        g.fin = e[i].finish;
        g.error = e[i].error;
        g.status = e[i].error_status;
      }
    }
    cv.notify_all();
  }
  bool wait_all(const std::vector<uint64_t> &ids, double s = 30) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] {
      for (uint64_t id : ids)
        if (by[id].fin == core::Finish::none) return false;
      return true;
    });
  }
};

std::vector<int32_t> prompt_of(int len, int32_t first = 20, int32_t second = 21) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 20 + (k * 7) % 30;
  p[0] = first;
  if (len > 1) p[1] = second;
  return p;
}

core::SamplingParams greedy(int max_tokens) {
  core::SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = max_tokens;
  return p;
}

core::BatchConfig cfg() {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  return bc;
}

bool has(const std::string &s, const std::string &w) { return s.find(w) != std::string::npos; }

// Neighbours alone: the reference outputs.
std::map<uint64_t, Got> run_neighbours() {
  CapModel fm(4, 1024);
  core::BatchEngine e(fm, cfg());
  Collect sink;
  e.start(&sink);
  for (uint64_t id = 1; id <= 3; ++id) e.submit(id, prompt_of(30 + static_cast<int>(id) * 5), greedy(300));
  sink.wait_all({1, 2, 3});
  e.stop();
  return sink.by;
}

void test_fail_alone() {
  const auto ref = run_neighbours();
  CapModel fm(4, 1024);
  core::BatchEngine e(fm, cfg());
  Collect sink;
  e.start(&sink);
  for (uint64_t id = 1; id <= 3; ++id) e.submit(id, prompt_of(30 + static_cast<int>(id) * 5), greedy(300));
  e.submit(10, prompt_of(40, kStale, 31), greedy(50));  // the model refuses its first prefill call (a slot ahead of the engine's position)
  e.submit(13, prompt_of(40, kNever), greedy(50));      // refused however it starts
  e.submit(11, prompt_of(1024), greedy(50));            // as long as the slot: refused at admission
  e.submit(12, prompt_of(2000), greedy(50));            // longer than the slot
  const bool done = sink.wait_all({1, 2, 3, 10, 11, 12, 13});
  expect(done, "every request, the failing ones and the neighbours, got a final answer (the engine did not stop)");
  const Got &st = sink.by[10];
  expect(fm.refusals_ >= 2, "the model refused calls (" + std::to_string(fm.refusals_) + ")");
  {
    // the same request alone, for its reference tokens
    CapModel fm2(4, 1024);
    core::BatchEngine e2(fm2, cfg());
    Collect s2;
    e2.start(&s2);
    e2.submit(1, prompt_of(40, 20, 31), greedy(50));
    s2.wait_all({1});
    e2.stop();
    expect(st.fin == core::Finish::length && st.toks.size() == 50 && st.toks == s2.by[1].toks,
           "a prompt that fits whose slot state was ahead: run again from token 0, 50 tokens identical to a clean run (it did not fail)");
  }
  const Got &v = sink.by[13];
  expect(v.fin == core::Finish::error && v.status == 400, "a prompt the model refuses from token 0 too: Finish::error with status 400");
  expect(has(v.error, "1024") && has(v.error, "40 tokens"), "its message names the capacity (1024) and the prompt's tokens (40): \"" + v.error + "\"");
  for (uint64_t id : {11, 12}) {
    const Got &g = sink.by[id];
    expect(g.fin == core::Finish::error && g.status == 400 && has(g.error, "1024") && has(g.error, std::to_string(id == 11 ? 1024 : 2000) + " tokens"),
           "a prompt of " + std::string(id == 11 ? "1024" : "2000") + " tokens: 400 naming the counts: \"" + g.error + "\"");
  }
  for (uint64_t id = 1; id <= 3; ++id) {
    const Got &g = sink.by[id];
    expect(g.fin == core::Finish::length && g.toks.size() == 300 && g.toks == ref.at(id).toks, "neighbour " + std::to_string(id) + ": 300 tokens, identical to its run without the failing requests");
  }
  // Still serving, and the failed slots are free: more requests than slots, one after the other and together.
  std::vector<uint64_t> more;
  for (uint64_t id = 20; id < 32; ++id) {
    e.submit(id, prompt_of(25), greedy(20));
    more.push_back(id);
  }
  e.submit(40, prompt_of(33, kNever), greedy(5));  // and another failing one while those run
  more.push_back(40);
  expect(sink.wait_all(more), "after the failures the engine accepts and finishes 12 more requests than its 4 slots hold at once");
  int ok = 0;
  for (uint64_t id = 20; id < 32; ++id) ok += sink.by[id].fin == core::Finish::length && sink.by[id].toks.size() == 20;
  expect(ok == 12, "all 12 later requests ran to their 20 tokens (" + std::to_string(ok) + ")");
  expect(sink.by[40].fin == core::Finish::error && sink.by[40].status == 400, "another refused prompt also fails alone");
  e.stop();
  const core::Stats s = e.stats();
  expect(s.kv_capacity_errors == 2 && s.kv_state_retries == 3, "Stats: 2 requests failed alone (13 and 40), 3 runs started again: 10, and 13 and 40 once before they failed (" +
                                                                     std::to_string(s.kv_capacity_errors) + " / " + std::to_string(s.kv_state_retries) + ")");
  expect(s.running == 0 && fm.errors_ == 0, "nothing still running, the model was never fed past its capacity");
}

void test_pool_full_waits() {
  // pool 320 tokens: each request needs 128 + headroom; the third waits for pages, then runs. No error.
  CapModel fm(4, 1024, 320);
  core::BatchEngine e(fm, cfg());
  Collect sink;
  e.start(&sink);
  std::vector<uint64_t> ids;
  for (uint64_t id = 1; id <= 4; ++id) {
    e.submit(id, prompt_of(120), greedy(40));
    ids.push_back(id);
  }
  expect(sink.wait_all(ids), "a pool too small for all at once: every request finishes");
  int ok = 0;
  for (uint64_t id : ids) ok += sink.by[id].fin == core::Finish::length && sink.by[id].toks.size() == 40;
  expect(ok == 4, "all 4 ran to their 40 tokens, none refused (waiting or preempted per the engine's policy)");
  e.stop();
  expect(e.stats().kv_capacity_errors == 0, "no capacity error is counted for a request that only had to wait");
}

}  // namespace

int main() {
  std::printf("== kv-outgrew gate ==\n");
  try {
    test_fail_alone();
    test_pool_full_waits();
  } catch (const std::exception &x) {
    std::printf("[FAIL] exception: %s\n", x.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
