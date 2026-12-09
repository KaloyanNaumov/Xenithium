// GLM-5.3-Flash serving adapter gate (host only): glm53::StepAdapter (include/xenithium/arch/glm53/step_model.hpp) over a
// fake model with glm53::Model's step interface, alone and behind core::BatchEngine. The fake's pick after each row is a
// hash of every token before it, so a lost, repeated or reordered row changes every later token.
// Checks: prompt calls split into steps of up to step_rows_cap rows; the first output token is the pick of the prompt's
// last row; one decode row per step; requests on the one slot start a fresh sequence; sampling and logprobs on the host
// logits; prompt logprobs line up with their rows across steps and calls; a CPU-pool timeout (the fake's test hook) ends
// only its request with an error, after the pool's late job, and the next requests run as on a fresh engine; with
// speculative rows (a second fake), replies equal the greedy replies and the state after each accept is the state
// after the kept rows.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/glm53/step_model.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace core = xenithium::core;
namespace g = xenithium::arch::glm53;

namespace {

int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
bool throws(const std::function<void()> &f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

constexpr int kVocab = 1000;
constexpr int kRowsCap = 32;
constexpr float kTop = 8.0f;  // the pick's logit; every other logit is 0
constexpr uint64_t kSeed = 0x1234567;

uint64_t mix(uint64_t h, int32_t t) {
  h ^= static_cast<uint64_t>(t) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xff51afd7ed558ccdull;
}
int32_t pick_of(uint64_t h) { return 1 + static_cast<int32_t>((h >> 17) % static_cast<uint64_t>(kVocab - 1)); }  // never 0 (the EOS here)

// glm53::Model's interface as the adapter uses it.
struct FakeModel {
  g::Config cfg;
  int64_t cap = 4096;
  int64_t pos = 0;
  bool begun = false;
  uint64_t h = kSeed;
  std::vector<int32_t> picks;  // the last step's picks
  std::vector<int> steps;      // rows of every step
  int errors = 0;
  // The pool-timeout hook (this test only): step number fail_step (counted from 0 over the model's life) throws as
  // Model::cpu_timeout_check does, and a late pool job still runs for 50 ms after it; recover_after_pool_timeout waits
  // for that job, as the model waits for done == req.
  int fail_step = -1;
  bool recoverable = true;
  std::thread late;
  std::atomic<bool> late_busy{false};
  int steps_while_late = 0, recovered = 0;
  FakeModel() { cfg.vocab = kVocab; }
  ~FakeModel() {
    if (late.joinable()) late.join();
  }
  bool recover_after_pool_timeout(int wait_ms) {
    (void)wait_ms;
    if (!recoverable) return false;
    if (late.joinable()) late.join();
    ++recovered;
    begin_sequence();
    return true;
  }
  uint64_t pool_recoveries() const { return static_cast<uint64_t>(recovered); }
  int64_t capacity() const { return cap; }
  const g::Config &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }
  void begin_sequence() {
    pos = 0, h = kSeed, begun = true;
  }
  void step(const int32_t *t, int rows) {
    if (late_busy.load()) ++steps_while_late;
    if (static_cast<int>(steps.size()) == fail_step) {
      steps.push_back(rows);
      late_busy = true;
      late = std::thread([this] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        late_busy = false;
      });
      throw std::runtime_error("glm53 model: card 0 timed out waiting for the MoE CPU pool (> 500 ms): the step's output is wrong");
    }
    if (!begun || rows < 1 || rows > kRowsCap || pos + rows > cap) ++errors;
    steps.push_back(rows);
    picks.assign(static_cast<size_t>(rows), 0);
    for (int r = 0; r < rows; ++r) {
      if (t[r] < 0 || t[r] >= kVocab) ++errors;
      h = mix(h, t[r]);
      picks[static_cast<size_t>(r)] = pick_of(h);
    }
    pos += rows;
  }
  std::vector<int32_t> tokens(int rows) {
    if (rows < 1 || rows > static_cast<int>(picks.size())) ++errors;
    return std::vector<int32_t>(picks.begin(), picks.begin() + std::min<size_t>(static_cast<size_t>(rows), picks.size()));
  }
  void logits(int rows, std::vector<float> &out) {
    if (rows < 1 || rows > static_cast<int>(picks.size())) ++errors;
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows && r < static_cast<int>(picks.size()); ++r) out[static_cast<size_t>(r) * kVocab + picks[static_cast<size_t>(r)]] = kTop;
  }
};

// The greedy reply of a fresh sequence: n tokens after the prompt.
std::vector<int32_t> reference(const std::vector<int32_t> &prompt, int n) {
  uint64_t h = kSeed;
  for (int32_t t : prompt) h = mix(h, t);
  std::vector<int32_t> out;
  for (int i = 0; i < n; ++i) {
    out.push_back(pick_of(h));
    h = mix(h, out.back());
  }
  return out;
}

std::vector<int32_t> prompt_of(int i, int len) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 1 + (i * 131 + k * 7) % 200;
  return p;
}

// Steps a fresh request makes: its prompt in steps of up to kRowsCap rows (calls are whole steps: the chunk is a
// multiple of kRowsCap), then n - 1 decode steps of one row.
std::vector<int> expected_steps(int len, int n) {
  std::vector<int> s;
  for (int i = 0; i < len; i += kRowsCap) s.push_back(std::min(kRowsCap, len - i));
  for (int i = 1; i < n; ++i) s.push_back(1);
  return s;
}

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, core::Finish> fin;
  std::map<uint64_t, std::string> err;
  std::map<uint64_t, int> lps;
  std::map<uint64_t, std::vector<core::TokenLogprob>> prompt_lps;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      auto &t = toks[e[i].id];
      t.insert(t.end(), e[i].tokens, e[i].tokens + e[i].n);
      lps[e[i].id] += static_cast<int>(e[i].logprobs.size());
      if (!e[i].prompt_logprobs.empty()) prompt_lps[e[i].id] = e[i].prompt_logprobs;
      if (e[i].finish != core::Finish::none) {
        fin[e[i].id] = e[i].finish;
        err[e[i].id] = e[i].error;
      }
    }
    cv.notify_all();
  }
  bool wait(size_t n, double s = 20) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] { return fin.size() >= n; });
  }
};

core::BatchConfig batch_config() {
  core::BatchConfig bc;
  bc.model.name = "glm53-fake";
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  return bc;
}

void adapter_alone() {
  FakeModel fm;
  g::StepAdapter<FakeModel> a(fm, 100);
  expect(a.slots() == 1 && a.max_rows() == 1 && a.capacity() == 4096 && a.vocab() == kVocab, "adapter: 1 slot, 1 decode row, the model's capacity and vocabulary");
  expect(a.prefill_chunk() == 128, "adapter: a prefill chunk of 100 rounds up to whole 32-row steps (128)");
  expect(a.draft_depth(1) == 0 && a.snap_capacity() == 0 && a.kv_pool_tokens() == 0 && a.prefill_layers() == 0,
         "adapter: no drafter, no prefix cache, no KV pool, no split prompt calls");
  const auto p = prompt_of(1, 100);
  a.begin(0);
  a.prefill(0, p.data(), 100, -1);
  expect(fm.steps == std::vector<int>({32, 32, 32, 4}), "adapter: 100 prompt tokens run as steps of 32, 32, 32, 4 rows");
  const int32_t first = a.prefill_pick();
  expect(first == reference(p, 1)[0], "adapter: prefill_pick is the pick of the prompt's last row");
  std::vector<float> row;
  a.prefill_logits(row);
  expect(row.size() == static_cast<size_t>(kVocab) && row[static_cast<size_t>(first)] == kTop, "adapter: prefill_logits is the last row's logits");
  const std::vector<int> s0 = {0};
  a.step(s0, &first);
  int32_t second = -1;
  a.picks(1, &second);
  expect(fm.steps.back() == 1 && second == reference(p, 2)[1], "adapter: a decode step is one row, its pick follows the history");
  expect(throws([&] { a.begin(1); }), "adapter: slot 1 is refused (one sequence)");
  const std::vector<int> s01 = {0, 1};
  const int32_t two[2] = {5, 6};
  expect(throws([&] { a.step(s01, two); }), "adapter: a step of two sequences is refused");
  expect(throws([&] { a.prefill(0, p.data(), 0, -1); }) && throws([&] { a.prefill(0, p.data(), 129, -1); }), "adapter: prefill calls of 0 or more than the chunk are refused");
  a.begin(0);
  a.prefill(0, p.data(), 1, -1);
  expect(a.prefill_pick() == reference({p[0]}, 1)[0], "adapter: begin starts a fresh sequence");
  expect(fm.errors == 0, "adapter: the model saw no bad call");
}

// One request alone on a fresh engine: the reply and every step.
void engine_greedy() {
  const int lens[] = {1, 31, 32, 33, 100, 300};
  for (int i = 0; i < 6; ++i) {
    FakeModel fm;
    g::StepAdapter<FakeModel> a(fm, 128);
    core::BatchEngine e(a, batch_config());
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10 + i;
    const auto pr = prompt_of(i, lens[i]);
    e.submit(1, pr, p);
    const bool done = c.wait(1);
    e.stop();
    const std::string tag = "engine greedy, prompt " + std::to_string(lens[i]) + ": ";
    expect(done && c.fin[1] == core::Finish::length && c.toks[1] == reference(pr, 10 + i), tag + "the reply is the model's greedy continuation, max_tokens long");
    expect(fm.steps == expected_steps(lens[i], 10 + i) && fm.errors == 0, tag + "prompt steps of up to 32 rows, then one row per decode step");
  }
}

// Three requests at once on the one slot: they run one after another, each from a fresh sequence.
void engine_queue() {
  FakeModel fm;
  g::StepAdapter<FakeModel> a(fm, 64);
  core::BatchEngine e(a, batch_config());
  Collect c;
  e.start(&c);
  for (int i = 0; i < 3; ++i) {
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 6 + i;
    e.submit(static_cast<uint64_t>(10 + i), prompt_of(20 + i, 40 + 30 * i), p);
  }
  const bool done = c.wait(3);
  e.stop();
  bool eq = done;
  for (int i = 0; i < 3; ++i) eq &= c.toks[static_cast<uint64_t>(10 + i)] == reference(prompt_of(20 + i, 40 + 30 * i), 6 + i);
  expect(eq && fm.errors == 0, "engine: 3 requests on 1 slot all finish, each reply == its request alone");
  expect(e.stats().slots == 1, "engine: the engine sees 1 slot");
}

// Sampled with logprobs (the host logits path), and greedy with prompt logprobs across steps and calls.
void engine_host_paths() {
  FakeModel fm;
  g::StepAdapter<FakeModel> a(fm, 128);
  core::BatchEngine e(a, batch_config());
  Collect c;
  e.start(&c);
  core::SamplingParams s;
  s.temperature = 0.8f;
  s.has_seed = true;
  s.seed = 7;
  s.max_tokens = 6;
  s.logprobs = 2;
  e.submit(1, prompt_of(3, 50), s);
  // the prompt is the model's own greedy text after its first token, so row j's pick is prompt token j + 1: every
  // prompt logprob is log(e^8 / (e^8 + 999)) with rank 1, where a row off by one would score about -8
  std::vector<int32_t> pr = {5};
  const auto cont = reference(pr, 149);
  pr.insert(pr.end(), cont.begin(), cont.end());
  core::SamplingParams q;
  q.temperature = 0;
  q.max_tokens = 4;
  q.prompt_logprobs = 0;
  e.submit(2, pr, q);
  const bool done = c.wait(2);
  e.stop();
  expect(done && c.fin[1] == core::Finish::length && c.toks[1].size() == 6 && c.lps[1] == 6, "engine: a sampled request runs to max_tokens with a logprob per token");
  const double want = kTop - std::log(std::exp(static_cast<double>(kTop)) + (kVocab - 1));
  const auto &pl = c.prompt_lps[2];
  bool rows_ok = pl.size() == pr.size() && std::isnan(pl[0].logprob);
  for (size_t j = 1; rows_ok && j < pl.size(); ++j) rows_ok = std::fabs(pl[j].logprob - want) < 1e-3 && pl[j].rank == 1;
  expect(done && c.fin[2] == core::Finish::length && rows_ok,
         "engine: 150 prompt logprobs (calls of 128 + 22 rows, steps of 32) each score its own row (" + std::to_string(pl.size()) + " returned)");
  expect(c.toks[2] == reference(pr, 4) && fm.errors == 0, "engine: the prompt-logprob request's reply is the greedy continuation");
}

// A CPU-pool timeout in a prompt step and in a decode step: that request ends with Finish::error and the timeout's
// text, the engine and its queue go on, no step runs while the late pool job does, and the next requests (one queued
// behind it, one submitted after) give the greedy reply of a fresh sequence.
void engine_pool_timeout() {
  const struct {
    const char *where;
    int fail_step;  // prompt 100 = steps 0..3 (32, 32, 32, 4), then the decode steps
  } cases[] = {{"a prompt step", 1}, {"a decode step", 7}};
  for (const auto &k : cases) {
    FakeModel fm;
    fm.fail_step = k.fail_step;
    g::StepAdapter<FakeModel> a(fm, 128);
    core::BatchEngine e(a, batch_config());
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10;
    const auto p1 = prompt_of(1, 100), p2 = prompt_of(2, 33), p3 = prompt_of(3, 70);
    e.submit(1, p1, p);
    e.submit(2, p2, p);
    bool done = c.wait(2);
    e.submit(3, p3, p);
    done = done && c.wait(3);
    e.stop();
    const std::string tag = std::string("pool timeout in ") + k.where + ": ";
    const auto ref1 = reference(p1, 10);
    const auto &t1 = c.toks[1];
    expect(done && c.fin[1] == core::Finish::error && c.err[1].find("timed out waiting for the MoE CPU pool") != std::string::npos &&
               t1.size() < 10 && std::equal(t1.begin(), t1.end(), ref1.begin()),
           tag + "its request ends with an error (\"" + c.err[1].substr(0, 40) + "...\") after " + std::to_string(t1.size()) + " correct tokens");
    expect(fm.recovered == 1 && fm.steps_while_late == 0, tag + "the model recovered once, and no step ran while the late pool job did");
    expect(c.fin[2] == core::Finish::length && c.toks[2] == reference(p2, 10) && c.fin[3] == core::Finish::length && c.toks[3] == reference(p3, 10),
           tag + "the queued request and a later one give the greedy reply of a fresh sequence");
    expect(fm.errors == 0, tag + "the model saw no bad call");
  }
}

// The server's warm-up (warm_up_or_recover, as serve.cpp start calls it): a pool timeout in a warm-up request (the
// 12:58 cold start) is not fatal: the call returns, the server starts, and the engine then serves a request as a
// fresh sequence.
void warm_up_pool_timeout() {
  FakeModel fm;
  fm.fail_step = 1;  // the first warm-up request's second prompt step
  g::StepAdapter<FakeModel> a(fm, 128);
  core::BatchEngine e(a, batch_config());
  core::WarmRequest w;
  w.prompt = prompt_of(5, 40);
  w.params.temperature = 0;
  w.params.max_tokens = 4;
  w.params.ignore_eos = true;
  bool threw = false;
  double ms = 0;
  try {
    ms = g::warm_up_or_recover(e, fm, {{w}, {w}});
  } catch (const std::exception &x) {
    threw = true;
    std::printf("  warm-up threw: %s\n", x.what());
  }
  expect(!threw && ms < 0 && fm.recovered == 1, "warm-up: a pool timeout in a warm-up request: the model recovered once, the warm-up returns (the server starts)");
  Collect c;
  e.start(&c);
  core::SamplingParams p;
  p.temperature = 0;
  p.max_tokens = 10;
  const auto p1 = prompt_of(6, 50);
  e.submit(1, p1, p);
  const bool done = c.wait(1);
  e.stop();
  expect(done && c.fin[1] == core::Finish::length && c.toks[1] == reference(p1, 10) && fm.errors == 0,
         "warm-up: after it, a request gives the greedy reply of a fresh sequence");
  FakeModel f2;  // no timeout: the warm-up returns its time, no recovery
  g::StepAdapter<FakeModel> a2(f2, 128);
  core::BatchEngine e2(a2, batch_config());
  const double ms2 = g::warm_up_or_recover(e2, f2, {{w}});
  expect(ms2 >= 0 && f2.recovered == 0 && f2.errors == 0, "warm-up: without a timeout it returns its wall time and no recovery runs");
}

// glm53::Model's interface with several slots and speculative rows. A slot's state is the hash of every row it holds
// (as the KDA states follow every row) and its position; spec_save copies both, spec_recover leaves the state after the
// verify step's kept rows (no row runs again: a second run of them would move the state past it). draft() gives the true
// continuation, with one wrong draft (at a place that moves) in one call of `wrong_every`, and checks the alignment: the
// slot's state is the state after the row the drafts follow, whatever the verify step ran past it.
struct SpecFake {
  struct Seq {
    uint64_t h = kSeed;
    int64_t pos = 0;
  };
  g::Config cfg;
  int rows_max = 4, wrong_every = 3;
  std::vector<Seq> seq = std::vector<Seq>(2);
  Seq snap;
  int snap_slot = -1;
  std::vector<int32_t> picks;   // the last step's picks
  std::vector<uint64_t> row_h;  // the state after each row of the last step
  int errors = 0, saves = 0, recovers = 0, shared_steps = 0, draft_calls = 0;
  SpecFake() { cfg.vocab = kVocab; }
  int64_t capacity() const { return 4096; }
  const g::Config &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }
  int slots() const { return static_cast<int>(seq.size()); }
  void begin_sequence(int slot) { seq[static_cast<size_t>(slot)] = Seq{}; }
  void row(int slot, int32_t t) {
    Seq &q = seq[static_cast<size_t>(slot)];
    if (t < 0 || t >= kVocab || q.pos + 1 > capacity()) ++errors;
    q.h = mix(q.h, t);
    ++q.pos;
    row_h.push_back(q.h);
    picks.push_back(pick_of(q.h));
  }
  void step(const int32_t *t, int rows, int slot) {
    picks.clear(), row_h.clear();
    for (int r = 0; r < rows; ++r) row(slot, t[r]);
  }
  void step_slots(const int *sl, const int32_t *t, int n) {
    picks.clear(), row_h.clear();
    shared_steps += n > 1;
    for (int r = 0; r < n; ++r) row(sl[r], t[r]);
  }
  std::vector<int32_t> tokens(int rows) { return std::vector<int32_t>(picks.begin(), picks.begin() + rows); }
  void logits(int rows, std::vector<float> &out) {
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows; ++r) out[static_cast<size_t>(r) * kVocab + picks[static_cast<size_t>(r)]] = kTop;
  }
  int spec_rows() const { return rows_max; }
  void spec_save(int slot) {
    snap = seq[static_cast<size_t>(slot)], snap_slot = slot;
    ++saves;
  }
  void spec_recover(int slot, int kept) {
    if (slot != snap_slot || kept < 1 || kept >= static_cast<int>(row_h.size()) || seq[static_cast<size_t>(slot)].pos != snap.pos + static_cast<int64_t>(row_h.size())) {
      ++errors;  // not after a verify step of more rows of the saved slot
      return;
    }
    seq[static_cast<size_t>(slot)] = Seq{row_h[static_cast<size_t>(kept) - 1], snap.pos + kept}, snap_slot = -1;
    ++recovers;
  }
  std::vector<int32_t> draft(int slot, int row, int32_t next, int depth) {
    if (row < 0 || row >= static_cast<int>(row_h.size()) || row_h[static_cast<size_t>(row)] != seq[static_cast<size_t>(slot)].h ||
        pick_of(seq[static_cast<size_t>(slot)].h) != next) {
      ++errors;  // the state is not the state after the kept rows, or `next` does not follow them
      return {};
    }
    std::vector<int32_t> d;
    uint64_t h = seq[static_cast<size_t>(slot)].h;
    const int wrong = draft_calls % wrong_every == 0 ? draft_calls / wrong_every % depth : -1;
    for (int j = 0; j < depth; ++j) {
      h = mix(h, j == 0 ? next : d.back());
      const int32_t t = pick_of(h);
      d.push_back(j != wrong ? t : t == 1 ? 2 : t - 1);
    }
    ++draft_calls;
    return d;
  }
};

// Speculative decoding of one sequence: the reply with drafts is the greedy reply without them, at each depth, when
// some verify steps keep every row and some keep fewer (the rollback).
void engine_spec_one() {
  for (const int rows_max : {2, 3, 4}) {
    SpecFake fm;
    fm.rows_max = rows_max;
    g::StepAdapter<SpecFake> a(fm, 128);
    core::BatchEngine e(a, batch_config());
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 61;
    const auto pr = prompt_of(rows_max, 70);
    e.submit(1, pr, p);
    const bool done = c.wait(1);
    e.stop();
    const std::string tag = "engine spec, " + std::to_string(rows_max - 1) + " drafts: ";
    expect(a.draft_depth(1) == rows_max - 1 && a.draft_depth(2) == 0 && a.max_rows() == rows_max, tag + "one sequence drafts, two do not");
    expect(done && c.fin[1] == core::Finish::length && c.toks[1] == reference(pr, 61), tag + "the reply is the greedy reply without drafts");
    expect(fm.recovers > 0 && fm.saves > fm.recovers, tag + "some verify steps kept fewer rows (recovered) and some kept all (" +
                                                           std::to_string(fm.saves) + " verify steps, " + std::to_string(fm.recovers) + " recoveries)");
    expect(fm.errors == 0, tag + "after each accept the state is the state after the kept rows");
  }
}

// Two requests at once: every step carries one row of each (no drafts); the one that goes on alone drafts again.
void engine_spec_two() {
  SpecFake fm;
  g::StepAdapter<SpecFake> a(fm, 128);
  core::BatchEngine e(a, batch_config());
  Collect c;
  e.start(&c);
  core::SamplingParams p;
  p.temperature = 0;
  p.max_tokens = 20;
  core::SamplingParams q = p;
  q.max_tokens = 60;
  const auto p1 = prompt_of(5, 40), p2 = prompt_of(6, 90);
  e.submit(1, p1, p);
  e.submit(2, p2, q);
  const bool done = c.wait(2);
  e.stop();
  expect(done && c.toks[1] == reference(p1, 20) && c.toks[2] == reference(p2, 60), "engine spec, two requests: both replies are the greedy replies");
  expect(fm.shared_steps > 0 && fm.saves > 0 && fm.errors == 0, "engine spec, two requests: one-row steps of both, then verify steps of the one left (" +
                                                                    std::to_string(fm.shared_steps) + " shared steps, " + std::to_string(fm.saves) + " verify steps)");
}

// glm53::Model's interface with several slots and the prefix cache's snapshots. A slot's state has the two parts the
// model's has: the recurrent part (the hash of every row, as the KDA states and the MLA rings; with the position, all a
// snapshot holds) and the pages (each position's token, as the MLA cache: a fork copies them, a restore finds them in
// place, begin_sequence leaves them). Every row checks that the two agree: the slot's pages below its position give its
// recurrent state. A restore to a wrong state or position, or a fork without the source's pages, fails that check.
struct PrefixFake {
  struct Seq {
    uint64_t h = kSeed;
    int64_t pos = 0;
    std::vector<int32_t> page;
  };
  struct Snap {
    uint64_t h = 0;
    int64_t pos = 0;
    bool used = false;
  };
  g::Config cfg;
  std::vector<Seq> seq = std::vector<Seq>(3);
  std::vector<Snap> snap = std::vector<Snap>(16);
  std::vector<int32_t> picks;
  int errors = 0, restores = 0, forks = 0;
  int64_t rows = 0;
  PrefixFake() { cfg.vocab = kVocab; }
  int64_t capacity() const { return 4096; }
  const g::Config &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }
  int slots() const { return static_cast<int>(seq.size()); }
  void begin_sequence(int slot) { seq[static_cast<size_t>(slot)].h = kSeed, seq[static_cast<size_t>(slot)].pos = 0; }
  void row(int slot, int32_t t) {
    Seq &q = seq[static_cast<size_t>(slot)];
    uint64_t h = kSeed;
    for (int64_t i = 0; i < q.pos; ++i) h = mix(h, q.page[static_cast<size_t>(i)]);
    errors += h != q.h;
    if (static_cast<int64_t>(q.page.size()) <= q.pos) q.page.resize(static_cast<size_t>(q.pos) + 1);
    q.page[static_cast<size_t>(q.pos++)] = t;
    q.h = mix(q.h, t);
    picks.push_back(pick_of(q.h));
    ++rows;
  }
  void step(const int32_t *t, int n, int slot) {
    picks.clear();
    for (int r = 0; r < n; ++r) row(slot, t[r]);
  }
  void step_slots(const int *sl, const int32_t *t, int n) {
    picks.clear();
    for (int r = 0; r < n; ++r) row(sl[r], t[r]);
  }
  std::vector<int32_t> tokens(int n) { return std::vector<int32_t>(picks.begin(), picks.begin() + n); }
  void logits(int n, std::vector<float> &out) {
    out.assign(static_cast<size_t>(n) * kVocab, 0.0f);
    for (int r = 0; r < n; ++r) out[static_cast<size_t>(r) * kVocab + picks[static_cast<size_t>(r)]] = kTop;
  }
  int snap_capacity() const { return static_cast<int>(snap.size()); }
  int snap_save(int slot) {
    for (size_t i = 0; i < snap.size(); ++i)
      if (!snap[i].used) {
        snap[i] = Snap{seq[static_cast<size_t>(slot)].h, seq[static_cast<size_t>(slot)].pos, true};
        return static_cast<int>(i);
      }
    return -1;
  }
  void snap_restore(int slot, int id) {
    const Snap &s = snap[static_cast<size_t>(id)];
    errors += !s.used;
    seq[static_cast<size_t>(slot)].h = s.h, seq[static_cast<size_t>(slot)].pos = s.pos;
    ++restores;
  }
  void snap_fork(int dst, int src, int id) {
    const Snap &s = snap[static_cast<size_t>(id)];
    errors += !s.used || dst == src;
    Seq &d = seq[static_cast<size_t>(dst)];
    const Seq &f = seq[static_cast<size_t>(src)];
    d.page.resize(std::max(d.page.size(), static_cast<size_t>(s.pos)));
    std::copy_n(f.page.begin(), s.pos, d.page.begin());
    d.h = s.h, d.pos = s.pos;
    ++forks;
  }
  void snap_free(int id) { snap[static_cast<size_t>(id)].used = false; }
  bool snap_live(int slot) const { return seq[static_cast<size_t>(slot)].pos > 0; }
};

// The prefix cache: requests that share a prompt prefix continue it from a snapshot, in place on the parked slot
// (restore) and as a copy on another slot (fork), and each reply is the reply of the same request with the cache off
// (the full prefill from position 0).
void engine_prefix_cache() {
  std::vector<int32_t> common = prompt_of(11, 330);
  auto with_tail = [&](int seed, int n) {
    std::vector<int32_t> p = common;
    const auto t = prompt_of(seed, n);
    p.insert(p.end(), t.begin(), t.end());
    return p;
  };
  const std::vector<std::vector<int32_t>> prompts = {with_tail(21, 50), with_tail(22, 41), with_tail(23, 77), with_tail(24, 33)};
  core::SamplingParams sp;
  sp.temperature = 0;
  sp.max_tokens = 24;
  struct Run {
    std::map<uint64_t, std::vector<int32_t>> toks;
    core::Stats st;
    int errors = 0, restores = 0, forks = 0;
    int64_t rows = 0;
    bool done = false, cache = false;
  };
  auto run = [&](bool cache) {
    PrefixFake fm;
    g::StepAdapter<PrefixFake> a(fm, 128);
    core::BatchConfig bc = batch_config();
    bc.prefix_cache = cache;
    core::BatchEngine e(a, bc);
    Collect c;
    e.start(&c);
    e.submit(1, prompts[0], sp);  // fills the cache
    bool done = c.wait(1);
    e.submit(2, prompts[1], sp);  // alone: in place on the parked slot
    done = done && c.wait(2);
    e.submit(3, prompts[2], sp);  // two at once: one in place, one on another slot
    e.submit(4, prompts[3], sp);
    done = done && c.wait(4);
    Run r;
    r.st = e.stats();
    e.stop();
    r.toks = c.toks, r.errors = fm.errors, r.restores = fm.restores, r.forks = fm.forks, r.rows = fm.rows, r.done = done;
    r.cache = a.snap_capacity() > 0 && a.snap_align() == 64;
    return r;
  };
  const Run off = run(false), on = run(true);
  expect(on.cache, "prefix cache: the adapter passes the model's snapshot store on, snapshots at multiples of 64");
  bool same = off.done && on.done;
  for (uint64_t id = 1; id <= 4 && same; ++id)
    same = on.toks.at(id) == off.toks.at(id) && on.toks.at(id) == reference(prompts[static_cast<size_t>(id) - 1], sp.max_tokens);
  expect(same, "prefix cache: every reply is the reply with the cache off (the full prefill) and the fresh sequence's greedy reply");
  expect(off.restores == 0 && off.forks == 0 && on.restores >= 1 && on.forks >= 1 && on.st.prefix_restores + on.st.prefix_forks == 3,
         "prefix cache: the three later requests continue the shared prefix, in place (" + std::to_string(on.restores) + " restores) and as a copy (" +
             std::to_string(on.forks) + " forks)");
  expect(on.st.prefix_hits == 3 * 256 && off.rows - on.rows == 3 * 256, "prefix cache: 256 prompt rows of each later request do not run again (" +
                                                                              std::to_string(off.rows) + " rows without the cache, " + std::to_string(on.rows) + " with it)");
  expect(on.errors == 0 && off.errors == 0, "prefix cache: after each restore and fork the slot's pages and its recurrent state agree at every row");
}

}  // namespace

int main() {
  try {
    adapter_alone();
    engine_greedy();
    engine_queue();
    engine_host_paths();
    engine_pool_timeout();
    warm_up_pool_timeout();
    engine_spec_one();
    engine_spec_two();
    engine_prefix_cache();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
