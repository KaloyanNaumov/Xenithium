// Xenithium · GLM-5.3-Flash serving adapter gate (host only): glm53::StepAdapter
// (include/xenithium/arch/glm53/step_model.hpp) over a fake model with glm53::Model's step interface, alone and behind
// core::BatchEngine. The fake's pick after each row is a hash of every token before it, so a lost, repeated or
// reordered row changes every later token.
// Checks: prompt calls split into steps of up to step_rows_cap rows; the first output token is the pick of the prompt's
// last row; one decode row per step; requests on the one slot start a fresh sequence; sampling and logprobs on the host
// logits; prompt logprobs line up with their rows across steps and calls; a CPU-pool timeout (the fake's test hook) ends
// only its request with an error, after the pool's late job, and the next requests run as on a fresh engine; with
// speculative rows (a second fake), replies equal the greedy replies and the state after each accept is the state
// after the kept rows. Batched drafting and the drafter in the prefix cache (BatchFake: the model's own drafter
// bookkeeping, glm53::MtpTrack, over a fake drafter): replies equal the greedy replies when the sequences of one verify
// step keep different rows, when one ends at an EOS inside its segment or by a cancel, on a slot used again, and after
// a snapshot's restore and fork; every drafter state holds the rows of its own sequence at each draft call.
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

#include "xenithium/arch/glm53/mtp_slots.hpp"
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

// The server's warm-up (warm_up_or_recover, as serve.cpp start calls it): a pool timeout in a warm-up request (a cold
// page cache at start) is not fatal: the call returns, the server starts, and the engine then serves a request as a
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

// ---- batched drafting, and the drafter in the prefix cache -------------------------------------------------------------

// The MTP drafter's calls as glm53::MtpTrack makes them (GlmMtpDrafter's). A state's cache holds a row per position: the
// trunk's hidden of that position (here: BatchFake's state after the row) and the token after it. As the device drafter,
// a pass reads its hiddens from rows of the head or from the state's kept row and then writes rows of the head (here:
// zero, so that a later read of a destroyed row is an error). Drafts are the true continuation of the state's last row;
// some calls give a wrong one, at other calls per state, so the sequences of one verify step keep different rows.
struct FakeDrafter {
  struct Row {
    uint64_t h = 0;  // 0: not a row of the text (a draft's)
    int32_t t = -1;
  };
  struct State {
    int64_t pos = 0;
    std::vector<Row> cache;
    uint64_t keep = 0;
  };
  std::vector<State> st;
  std::vector<uint64_t> *head = nullptr;  // BatchFake::head
  int cur = 0, errors = 0;
  uint64_t draft_calls = 0;

  State &at(int state) { return st[static_cast<size_t>(state)]; }
  void use(int state) { cur = state; }
  void reset() { at(cur).pos = 0; }
  void rollback(int64_t pos) {
    errors += pos > at(cur).pos;
    at(cur).pos = pos;
  }
  void put(int state, int64_t pos, const uint64_t *h, const int32_t *t, int rows) {
    State &s = at(state);
    errors += pos > s.pos;  // a position before it has no pass
    s.cache.resize(std::max(s.cache.size(), static_cast<size_t>(pos + rows)));
    for (int r = 0; r < rows; ++r) {
      errors += h[r] == 0;  // a row of the head that a pass destroyed
      s.cache[static_cast<size_t>(pos + r)] = Row{h[r], t[r]};
    }
    s.pos = pos + rows;
  }
  std::vector<int32_t> drafts(int state, int depth) {
    State &s = at(state);
    const Row last = s.cache[static_cast<size_t>(s.pos - 1)];
    const uint64_t call = draft_calls + static_cast<uint64_t>(state);
    const int wrong = call % 3 == 0 ? static_cast<int>(call / 3 % static_cast<uint64_t>(depth)) : -1;
    std::vector<int32_t> d;
    uint64_t h = last.h;
    for (int j = 0; j < depth; ++j) {
      h = mix(h, j == 0 ? last.t : d.back());
      const int32_t t = pick_of(h);
      d.push_back(j != wrong ? t : t == 1 ? 2 : t - 1);
    }
    s.cache.resize(std::max(s.cache.size(), static_cast<size_t>(s.pos + depth - 1)));
    for (int j = 0; j + 1 < depth; ++j) s.cache[static_cast<size_t>(s.pos + j)] = Row{};  // the chain's rows
    return d;
  }
  std::vector<int32_t> draft_rows_head(int first_row, const int32_t *t, int64_t pos, int rows, bool pick) {
    errors += pick || rows > g::kMtpStepRows || pos != at(cur).pos;
    put(cur, pos, head->data() + first_row, t, rows);
    std::fill_n(head->begin(), rows, 0);
    return {};
  }
  std::vector<int32_t> draft_head_chain(int first_row, const int32_t *t, int64_t pos, int rows, int depth) {
    errors += rows > g::kMtpStepRows || pos != at(cur).pos;
    put(cur, pos, head->data() + first_row, t, rows);
    std::vector<int32_t> d = drafts(cur, depth);
    at(cur).pos += depth - 1;  // the one-sequence calls leave the position after the chain: the caller rolls back
    ++draft_calls;
    std::fill_n(head->begin(), rows, 0);
    return d;
  }
  std::vector<std::vector<int32_t>> draft_segs(const std::vector<g::MtpSeg> &segs, int depth) {
    std::vector<std::vector<uint64_t>> h(segs.size());  // every hidden is read before a pass writes the head
    for (size_t i = 0; i < segs.size(); ++i) {
      const g::MtpSeg &sg = segs[i];
      errors += sg.rows < 1 || sg.rows > g::kMtpSegRows || (sg.head_row < 0 && sg.rows != 1);
      for (int r = 0; r < sg.rows; ++r) h[i].push_back(sg.head_row < 0 ? at(sg.state).keep : (*head)[static_cast<size_t>(sg.head_row + r)]);
    }
    std::vector<std::vector<int32_t>> out(segs.size());
    int nd = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
      const g::MtpSeg &sg = segs[i];
      put(sg.state, sg.pos, h[i].data(), sg.tok, sg.rows);
      if (sg.draft && depth > 0) out[i] = drafts(sg.state, depth), ++nd;
    }
    draft_calls += nd > 0;
    std::fill_n(head->begin(), nd, 0);
    return out;
  }
  void keep(int state, int head_row) {
    errors += (*head)[static_cast<size_t>(head_row)] == 0;
    at(state).keep = (*head)[static_cast<size_t>(head_row)];
  }
  // The state's rows [0, pos) are the rows of the sequence that starts with `first` and has the state h, `next` after it.
  bool holds(int state, int32_t first, uint64_t h, int64_t pos, int32_t next) {
    const State &s = at(state);
    if (pos < 1 || static_cast<int64_t>(s.cache.size()) < pos) return false;
    const Row &last = s.cache[static_cast<size_t>(pos - 1)];
    if (s.cache[0].h != mix(kSeed, first) || last.h != h || last.t != next) return false;
    for (size_t q = 0; q + 1 < static_cast<size_t>(pos); ++q)
      if (s.cache[q + 1].h != mix(s.cache[q].h, s.cache[q].t)) return false;
    return true;
  }
};

// glm53::Model's interface with batched drafting and the prefix cache. The trunk is PrefixFake's (the recurrent state
// and the pages, checked against each other at every row), with a copy per slot for spec_save. The drafter's
// bookkeeping is the model's own (glm53::MtpTrack), over FakeDrafter, called where Model calls it. After each draft call
// the drafter's state of every drafting slot must hold exactly that slot's sequence (FakeDrafter::holds).
struct BatchFake {
  struct Seq {
    uint64_t h = kSeed;
    int64_t pos = 0;
    std::vector<int32_t> page;
    uint64_t save_h = 0;  // spec_save's copy
    int64_t save_pos = 0;
    int run = -1, seg = 0;  // Model::spec_run_, spec_seg_
    bool loaded = false;    // continued from a snapshot
  };
  struct Snap {
    uint64_t h = 0;
    int64_t pos = 0;
    bool used = false;
    g::MtpTrack<FakeDrafter>::Snap mtp;
    uint64_t keep = 0;
  };
  g::Config cfg;
  int rows_max = 4, depth_cap = 2;
  bool batched, fixed = true;
  std::vector<Seq> seq;
  std::vector<Snap> snap = std::vector<Snap>(16);
  std::vector<uint64_t> row_h, head = std::vector<uint64_t>(kRowsCap, 0);  // the state after each row of the last step; head: the drafter's copy
  std::vector<int32_t> picks;
  FakeDrafter dr;
  g::MtpTrack<FakeDrafter> track;
  int errors = 0, begins = 0, batch_verifies = 0, step_n = 0, step_rows = 0, step_recovers = 0, mixed = 0, kept_one = 0, kept_more = 0;
  int drafted_loaded = 0, recovers_loaded = 0, no_drafts = 0, restores = 0, forks = 0;
  std::vector<int64_t> ended_inside;  // positions of the sequences that ended before their segment's last row while others went on
  std::function<void()> on_step;      // a test's stop (Gate)

  BatchFake(int slots, bool batched_) : batched(batched_), seq(static_cast<size_t>(slots)), track(dr, slots, !batched_) {
    cfg.vocab = kVocab;
    dr.st.resize(batched ? static_cast<size_t>(slots) : 1);
    dr.head = &head;
  }
  Seq &at(int slot) { return seq[static_cast<size_t>(slot)]; }
  int64_t capacity() const { return 4096; }
  const g::Config &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }
  int slots() const { return static_cast<int>(seq.size()); }
  void begin_sequence(int slot) {
    Seq &q = at(slot);
    q.h = kSeed, q.pos = 0, q.run = -1, q.loaded = false;
    track.drop(slot);
    ++begins;
  }
  void row(int slot, int32_t t) {
    Seq &q = at(slot);
    uint64_t h = kSeed;
    for (int64_t i = 0; i < q.pos; ++i) h = mix(h, q.page[static_cast<size_t>(i)]);
    errors += h != q.h;
    if (static_cast<int64_t>(q.page.size()) <= q.pos) q.page.resize(static_cast<size_t>(q.pos) + 1);
    q.page[static_cast<size_t>(q.pos++)] = t;
    q.h = mix(q.h, t);
    head[picks.size()] = q.h;
    row_h.push_back(q.h);
    picks.push_back(pick_of(q.h));
  }
  void step_segs(const int *sl, const int32_t *t, int n, int seg_rows) {
    if (on_step) on_step();
    mixed += step_n > 1 && step_rows > 1 && step_recovers > 0 && step_recovers < step_n;  // the verify step before this one
    step_n = n, step_rows = seg_rows, step_recovers = 0;
    std::vector<int32_t> first;
    std::vector<int64_t> pos0;
    for (int g = 0; g < n; ++g) first.push_back(t[g * seg_rows]), pos0.push_back(at(sl[g]).pos);
    track.before(sl, first.data(), n);
    picks.clear(), row_h.clear();
    for (int g = 0; g < n; ++g)
      for (int r = 0; r < seg_rows; ++r) row(sl[g], t[g * seg_rows + r]);
    for (int s = 0; s < slots(); ++s) {  // Model::run_step: the verify step of the saved slots in it
      const int g = static_cast<int>(std::find(sl, sl + n, s) - sl);
      at(s).run = g < n && seg_rows > 1 && at(s).run == 0 ? seg_rows : -1;
      at(s).seg = g < n ? g : 0;
    }
    batch_verifies += n > 1 && seg_rows > 1;
    track.after(sl, pos0.data(), t, n, seg_rows);
  }
  void step(const int32_t *t, int rows, int slot) { step_segs(&slot, t, 1, rows); }
  void step_slots(const int *sl, const int32_t *t, int n) { step_segs(sl, t, n, 1); }
  std::vector<int32_t> tokens(int rows) { return std::vector<int32_t>(picks.begin(), picks.begin() + rows); }
  void logits(int rows, std::vector<float> &out) {
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows; ++r) out[static_cast<size_t>(r) * kVocab + picks[static_cast<size_t>(r)]] = kTop;
  }
  int spec_rows() const { return rows_max; }
  void spec_save(int slot) {
    if (!batched)
      for (Seq &q : seq) q.run = -1;  // one copy
    Seq &q = at(slot);
    q.save_h = q.h, q.save_pos = q.pos, q.run = 0;
  }
  void spec_recover(int slot, int kept) {
    Seq &q = at(slot);
    if (q.run < 2 || kept < 1 || kept >= q.run || q.pos != q.save_pos + q.run) {
      ++errors;  // not after a verify step of more rows of the saved slot
      return;
    }
    q.h = row_h[static_cast<size_t>(q.seg * q.run + kept - 1)], q.pos = q.save_pos + kept, q.run = -1;
    track.recover(slot, kept);
    ++step_recovers, kept == 1 ? ++kept_one : ++kept_more, recovers_loaded += q.loaded;
  }
  int batch_depth(int n) const { return batched && n > 1 ? std::min({rows_max - 1, depth_cap, kRowsCap / n - 1}) : 0; }
  bool batch_depth_fixed() const { return fixed; }
  std::vector<int32_t> draft(int slot, int row, int32_t next, int depth) { return std::move(draft_slots(&slot, &row, &next, &depth, 1)[0]); }
  std::vector<std::vector<int32_t>> draft_slots(const int *sl, const int *row, const int32_t *next, const int *depth, int n) {
    std::vector<uint8_t> want(static_cast<size_t>(n), 0);
    int d = rows_max - 1;
    for (int g = 0; g < n; ++g) {
      const Seq &q = at(sl[g]);
      // the slot's state is the state after the row the drafts follow, and `next` follows it
      errors += row_h[static_cast<size_t>(row[g])] != q.h || pick_of(q.h) != next[g];
      if (depth[g] > 0) want[static_cast<size_t>(g)] = 1, d = std::min(d, depth[g]);
      else if (n > 1 && row[g] - g * step_rows < step_rows - 1) ended_inside.push_back(q.pos);
    }
    std::vector<std::vector<int32_t>> out = track.draft(sl, row, next, want.data(), n, d);
    for (int g = 0; g < n; ++g) {
      const Seq &q = at(sl[g]);
      if (!out[static_cast<size_t>(g)].empty()) errors += !dr.holds(track.state(sl[g]), q.page[0], q.h, q.pos, next[g]), drafted_loaded += q.loaded;
      else no_drafts += want[static_cast<size_t>(g)];
    }
    return out;
  }
  int snap_capacity() const { return static_cast<int>(snap.size()); }
  int snap_save(int slot) {
    for (size_t i = 0; i < snap.size(); ++i)
      if (!snap[i].used) {
        snap[i] = Snap{at(slot).h, at(slot).pos, true, track.save(slot, at(slot).pos), 0};
        snap[i].keep = dr.at(track.state(slot)).keep;
        return static_cast<int>(i);
      }
    return -1;
  }
  void snap_restore(int slot, int id) { snap_fork(slot, slot, id); }
  void snap_fork(int dst, int src, int id) {
    const Snap &s = snap[static_cast<size_t>(id)];
    errors += !s.used;
    Seq &d = at(dst);
    if (dst != src) {
      d.page.resize(std::max(d.page.size(), static_cast<size_t>(s.pos)));
      std::copy_n(at(src).page.begin(), s.pos, d.page.begin());
    }
    dst != src ? ++forks : ++restores;
    d.h = s.h, d.pos = s.pos, d.run = -1, d.loaded = true;
    track.drop(dst);
    if (track.load(dst, src, s.mtp)) {  // Model::snap_fork: the drafter's rows below its cursor, its kept row and cursor
      FakeDrafter::State &to = dr.at(track.state(dst));
      const FakeDrafter::State &from = dr.at(track.state(src));
      if (&to != &from) {
        to.cache.resize(std::max(to.cache.size(), static_cast<size_t>(s.mtp.fed)));
        std::copy_n(from.cache.begin(), s.mtp.fed, to.cache.begin());
      }
      to.keep = s.keep, to.pos = s.mtp.fed;
    }
  }
  void snap_free(int id) { snap[static_cast<size_t>(id)].used = false; }
  bool snap_live(int slot) const { return seq[static_cast<size_t>(slot)].pos > 0 && track.open(slot, seq[static_cast<size_t>(slot)].pos); }
};

// Stops the engine's thread inside a model step (BatchFake::on_step) until the test opens it: what the test does
// meanwhile (a cancel, a submit) reaches the engine at a known step.
struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool shut = false, held = false;
  void pass() {  // the engine's thread
    std::unique_lock<std::mutex> lk(mu);
    if (!shut) return;
    held = true;
    cv.notify_all();
    cv.wait(lk, [&] { return !shut; });
  }
  void close() {
    std::lock_guard<std::mutex> lk(mu);
    shut = true;
  }
  bool wait_held() {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(20), [&] { return held; });
  }
  void open() {
    {
      std::lock_guard<std::mutex> lk(mu);
      shut = false;
    }
    cv.notify_all();
  }
};

// Batched drafting: five requests on three slots, all waiting when the engine starts (two take a slot that another
// request left, while the others decode). Each reply is the greedy reply without drafts, whatever the depth, when in
// most verify steps one sequence keeps fewer rows than the others; each slot's drafter state holds its own sequence
// after every draft call. Off (ModelOptions::mtp_batch_depth 0): one drafter state, one row of each sequence.
void engine_batch_drafts() {
  struct Case {
    const char *name;
    bool batched, fixed;
    int depth;
  };
  for (const Case &k : {Case{"1 draft", true, true, 1}, Case{"2 drafts", true, true, 2}, Case{"the engine's depth", true, false, 2}, Case{"off", false, true, 2}}) {
    BatchFake fm(3, k.batched);
    fm.fixed = k.fixed, fm.depth_cap = k.depth;
    g::StepAdapter<BatchFake> a(fm, 128);
    core::BatchConfig bc = batch_config();
    bc.prefix_cache = false;
    core::BatchEngine e(a, bc);
    Collect c;
    core::SamplingParams p;
    p.temperature = 0;
    const int len[5] = {150, 90, 200, 120, 160};
    for (int i = 0; i < 5; ++i) {
      p.max_tokens = len[i];
      e.submit(static_cast<uint64_t>(i) + 1, prompt_of(31 + i, 40 + 13 * i), p);
    }
    e.start(&c);
    const bool done = c.wait(5);
    const core::Stats st = e.stats();
    e.stop();
    bool same = done;
    for (int i = 0; i < 5 && same; ++i) same = c.toks[static_cast<uint64_t>(i) + 1] == reference(prompt_of(31 + i, 40 + 13 * i), len[i]);
    const std::string tag = std::string("engine batched drafts, ") + k.name + ": ";
    expect(same, tag + "every reply is the greedy reply without drafts");
    expect(fm.errors == 0 && fm.dr.errors == 0 && fm.begins == 5,
           tag + "the state after each accept is the state after the kept rows, and a drafter state holds the rows of the sequence it drafts for");
    if (!k.batched) {
      expect(a.draft_depth(3) == 0 && a.max_rows() == fm.rows_max && fm.batch_verifies == 0, tag + "several sequences run one row each");
      continue;
    }
    expect(a.draft_depth(3) == k.depth && a.max_rows() == 3 * (1 + k.depth) && a.depth_fixed(3) == k.fixed && a.depth_probe(3),
           tag + "the adapter gives the model's depth for a step of several sequences");
    expect(fm.batch_verifies > 0 && fm.no_drafts == 0 && st.spec_accepted_tokens > 0,
           tag + "verify steps carry a segment of each sequence, and every sequence that goes on gets drafts (" + std::to_string(fm.batch_verifies) + " steps)");
    if (k.fixed)
      expect(fm.mixed > 0 && fm.kept_one > 0 && (k.depth == 1 || fm.kept_more > 0),
             tag + "in one verify step some sequences keep every row and some fewer (" + std::to_string(fm.mixed) + " such steps; " + std::to_string(fm.kept_one) +
                 " times only the token's row, " + std::to_string(fm.kept_more) + " times a part of the drafts)");
  }
}

// A sequence of a batch that ends: at the EOS on a row before its segment's last one, and by a cancel. The other
// sequences' replies do not change, and a new request on the cancelled one's slot gets its own greedy reply.
void engine_batch_drafts_end() {
  const auto p1 = prompt_of(41, 50), p2 = prompt_of(42, 61), p3 = prompt_of(43, 72), p4 = prompt_of(44, 45);
  core::SamplingParams p;
  p.temperature = 0;
  p.max_tokens = 90;
  const auto r1 = reference(p1, 90), r2 = reference(p2, 90), r3 = reference(p3, 90);
  bool same = true, clean = true;
  int inside = 0;
  for (size_t k = 20; k < 32; ++k) {  // the EOS at up to 12 places of request 1's reply
    const int32_t eos = r1[k];
    if (std::count(r2.begin(), r2.end(), eos) + std::count(r3.begin(), r3.end(), eos) > 0) continue;
    const auto end1 = std::find(r1.begin(), r1.end(), eos) + 1;
    BatchFake fm(3, true);
    g::StepAdapter<BatchFake> a(fm, 128);
    core::BatchConfig bc = batch_config();
    bc.prefix_cache = false;
    bc.eos_ids = {eos};
    core::BatchEngine e(a, bc);
    Collect c;
    e.submit(1, p1, p);
    e.submit(2, p2, p);
    e.submit(3, p3, p);
    e.start(&c);
    const bool done = c.wait(3);
    e.stop();
    same = same && done && c.fin[1] == core::Finish::stop && c.toks[1] == std::vector<int32_t>(r1.begin(), end1) && c.toks[2] == r2 && c.toks[3] == r3;
    clean = clean && fm.errors == 0 && fm.dr.errors == 0 && fm.no_drafts == 0;
    // the EOS's row is the one of the reply's token before it: the position of a sequence that ended inside its segment
    inside += static_cast<int>(std::count(fm.ended_inside.begin(), fm.ended_inside.end(), static_cast<int64_t>(p1.size()) + (end1 - r1.begin()) - 1));
  }
  expect(same, "engine batched drafts, EOS: the reply ends at the EOS and the other sequences' replies are their greedy replies");
  expect(inside > 0 && clean, "engine batched drafts, EOS: the EOS came on a row before its segment's last one (" + std::to_string(inside) +
                                  " runs), the slot kept the rows up to it and the others' drafter states stayed right");

  p.max_tokens = 300;
  BatchFake fm(3, true);
  Gate gate;
  bool shut = false;
  fm.on_step = [&] {
    if (!shut && fm.batch_verifies == 10) shut = true, gate.close();  // the three decode together, request 1 is some 20 tokens in
    gate.pass();
  };
  g::StepAdapter<BatchFake> a(fm, 128);
  core::BatchConfig bc = batch_config();
  bc.prefix_cache = false;
  core::BatchEngine e(a, bc);
  Collect c;
  e.submit(1, p1, p);
  e.submit(2, p2, p);
  e.submit(3, p3, p);
  e.start(&c);
  const bool held = gate.wait_held();
  e.cancel(1);
  core::SamplingParams q = p;
  q.max_tokens = 60;
  e.submit(4, p4, q);  // takes the cancelled request's slot while 2 and 3 decode
  gate.open();
  const bool done = held && c.wait(4);
  e.stop();
  const auto full = reference(p1, 300);
  expect(done && c.fin[1] == core::Finish::cancelled && !c.toks[1].empty() && c.toks[1].size() < full.size() &&
             std::equal(c.toks[1].begin(), c.toks[1].end(), full.begin()) && c.toks[2] == reference(p2, 300) && c.toks[3] == reference(p3, 300) &&
             c.toks[4] == reference(p4, 60),
         "engine batched drafts, cancel: the cancelled reply is a part of its greedy reply, the others and the request on its slot get theirs");
  expect(fm.errors == 0 && fm.dr.errors == 0 && fm.no_drafts == 0 && fm.begins == 4, "engine batched drafts, cancel: every drafter state holds its own sequence after it");
}

// The prefix cache with the drafter: a sequence continued from a snapshot, in place and on another slot, drafts as the
// first one did (the snapshot holds the drafter's cursor and kept row, a fork copies its rows), rejects some drafts, and
// its reply is the reply with the cache off. With one slot, with three (batched drafting), and with three that share
// one drafter state (batched drafting off: a sequence drafts while it decodes alone).
void engine_prefix_cache_drafts() {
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
  sp.max_tokens = 40;
  struct Case {
    const char *name;
    int slots;
    bool batched;
  };
  for (const Case &k : {Case{"1 slot", 1, false}, Case{"3 slots", 3, true}, Case{"3 slots, one drafter state", 3, false}}) {
    struct Run {
      std::map<uint64_t, std::vector<int32_t>> toks;
      core::Stats st;
      int errors = 0, restores = 0, forks = 0, drafted = 0, recovers = 0, no_drafts = 0;
      bool done = false, open = false;
    };
    auto run = [&](bool cache) {
      BatchFake fm(k.slots, k.batched);
      Gate gate;
      fm.on_step = [&] { gate.pass(); };
      g::StepAdapter<BatchFake> a(fm, 128);
      core::BatchConfig bc = batch_config();
      bc.prefix_cache = cache;
      core::BatchEngine e(a, bc);
      Collect c;
      e.start(&c);
      e.submit(1, prompts[0], sp);  // fills the cache
      bool done = c.wait(1);
      e.submit(2, prompts[1], sp);  // alone: in place on the parked slot
      done = done && c.wait(2);
      gate.close();  // request 3 stops in its first step until request 4 waits too
      e.submit(3, prompts[2], sp);  // with three slots: one in place, one on another slot
      e.submit(4, prompts[3], sp);
      gate.open();
      done = done && c.wait(4);
      Run r;
      r.st = e.stats();
      e.stop();
      r.toks = c.toks, r.errors = fm.errors + fm.dr.errors, r.restores = fm.restores, r.forks = fm.forks, r.done = done;
      r.drafted = fm.drafted_loaded, r.recovers = fm.recovers_loaded, r.no_drafts = fm.no_drafts;
      r.open = a.snap_capacity() > 0 && !a.prefix_strict();
      return r;
    };
    const Run off = run(false), on = run(true);
    const std::string tag = std::string("prefix cache with the drafter, ") + k.name + ": ";
    bool same = off.done && on.done && on.open;
    for (uint64_t id = 1; id <= 4 && same; ++id)
      same = on.toks.at(id) == off.toks.at(id) && on.toks.at(id) == reference(prompts[static_cast<size_t>(id) - 1], sp.max_tokens);
    expect(same, tag + "every reply is the reply with the cache off and the fresh sequence's greedy reply");
    expect(off.restores + off.forks == 0 && on.st.prefix_restores + on.st.prefix_forks == 3 && on.restores >= 1 && (k.slots == 1 || on.forks >= 1),
           tag + "the three later requests continue the shared prefix (" + std::to_string(on.restores) + " restores, " + std::to_string(on.forks) + " forks)");
    // (one state for three slots: the sequences that decode together do not draft, and none after that)
    expect(on.drafted > 0 && on.recovers > 0 && (on.no_drafts == 0 || (k.slots > 1 && !k.batched)) && on.errors == 0 && off.errors == 0,
           tag + "a continued sequence drafts from a drafter state that holds its rows, and rejects some drafts (" + std::to_string(on.drafted) +
               " draft calls, " + std::to_string(on.recovers) + " rejections after a restore or a fork)");
  }
  {  // one state for two slots: a fork to the other slot writes the state's pages, so the source's snapshot is refused then
    FakeDrafter d;
    d.st.resize(1);
    g::MtpTrack<FakeDrafter> t(d, 2, true);
    const g::MtpTrack<FakeDrafter>::Snap sn{true, 256, 0};
    expect(t.load(1, 0, sn) && !t.load(0, 0, sn), "prefix cache with one drafter state: after a fork to another slot, the older snapshot does not load");
  }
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
    engine_batch_drafts();
    engine_batch_drafts_end();
    engine_prefix_cache_drafts();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
