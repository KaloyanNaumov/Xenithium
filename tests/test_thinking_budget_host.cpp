// Host-only gate for the thinking budget (--thinking-budget / XEN_THINKING_BUDGET, core:BatchConfig::thinking_budget).
//
// A scripted StepModel answers with tokens of a fixed vocabulary:
//   runaway     - it never closes its reasoning block (exactly the failure the feature fixes: reasoning eats
//                 max_tokens and the reply's `content` comes back empty);
//   self_close  - it reasons `self_close_at` tokens and then closes the block itself with the block's own end token;
//   answers     - a request that never opens a reasoning block.
// The gate drives the real BatchEngine over it and checks:
//   budget 0 touches nothing, and is identical to the same request without reasoning_open;
//   the budget cuts a runaway: the reasoning stops at the budget, the engine emits its closing string (the encoded
//     --thinking-end-str, then the block's own end token) and the request keeps generating non-empty content;
//   the same cut fires early when max_tokens would run dry inside the close and leave the answer empty;
//   a request that closes its own block is left exactly as it was (no injected token, no cut counted);
//   with speculative drafts running, a cut drops the request's drafts: every step of a request with a close armed
//     carries one row, and drafts resume once the close is out;
//   KV consistency: the model is fed exactly the tokens the engine emitted (its state == prompt + the emitted
//     stream), and every token the model is fed that is not its own pick is one of the injected closing tokens;
//   a stop token inside the closing string does not end the request (the engine's own token is not the model's pick);
//   a request's own budget (vLLM's `thinking_token_budget`) acts with no engine-wide budget set, and 0 is a budget;
//   a constrained request (json_object, a schema, a forced tool call's array; the real grammar over a byte vocabulary) is cut
//     too, with and without drafts: its close ends at the block's end token and the document that follows is whole;
//   the settings: the catalog's entries (--thinking-budget, --thinking-budget-table, --thinking-end-str) default off,
//     bind their fields and refuse a negative budget.
// No GPU, no checkpoint, no network: everything runs on a scripted model in memory.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// Taken from b-line (nxtlvlyt/b-line); the settings checks are written for this tree's catalog.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/server/thinking_budget.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "byte_tokenizer.hpp"

namespace core = xenithium::core;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// The scripted model's ids: 0 is the EOS (never emitted), the rest are the script's alphabet.
constexpr int32_t kEos = 0, kReason = 5, kCloseText = 6, kEnd = 7, kAnsA = 9;
constexpr int kVocab = 64;
const std::vector<int32_t> kClose = {kCloseText};  // --thinking-end-str encoded; think_cut appends kEnd to it

bool is_close(int32_t t) { return t == kCloseText || t == kEnd; }

// A StepModel with no numbers in it: every pick is the script's next token for the slot, so any token the engine
// feeds is visible in the slot's history and any token it does not emit is missing from it.
class ScriptModel final : public core::StepModel {
 public:
  enum Kind { kRunaway, kSelfClose, kAnswers };

  ScriptModel(int slots, int64_t cap, Kind kind, int self_close_at)
      : hist_(static_cast<size_t>(slots)),
        plen_(static_cast<size_t>(slots), 0),
        begun_(static_cast<size_t>(slots), false),
        cap_(cap),
        kind_(kind),
        self_close_at_(self_close_at) {}

  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return cap_; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return depth_ > 0 ? 8 : 4; }
  int prefill_chunk() const override { return 512; }

  // The script's token after `len` tokens of a prompt of `plen`: what the model emits next in that state.
  int32_t pick_after(int plen, size_t len) const {
    const int out = static_cast<int>(len) - plen;  // output tokens the model has been fed
    switch (kind_) {
      case kAnswers:
        return kAnsA;
      case kRunaway:
        return kReason;  // it never closes its reasoning block
      case kSelfClose:
        return out < self_close_at_ ? kReason : (out == self_close_at_ ? kEnd : kAnsA);
    }
    return kAnsA;
  }
  int32_t pick_of(int s) const { return pick_after(plen_[static_cast<size_t>(s)], hist_[static_cast<size_t>(s)].size()); }

  void begin(int s) override {
    hist_.at(static_cast<size_t>(s)).clear();
    plen_.at(static_cast<size_t>(s)) = 0;
    begun_.at(static_cast<size_t>(s)) = true;
  }
  void prefill(int s, const int32_t *t, int n, int32_t next) override {
    (void)next;
    if (!begun_.at(static_cast<size_t>(s)) || n < 1 || n > prefill_chunk()) ++errors_;
    auto &h = hist_.at(static_cast<size_t>(s));
    h.insert(h.end(), t, t + n);
    plen_.at(static_cast<size_t>(s)) = static_cast<int>(h.size());
    pf_slot_ = s;
  }
  int32_t prefill_pick() override { return pick_of(pf_slot_); }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(static_cast<size_t>(kVocab), 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }

  void step(const std::vector<int> &sl, const int32_t *t) override {
    picks_.clear();
    log_.push_back({false, static_cast<int>(sl.size()), !sl.empty() && is_close(t[0])});
    for (size_t i = 0; i < sl.size(); ++i) {
      note_feed(sl[i], t[i]);
      auto &h = hist_.at(static_cast<size_t>(sl[i]));
      h.push_back(t[i]);
      if (static_cast<int64_t>(h.size()) > cap_) ++errors_;
      picks_.push_back(pick_of(sl[i]));
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  // ---- speculative drafts: the model's own picks, so a greedy request accepts all of them ----
  int depth_ = 0;
  int draft_depth(int n) const override { return depth_ <= 0 ? 0 : std::min(depth_, max_rows() / n - 1); }
  std::vector<int32_t> drafts_from(int s, int32_t last, int d) const {
    std::vector<int32_t> out;
    auto ht = hist_.at(static_cast<size_t>(s));
    ht.push_back(last);
    for (int i = 0; i < d; ++i) {
      const int32_t p = pick_after(plen_[static_cast<size_t>(s)], ht.size());
      out.push_back(p);
      ht.push_back(p);
    }
    return out;
  }
  std::vector<int32_t> first_drafts(int s, int32_t first, int d, int sequences) override {
    (void)sequences;
    return drafts_from(s, first, d);
  }
  // One record per step and per verify segment, in the order the engine ran them: how many rows it carried and
  // whether the token it was fed was one of the engine's injected closing tokens.
  struct LogRec {
    bool verify = false;
    int rows = 0;
    bool fed_close = false;
  };
  std::vector<LogRec> log_;
  void verify(const std::vector<core::StepModel::SpecSeg> &segs) override {
    picks_.clear();
    pending_.clear();
    for (const auto &g : segs) {
      if (g.rows < 1 || g.parent) ++errors_;  // this gate drafts chains only
      log_.push_back({true, g.rows, g.rows > 0 && is_close(g.tokens[0])});
      auto ht = hist_.at(static_cast<size_t>(g.slot));
      note_feed(g.slot, g.tokens[0]);
      for (int k = 0; k < g.rows; ++k) {
        ht.push_back(g.tokens[k]);
        picks_.push_back(pick_after(plen_[static_cast<size_t>(g.slot)], ht.size()));
      }
      pending_.push_back({g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.rows)});
    }
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<core::StepModel::SpecAccept> &a) override {
    std::vector<std::vector<int32_t>> out;
    if (a.size() != pending_.size()) ++errors_;
    for (size_t k = 0; k < a.size() && k < pending_.size(); ++k) {
      const int s = pending_[k].first;
      const std::vector<int32_t> &toks = pending_[k].second;
      const int n = a[k].n;
      if (n < 1 || n > static_cast<int>(toks.size())) ++errors_;
      auto &h = hist_.at(static_cast<size_t>(s));
      for (int r = 0; r < n && r < static_cast<int>(toks.size()); ++r) {
        h.push_back(toks[static_cast<size_t>(r)]);
        if (static_cast<int64_t>(h.size()) > cap_) ++errors_;
      }
      out.push_back(a[k].depth > 0 ? drafts_from(s, a[k].next[std::min(n, static_cast<int>(toks.size())) - 1], a[k].depth)
                                   : std::vector<int32_t>{});
    }
    return out;
  }

  // The engine feeds the model one token per token it emitted; anything that is not the model's own pick at that
  // point is the engine's injected closing token. Both counts are checked against the emitted stream.
  int fed_not_pick_ = 0, fed_close_ = 0, errors_ = 0;
  void note_feed(int s, int32_t tok) {
    const auto &h = hist_.at(static_cast<size_t>(s));
    if (tok != pick_after(plen_[static_cast<size_t>(s)], h.size())) ++fed_not_pick_;
    if (is_close(tok)) ++fed_close_;
  }

  const std::vector<int32_t> &hist(int s) const { return hist_.at(static_cast<size_t>(s)); }
  int used_slots() const {
    int n = 0;
    for (const auto &h : hist_)
      if (!h.empty()) ++n;
    return n;
  }

 private:
  std::vector<std::vector<int32_t>> hist_;
  std::vector<int> plen_;
  std::vector<char> begun_;
  int64_t cap_;
  Kind kind_;
  int self_close_at_;
  int pf_slot_ = 0;
  std::vector<int32_t> picks_;
  std::vector<std::pair<int, std::vector<int32_t>>> pending_;
};

// Everything the engine handed the client, in order, plus its finish reason.
struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<int32_t> toks;
  core::Finish fin = core::Finish::none;
  std::vector<int> per_step;  // the tokens of every event, to see the steps the close was emitted over
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      toks.insert(toks.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].n) per_step.push_back(e[i].n);
      if (e[i].finish != core::Finish::none) fin = e[i].finish;
    }
    cv.notify_all();
  }
  bool wait(double s = 30) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] { return fin != core::Finish::none; });
  }
};

std::vector<int32_t> gate_prompt(int len) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 20 + k;  // nothing of the script's alphabet
  return p;
}

struct Cfg {
  ScriptModel::Kind kind = ScriptModel::kRunaway;
  int self_close_at = 3;
  int budget = 0;
  int max_tokens = 20;
  bool reasoning_open = true;
  int depth = 0;
  bool stop_in_close = false;
  int req_budget = -2;  // SamplingParams::thinking_budget (-2 = the engine-wide one)
};

struct Ran {
  bool ran = false;
  std::vector<int32_t> out;
  core::Finish fin = core::Finish::none;
  uint64_t cuts = 0;
  std::vector<int32_t> model_hist;  // the one slot's history (prompt + everything fed to the model)
  std::vector<ScriptModel::LogRec> log;  // every step and verify segment, in order
  int fed_not_pick = 0, fed_close = 0, errors = 0;
  int max_rows = 0;  // the most rows of any step or verify
};

Ran run_one(const Cfg &c) {
  Ran r;
  ScriptModel fm(2, 4096, c.kind, c.self_close_at);
  fm.depth_ = c.depth;
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.thinking_budget = c.budget;
  if (c.budget > 0 || c.req_budget >= 0) {  // the server arms the close always; a request's own budget needs no engine-wide one
    bc.thinking_close = kClose;
    bc.thinking_end = kEnd;
  }
  core::BatchEngine e(fm, bc);
  Collect sink;
  e.start(&sink);
  core::SamplingParams p;
  p.temperature = 0.0f;  // greedy: the engine takes the model's picks
  p.max_tokens = c.max_tokens;
  p.reasoning_open = c.reasoning_open;
  p.thinking_budget = c.req_budget;
  if (c.stop_in_close) p.stop_token_ids = {kCloseText};  // a stop id inside the engine's own closing string
  const std::vector<int32_t> prompt = gate_prompt(9);
  e.submit(1, prompt, p);
  r.ran = sink.wait();
  e.stop();
  r.out = sink.toks;
  r.fin = sink.fin;
  r.cuts = e.stats().thinking_cuts;
  r.log = fm.log_;
  r.fed_not_pick = fm.fed_not_pick_;
  r.fed_close = fm.fed_close_;
  r.errors = fm.errors_;
  if (fm.used_slots() == 1) r.model_hist = fm.hist(0);
  for (const auto &l : r.log) r.max_rows = std::max(r.max_rows, l.rows);
  r.ran = r.ran && fm.used_slots() == 1;
  return r;
}

std::string hex(const std::vector<int32_t> &v) {
  std::string s;
  for (int32_t t : v) s += std::to_string(t) + " ";
  return s;
}

std::vector<int32_t> repeated(int32_t t, size_t n) { return std::vector<int32_t>(n, t); }

// The join of two token runs.
std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// ---- budget 0 ----------------------------------------------------------------------------------------------------------

void test_budget_off() {
  const Ran a = run_one(Cfg{});  // runaway thinking request, budget 0
  expect(a.ran && a.fin == core::Finish::length, "budget 0: a runaway thinking request still runs to max_tokens (finish length)");
  expect(a.out == repeated(kReason, 20), "budget 0: nothing is injected: 20 reasoning tokens (" + hex(a.out) + ")");
  expect(a.cuts == 0, "budget 0: no request was cut (Stats::thinking_cuts == 0)");
  expect(a.fed_close == 0 && a.fed_not_pick == 0, "budget 0: the model was never fed anything but its own picks");

  const Ran b = run_one(Cfg{.reasoning_open = false});
  expect(b.out == a.out && b.cuts == 0, "budget 0: the same request without reasoning_open gives byte-identical output");

  // The feature on, but a request that does not start inside its reasoning block, is left alone.
  const Ran d = run_one(Cfg{.kind = ScriptModel::kAnswers, .budget = 8, .reasoning_open = false});
  expect(d.out == repeated(kAnsA, 20) && d.cuts == 0,
         "budget 8: a request whose prompt does not end inside its reasoning block is untouched (" + hex(d.out) + ")");
}

// ---- the cut -----------------------------------------------------------------------------------------------------------

void test_cut_at_budget() {
  const Cfg c{.budget = 8, .max_tokens = 20};
  const Ran r = run_one(c);
  const std::vector<int32_t> want = cat(cat(repeated(kReason, 8), {kCloseText, kEnd}), repeated(kReason, 10));
  expect(r.ran && r.fin == core::Finish::length, "budget 8: the cut request still ends on length (finish length)");
  expect(r.out == want, "budget 8: 8 reasoning tokens, then the closing string, then the answer (" + hex(r.out) + ")");
  expect(r.cuts == 1, "budget 8: exactly one cut was counted (Stats::thinking_cuts == 1)");
  expect(r.out.size() == 20 && r.out[8] == kCloseText && r.out[9] == kEnd, "budget 8: the block closed with the end token at token 10");
  const std::vector<int32_t> answer(r.out.begin() + 10, r.out.end());
  expect(!answer.empty(), "budget 8: non-empty content follows the close (" + std::to_string(answer.size()) + " tokens)");
  expect(r.fed_close == 2 && r.fed_not_pick == 2, "budget 8: the only tokens fed that are not the model's picks are the two injected ones");
}

// The other half of the failure: reasoning that would eat max_tokens and answer with nothing.
// a request's own budget (the server's per-effort table) beats the engine-wide one.
void test_per_request_budget() {
  const Ran lo = run_one(Cfg{.budget = 8, .max_tokens = 30, .req_budget = 4});
  expect(lo.out.size() == 30 && lo.out[4] == kCloseText && lo.out[5] == kEnd && lo.cuts == 1,
         "per-request 4 under engine 8: the cut is at token 4 (" + hex(lo.out) + ")");
  const Ran hi = run_one(Cfg{.budget = 8, .max_tokens = 30, .req_budget = 12});
  expect(hi.out.size() == 30 && hi.out[12] == kCloseText && hi.out[13] == kEnd && hi.cuts == 1,
         "per-request 12 over engine 8: the cut is at token 12 (" + hex(hi.out) + ")");
  const Ran none = run_one(Cfg{.budget = 8, .max_tokens = 30, .req_budget = -1});
  expect(none.out == repeated(kReason, 30) && none.cuts == 0, "per-request -1 (no budget): a runaway request is left alone (" + hex(none.out) + ")");
  const Ran inh = run_one(Cfg{.budget = 8, .max_tokens = 30, .req_budget = -2});
  expect(inh.out[8] == kCloseText && inh.cuts == 1, "per-request -2 (unset): the engine-wide budget 8 applies");
}

void test_cut_for_answer_headroom() {
  const Cfg c{.budget = 64, .max_tokens = 12};
  const Ran r = run_one(c);
  expect(r.ran && r.fin == core::Finish::length, "headroom: the request still ends on length");
  expect(r.out.size() == 12 && r.out[0] == kReason && r.out[1] == kReason && r.out[2] == kCloseText && r.out[3] == kEnd,
         "headroom: the cut fires at token 2, before the budget, when 12 tokens are all that is left (" + hex(r.out) + ")");
  const std::vector<int32_t> answer(r.out.begin() + 4, r.out.end());
  expect(answer.size() == 8, "headroom: the answer keeps 8 tokens of the 12 instead of nothing (" + hex(answer) + ")");
  expect(r.cuts == 1 && r.fed_close == 2, "headroom: one cut, two injected tokens");
}

// A request that closes its own block is not touched, whichever way the budget sits.
void test_untouched_self_close() {
  const Cfg c{.kind = ScriptModel::kSelfClose, .self_close_at = 3, .budget = 8, .max_tokens = 20};
  const Ran r = run_one(c);
  const std::vector<int32_t> want = cat(cat(repeated(kReason, 3), {kEnd}), repeated(kAnsA, 16));
  expect(r.ran && r.out == want, "self-close(3) with budget 8: the model's own stream, untouched (" + hex(r.out) + ")");
  expect(r.cuts == 0, "self-close(3) with budget 8: no cut (the model closed its own block)");
  expect(std::find(r.out.begin(), r.out.end(), kCloseText) == r.out.end(), "self-close(3): the engine injected nothing");
  expect(r.fed_not_pick == 0, "self-close(3): every fed token was the model's own pick");  // (fed_close counts the model's own </think> too)

  // The budget is what cuts it when the model would have reasoned past the budget.
  const Ran d = run_one(Cfg{.kind = ScriptModel::kSelfClose, .self_close_at = 9, .budget = 8, .max_tokens = 20});
  const std::vector<int32_t> want_d = cat(cat(repeated(kReason, 8), {kCloseText, kEnd}), repeated(kAnsA, 10));
  expect(d.out == want_d && d.cuts == 1, "self-close(9) with budget 8: cut at 8 reasoning tokens, then the answer (" + hex(d.out) + ")");
}

// ---- drafts, KV, and a stop token inside the close ---------------------------------------------------------------------

// A cut clears the request's pending drafts: every step of the armed close carries one row, and the drafts resume
// at full depth once the close is out.
void test_drafts_clear_on_cut() {
  const Cfg c{.budget = 5, .max_tokens = 30, .depth = 3};
  const Ran r = run_one(c);
  expect(r.ran && r.fin == core::Finish::length, "drafts: the speculative request ends on length");
  const std::vector<int32_t> want = cat(cat(repeated(kReason, 5), {kCloseText, kEnd}), repeated(kReason, 23));
  expect(r.out == want, "drafts: the speculative path emits the same stream as plain steps (" + std::to_string(r.out.size()) + " tokens)");
  expect(r.cuts == 1 && r.fed_close == 2, "drafts: one cut, two injected closing tokens");
  size_t first = r.log.size(), last = 0;
  for (size_t i = 0; i < r.log.size(); ++i)
    if (r.log[i].fed_close) {
      if (first == r.log.size()) first = i;
      last = i;
    }
  bool deep_before = false, deep_after = false, one_row_during = true;
  for (size_t i = 0; i < first; ++i) deep_before |= r.log[i].verify && r.log[i].rows == 4;
  for (size_t i = first; i <= last && i < r.log.size(); ++i) one_row_during &= r.log[i].rows == 1;
  for (size_t i = last + 1; i < r.log.size(); ++i) deep_after |= r.log[i].verify && r.log[i].rows == 4;
  expect(deep_before, "drafts: verifies carried 1 + depth rows before the cut (max rows " + std::to_string(r.max_rows) + ")");
  expect(first < r.log.size(), "drafts: the engine's close came back into the model's state");
  expect(one_row_during, "drafts: every step of the armed close carries one row (the pending drafts went)");
  expect(deep_after, "drafts: the drafts resume at full depth once the close is out");
}

// The model's state is exactly what the engine emitted: prompt + the emitted stream but its last token (never fed).
void test_kv_state_consistent() {
  for (int depth : {0, 3}) {
    const Cfg c{.budget = 6, .max_tokens = 24, .depth = depth};
    const Ran r = run_one(c);
    const std::vector<int32_t> prompt = gate_prompt(9);
    const std::vector<int32_t> fed(prompt.begin(), prompt.end());
    const std::vector<int32_t> want = cat(fed, std::vector<int32_t>(r.out.begin(), r.out.end() - 1));
    expect(r.model_hist == want,
           "KV (depth " + std::to_string(depth) + "): the model holds the prompt and every token the engine emitted (" +
               std::to_string(r.model_hist.size()) + " tokens)");
    expect(r.errors == 0, "KV (depth " + std::to_string(depth) + "): no model misuse (over a slot, an out-of-range token)");
  }
}

// A stop id inside the engine's own closing string must not end the request: it is not the model's pick.
void test_forced_close_is_not_a_stop() {
  const Cfg c{.budget = 8, .max_tokens = 20, .stop_in_close = true};
  const Ran r = run_one(c);
  const std::vector<int32_t> want = cat(cat(repeated(kReason, 8), {kCloseText, kEnd}), repeated(kReason, 10));
  expect(r.out == want, "stop id in the close: the request keeps going past it (" + hex(r.out) + ")");
  expect(r.fin == core::Finish::length, "stop id in the close: it finishes on length, not on stop");
  expect(r.cuts == 1, "stop id in the close: the cut still happened once");
}

// A request's own budget (vLLM's `thinking_token_budget`) needs no engine-wide budget: the server arms the close always.
void test_own_budget_without_engine_default() {
  const Ran r = run_one(Cfg{.budget = 0, .max_tokens = 20, .req_budget = 4});
  const std::vector<int32_t> want = cat(cat(repeated(kReason, 4), {kCloseText, kEnd}), repeated(kReason, 14));
  expect(r.ran && r.out == want && r.cuts == 1, "own budget 4, engine budget 0: cut at 4 reasoning tokens (" + hex(r.out) + ")");
  // 0 is a budget (vLLM: the block is closed at once): the close takes the first token's place
  const Ran z = run_one(Cfg{.budget = 0, .max_tokens = 20, .req_budget = 0});
  expect(z.ran && z.cuts == 1 && z.out.size() == 20 && z.out[0] == kCloseText && z.out[1] == kEnd && z.out[2] == kReason,
         "own budget 0: the block is closed before any reasoning token (" + hex(z.out) + ")");
  const Ran none = run_one(Cfg{.budget = 0, .max_tokens = 20, .req_budget = -1});
  expect(none.out == repeated(kReason, 20) && none.cuts == 0, "own budget -1 (unlimited), engine budget 0: untouched");
  const Ran unset = run_one(Cfg{.budget = 0, .max_tokens = 20, .req_budget = -2});
  expect(unset.out == repeated(kReason, 20) && unset.cuts == 0, "no own budget, engine budget 0: untouched");
}

// ---- a constrained request ----------------------------------------------------------------------------------------------

namespace bt = byte_tokenizer;
namespace text = xenithium::text;

// Speaks bytes: it reasons ('r') for `reason` tokens (never closing its block when that is out of reach), and after the block's end
// token it writes `doc`, then the EOS. What follows the end token moves it along the document, so a stray token there shows.
class SpeakModel final : public core::StepModel {
 public:
  SpeakModel(std::string doc, int reason, int depth) : doc_(std::move(doc)), reason_(reason), depth_(depth) {}
  int slots() const override { return 1; }
  int64_t capacity() const override { return 4096; }
  int64_t vocab() const override { return bt::kVocab; }
  int max_rows() const override { return 8; }
  int prefill_chunk() const override { return 512; }
  int draft_depth(int) const override { return depth_; }
  void begin(int) override { hist_.clear(); }
  void prefill(int, const int32_t *t, int n, int32_t) override {
    hist_.insert(hist_.end(), t, t + n);
    plen_ = hist_.size();
  }
  int32_t prefill_pick() override { return pick(hist_); }
  void prefill_logits(std::vector<float> &row) override { rows_ = {pick(hist_)}, logits(1, row); }
  void step(const std::vector<int> &, const int32_t *t) override {
    hist_.push_back(t[0]);
    rows_ = {pick(hist_)};
  }
  void picks(int rows, int32_t *out) override { std::copy_n(rows_.begin(), rows, out); }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * bt::kVocab, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(rows); ++i) out[i * bt::kVocab + static_cast<size_t>(rows_.at(i))] = 30.0f;
  }
  std::vector<int32_t> first_drafts(int, int32_t first, int d, int) override { return chain(first, d); }
  void verify(const std::vector<core::StepModel::SpecSeg> &segs) override {
    seg_.assign(segs.at(0).tokens, segs.at(0).tokens + segs.at(0).rows);
    max_rows_ = std::max(max_rows_, segs.at(0).rows);
    rows_.clear();
    auto h = hist_;
    for (int32_t t : seg_) h.push_back(t), rows_.push_back(pick(h));
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<core::StepModel::SpecAccept> &a) override {
    hist_.insert(hist_.end(), seg_.begin(), seg_.begin() + a.at(0).n);
    return {a[0].depth > 0 ? chain(a[0].next[a[0].n - 1], a[0].depth) : std::vector<int32_t>{}};
  }
  int max_rows_ = 0;  // the most rows a verify carried

 private:
  int32_t pick(const std::vector<int32_t> &h) const {
    const auto end = std::find(h.begin() + static_cast<std::ptrdiff_t>(plen_), h.end(), bt::kThinkEnd);
    if (end == h.end()) return static_cast<int>(h.size() - plen_) < reason_ ? 'r' : bt::kThinkEnd;
    const size_t at = static_cast<size_t>(h.end() - end) - 1;
    return at < doc_.size() ? static_cast<unsigned char>(doc_[at]) : bt::kEos;
  }
  std::vector<int32_t> chain(int32_t last, int d) const {
    std::vector<int32_t> out;
    auto h = hist_;
    h.push_back(last);
    for (int i = 0; i < d; ++i) out.push_back(pick(h)), h.push_back(out.back());
    return out;
  }
  std::string doc_;
  int reason_, depth_;
  size_t plen_ = 0;
  std::vector<int32_t> hist_, rows_, seg_;
};

void test_constrained() {
  const std::string dir = bt::write_tokenizer_dir("thinking-budget");
  text::Tokenizer tok;
  std::string err;
  const bool loaded = tok.load(dir, err);
  std::filesystem::remove_all(dir);
  expect(loaded, "constrained: the byte tokenizer loads " + err);
  if (!loaded) return;
  const auto vocab = text::ConstraintVocab::build(tok, bt::kVocab, {bt::kEos});
  const std::vector<int32_t> close = tok.encode(xenithium::server::kDefaultThinkingEnd);
  const std::string sentence = "\n\nI have thought enough; time to answer.\n";
  const struct {
    const char *name, *schema, *doc;
  } kinds[] = {
      {"json_object", R"({"type":"object"})", R"({"n": 32})"},
      {"json_schema", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})", R"({"city": "Paris"})"},
      // tool_choice "required" / a named function: the array of calls the server compiles from the request's tools
      {"forced tool call", R"({"type":"array","minItems":1,"items":{"type":"object","anyOf":[{"properties":{"name":{"type":"string","enum":["find"]},"parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}},"required":["name","parameters"]}]}})",
       R"([{"name": "find", "parameters": {"q": "x"}}])"},
  };
  const struct {
    const char *name;
    int budget, max_tokens, reason, reasoned;  // reasoned: the reasoning tokens before the close
    bool cut;
  } cases[] = {
      {"budget 5", 5, 200, 1 << 20, 5, true},
      {"budget 0", 0, 200, 1 << 20, 0, true},
      // the close (the sentence and the end token) and kThinkingHeadroom tokens are kept of max_tokens
      {"budget 500, max_tokens 100", 500, 100, 1 << 20, -1, true},
      {"budget 9, the model closes at 3", 9, 200, 3, 3, false},
      {"no budget, the model closes at 3", -1, 200, 3, 3, false},
  };
  for (const auto &k : kinds) {
    xenithium::json::Value schema;
    xenithium::json::parse(k.schema, schema);
    const auto spec = text::compile_json_constraint(schema, false, vocab, bt::kThinkEnd, err);
    expect(spec != nullptr, std::string("constrained, ") + k.name + ": the schema compiles " + err);
    if (!spec) continue;
    for (const auto &c : cases)
      for (int depth : {0, 3})
        for (float temperature : {0.0f, 0.7f}) {
          SpeakModel m(k.doc, c.reason, depth);
          core::BatchConfig bc;
          bc.eos_ids = {bt::kEos};
          bc.log_interval_s = 0;
          bc.adaptive_depth = false;
          bc.thinking_close = close;
          bc.thinking_end = bt::kThinkEnd;
          core::BatchEngine e(m, bc);
          Collect sink;
          e.start(&sink);
          core::SamplingParams p;
          p.temperature = temperature;
          p.has_seed = true;
          p.seed = 1;
          p.max_tokens = c.max_tokens;
          p.reasoning_open = true;
          p.thinking_budget = c.budget;
          p.constraint = spec;
          e.submit(1, gate_prompt(9), p);
          const bool ran = sink.wait();
          e.stop();
          std::string out;
          for (int32_t t : sink.toks) out += t == bt::kThinkEnd ? "</think>" : t < 256 ? std::string(1, static_cast<char>(t)) : "";
          std::string shown;
          xenithium::json::write_string(out, shown);
          const size_t doc_len = std::string(k.doc).size();
          const std::string label = std::string("constrained, ") + k.name + ", " + c.name + (depth ? ", drafts" : "") + (temperature > 0 ? ", sampled" : "");
          const auto w = text::walk_constraint(*spec, sink.toks);
          expect(w.first_rejected < 0, label + ": every token is one the grammar offered (first refused " + std::to_string(w.first_rejected) + ")");
          expect(e.stats().thinking_cuts == (c.cut ? 1u : 0u), label + ": " + (c.cut ? "one cut" : "no cut"));
          expect(depth == 0 || m.max_rows_ > 1, label + ": drafts ran (" + std::to_string(m.max_rows_) + " rows)");
          if (c.reasoned >= 0) {
            const std::string want = std::string(static_cast<size_t>(c.reasoned), 'r') + (c.cut ? sentence : "") + "</think>" + k.doc;
            expect(ran && sink.fin == core::Finish::stop && out == want, label + ": the close ends at </think> and the document is whole (" + shown + ")");
          } else {  // max_tokens keeps kThinkingHeadroom tokens for the answer: a document that fits is whole, a longer one is begun
            const std::string answer = out.substr(std::min(out.size(), out.find("</think>") + 8));
            expect(ran && out.find(sentence + "</think>") != std::string::npos && answer.size() >= std::min<size_t>(doc_len, core::BatchConfig::kThinkingHeadroom) &&
                       std::string(k.doc).compare(0, answer.size(), answer) == 0,
                   label + ": the block closes in time for an answer (" + answer + ")");
          }
        }
  }
}

// ---- the settings ---------------------------------------------------------------------------------------------------------

namespace st = xenithium::settings;

// The catalog's way of taking a flag (tools/server/options.cpp parse_flags): the value checked, then bound to its field.
bool take_flag(const char *flag, const std::string &value, xenithium::serve::Options &o, bool *refused = nullptr) {
  const st::Setting *s = st::catalog().find_flag(flag);
  if (!s) return false;
  if (st::check_flag_value(flag, value)) {
    if (refused) *refused = true;
    return false;
  }
  return s->bind.set(o, value);
}

void test_options() {
  xenithium::serve::Options d;
  expect(d.thinking_budget == 0, "options: --thinking-budget defaults to 0 (off)");
  expect(d.thinking_budget_table.empty(), "options: --thinking-budget-table defaults to none");
  expect(d.thinking_end_str.empty(), "options: --thinking-end-str defaults to empty (the built-in closing text)");
  for (const char *key : {"XEN_THINKING_BUDGET", "XEN_THINKING_BUDGET_TABLE", "XEN_THINKING_END_STR"}) {
    const st::Setting *s = st::catalog().find(key);
    expect(s && s->flag.starts_with("--thinking-"), std::string("options: ") + key + " is a setting with a --thinking-* flag");
  }

  xenithium::serve::Options f;
  expect(take_flag("--thinking-budget", "2048", f) && f.thinking_budget == 2048, "options: --thinking-budget 2048 is taken and sets it");
  xenithium::serve::Options s;
  const std::string endstr = " done\n</think>\n\n";
  expect(take_flag("--thinking-end-str", endstr, s) && s.thinking_end_str == endstr, "options: --thinking-end-str sets the closing text");
  xenithium::serve::Options t;
  expect(take_flag("--thinking-budget-table", "low=512,default=8192", t) && t.thinking_budget_table == "low=512,default=8192",
         "options: --thinking-budget-table sets the table");

  xenithium::serve::Options bad;
  bool refused = false;
  expect(!take_flag("--thinking-budget", "-1", bad, &refused) && refused && bad.thinking_budget == 0,
         "options: a negative --thinking-budget is refused and leaves the field alone");
  refused = false;
  expect(!take_flag("--thinking-budget", "abc", bad, &refused) && refused, "options: a non-number --thinking-budget is refused");
}

}  // namespace

int main() {
  std::printf("== thinking-budget gate ==\n");
  try {
    test_budget_off();
    test_cut_at_budget();
    test_cut_for_answer_headroom();
    test_per_request_budget();
    test_own_budget_without_engine_default();
    test_untouched_self_close();
    test_drafts_clear_on_cut();
    test_kv_state_consistent();
    test_forced_close_is_not_a_stop();
    test_constrained();
    test_options();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
