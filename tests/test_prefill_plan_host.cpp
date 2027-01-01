// Host gate for the prefill interleaving policy (include/xenithium/core/prefill_plan.hpp), no GPU.
// The policy's inputs are the decode rows of the loop and the waiting prompts; its output is the next call (which prompt,
// how many rows). A deterministic loop (a prefill call, then one decode step, as BatchEngine runs them) with a cost model
// of a call (a fixed part + a part per row) stands in for the device:
//  - the budget arithmetic: decode rows first, whole quanta, floor and chunk
//  - the time budget's defect: a stall budget under a call's fixed cost leaves one quantum per call, and the per-step token
//    budget reads the prompts several times faster beside the same decoders (the 4 x 32K beside 2 decoders case)
//  - fairness: --max-num-partial-prefills 1 reads the prompts one after another (shortest first), K prompts take the calls
//    in turn; a short prompt is not held behind long ones; a long-prompt threshold caps its calls
//  - decode rows are protected: every loop carries the decode step, and the prefill call never leaves fewer than a quantum
//    nor takes more than the budget less the decode rows (above the floor)
// The decode-gap block at the end refits the cost model to W5's card measurements (4 x 32K beside 2 decoders) and compares the
// token budgets with --max-decode-gap-ms (whole chunks in parts of whole layers).
// The first blocks' cost model constants are the R&D engine's measured shape (PF / W3, 2026-12-12): a prefill call costs about 150 ms
// fixed + 0.17 ms per row (4,096 rows in about 850 ms = 4.8K tokens/s alone), a decode step with two streams about 35 ms.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/core/prefill_plan.hpp"

namespace pf = xenithium::core::pfplan;
namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr double kFixedMs = 150, kRowMs = 0.17, kStepMs = 35;
constexpr int kDraftRows = 10;  // a stream's rows in a speculative step (a token and its drafts)

struct Prompt {
  size_t len, left;
  double first_token_ms = -1;
};
struct Run {
  std::vector<Prompt> p;
  double wall_ms = 0, prefill_ms = 0;
  int calls = 0, decode_steps = 0, min_rows = 1 << 30, max_rows = 0;
  std::vector<int> order;  // the prompt each call served
  uint64_t rows = 0;
};

// `rule`: 0 = the policy as given; 1 = the old time budget's arithmetic (rows = (stall - fixed) / per-row, one quantum at least)
Run simulate(pf::Policy pol, int decoders, std::vector<size_t> prompts, int rule = 0, double stall_ms = 100, std::vector<double> arrive = {}) {
  Run r;
  for (size_t n : prompts) r.p.push_back({n, n});
  std::vector<uint64_t> admit(prompts.size()), served(prompts.size(), 0);
  for (size_t i = 0; i < prompts.size(); ++i) admit[i] = i;
  uint64_t seq = 0;
  std::vector<double> last(prompts.size(), -1);  // when a prompt's last call started
  bool after_long = false;
  const int dec_rows = decoders * kDraftRows;
  for (;;) {
    std::vector<pf::Waiter> w;
    std::vector<size_t> at;
    for (size_t i = 0; i < r.p.size(); ++i)
      if (r.p[i].left > 0 && (arrive.empty() || arrive[i] <= r.wall_ms)) {
        const double since = last[i] >= 0 ? last[i] : arrive.empty() ? 0 : arrive[i];
        w.push_back({r.p[i].len, r.p[i].left, admit[i], served[i], r.wall_ms - since});
        at.push_back(i);
      }
    if (w.empty()) {
      bool any = false;
      for (const auto &x : r.p) any |= x.left > 0;
      if (!any) break;
      r.wall_ms += 1;  // nothing has arrived yet
      continue;
    }
    pf::Call c = pf::plan(pol, decoders > 0 ? dec_rows : 0, w, after_long);
    if (rule == 1 && decoders > 0) {
      const int q = pol.quantum;
      const int by_time = static_cast<int>((stall_ms - kFixedMs) / kRowMs) / q * q;
      c.rows = static_cast<int>(std::min<size_t>(w[static_cast<size_t>(c.index)].left, static_cast<size_t>(std::max(q, std::min(by_time, pol.chunk)))));
    } else if (decoders == 0) {
      c.rows = static_cast<int>(std::min<size_t>(w[static_cast<size_t>(c.index)].left, static_cast<size_t>(pol.chunk)));
    }
    const size_t k = at[static_cast<size_t>(c.index)];
    last[k] = r.wall_ms;
    after_long = r.p[k].left > pf::kSmallRows;
    const double ms = kFixedMs + kRowMs * c.rows;
    r.wall_ms += ms;
    r.prefill_ms += ms;
    r.p[k].left -= static_cast<size_t>(c.rows);
    served[k] = ++seq;
    ++r.calls;
    r.rows += static_cast<uint64_t>(c.rows);
    r.min_rows = std::min(r.min_rows, c.rows);
    r.max_rows = std::max(r.max_rows, c.rows);
    r.order.push_back(static_cast<int>(k));
    if (r.p[k].left == 0) r.p[k].first_token_ms = r.wall_ms;
    if (decoders > 0) {  // the loop's decode step
      r.wall_ms += kStepMs;
      ++r.decode_steps;
    }
  }
  return r;
}

double rate(const Run &r) { return static_cast<double>(r.rows) / (r.wall_ms * 1e-3); }

pf::Policy policy(int step_tokens, int partial = 1, int longth = 0) { return {step_tokens, partial, longth, 4096, 64}; }
}  // namespace

int main() {
  // ---- the budget arithmetic --------------------------------------------------------------------------------------
  {
    expect(pf::budget_rows(policy(1024), 20) == 960, "budget: 1024 tokens less 20 decode rows = 1004, whole quanta = 960");
    expect(pf::budget_rows(policy(1024), 0) == 1024, "budget: no decode rows = the whole budget");
    expect(pf::budget_rows(policy(1024), 5000) == 64, "budget: decode rows past the budget leave one quantum (prefill is never starved)");
    expect(pf::budget_rows(policy(1024), 1000) == 64, "budget: 24 left is under a quantum -> one quantum");
    expect(pf::budget_rows(policy(16384), 20) == 4096, "budget: a budget over the chunk is the chunk");
    pf::Policy small{128, 1, 0, 32, 64};
    expect(pf::budget_rows(small, 0) == 32, "budget: a chunk under the quantum is the floor and the cap (32 rows)");
    bool protect = true;
    for (int dec = 0; dec <= 4000; dec += 7) {
      const int rows = pf::budget_rows(policy(2048), dec);
      protect &= rows >= 64 && rows <= 4096 && (rows + dec <= 2048 || rows == 64) && rows % 64 == 0;
    }
    expect(protect, "budget: for 0..4000 decode rows the call + the decode rows stay within the budget (or are the one-quantum floor), whole quanta");
  }

  // ---- the defect: the time budget under a call's fixed cost ---------------------------------------------------------
  {
    const std::vector<size_t> four(4, 32000);
    const Run solo = simulate(policy(0), 0, {32000});
    const Run old = simulate(policy(0), 2, four, 1);
    const Run t1k = simulate(policy(1024), 2, four);
    const Run t2k = simulate(policy(2048), 2, four);
    std::printf("  solo 32K %.0f tok/s | 4 x 32K beside 2 decoders: old rule %.0f (rows/call %d) | 1024: %.0f (%d) | 2048: %.0f (%d)\n", rate(solo),
                rate(old), old.max_rows, rate(t1k), t1k.max_rows, rate(t2k), t2k.max_rows);
    expect(rate(solo) > 4500 && rate(solo) < 5000, "cost model: one 32K prompt alone reads about 4.8K tokens/s");
    expect(old.max_rows == 64 && old.min_rows == 64, "old rule: a 100 ms stall budget under the 150 ms fixed cost reads 64 rows per call");
    expect(rate(old) < 450, "old rule: 4 x 32K beside 2 decoders reads under 450 tokens/s (the W2 / W3 finding)");
    expect(rate(t1k) > 5 * rate(old), "1024 budget: more than 5x the old rule's rate beside the same decoders");
    expect(rate(t2k) > rate(t1k) && rate(t2k) > 3000, "2048 budget: faster again, over 3K tokens/s");
    expect(t1k.calls < old.calls / 10, "1024 budget: a tenth of the calls");
    expect(t1k.decode_steps == t1k.calls && old.decode_steps == old.calls, "decode rows protected: every call is followed by the decode step");
  }

  // ---- fairness: one at a time, or in turn ---------------------------------------------------------------------------------
  {
    const std::vector<size_t> four(4, 32000);
    const Run one = simulate(policy(1024, 1), 2, four);
    const Run turn = simulate(policy(1024, 4), 2, four);
    std::printf("  K=1 first tokens (s):");
    for (const auto &x : one.p) std::printf(" %.1f", x.first_token_ms / 1e3);
    std::printf(" | K=4:");
    for (const auto &x : turn.p) std::printf(" %.1f", x.first_token_ms / 1e3);
    std::printf("\n");
    bool serial = true;
    for (size_t i = 1; i < one.p.size(); ++i) serial &= one.p[i].first_token_ms > one.p[i - 1].first_token_ms + 5000;
    expect(serial, "K=1: the prompts finish one after another (first tokens 5+ s apart, as measured)");
    expect(one.order.front() == 0 && one.order[1] == 0, "K=1: the same prompt's calls run back to back");
    // in turn: calls rotate 0,1,2,3,0,1,2,3
    bool rotate = turn.order.size() >= 8;
    for (size_t i = 0; i < 8 && rotate; ++i) rotate &= turn.order[i] == static_cast<int>(i % 4);
    expect(rotate, "K=4: the four prompts take the calls in turn");
    const double spread_in_turn = turn.p[3].first_token_ms - turn.p[0].first_token_ms, spread_one = one.p[3].first_token_ms - one.p[0].first_token_ms;
    expect(spread_in_turn < spread_one / 4, "K=4: the first tokens come within a quarter of the serial spread");
    expect(turn.p[0].first_token_ms > one.p[0].first_token_ms, "K=4: the first prompt's first token comes later than serial (the honest cost)");
    expect(std::abs(rate(turn) - rate(one)) < rate(one) * 0.01, "K=4: the aggregate rate is the same (same calls, same costs)");
    expect(turn.max_rows == one.max_rows && turn.calls == one.calls, "K=4: the same calls, only in another order");

    // K=2 with two long prompts and a short one: the short one (fewest left) is always in flight
    const Run mix = simulate(policy(1024, 2), 2, {32000, 32000, 3000});
    expect(mix.p[2].first_token_ms < mix.p[0].first_token_ms / 3, "K=2: a 3K prompt behind two 32K prompts gets its first token in under a third of their time");
    const Run mix1 = simulate(policy(1024, 1), 2, {32000, 32000, 3000});
    expect(mix1.p[2].first_token_ms < mix1.p[0].first_token_ms / 3, "K=1: the shortest-first rule serves it early too");

    // K=2: the in-flight pair are the two shortest; a third (longest) waits until one of them ends
    const Run pair = simulate(policy(1024, 2), 2, {20000, 25000, 30000});
    bool third_waits = true;
    size_t first_other_end = 0;
    for (size_t i = 0; i < pair.order.size(); ++i)
      if (pair.order[i] == 2) {
        first_other_end = i;
        break;
      }
    int calls0 = 0, calls1 = 0;
    for (size_t i = 0; i < first_other_end; ++i) (pair.order[i] == 0 ? calls0 : calls1)++;
    third_waits = calls0 >= 18 && pair.p[0].first_token_ms < pair.p[2].first_token_ms;
    expect(third_waits, "K=2: the longest prompt takes no call until one of the two shorter ones is done");
  }

  // ---- a late short prompt, and the long-prompt threshold -------------------------------------------------------------
  {
    const Run late = simulate(policy(1024, 2), 2, {32000, 32000, 1500}, 0, 100, {0, 0, 20000});
    expect(late.p[2].first_token_ms > 0 && late.p[2].first_token_ms - 20000 < 2000, "a 1.5K prompt arriving 20 s into two 32K prefills is read within 2 s");
    const Run late1 = simulate(policy(1024, 1), 2, {32000, 32000, 1500}, 0, 100, {0, 0, 20000});
    expect(late1.p[2].first_token_ms - 20000 < 2000, "K=1: the same (shortest first)");

    const pf::Policy lt = policy(2048, 1, 512);
    const pf::Waiter big{32000, 32000, 0, 0}, small{400, 400, 1, 0};
    expect(pf::rows_cap(lt, big, 20) == 512, "threshold 512: a 32K prompt's call is 512 rows");
    expect(pf::rows_cap(lt, small, 20) == 1984, "threshold 512: the small prompt's cap is the budget (1984)");
    expect(pf::rows_cap(policy(0, 1, 512), big, 20) == 512 && pf::rows_cap(policy(0, 1, 512), small, 20) == 4096, "threshold without a token budget: the cap alone");
    expect(pf::rows_cap(policy(2048, 1, 10), big, 20) == 64, "threshold under a quantum: never below one quantum");
    const Run capped = simulate(policy(2048, 1, 512), 2, {32000});
    expect(capped.max_rows == 512, "the simulated 32K prompt reads 512 rows per call");
  }

  // ---- small prompts that keep coming ----------------------------------------------------------------------------------
  {
    // a 450-token prompt and two of 100 tokens, then another of 100 each time one is read, for 60 s (they come as fast as they are read)
    std::vector<size_t> lens{450, 100, 100};
    std::vector<double> at{0, 0, 0};
    for (double t = 1; t < 60000; t += kFixedMs + 100 * kRowMs + kStepMs) lens.push_back(100), at.push_back(t);
    const Run r = simulate(policy(0), 2, lens, 0, 100, at);
    expect(r.p[0].first_token_ms < 1000, "small prompts: one of 450 tokens is not passed by the shorter ones that come after it (first token after " +
                                             std::to_string(static_cast<int>(r.p[0].first_token_ms)) + " ms of a 60 s stream)");
    double worst = 0;
    for (size_t i = 1; i < lens.size(); ++i) worst = std::max(worst, r.p[i].first_token_ms - at[i]);
    expect(worst < 1000, "small prompts: none of the stream waits a second (" + std::to_string(static_cast<int>(worst)) + " ms at most)");
    const pf::Waiter small_late{90, 90, 9, 0}, small_early{512, 512, 3, 0}, over{513, 513, 1, 0}, tail{20000, 300, 2, 0};
    expect(pf::plan(policy(0), 10, {over, small_late, small_early}).index == 2, "small prompts: by admission, and before one of 513 tokens that came first");
    expect(pf::plan(policy(0), 10, {small_late, small_early, tail}).index == 2, "small prompts: the last 300 tokens of a long prompt are one, at the long prompt's own admission");
  }

  // ---- a long prompt among small ones that do not stop ---------------------------------------------------------------------
  {
    // 100-token prompts for 60 s, as fast as they are read; the long prompts are there from the start
    const double small_ms = kFixedMs + 100 * kRowMs, long_ms = kFixedMs + 4096 * kRowMs;
    const auto stream = [&](std::vector<size_t> lens, double every, std::vector<double> &at) {
      const size_t longs = lens.size();
      at.assign(longs, 0);
      for (int i = 0; i < 3; ++i) lens.push_back(100), at.push_back(0);
      for (double t = 1; t < 60000; t += every) lens.push_back(100), at.push_back(t);
      return simulate(policy(0), 0, lens, 0, 100, at);
    };
    // five calls, each after at most the wait and one small call
    const double bound = 5 * (pf::kLongWaitMs + small_ms + long_ms);
    std::vector<double> at;
    const Run one = stream({20000}, small_ms, at);
    expect(one.p[0].first_token_ms < bound, "among small prompts: a 20K one is read within " + std::to_string(static_cast<int>(bound)) + " ms (first token after " +
                                                std::to_string(static_cast<int>(one.p[0].first_token_ms)) + " ms of a 60 s stream)");
    const Run two = stream({24000, 20000}, small_ms, at);
    expect(two.p[1].first_token_ms < two.p[0].first_token_ms && two.p[0].first_token_ms < 2 * bound,
           "among small prompts: of two long ones the shorter ends first, both within twice that (" + std::to_string(static_cast<int>(two.p[1].first_token_ms)) + " and " +
               std::to_string(static_cast<int>(two.p[0].first_token_ms)) + " ms)");
    bool in_a_row = false;
    for (size_t i = 1; i < 100; ++i) in_a_row |= two.order[i] < 2 && two.order[i - 1] < 2;
    expect(!in_a_row, "among small prompts: never two long calls in a row while small ones wait");
    // small prompts with room between them: a long one's calls are in their way, one at a time
    const Run slow = stream({20000}, 600, at);
    double worst = 0;
    for (size_t i = 1; i < at.size(); ++i) worst = std::max(worst, slow.p[i].first_token_ms - at[i]);
    expect(worst < long_ms + 3 * small_ms, "among small prompts: none waits for more than one long call (" + std::to_string(static_cast<int>(worst)) + " ms at most)");

    const double due = pf::kLongWaitMs;
    const pf::Waiter small{100, 100, 9, 0, 5000}, waited{20000, 20000, 1, 0, due}, not_yet{20000, 20000, 1, 0, due - 1}, shorter_due{9000, 9000, 2, 0, due},
        longer_due{30000, 30000, 0, 0, 2 * due}, fresh{800, 800, 3, 0, 0};
    expect(pf::pick(policy(0), {small, not_yet}) == 0 && pf::pick(policy(0), {small, waited}) == 1, "long wait: the long prompt takes the call once it has waited it");
    expect(pf::pick(policy(0), {small, waited}, true) == 0, "long wait: after a long call the small one comes first");
    expect(pf::pick(policy(0), {longer_due, small, shorter_due, fresh}) == 2, "long wait: of the overdue ones the fewest tokens left");
    expect(pf::pick(policy(0), {fresh, waited}) == 0, "long wait: long prompts alone keep their order");
    expect(pf::pick(policy(0, 2), {small, {100, 100, 8, 1, 0}, waited}) == 2, "long wait: with two in flight the overdue one gets a call from outside them");
  }

  // ---- the plan's edges -----------------------------------------------------------------------------------------------
  {
    expect(pf::plan(policy(1024), 10, {}).index == -1, "plan: no waiting prompt, no call");
    const pf::Call tail = pf::plan(policy(1024), 10, {{500, 100, 0, 0}});
    expect(tail.index == 0 && tail.rows == 100, "plan: a prompt's last 100 tokens are one call of 100 rows (not rounded up)");
    const pf::Call tie = pf::plan(policy(1024, 1), 10, {{900, 900, 5, 0}, {900, 900, 3, 0}});
    expect(tie.index == 1, "plan: equal tokens left, the earlier admitted first");
    const pf::Call shorter = pf::plan(policy(1024, 1), 10, {{9000, 9000, 1, 0}, {900, 900, 3, 0}});
    expect(shorter.index == 1, "plan: K=1 takes the fewest tokens left whatever the admission order");
    const pf::Call rr = pf::plan(policy(1024, 2), 10, {{9000, 9000, 1, 4}, {900, 900, 3, 7}});
    expect(rr.index == 0, "plan: K=2 takes the one served longest ago (stamp 4 against 7), though it has more tokens left");
    const pf::Call out = pf::plan(policy(1024, 2), 10, {{9000, 9000, 1, 0}, {900, 900, 3, 9}, {800, 800, 4, 8}});
    expect(out.index == 2, "plan: the in-flight pair are the two shortest: the 9K prompt (never served) is not one of them");
  }

  // ---- the decode gap (--max-decode-gap-ms): W5's 4 x 32K beside 2 decoders, refit to the card measurements ------------------------
  // W5 (c7 build, QFN TP2, 4 x ~32K prompts beside 2 decoders) measured, per token budget, a loop of one call + one decode step:
  // 512 -> 3,358 tok/s, 1024 -> 4,468, 2048 -> 5,302; the decoders at 7.8 / 5.1 / 3.1 chunks/s against 42-46 idle. Those three
  // loops fit one call cost of 40 ms + 0.156 ms per row (448 rows 110 ms, 960 rows 190 ms, 1,984 rows 350 ms) and a decode step
  // of 22 ms, and the old time budget's 3,269 tok/s (W4: 100 ms stall = 384-row calls) agrees. The PS constants above (150 ms +
  // 0.17) were inferred before that data. A call split into parts by layers repeats no fixed cost: it takes the call's time
  // plus one decode step per part.
  {
    constexpr double a = 40, b = 0.156, step = 22, idle_steps = 1000.0 / step;
    constexpr int layers = 40, chunk = 4096;
    const double total = 127300;  // 4 x ~32K prompt tokens (W5: 127.2-127.4K)
    struct Res {
      double tok_s = 0, steps_s = 0, share = 0, worst_gap_ms = 0, wall_s = 0;
      int parts = 0;
    };
    // token budget: loop = call of `rows` + one decode step
    auto budget = [&](int tokens) {
      const int rows = pf::budget_rows(policy(tokens), 20);
      const double loops = std::ceil(total / rows), wall = loops * (a + b * rows + step);
      return Res{total / wall * 1e3, loops / wall * 1e3, loops / wall * 1e3 / idle_steps, a + b * rows + step, wall / 1e3, 1};
    };
    // decode gap G: whole chunks, parts of (G - step), `sync` ms per part of host sync on top (unmeasured: swept)
    auto gap = [&](double G, double sync = 0) {
      const double call = a + b * chunk, part = pf::part_ms(G, step);
      const int p = pf::parts(call, part, layers);
      const double loops = total / chunk, loop = call + p * (step + sync);
      return Res{total / (loops * loop) * 1e3, p / loop * 1e3, p / loop * 1e3 / idle_steps, call / p + step + sync, loops * loop / 1e3, p};
    };
    const Res w512 = budget(512), w1k = budget(1024), w2k = budget(2048);
    std::printf("  refit vs W5: 512 %.0f tok/s (measured 3,358), 1024 %.0f (4,468), 2048 %.0f (5,302); decoders %.1f / %.1f / %.1f steps/s (7.8 / 5.1 / 3.1)\n",
                w512.tok_s, w1k.tok_s, w2k.tok_s, w512.steps_s, w1k.steps_s, w2k.steps_s);
    expect(std::abs(w512.tok_s / 3358 - 1) < 0.03 && std::abs(w1k.tok_s / 4468 - 1) < 0.03 && std::abs(w2k.tok_s / 5302 - 1) < 0.03,
           "W5 refit: the cost model (40 ms + 0.156 ms/row, step 22 ms) reproduces the three measured prefill rates within 3 %");
    expect(std::abs(w512.steps_s / 7.8 - 1) < 0.12 && std::abs(w1k.steps_s / 5.1 - 1) < 0.12 && std::abs(w2k.steps_s / 3.1 - 1) < 0.15,
           "W5 refit: and the decoders' measured step rates within 12-15 %");
    expect(w1k.share < 0.12 && w2k.share < 0.07, "W5 refit: the budgets leave the decoders 11 % (1024) and 6 % (2048) of their idle rate, as measured");
    const Res g40 = gap(40), g50 = gap(50), g60 = gap(60), g100 = gap(100), g200 = gap(200);
    const Res g50s = gap(50, 2);
    std::printf("  gap 40: %.0f tok/s, decoders %.1f/s = %.0f %% of idle, %d parts, worst gap %.0f ms\n"
                "  gap 50: %.0f tok/s, decoders %.1f/s = %.0f %% of idle, %d parts, worst gap %.0f ms, 4 x 32K done in %.1f s (1024 budget %.1f s); with 2 ms host sync a part: %.0f tok/s, %.0f %%\n"
                "  gap 60: %.0f tok/s, %.0f %% | gap 100: %.0f tok/s, %.0f %% | gap 200: %.0f tok/s, %.0f %%\n",
                g40.tok_s, g40.steps_s, g40.share * 100, g40.parts, g40.worst_gap_ms, g50.tok_s, g50.steps_s, g50.share * 100, g50.parts, g50.worst_gap_ms,
                g50.wall_s, w1k.wall_s, g50s.tok_s, g50s.share * 100, g60.tok_s, g60.share * 100, g100.tok_s, g100.share * 100, g200.tok_s, g200.share * 100);
    expect(g50.tok_s >= 3269 && g50.share >= 0.40 && g50.share <= 0.50, "gap 50: prefill at or over the old budget-0 rate (3,269 tok/s) and the decoders at 40-50 % of their idle rate");
    expect(g50.tok_s > w512.tok_s * 0.95 && g50.share > 2.0 * w512.share, "gap 50: the prefill rate of the 512 budget (3,358) with over 2x its decode share: the gap does not repay the fixed cost");
    expect(g50.worst_gap_ms <= 52 && w1k.worst_gap_ms > 4 * g50.worst_gap_ms, "gap 50: the decoders' worst pause is about 50 ms (the 1024 budget: over 200 ms)");
    expect(g50s.tok_s > 3100 && g50s.share > 0.40, "gap 50 with 2 ms of host sync per part: still over 3.1K tok/s and 40 %");
    expect(pf::kQwen38DefaultGapMs == 40, "qwen38 one / two cards default to a gap of 40 ms (serve.cpp reads this constant; four cards default to 0 and take it with --max-decode-gap-ms 40)");
    expect(pf::part_ms(pf::kQwen38DefaultGapMs, 21.3) > 18.6 && pf::part_ms(pf::kQwen38DefaultGapMs, 21.3) < 18.8,
           "four cards' measured decode step (21.3 ms) with --max-decode-gap-ms 40 gives parts of about 18.7 ms, against the 90 ms of the default");
    expect(g40.share >= 0.50 && g40.worst_gap_ms <= 42 && g40.tok_s > 2500, "gap 40 (the default): the decoders at over half their idle rate in the model (44 % measured), worst pause about 40 ms");
    expect(g40.share > g50.share && g50.share > g60.share && g60.share > g100.share && g100.share > g200.share, "the share of decode rises as the gap tightens");
    expect(g40.tok_s < g50.tok_s && g50.tok_s < g60.tok_s && g60.tok_s < g100.tok_s && g100.tok_s < g200.tok_s, "the prefill rate rises as the gap loosens");
    expect(g200.tok_s > 5000 && g200.share < 0.13, "gap 200 sits on the old budgets' point (5.3K tok/s, 11 % like the 1024 budget)");
    expect(pf::parts(a + b * chunk, 0, layers) == 1, "no part length (gap off): one part");
    expect(pf::part_ms(50, 22) == 28 && pf::part_ms(20, 22) == 6 && pf::part_ms(50, 22, 10) == 28, "part_ms: the gap less the step, never under the floor");
    expect(pf::parts(679, 28, 40) == 25 && pf::parts(679, 28, 10) == 10 && pf::parts(10, 28, 40) == 1 && pf::parts(679, 28, 1) == 1, "parts: ceil(call / part), at most one per layer, never under one");
    // the same prompts, K = 1: first tokens, 4 x 32K one after another under the gap
    const double per_prompt = 32000.0 / g50.tok_s;
    expect(g50.wall_s > w1k.wall_s && g50.wall_s < w512.wall_s * 1.05, "gap 50: the burst takes longer than at the 1024 budget (the cost) and not longer than at the 512 budget");
    expect(per_prompt > 8 && per_prompt < 11, "gap 50: each 32K prompt about 9.6 s (the 1024 budget: 7.1 s)");
  }

  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures ? 1 : 0;
}
