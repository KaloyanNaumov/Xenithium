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
// The cost model's constants are the R&D engine's measured shape (PF / W3, 2026-12-12): a prefill call costs about 150 ms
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
  const int dec_rows = decoders * kDraftRows;
  for (;;) {
    std::vector<pf::Waiter> w;
    std::vector<size_t> at;
    for (size_t i = 0; i < r.p.size(); ++i)
      if (r.p[i].left > 0 && (arrive.empty() || arrive[i] <= r.wall_ms)) {
        w.push_back({r.p[i].len, r.p[i].left, admit[i], served[i]});
        at.push_back(i);
      }
    if (w.empty()) {
      bool any = false;
      for (const auto &x : r.p) any |= x.left > 0;
      if (!any) break;
      r.wall_ms += 1;  // nothing has arrived yet
      continue;
    }
    pf::Call c = pf::plan(pol, decoders > 0 ? dec_rows : 0, w);
    if (rule == 1 && decoders > 0) {
      const int q = pol.quantum;
      const int by_time = static_cast<int>((stall_ms - kFixedMs) / kRowMs) / q * q;
      c.rows = static_cast<int>(std::min<size_t>(w[static_cast<size_t>(c.index)].left, static_cast<size_t>(std::max(q, std::min(by_time, pol.chunk)))));
    } else if (decoders == 0) {
      c.rows = static_cast<int>(std::min<size_t>(w[static_cast<size_t>(c.index)].left, static_cast<size_t>(pol.chunk)));
    }
    const size_t k = at[static_cast<size_t>(c.index)];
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

  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures ? 1 : 0;
}
