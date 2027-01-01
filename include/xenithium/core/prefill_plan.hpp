// Prefill interleaving policy: which waiting prompt gets the next prefill call beside decoding streams, and how many
// rows it takes. Pure arithmetic (no model, no clock), so a host test drives it with a cost model.
//
// vLLM's chunked prefill mixes prompt chunks into decode steps under a per-step token budget. Xenithium runs a prefill
// call and a decode step one after the other in each loop, so the budget is the rows of one loop: the decoding rows
// (one per stream plus its drafts) are taken first and the prompt call gets what is left of the step's tokens.
//   --max-num-batched-tokens N       the loop's token budget (0 = off: the time budget --prefill-stall-ms sizes the call)
//   --max-num-partial-prefills K     how many prompts are in flight at once; their calls rotate (1 = the first in the
//                                    order below runs to its end)
//   --long-prefill-token-threshold T a prompt longer than T takes at most T rows per call (0 = off)
//   --max-decode-gap-ms G            (ours) the streams' longest gap between steps: whole-chunk calls in parts (0 = off)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xenithium::core::pfplan {

struct Policy {
  int step_tokens = 0;     // max-num-batched-tokens; 0 = off
  int max_partial = 1;     // max-num-partial-prefills (>= 1)
  int long_threshold = 0;  // long-prefill-token-threshold; 0 = off
  int chunk = 4096;        // the model's most rows per call
  int quantum = 64;        // calls beside decoding are a multiple of this, and never fewer unless the prompt ends sooner
};

struct Waiter {
  size_t prompt = 0;   // the prompt's length
  size_t left = 0;     // its tokens not yet read (> 0)
  uint64_t admit = 0;  // admission order (earlier = smaller)
  uint64_t served = 0; // the loop stamp of its last call (0 = none yet)
  double waited_ms = 0; // since its last call started, or since it was admitted when it had none
};

struct Call {
  int index = -1;  // into the waiters; -1 = none waiting
  int rows = 0;
};

// The rows a call may take beside `decode_rows` decoding rows: the loop's tokens less the decode rows, a whole number of
// quanta, between one quantum and the chunk. The decode rows are counted first, so many streams cannot squeeze prefill
// below one quantum and prefill cannot take the streams' step.
inline int budget_rows(const Policy &p, int decode_rows) {
  const int lo = std::min(std::max(1, p.quantum), std::max(1, p.chunk));
  const int64_t room = static_cast<int64_t>(p.step_tokens) - std::max(0, decode_rows);
  int64_t r = room / std::max(1, p.quantum) * std::max(1, p.quantum);
  return static_cast<int>(std::clamp<int64_t>(r, lo, std::max(1, p.chunk)));
}

// A prompt with at most this many tokens left is a small one: about one call, whatever its exact length.
inline constexpr size_t kSmallRows = 512;

// A prompt with more than kSmallRows left that has had no call for this long takes the next one from the small prompts (pick).
inline constexpr double kLongWaitMs = 2000;

// The ordering every pick uses. Small prompts first, among themselves as they were admitted: by length, a small prompt would be passed by
// every shorter one that comes after it, for as long as they come. Then the others: fewest tokens left, then earliest admitted, then
// position. How long the others wait behind small ones is bounded in pick, not here.
inline bool shorter(const Waiter &a, size_t ia, const Waiter &b, size_t ib) {
  const bool sa = a.left <= kSmallRows, sb = b.left <= kSmallRows;
  if (sa != sb) return sa;
  if (sa) return a.admit != b.admit ? a.admit < b.admit : ia < ib;
  if (a.left != b.left) return a.left < b.left;
  if (a.admit != b.admit) return a.admit < b.admit;
  return ia < ib;
}

// The waiter whose call runs next. The first `max_partial` waiters in the order above are the partial prefills in flight; the one served
// longest ago among them goes (ties: the first in the order). With max_partial 1 that is the first in the order.
//
// Where that would start with a small prompt, a long one (more than kSmallRows left) that has waited kLongWaitMs takes this call
// instead: the one with the fewest tokens left, in the first `max_partial` or not. Not twice in a row: `after_long` says the last
// call went to a long prompt, and then the small ones get theirs first. So under a stream of small prompts the calls alternate at
// worst, and a long prompt has a call about every kLongWaitMs. Among long prompts alone the order is unchanged.
inline int pick(const Policy &p, const std::vector<Waiter> &w, bool after_long = false) {
  if (w.empty()) return -1;
  std::vector<size_t> order(w.size());
  for (size_t i = 0; i < w.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return shorter(w[a], a, w[b], b); });
  if (!after_long && w[order[0]].left <= kSmallRows)  // a small one is waiting (they are first in the order)
    for (const size_t c : order)
      if (w[c].left > kSmallRows && w[c].waited_ms >= kLongWaitMs) return static_cast<int>(c);
  const size_t k = std::min(order.size(), static_cast<size_t>(std::max(1, p.max_partial)));
  size_t best = order[0];
  for (size_t j = 1; j < k; ++j) {
    const size_t c = order[j];
    if (w[c].served < w[best].served) best = c;
  }
  return static_cast<int>(best);
}

// The rows cap of a prompt's call beside decoding: the loop's budget (when on), and a long prompt's threshold.
inline int rows_cap(const Policy &p, const Waiter &w, int decode_rows) {
  int cap = std::max(1, p.chunk);
  if (p.step_tokens > 0) cap = std::min(cap, budget_rows(p, decode_rows));
  if (p.long_threshold > 0 && w.prompt > static_cast<size_t>(p.long_threshold)) cap = std::min(cap, std::max(p.long_threshold, std::min(p.quantum, p.chunk)));
  return cap;
}

// --max-decode-gap-ms G: while streams decode, the longest time between two of their steps is about G. A prompt call stays a
// whole chunk (its fixed cost is paid once) and runs in parts of whole layers, a decode step between the parts; a part is
// G less the decode step's time (at least `floor_ms`). Parts do not repeat the call's fixed cost (the layers run once each), so
// the gap is bought with the steps alone: a call of C ms in p parts takes C + p x step ms, the streams get p steps of it.
inline double part_ms(double gap_ms, double step_ms, double floor_ms = 6.0) { return std::max(floor_ms, gap_ms - step_ms); }

// The gap qwen38 takes on one and two cards (--max-decode-gap-ms -1): 40 ms, the decoders at about 44 % of their idle speed (W7 measured
// 36-40 % at 50 ms; the prompt's reading speed did not move at any gap).
inline constexpr double kQwen38DefaultGapMs = 40;

// The parts of a call predicted to take `call_ms`, of about `part` ms each, at most one per layer.
inline int parts(double call_ms, double part, int layers) {
  if (!(part > 0) || layers < 2) return 1;
  const double p = std::ceil(std::max(0.0, call_ms) / part);
  return static_cast<int>(std::clamp(p, 1.0, static_cast<double>(layers)));
}

// The next call beside `decode_rows` decoding rows.
inline Call plan(const Policy &p, int decode_rows, const std::vector<Waiter> &w, bool after_long = false) {
  Call c;
  c.index = pick(p, w, after_long);
  if (c.index < 0) return c;
  const Waiter &x = w[static_cast<size_t>(c.index)];
  c.rows = static_cast<int>(std::min<size_t>(x.left, static_cast<size_t>(rows_cap(p, x, decode_rows))));
  return c;
}

}  // namespace xenithium::core::pfplan
