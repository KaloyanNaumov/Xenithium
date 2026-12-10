// Xenithium · gate exchange-score: the expert exchange's scorer (arch/common/exchange_score.hpp). Host only, no card.
//   - the same counter sequence gives the same exchanges: inline (the exchange's sync mode) two times, and on the
//     scorer's thread; the scan runs on that thread, not on the caller's;
//   - a result of an older placement generation is re-based: an exchange that no longer holds is not returned, the
//     others are, and the policy gets it back (the next round chooses it again);
//   - an exchange published between a snapshot and its result changes neither the result nor the hit counts;
//   - a snapshot that waited over a placement change counts each step's reads against that step's placement, and
//     settle() brings every read into the statistics.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "xenithium/arch/common/exchange_score.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

using xenithium::arch::common::ExchangeScoreOptions;
using xenithium::arch::common::ExchangeScorer;
using Swap = ExchangeScorer::Swap;

constexpr int M = 3, E = 8;  // experts 0-3 of each slot start hot

std::vector<uint8_t> start_hot() {
  std::vector<uint8_t> hot(static_cast<size_t>(M) * E, 0);
  for (int m = 0; m < M; ++m)
    for (int e = 0; e < 4; ++e) hot[static_cast<size_t>(m) * E + e] = 1;
  return hot;
}

ExchangeScoreOptions options(bool async, int limit = 2) {
  ExchangeScoreOptions o;
  o.limit = limit, o.half_life = 8, o.async = async;
  return o;
}

void snapshot(ExchangeScorer &s, const std::vector<uint32_t> &counters) { std::memcpy(s.begin_snapshot(), counters.data(), counters.size() * 4); }

bool wait_take(ExchangeScorer &s, std::vector<Swap> &out) {
  for (int i = 0; i < 200000; ++i) {
    if (s.take(out)) return true;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return false;
}

bool same(const Swap &a, const Swap &b) { return a.m == b.m && a.in == b.in && a.out == b.out && a.gain == b.gain; }

// Slot 0: cold 6 is read more than the weakest hot expert, 3. 26 reads, 16 of hot experts.
void reads_x(std::vector<uint32_t> &c) { c[0] += 5, c[1] += 5, c[2] += 5, c[3] += 1, c[6] += 10; }
// Slot 1: cold 7 is read more than the weakest hot expert, 0. 19 reads, 13 of hot experts.
void reads_y(std::vector<uint32_t> &c) { c[E + 0] += 1, c[E + 1] += 4, c[E + 2] += 4, c[E + 3] += 4, c[E + 7] += 6; }

struct Run {
  std::vector<Swap> swaps;
  ExchangeScorer::Stats stats;
  std::thread::id thread;
};

// 60 steps of reads that drift over the experts. Each result is accepted at its boundary and published at the next.
Run drift(bool async, int limit) {
  ExchangeScorer s(M, E, start_hot(), nullptr, options(async, limit));
  std::vector<uint32_t> c(static_cast<size_t>(M) * E, 0);
  std::vector<Swap> got, flight;
  Run r;
  uint32_t x = 12345;
  for (int t = 0; t < 60; ++t) {
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < 3; ++k) {
        x = x * 1664525u + 1013904223u;
        c[static_cast<size_t>(m) * E + ((x >> 24) % 5 + static_cast<uint32_t>(t / 20 + m)) % E] += 1;
      }
    snapshot(s, c);
    for (const Swap &w : flight) s.published(w);
    flight.clear();
    s.submit();
    CHECK(wait_take(s, got), "a result for step %d", t);
    for (const Swap &w : got) s.accept(w), flight.push_back(w), r.swaps.push_back(w);
  }
  r.stats = s.stats(), r.thread = s.scored_on();
  return r;
}

// Exchange X (slot 0: 6 in, 3 out) is in flight at the second snapshot. order 0: published after the result is taken;
// 1: between the snapshot and submit (the engine's finish stage); 2: between submit and the result (the next boundary).
Run publish(int order) {
  ExchangeScorer s(M, E, start_hot(), nullptr, options(true));
  std::vector<uint32_t> c(static_cast<size_t>(M) * E, 0);
  std::vector<Swap> got;
  reads_x(c);
  snapshot(s, c);
  s.submit();
  CHECK(wait_take(s, got) && got.size() == 1 && got[0].m == 0 && got[0].in == 6 && got[0].out == 3, "X chosen");
  const Swap x = got.empty() ? Swap{} : got[0];
  s.accept(x);
  c[6] += 5, c[3] += 2;  // 3 is still in the tables, 6 is not yet
  reads_y(c);
  snapshot(s, c);
  if (order == 1) s.published(x);
  s.submit();
  if (order == 2) s.published(x);
  Run r;
  CHECK(wait_take(s, r.swaps), "a result (order %d)", order);
  if (order == 0) s.published(x);
  r.stats = s.stats(), r.thread = s.scored_on();
  return r;
}

}  // namespace

int main() {
  {
    const Run a = drift(false, 2), b = drift(false, 2), t = drift(true, 2);
    CHECK(a.swaps.size() >= 3, "the drift gives exchanges, got %zu", a.swaps.size());
    bool eq = a.swaps.size() == b.swaps.size() && a.swaps.size() == t.swaps.size();
    for (size_t i = 0; eq && i < a.swaps.size(); ++i) eq = same(a.swaps[i], b.swaps[i]) && same(a.swaps[i], t.swaps[i]);
    CHECK(eq, "the same counters give the same exchanges: inline, inline again, and on the scorer's thread");
    CHECK(a.stats.picks == 60u * M * 3 && a.stats.hot_picks == t.stats.hot_picks && a.stats.steps == 60 && t.stats.steps == 60, "the same counts");
    CHECK(a.thread == std::this_thread::get_id(), "sync mode scores on the caller's thread");
    CHECK(t.thread != std::this_thread::get_id() && t.thread != std::thread::id(), "the scan runs on the scorer's thread");
    const Run n = drift(true, 0);
    CHECK(n.swaps.empty() && n.stats.picks == a.stats.picks && n.stats.steps == 60, "limit 0 counts and chooses nothing");
  }
  {  // a result of an older generation
    ExchangeScorer s(M, E, start_hot(), nullptr, options(false));
    std::vector<uint32_t> c(static_cast<size_t>(M) * E, 0);
    std::vector<Swap> got;
    reads_x(c), reads_y(c);
    snapshot(s, c);
    s.submit();
    const uint64_t g = s.generation();
    const Swap other{0, 5, 3, 0};  // expert 3 leaves by another exchange before the result is taken
    s.accept(other);
    CHECK(s.generation() != g, "accept is a new generation");
    CHECK(s.take(got) && got.size() == 1 && got[0].m == 1 && got[0].in == 7 && got[0].out == 0, "only the exchange that still holds is returned");
    CHECK(s.stats().rebased == 1 && s.stats().stale == 1, "one result re-based, one exchange dropped");
    CHECK(!s.target(0, 6) && !s.target(0, 3) && s.target(0, 5), "the target is the one of the accepted exchange");
    for (const Swap &w : got) s.accept(w);
    s.dropped(other);
    CHECK(s.target(0, 3) && !s.target(0, 5), "dropped: the target as before");
    snapshot(s, c);
    s.submit();
    CHECK(s.take(got) && got.size() == 1 && got[0].m == 0 && got[0].in == 6 && got[0].out == 3, "the policy got the stale exchange back: chosen again");
    CHECK(s.stats().rebased == 1, "a result of the current generation is not re-based");
  }
  {  // a publish between the snapshot and the result
    const Run ref = publish(0);
    CHECK(ref.swaps.size() == 1 && ref.swaps[0].m == 1 && ref.swaps[0].in == 7, "Y chosen");
    CHECK(ref.stats.picks == 52 && ref.stats.hot_picks == 31, "reference counts, got %llu of %llu", static_cast<unsigned long long>(ref.stats.hot_picks),
          static_cast<unsigned long long>(ref.stats.picks));
    for (int order = 1; order <= 2; ++order) {
      const Run r = publish(order);
      CHECK(r.swaps.size() == ref.swaps.size() && (r.swaps.empty() || same(r.swaps[0], ref.swaps[0])), "order %d: the same result", order);
      CHECK(r.stats.picks == 52 && r.stats.hot_picks == 31, "order %d: the reads count against the placement of their step, got %llu hot", order,
            static_cast<unsigned long long>(r.stats.hot_picks));
      CHECK(r.stats.stale == 0 && r.stats.rebased == (order == 2 ? 1 : 0), "order %d: re-based %lld", order, static_cast<long long>(r.stats.rebased));
    }
  }
  {  // a snapshot that waits over a publish, then settle
    ExchangeScorer s(M, E, start_hot(), nullptr, options(true));
    std::vector<uint32_t> c(static_cast<size_t>(M) * E, 0);
    std::vector<Swap> got;
    reads_x(c);  // 26 reads, 16 hot
    snapshot(s, c);
    s.submit();
    CHECK(wait_take(s, got) && got.size() == 1, "X chosen");
    const Swap x = got.empty() ? Swap{} : got[0];
    s.accept(x);
    c[0] += 1;  // 1 read, hot
    snapshot(s, c);
    s.submit();  // this result is not taken: the next snapshots wait
    c[3] += 4, c[6] += 1;  // before the publish: 3 hot, 6 cold
    snapshot(s, c);
    s.published(x);
    s.submit();
    CHECK(s.stats().late == 1, "the snapshot waits");
    c[3] += 2, c[6] += 5;  // after it: 3 cold, 6 hot
    snapshot(s, c);
    s.settle(10000);
    const auto &st = s.stats();
    CHECK(st.steps == 4 && st.jobs == 3, "settle: %lld steps in %lld jobs", static_cast<long long>(st.steps), static_cast<long long>(st.jobs));
    CHECK(st.picks == 39 && st.hot_picks == 26, "each step's reads against its placement: %llu of %llu hot", static_cast<unsigned long long>(st.hot_picks),
          static_cast<unsigned long long>(st.picks));
    CHECK(!s.take(got), "nothing is left with the scorer");
  }
  std::printf("%s: %d check(s), %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
