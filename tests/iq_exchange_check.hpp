// Xenithium · a random live-exchange run on a loaded IqExpertStore, for test_iq_store_host, test_iq_store_ds_host (host
// mode) and test_iq_store (cards). One exchange in slot m: spare_take -> write the entering expert's card blobs ->
// relocate in -> relocate out -> spare_put the old blobs. A quarter of the steps hold two exchanges of one slot in flight, so that a
// slot can take a spare of a larger size. After each exchange: the blob at card_blob equals gather (read back with
// `read`), hot_bytes and the free blob count are as before. Each 100 exchanges: all hot blobs are distinct, the hot
// counts are as at the start. A second thread calls gather and prefetch all the time. The entering experts come from
// the first `slots` slots that have hot experts (the one with the largest stride first) and expert ids below `ids`,
// so that the run reads a bounded part of the GGUF.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"

namespace xchg {

struct Result {
  int exchanges = 0, doubles = 0, blob_bad = 0, bytes_bad = 0, free_bad = 0, distinct_bad = 0, count_bad = 0, take_fail = 0;
  int mixed = 0;          // exchanges whose blob is larger than the slot's stride
  int guard_bad = 0;      // spare_put misuse that did not throw
  long bg_calls = 0;      // gather + prefetch calls of the second thread
  int bg_bad = 0;         // gathers that differ between two calls, failed prefetches
  std::vector<int> slots; // the slots used
};

// write(m, e, to): puts the card blobs of (m, e) at to[c]. read(m, e, c, dst): copies card_blob(m, e, c) to host dst.
template <class Write, class Read>
Result run(xenithium::arch::common::IqExpertStore &st, int L, int E, int n, uint64_t seed, int nslots, int ids, Write write, Read read) {
  Result r;
  const int C = st.cards();
  // slots: those with at least one hot expert; the largest stride first, then by m
  size_t big = 0;
  int big_m = -1;
  for (int m = 0; m < L; ++m)
    if (st.hot_count(m) > 0 && st.layout(m).stride > big) big = st.layout(m).stride, big_m = m;
  if (big_m < 0) throw std::runtime_error("exchange run: no hot expert");
  r.slots.push_back(big_m);
  for (int m = 0; m < L && static_cast<int>(r.slots.size()) < nslots; ++m)
    if (m != big_m && st.hot_count(m) > 0) r.slots.push_back(m);
  ids = std::min(ids, E);

  const int64_t hb0 = st.hot_bytes(0);
  const int free0 = st.spares_free();
  std::vector<int> hc0(static_cast<size_t>(L));
  for (int m = 0; m < L; ++m) hc0[static_cast<size_t>(m)] = st.hot_count(m);
  size_t maxs = 0;
  for (int m = 0; m < L; ++m) maxs = std::max(maxs, st.layout(m).stride);
  std::vector<uint8_t> got(maxs), want(maxs);

  std::atomic<bool> stop{false};
  std::atomic<long> bg_calls{0};
  std::atomic<int> bg_bad{0};
  std::thread bg([&] {
    std::mt19937_64 g(seed ^ 0x9E3779B97F4A7C15ull);
    std::vector<uint8_t> a(maxs), b(maxs);
    while (!stop.load()) {
      const int m = r.slots[g() % r.slots.size()], e = static_cast<int>(g() % static_cast<uint64_t>(ids)), c = static_cast<int>(g() % C);
      if (!st.prefetch(m, e)) bg_bad.fetch_add(1);
      st.gather(m, e, c, a.data());
      st.gather(m, e, c, b.data());
      if (std::memcmp(a.data(), b.data(), st.layout(m).stride) != 0) bg_bad.fetch_add(1);
      bg_calls.fetch_add(3);
    }
  });

  std::mt19937_64 rng(seed);
  try {
    // misuse is refused: a hot blob, a foreign pointer, a double put
    {
      int m = r.slots[0], e = 0;  // the slot with the smallest stride: a second take can use a larger size
      for (int q : r.slots)
        if (st.layout(q).stride < st.layout(m).stride) m = q;
      while (!st.hot(m, e)) ++e;
      std::vector<uint8_t *> p(static_cast<size_t>(C));
      for (int c = 0; c < C; ++c) p[static_cast<size_t>(c)] = const_cast<uint8_t *>(st.card_blob(m, e, c));
      auto throws = [&](uint8_t *const *b) {
        try {
          st.spare_put(m, b);
        } catch (const std::runtime_error &) {
          return true;
        }
        return false;
      };
      if (!throws(p.data())) ++r.guard_bad;
      std::vector<uint8_t *> q(p);
      q[0] += 64;  // not a blob start
      if (!throws(q.data())) ++r.guard_bad;
      std::vector<uint8_t *> t(static_cast<size_t>(C));
      if (st.spare_take(m, t.data())) {
        st.spare_put(m, t.data());
        if (!throws(t.data())) ++r.guard_bad;  // free already
      }
      if (C > 1 && st.spare_take(m, t.data())) {  // different indexes on the cards
        std::vector<uint8_t *> u(static_cast<size_t>(C));
        if (st.spare_take(m, u.data())) {
          std::vector<uint8_t *> mix(t);
          mix[1] = u[1];
          if (!throws(mix.data())) ++r.guard_bad;
          st.spare_put(m, u.data());
        }
        st.spare_put(m, t.data());
      }
      if (st.spares_free() != free0) ++r.guard_bad;
    }

    while (r.exchanges < n) {
      const int m = r.slots[rng() % r.slots.size()];
      const int k = (rng() % 4 == 0 && n - r.exchanges >= 2) ? 2 : 1;
      std::vector<int> hot_e, cold_e;
      for (int e = 0; e < E; ++e)
        if (st.hot(m, e)) hot_e.push_back(e);
      for (int e = 0; e < ids; ++e)
        if (!st.hot(m, e)) cold_e.push_back(e);
      if (static_cast<int>(hot_e.size()) < k || static_cast<int>(cold_e.size()) < k) continue;
      std::shuffle(hot_e.begin(), hot_e.end(), rng);
      std::shuffle(cold_e.begin(), cold_e.end(), rng);
      std::vector<std::vector<uint8_t *>> to(static_cast<size_t>(k), std::vector<uint8_t *>(static_cast<size_t>(C)));
      int took = 0, mixed = 0;
      for (; took < k; ++took) {
        if (st.spares_free(static_cast<int64_t>(st.layout(m).stride)) == 0) ++mixed;  // a larger size must serve
        if (!st.spare_take(m, to[static_cast<size_t>(took)].data())) break;
      }
      if (took < k) {  // give back what was taken; not an error when the spares are few
        ++r.take_fail;
        for (int i = 0; i < took; ++i) st.spare_put(m, to[static_cast<size_t>(i)].data());
        if (took == 0) throw std::runtime_error("exchange run: no spare blob at all");
        continue;
      }
      for (int i = 0; i < k; ++i) {
        const int ein = cold_e[static_cast<size_t>(i)], eout = hot_e[static_cast<size_t>(i)];
        write(m, ein, to[static_cast<size_t>(i)].data());
        st.relocate(m, ein, to[static_cast<size_t>(i)].data(), true);
        std::vector<uint8_t *> old(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) old[static_cast<size_t>(c)] = const_cast<uint8_t *>(st.card_blob(m, eout, c));
        st.relocate(m, eout, nullptr, false);
        st.spare_put(m, old.data());
        ++r.exchanges;
      }
      if (k == 2) ++r.doubles;
      r.mixed += mixed;
      const size_t S = st.layout(m).stride;
      for (int i = 0; i < k; ++i) {
        const int ein = cold_e[static_cast<size_t>(i)];
        bool bad = false;
        for (int c = 0; c < C; ++c) {
          if (st.card_blob(m, ein, c) != to[static_cast<size_t>(i)][static_cast<size_t>(c)]) bad = true;
          read(m, ein, c, got.data());
          st.gather(m, ein, c, want.data());
          if (std::memcmp(got.data(), want.data(), S) != 0) bad = true;
        }
        r.blob_bad += bad;
      }
      for (int c = 0; c < C; ++c)
        if (st.hot_bytes(c) != hb0) ++r.bytes_bad;
      if (st.spares_free() != free0) ++r.free_bad;
      if (r.exchanges % 100 < k) {  // each 100 exchanges: distinct blobs, constant hot counts, blob sizes
        for (int c = 0; c < C; ++c) {
          std::set<const uint8_t *> seen;
          int hot = 0;
          for (int mm = 0; mm < L; ++mm)
            for (int e = 0; e < E; ++e)
              if (st.hot(mm, e)) {
                ++hot;
                seen.insert(st.card_blob(mm, e, c));
              }
          if (static_cast<int>(seen.size()) != hot || seen.count(nullptr)) ++r.distinct_bad;
        }
        for (int mm = 0; mm < L; ++mm)
          if (st.hot_count(mm) != hc0[static_cast<size_t>(mm)]) ++r.count_bad;
      }
    }
  } catch (...) {
    stop = true;
    bg.join();
    throw;
  }
  stop = true;
  bg.join();
  r.bg_calls = bg_calls.load();
  r.bg_bad = bg_bad.load();
  return r;
}

}  // namespace xchg
