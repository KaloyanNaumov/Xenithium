// Host-only gate: the extensible KV pool the vLLM way, without a card (cell XK5).
//   sizing at util 1.0 on a TP2 card: pool = budget - (weights + scratch + graphs + PLE cache) - reserve, whatever KV lending is
//     doing (lending is not an input of the sizing: it lends the pool's idle pages, it does not hold the pool smaller); the
//     experts-first case (nothing free after the capture) reads "below the least";
//   the resize plan: grow within what the cards hold, shrink only over free blocks, partial, clamp, fit;
//   the pieces a shrink moves: KvPages::shrink over held / shared pages, VmmRegion::release over whole chunks (a physical
//     object is given back whole), the zeroed watermark after a release;
//   the lend layout cut again for a pool that moved: every lent slot above the KV limit, the limit above the held pages;
//   the engine: BatchEngine::kv_resize answered by the step thread between steps over a stub model with a real page pool:
//     a shrink under running requests is refused (or partial), a grow past the cards is refused, a fit takes what is free,
//     nothing running is disturbed, the counters and the pool size in Stats follow.
// No GPU, no checkpoint, no network.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/memory/kv_resize.hpp"
#include "xenithium/memory/kv_sizing.hpp"
#include "xenithium/model/kv_lend.hpp"
#include "xenithium/model/kv_pages.hpp"
#include "xenithium/rt/vmm.hpp"

namespace core = xenithium::core;
namespace mem = xenithium::memory;
namespace rt = xenithium::rt;
using xenithium::model::KvLend;
using xenithium::model::KvPages;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr int64_t kGiB = 1073741824, kMiB = 1048576;

// ---- sizing ------------------------------------------------------------------------------------------------------------

void test_sizing_tp2_qfn() {
  // A B70 (32 GiB) of the TP2 QFN pair: weights + routed experts 17.5 GiB, step scratch 1.9, graphs 2.1, the PLE row cache's
  // device part 1.0; the load's own pool is the least (1,048,576 tokens = 16,384 pages of 352 KiB, 5.5 GiB), committed.
  const int64_t total = 32 * kGiB, page = 352 * 1024;
  const int64_t weights = 17 * kGiB + kGiB / 2, scratch = 19 * kGiB / 10, graphs = 21 * kGiB / 10, ple = kGiB;
  const int64_t non_kv = weights + scratch + graphs + ple;
  const int64_t least_pages = 16384, committed = least_pages * page;
  const int64_t free_now = total - non_kv - committed;
  const int64_t reserve = kGiB / 4;
  mem::KvSizingRequest rq;
  rq.utilization = 1.0;
  rq.reserve_bytes = reserve;
  rq.min_pages = least_pages;
  rq.max_pages = 32 * (262144 / 64);
  const mem::KvCard cards[] = {{total, free_now, committed, page}, {total, free_now + 64 * kMiB, committed, page}};
  const mem::KvSizing s = mem::size_kv_pool(cards, rq);
  const int64_t want = (total - non_kv - reserve) / page;
  expect(s.source == mem::KvPoolSource::measured && s.pages == want && s.tight_card == 0,
         "util 1.0, TP2 QFN: pool = card - (weights + scratch + graphs + PLE cache) - reserve = " + std::to_string(want) + " pages, the tightest card sets it (" +
             std::to_string(s.pages) + ")");
  expect(s.pages * page <= total - non_kv - reserve && (s.pages + 1) * page > total - non_kv - reserve, "the pool takes every page that fits and none past the reserve");
  // the same measurement read before the load's pool was written (nothing committed) gives the same pool
  const mem::KvCard fresh[] = {{total, total - non_kv, 0, page}};
  rq.min_pages = 1;
  expect(mem::size_kv_pool(fresh, rq).pages == want, "committed KV is not counted twice: the pool is the same measured with or without the load's pages resident");
  rq.utilization = 0.9;
  const int64_t p09 = mem::size_kv_pool(cards, rq).pages;
  expect(p09 == (static_cast<int64_t>(0.9 * static_cast<double>(total)) - non_kv) / page && p09 < want, "util 0.9: the ceiling binds (" + std::to_string(p09) + " pages)");
  // no input of the sizing is the lend: with lending on the same cards give the same pool, so lending cannot hold it
  rq.utilization = 1.0;
  rq.min_pages = least_pages;
  expect(mem::size_kv_pool(cards, rq).pages == want, "KV lending is not an input of the sizing: the pool is what the memory holds");
  // experts first: the hot experts took everything (R&D def, 0.02 GiB free after the capture): the pool is the least, said so
  const mem::KvCard full[] = {{total, 20 * kMiB, committed, page}};
  const mem::KvSizing f = mem::size_kv_pool(full, rq);
  expect(f.below_least && f.pages == least_pages, "experts-first: nothing free after the capture -> below_least, the pool stays at the least (" + std::to_string(f.pages) + ")");
}

// A grow while serving (kv.fit, kv.resize) takes what is free; with --reserve under the graphs' room it must not take that room:
// the graphs recorded on first use evict and re-record when the pool took it (F-KV).
void test_grow_keeps_graph_room() {
  const int64_t total = 32 * kGiB, page = 352 * 1024, pool = 16384, committed = pool * page;
  const int64_t graph_room = (64 + 32) * kMiB;
  const mem::KvCard cards[] = {{total, 3 * kGiB, committed, page}};
  mem::KvSizingRequest rq;
  rq.min_pages = 1, rq.max_pages = 32768;
  rq.reserve_bytes = 0;  // --reserve 0 as the base sized a grow
  mem::KvResizeState st;
  st.pool = pool, st.high_water = 3000, st.least = 4096, st.most = 32768;
  st.fit = mem::size_kv_pool(cards, rq).pages;
  mem::KvResizeAsk fit;
  fit.kind = mem::KvResizeAsk::Kind::fit;
  const mem::KvResizePlan base = mem::plan_kv_resize(st, fit);
  const int64_t base_left = 3 * kGiB + committed - base.pages * page;
  rq.reserve_bytes = mem::kv_keep_free_bytes(0, 0, graph_room);
  st.fit = mem::size_kv_pool(cards, rq).pages;
  const mem::KvResizePlan kept = mem::plan_kv_resize(st, fit);
  const int64_t kept_left = 3 * kGiB + committed - kept.pages * page;
  expect(base.verdict == mem::KvResizeVerdict::grow && kept.verdict == mem::KvResizeVerdict::grow && base_left < graph_room, "--reserve 0, a fit grow: the base leaves " + std::to_string(base_left / kMiB) + " MiB free");
  expect(kept.pages < base.pages && kept_left >= graph_room, "the grow keeps the graphs' room free: " + std::to_string(kept_left / kMiB) + " MiB");
}

// ---- the plan -------------------------------------------------------------------------------------------------------------

mem::KvResizeState state(int64_t pool, int64_t high, int64_t fit) {
  mem::KvResizeState s;
  s.pool = pool, s.high_water = high, s.least = 4096, s.most = 32768, s.fit = fit;
  return s;
}
mem::KvResizeAsk ask(int64_t blocks, bool partial = false, bool evict = false) {
  mem::KvResizeAsk a;
  a.blocks = blocks, a.partial = partial, a.evict_parked = evict;
  return a;
}

void test_plan() {
  using V = mem::KvResizeVerdict;
  auto p = mem::plan_kv_resize(state(16384, 3000, 24000), ask(20000));
  expect(p.verdict == V::grow && p.pages == 20000 && !p.partial && !p.clamped, "plan: a grow within what the cards hold");
  p = mem::plan_kv_resize(state(16384, 3000, 24000), ask(30000));
  expect(p.verdict == V::refused && p.pages == 16384 && p.reason.find("24000") != std::string::npos, "plan: a grow past the cards is refused, with the figure (" + p.reason + ")");
  p = mem::plan_kv_resize(state(16384, 3000, 24000), ask(30000, true));
  expect(p.verdict == V::grow && p.pages == 24000 && p.partial, "plan: partial grows as far as the cards hold");
  p = mem::plan_kv_resize(state(16384, 3000, 16000), ask(20000, true));
  expect(p.verdict == V::refused, "plan: partial with nothing free to take is refused, not a no-op grow");
  p = mem::plan_kv_resize(state(16384, 3000, 90000), ask(40000));
  expect(p.verdict == V::grow && p.pages == 32768 && p.clamped, "plan: a grow past the slots' whole contexts is cut to them");
  p = mem::plan_kv_resize(state(16384, 3000, 24000), ask(8000));
  expect(p.verdict == V::shrink && p.pages == 8000, "plan: a shrink over free blocks goes the whole way");
  p = mem::plan_kv_resize(state(16384, 9000, 24000), ask(8000));
  expect(p.verdict == V::refused && p.pages == 16384 && p.reason.find("9000") != std::string::npos,
         "plan: blocks are returned only when free: a shrink below the held blocks is refused (" + p.reason + ")");
  p = mem::plan_kv_resize(state(16384, 9000, 24000), ask(8000, true));
  expect(p.verdict == V::shrink && p.pages == 9000 && p.partial, "plan: partial shrinks to the held blocks");
  p = mem::plan_kv_resize(state(9000, 9000, 24000), ask(8000, true));
  expect(p.verdict == V::refused, "plan: partial with nothing free above the held blocks is refused");
  p = mem::plan_kv_resize(state(16384, 3000, 24000), ask(100));
  expect(p.verdict == V::refused && p.reason.find("one context") != std::string::npos, "plan: below one context is refused (" + p.reason + ")");
  p = mem::plan_kv_resize(state(16384, 3000, 24000), ask(16384));
  expect(p.verdict == V::unchanged, "plan: the same size is unchanged");
  mem::KvResizeAsk fit;
  fit.kind = mem::KvResizeAsk::Kind::fit;
  p = mem::plan_kv_resize(state(16384, 3000, 24000), fit);
  expect(p.verdict == V::grow && p.pages == 24000, "plan: fit takes everything the cards hold");
  p = mem::plan_kv_resize(state(16384, 3000, 12000), fit);
  expect(p.verdict == V::unchanged && p.pages == 16384, "plan: fit never shrinks (a tenant took memory: the pool stays, a shrink is asked for by size)");
  p = mem::plan_kv_resize(state(16384, 3000, 90000), fit);
  expect(p.verdict == V::grow && p.pages == 32768, "plan: fit stops at the slots' whole contexts");
}

// ---- the pieces -----------------------------------------------------------------------------------------------------------

// The way back to a size the pool held (X-KV): not held to the keep-free floor, only to the memory and the graphs' room.
void test_regrow() {
  mem::KvResizeState st = state(8192, 0, 6000);  // booted at 16384 once; the keep-free floor allows 6000 now
  st.regrow = 0;
  expect(mem::plan_kv_resize(st, ask(16384)).verdict == mem::KvResizeVerdict::refused, "regrow: unknown (0) keeps the fit's refusal");
  st.regrow = 16384;
  const mem::KvResizePlan back = mem::plan_kv_resize(st, ask(16384));
  expect(back.verdict == mem::KvResizeVerdict::grow && back.pages == 16384, "regrow: back to the size the pool held is allowed past the fit");
  expect(mem::plan_kv_resize(st, ask(20000)).verdict == mem::KvResizeVerdict::refused, "regrow: a size the pool never held keeps the fit (the regrow reach is the peak)");
  mem::KvResizeAsk fit;
  fit.kind = mem::KvResizeAsk::Kind::fit;
  expect(mem::plan_kv_resize(st, fit).pages == 16384, "regrow: kv.fit takes the way back too");
  st.regrow = 12000;  // less of it is free now: partial lands there
  expect(mem::plan_kv_resize(st, ask(16384, true)).pages == 12000, "regrow: partial lands on what is free of it");
  const mem::KvCard c[] = {{32 * kGiB, 72 * kMiB, 100 * kGiB / 10, 352 * 1024}};
  const int64_t room = 64 * kMiB;
  expect(mem::kv_regrow_pages(c, 1.0, room, 1000000) == (72 * kMiB + 100 * kGiB / 10 - room) / (352 * 1024), "regrow: pages from free + committed less only the graphs' room");
  expect(mem::kv_regrow_pages(c, 1.0, room, 100) == 100 && mem::kv_regrow_pages(c, 1.0, 100 * kGiB, 1000000) == 0, "regrow: never past the peak, 0 when nothing fits");
  expect(mem::kv_graph_free(500, 0, 0) == 500 && mem::kv_graph_free(2500, 2000, 500) == 500 && mem::kv_graph_free(2480, 2000, 500) == 500 - 20 + 20 && mem::kv_graph_free(600, 2000, 500) == 500 &&
             mem::kv_graph_free(300, 2000, 500) == 300,
         "graph free: the memory a shrink gave back is not free for a recording; what a tenant or a recording took has left the count; below the base nothing is held");
}

void test_kv_pages_shrink() {
  KvPages p(4, 4, 24, true);  // 4 slots x 4 pages, a pool of 24
  expect(p.reserve(0, 3 * 64) && p.reserve(1, 4 * 64) && p.reserve(2, 2 * 64), "shrink: three sequences hold 9 pages");
  expect(p.high_water() == 9 && p.slot_high(1) == 7 && p.slot_high(3) == 0, "shrink: the high water is the highest held page + 1 (" + std::to_string(p.high_water()) + ")");
  expect(!p.shrink(8) && p.pool_pages() == 24, "shrink: refused below the high water, nothing changed");
  expect(!p.shrink(3) && !p.shrink(24) && !p.shrink(30), "shrink: not below one slot's capacity, not to the same size or more");
  const auto table = p.table();
  expect(p.shrink(12) && p.pool_pages() == 12 && p.limit() == 12 && p.table() == table && p.free_tokens() == 3 * 64, "shrink: to 12, tables kept, 3 pages free");
  expect(p.reserve(3, 3 * 64) && !p.reserve(3, 4 * 64), "shrink: the pool hands out its 12 pages and no more");
  p.release(0);
  p.release(1);
  // shared pages: a fork's shared page above the target holds the pool up
  KvPages q(3, 4, 16, true);
  expect(q.reserve(0, 4 * 64) && q.reserve(1, 1 * 64), "shrink/shared: a sequence holds 4 pages, another 1");
  expect(q.share(2, 0, 3) && q.holders(2) == 2, "shrink/shared: a fork shares 3 pages");
  q.release(0);  // the original lets go: pages 0..2 stay with the fork, page 3 is free
  expect(q.high_water() == 5 && !q.shrink(4) && q.shrink(5) && q.pool_pages() == 5, "shrink/shared: the fork's pages and the other sequence's hold the pool at 5");
  // a lend limit below the pool refuses (the caller takes the limit up first)
  KvPages l(4, 4, 24, true);
  expect(l.set_limit(10) && !l.shrink(12), "shrink: refused while a lend limit sits below the pool");
  expect(l.set_limit(24) && l.shrink(12), "shrink: after the limit is back at the pool's end it goes");
  KvPages s(4, 4, 24, true, true);
  expect(!s.shrink(12), "shrink: refused on a scrambled pool");
  KvPages f(2, 4, 8, false);
  expect(!f.shrink(4), "shrink: refused on the fixed layout");
  // grow after a shrink: the added pages are fresh and handed out last
  KvPages g(2, 8, 8, true);
  expect(g.grow(16) && g.shrink(8) && g.pool_pages() == 8 && g.grow(12) && g.pool_pages() == 12 && g.free_tokens() == 12 * 64, "shrink: grow, shrink and grow again keep the free list whole");
}

void test_vmm_release() {
  constexpr size_t G = 2 * kMiB;
  auto be = std::make_shared<rt::HostVmm>(G, 256 * kMiB);
  rt::VmmRegion r(be, 64 * kMiB, 8 * kMiB);
  r.commit(0, 30 * kMiB);
  expect(r.committed(0, 30 * kMiB) && r.committed_bytes() == 30 * kMiB && be->live_objects() == 4, "release: 30 MiB commit as objects of 8 MiB (the last 6): 4 objects");
  uint8_t *base = r.base();
  std::memset(base + 20 * kMiB, 0x5A, 4 * kMiB);
  const size_t freed = r.release(10 * kMiB, 30 * kMiB);
  // objects: [0,8) [8,16) [16,24) [24,30); wholly inside [10, 30): [16,24) and [24,30)
  expect(freed == 14 * kMiB && r.committed_bytes() == 16 * kMiB && be->live_objects() == 2 && be->physical_used() == 16 * kMiB,
         "release: only objects wholly inside the range go (14 MiB of 20): the straddling one stays (" + std::to_string(freed / kMiB) + " MiB)");
  expect(r.committed(0, 16 * kMiB) && !r.committed(16 * kMiB, 18 * kMiB) && r.mapped_end(10 * kMiB) == 16 * kMiB && r.mapped_end(20 * kMiB) == 20 * kMiB,
         "release: the books follow (mapped to 16 MiB; mapped_end of an unmapped offset is itself)");
  expect(r.committed_in(0, 30 * kMiB) == 16 * kMiB && r.committed_in(12 * kMiB, 30 * kMiB) == 4 * kMiB, "release: committed_in counts granules inside a range");
  expect(base == r.base() && r.release(0, 4 * kMiB) == 0, "release: the base never moved; a range holding no whole object gives nothing back");
  r.commit(0, 30 * kMiB);  // the pool grows again: only the gone objects are mapped (new ones, cut at the chunk edges)
  expect(r.committed(0, 30 * kMiB) && be->physical_used() == 30 * kMiB && be->live_objects() == 4, "release: a commit after it maps the missing part again (fresh objects)");
  // a release the driver refuses leaves the books matching the device
  rt::VmmRegion t(std::make_shared<rt::HostVmm>(G, 64 * kMiB), 32 * kMiB, 0);  // one object per run: nothing but the whole run goes
  t.commit(0, 16 * kMiB);
  expect(t.release(2 * kMiB, 16 * kMiB) == 0 && t.release(0, 16 * kMiB) == 16 * kMiB && t.committed_bytes() == 0, "release: without a chunk size the whole run goes or nothing does");
}

// The pool of one lend buffer the way Model::kv_resize_to treats it: lent experts back, the pool changes, the layout cut again
// for the new top and filled. Checked on the numbers the model uses: slots wholly above the limit, the limit above the held pages.
void test_lend_relayout() {
  const std::vector<size_t> pb = {4096, 2048, 1024};  // three buffers (K, V, scales): bytes of one 64-token page
  const size_t stride = 3 * 4096;                       // an expert blob: three pages of K
  const size_t cands = 400;
  const int keep = 8;
  for (int pool : {64, 160, 96, 40}) {
    KvLend lend(pb, pool, stride, 4096, cands);
    const int held_top = std::min(pool, 30);  // requests hold the lowest 30 pages
    const int target = std::max(keep, held_top + keep);
    const xenithium::model::KvLendFill f = xenithium::model::kv_lend_fill(lend, pool, target, cands);
    bool above = f.limit >= held_top && f.limit <= pool && f.n <= static_cast<int>(cands) && f.n <= static_cast<int>(lend.size());
    for (int k = 0; k < f.n; ++k) {
      const auto &sl = lend.slots()[static_cast<size_t>(k)];
      const size_t first_page = sl.off / pb[static_cast<size_t>(sl.buf)];
      above = above && static_cast<int>(first_page) >= f.limit - 0 && sl.off + 4096 * 3 <= static_cast<size_t>(pool) * pb[static_cast<size_t>(sl.buf)] && sl.min_page >= f.limit;
    }
    expect(above, "lend layout at " + std::to_string(pool) + " pages: " + std::to_string(f.n) + " experts lent, every slot at or above the KV limit " + std::to_string(f.limit) +
                      ", the limit over the held pages");
    KvPages kp(4, 16, pool, true);
    kp.reserve(0, 15 * 64);
    kp.reserve(1, (held_top - 15) * 64);
    expect(kp.set_limit(f.limit) && kp.limit() == f.limit && kp.high_water() <= f.limit, "lend layout at " + std::to_string(pool) + ": the page pool takes that limit");
  }
  // a bigger pool lends from its own top (the slots move with it): the first slot's offset follows the pool's size
  KvLend a(pb, 64, stride, 4096, cands), b(pb, 160, stride, 4096, cands);
  expect(!a.slots().empty() && !b.slots().empty() && b.slots()[0].min_page > a.slots()[0].min_page, "lend layout: the slots follow the pool's top (" + std::to_string(a.slots()[0].min_page) + " -> " +
                                                                                                          std::to_string(b.slots()[0].min_page) + ")");
  // nothing usable under a keep as large as the pool: no expert lent, the limit at the pool's end
  KvLend c(pb, 40, stride, 4096, cands);
  const auto nf = xenithium::model::kv_lend_fill(c, 40, 40, cands);
  expect(nf.n == 0 && nf.limit == 40, "lend layout: a keep as large as the pool lends nothing, the limit stays at the pool's end");
}

// The protocol over the real pieces: a pool in VMM regions with a page pool over it, lend on; grow, shrink with held pages,
// shrink after they go, grow again; the memory the books say follows.
void test_pool_protocol() {
  constexpr size_t G = 2 * kMiB;
  constexpr int kMax = 128;  // pages reserved (slots x context)
  const size_t per_page = 512 * 1024;
  auto be = std::make_shared<rt::HostVmm>(G, 512 * kMiB);
  rt::VmmRegion region(be, kMax * per_page, 8 * kMiB);
  int pool = 32;
  region.commit(0, pool * per_page);
  KvPages kp(8, 16, pool, true);
  auto resize = [&](int pages) {  // what Model::kv_resize_to does to these pieces
    if (!kp.set_limit(pool)) return false;  // the lent experts are back: the limit is at the pool's end
    if (pages > pool) {
      region.commit(0, pages * per_page);
      if (!kp.grow(pages)) return false;
    } else {
      if (!kp.shrink(pages)) return false;
      region.release(pages * per_page, kMax * per_page);
    }
    pool = pages;
    return true;
  };
  expect(resize(96) && kp.pool_pages() == 96 && region.committed(0, 96 * per_page), "protocol: grow 32 -> 96 pages, mapped");
  expect(kp.reserve(0, 16 * 64) && kp.reserve(1, 16 * 64) && kp.reserve(2, 8 * 64), "protocol: three sequences hold 40 pages");
  const uint64_t used = region.committed_bytes();
  expect(!resize(32) && pool == 96 && region.committed_bytes() == used, "protocol: a shrink to 32 under 40 held pages is refused, nothing unmapped");
  expect(resize(48) && kp.pool_pages() == 48 && region.committed_bytes() < used, "protocol: a shrink to 48 (over the 40 held) goes, memory given back (" + std::to_string(used / kMiB) + " -> " +
                                                                                      std::to_string(region.committed_bytes() / kMiB) + " MiB)");
  kp.release(0);
  kp.release(1);
  kp.release(2);
  expect(resize(16) && region.committed_bytes() <= 16 * per_page + 8 * kMiB, "protocol: after the sequences go, a shrink to 16 leaves at most one chunk mapped past the pool");
  expect(resize(128) && kp.pool_pages() == 128 && region.committed(0, 128 * per_page) && kp.reserve(3, 16 * 64) && kp.free_tokens() == (128 - 16) * 64,
         "protocol: grown again to the whole reservation, every page usable");
}


// ---- shrink / fit cycles over the real pieces (X-KV) ---------------------------------------------------------------------
// One card as Model sees it: arrays of VmmRegions (per-page bytes differ, granule 2 MiB, chunks scaled down), a backend whose
// budget is the card's VRAM less what is not KV, a page pool, and the sizing and plan the engine runs. free is the card's
// budget less the physical objects (what sysman reports).
struct SimCard {
  static constexpr size_t G = 2 * kMiB, kChunk = 16 * kMiB;
  static constexpr int64_t kGraphRoom = 64 * kMiB, kGraphStep = 4 * kMiB;
  int64_t total, other;  // card VRAM, bytes in use that are not KV
  std::shared_ptr<rt::HostVmm> be;
  std::vector<std::unique_ptr<rt::VmmRegion>> reg;
  std::vector<size_t> pp;  // bytes per page of each array
  int64_t most;
  double util;
  int64_t reserve;
  int fixed;  // 0: the base's behaviour (no way back past the keep-free floor, graphs count the card's raw free memory); 1: X-KV
              // (regrow past the floor, the hold is pages x page bytes); 2: X-KV2 (the hold is the physical bytes given back, the
              // regrow floor is what the pool left at its peak, a fit is checked against the granule cost of every array)
  size_t chunk;
  int64_t peak = 0, hold = 0, hold_base = 0, peak_phys = 0, peak_left = -1;
  KvPages kp;
  SimCard(int64_t total_, int64_t other_, int64_t most_, int pool0, double util_, int64_t reserve_, const std::vector<size_t> &per_page, int fixed_, size_t chunk_ = kChunk)
      : total(total_), other(other_), be(std::make_shared<rt::HostVmm>(G, static_cast<size_t>(total_ - other_))), pp(per_page), most(most_), util(util_),
        reserve(reserve_), fixed(fixed_), chunk(chunk_), kp(4, static_cast<int>(most_ / 4), pool0, true) {
    for (size_t p : pp) {
      reg.push_back(std::make_unique<rt::VmmRegion>(be, static_cast<size_t>(most) * p, chunk));
      reg.back()->commit(0, static_cast<size_t>(pool0) * p);
    }
    peak = pool0;
  }
  int64_t page_bytes() const {
    int64_t n = 0;
    for (size_t p : pp) n += static_cast<int64_t>(p);
    return n;
  }
  int64_t committed() const {  // Model::kv_phys_bytes
    int64_t n = 0;
    for (size_t i = 0; i < reg.size(); ++i) n += static_cast<int64_t>(reg[i]->committed_in(0, static_cast<size_t>(most) * pp[i]));
    return n;
  }
  int64_t free_bytes() const { return total - other - static_cast<int64_t>(be->physical_used()); }
  mem::KvResizeState state() {  // Model::kv_resize_state
    mem::KvResizeState st;
    st.pool = kp.pool_pages(), st.high_water = kp.high_water(), st.least = kp.slot_pages(), st.most = most;
    const mem::KvCard c[] = {{total, free_bytes(), committed(), page_bytes()}};
    mem::KvSizingRequest rq;
    rq.utilization = util, rq.reserve_bytes = mem::kv_keep_free_bytes(static_cast<double>(reserve) / kGiB, 0, 96 * kMiB), rq.min_pages = 1, rq.max_pages = most;
    st.fit = mem::size_kv_pool(c, rq).pages;
    if (fixed >= 2 && peak <= kp.pool_pages() && peak_left < 0) note_peak(true);
    peak = std::max<int64_t>(peak, kp.pool_pages());
    const int64_t keep = rq.reserve_bytes;
    if (fixed >= 2 && st.fit > st.pool) st.fit = mem::kv_pages_within(st.pool, st.fit, [&](int64_t p) { return cost(static_cast<int>(p)) <= free_bytes() - keep; });
    if (fixed == 1 && peak > st.pool) st.regrow = mem::kv_regrow_pages(c, util, kGraphRoom, std::min(peak, most));
    if (fixed >= 2 && peak > st.pool) {
      const int64_t floor = mem::kv_regrow_floor_bytes(kGraphRoom, peak_left);
      const int64_t floors[] = {floor};
      st.regrow = mem::kv_regrow_pages(c, floors, util, std::min(peak, most));
      if (st.regrow > st.pool) st.regrow = mem::kv_pages_within(st.pool, st.regrow, [&](int64_t p) { return cost(static_cast<int>(p)) <= free_bytes() - floor; });
    }
    return st;
  }
  int64_t cost(int pages) const {  // Model::kv_commit_cost
    int64_t n = 0;
    for (size_t i = 0; i < reg.size(); ++i) n += static_cast<int64_t>(reg[i]->uncommitted_in(0, static_cast<size_t>(pages) * pp[i]));
    return n;
  }
  void note_peak(bool left) {  // Model::kv_note_peak
    peak_phys = std::max(peak_phys, committed());
    if (left) peak_left = free_bytes();
  }
  void hold_update() {  // Model::kv_hold_update
    const int64_t h = fixed >= 2 ? mem::kv_given_back_bytes(peak_phys, committed()) : std::max<int64_t>(0, peak - kp.pool_pages()) * page_bytes();
    hold = fixed ? h : 0, hold_base = free_bytes() - h;
  }
  bool resize_to(int pages) {  // Model::kv_resize_to
    const int cur = kp.pool_pages();
    if (pages == cur) return true;
    if (pages > cur) {
      try {
        for (size_t i = 0; i < reg.size(); ++i) reg[i]->commit(0, static_cast<size_t>(pages) * pp[i]);
      } catch (const std::exception &) {
        return false;
      }
      if (!kp.grow(pages)) return false;
    } else {
      if (fixed >= 2 && cur >= peak) note_peak(true), peak = cur;
      if (!kp.shrink(pages)) return false;
      for (size_t i = 0; i < reg.size(); ++i) reg[i]->release(static_cast<size_t>(pages) * pp[i], static_cast<size_t>(most) * pp[i]);
    }
    if (fixed >= 2) note_peak(pages >= peak);
    peak = std::max<int64_t>(peak, pages);
    hold_update();
    return true;
  }
  mem::KvResizeResult run(const mem::KvResizeAsk &a) {  // BatchEngine::kv_resize_now
    mem::KvResizeResult r;
    const mem::KvResizePlan plan = mem::plan_kv_resize(state(), a);
    r.verdict = mem::kv_resize_verdict_name(plan.verdict);
    r.blocks_before = kp.pool_pages();
    r.reason = plan.reason;
    if (plan.verdict == mem::KvResizeVerdict::refused) return r;
    r.ok = plan.verdict == mem::KvResizeVerdict::unchanged || resize_to(static_cast<int>(plan.pages));
    r.blocks_after = kp.pool_pages();
    return r;
  }
  // First-use graph recordings (Model::graph_room): each takes kGraphStep of the card while the free count it sees holds the
  // room; below it the least recently used graph is replaced and nothing more is taken.
  int64_t record_graphs(int64_t demand) {
    int64_t took = 0;
    while (demand > 0) {
      const double f = mem::kv_graph_free(static_cast<double>(free_bytes()) / kMiB, static_cast<double>(hold) / kMiB, static_cast<double>(hold_base) / kMiB);
      // Model::graph_room: a count below zero is "unknown" and evicts nothing; between zero and the room the graphs replace one another
      if ((f >= 0 && f < static_cast<double>(kGraphRoom / kMiB)) || free_bytes() < kGraphStep) break;
      be->create(static_cast<size_t>(kGraphStep));
      took += kGraphStep, demand -= kGraphStep;
    }
    return took;
  }
};

// A pool the way the boot commit leaves it: grown until `left` bytes are free (below the keep-free floor a fit keeps).
int boot_pool_leaving(SimCard &c, int64_t left) {
  int pages = c.kp.pool_pages();
  while (true) {
    const int next = pages + 1;
    int64_t need = 0;
    for (size_t i = 0; i < c.reg.size(); ++i) need += static_cast<int64_t>(c.reg[i]->round_up(static_cast<size_t>(next) * c.pp[i]) - c.reg[i]->committed_in(0, static_cast<size_t>(c.most) * c.pp[i]));
    if (next > c.most || c.free_bytes() - std::max<int64_t>(need, 0) < left) break;
    if (!c.resize_to(next)) break;
    pages = next;
  }
  return pages;
}

std::vector<size_t> sim_arrays() {  // 19 arrays of different page sizes (none a granule multiple)
  std::vector<size_t> pp;
  for (int i = 0; i < 19; ++i) pp.push_back(static_cast<size_t>(1000 + 760 * i));
  return pp;
}

// W4 on a card: the pool booted past what a fit keeps free (72 MiB left, the keep-free floor is 384 MiB), shrinks to half, and
// the way back to the boot pool must be open; shrink / fit cycles, with the graphs a load records into what is free, must
// land on one pool.
void run_cycles(int fixed, std::vector<int> &lands, int &boot_pool, bool &back_ok, std::string &back_why) {
  SimCard c(2 * kGiB, 0, 8192, 2048, 1.0, 3 * kGiB / 8, sim_arrays(), fixed);
  c.other = c.total - static_cast<int64_t>(c.be->physical_used()) - 1 * kGiB;
  boot_pool = boot_pool_leaving(c, 72 * kMiB);
  c.record_graphs(24 * kMiB);  // the load's first requests (the room is 64 MiB: they stop at it)
  mem::KvResizeAsk shrink, fit, back;
  shrink.blocks = boot_pool / 2;
  fit.kind = mem::KvResizeAsk::Kind::fit;
  back.blocks = boot_pool;
  const mem::KvResizeResult s0 = c.run(shrink);
  c.record_graphs(40 * kMiB);  // c4 under the shrunk pool
  const mem::KvResizeResult g0 = c.run(back);
  back_ok = s0.ok && g0.ok && c.kp.pool_pages() == boot_pool;
  back_why = g0.verdict + ": " + g0.reason;
  if (!back_ok && g0.verdict == "refused") c.run(fit);  // as W4: kv.fit takes what the keep-free floor allows
  lands.clear();
  for (int i = 0; i < 5; ++i) {
    c.run(shrink);
    c.record_graphs(40 * kMiB);
    c.run(fit);
    lands.push_back(c.kp.pool_pages());
  }
}

void test_shrink_fit_cycles() {
  std::vector<int> lb, lf;
  int bootb = 0, bootf = 0;
  bool okb = false, okf = false;
  std::string whyb, whyf;
  run_cycles(0, lb, bootb, okb, whyb);
  run_cycles(1, lf, bootf, okf, whyf);
  auto join = [](const std::vector<int> &v) {
    std::string s;
    for (int x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
    return s;
  };
  std::printf("  base:  boot %d, back to boot: %s (%s); fit cycles land on %s\n", bootb, okb ? "ok" : "REFUSED", whyb.c_str(), join(lb).c_str());
  std::printf("  fixed: boot %d, back to boot: %s (%s); fit cycles land on %s\n", bootf, okf ? "ok" : "REFUSED", whyf.c_str(), join(lf).c_str());
  expect(bootb == bootf && bootb > 2048, "cycles: the card boots at " + std::to_string(bootf) + " pages with the pool past the keep-free floor (72 MiB left)");
  expect(!okb, "cycles, base behaviour: a shrink, then a resize back to the boot pool is refused (" + whyb + ")");
  expect(okf, "cycles: a shrink, then a resize back to the boot pool succeeds (" + whyf + ")");
  bool drift = lb.size() > 1;
  for (size_t i = 1; i < lb.size(); ++i) drift = drift && lb[i] < lb[i - 1];
  expect(drift, "cycles, base behaviour: every shrink + fit lands lower (" + join(lb) + "): the graphs recorded into the memory the shrink gave back");
  bool stable = !lf.empty();
  for (int v : lf) stable = stable && v == bootf;
  expect(stable, "cycles: every shrink + fit lands on the boot pool " + std::to_string(bootf) + " (" + join(lf) + ")");
}

// ---- W6 on the card: the numbers X-KV2 explains (cell X-KV2) ---------------------------------------------------------------
// W6 measured X-KV on four cards: kv.resize back to the boot pool still refused (16377 held of 16384, 7 short), five shrink / kv.fit
// cycles landing 16317 16290 16270 16217 16180, free after the touch 0.040 -> 0.018 GiB while xpu-smi used rose 85 MiB per card.
// The geometry here is that card's: 64 MiB physical objects, arrays of several sizes (352 KiB a page in all), a shrink that gives
// back less than the pages it drops because the object straddling the pool's end stays whole (W6: 2.25 of 2.74 GiB), a boot that
// leaves 41 MiB free (less than the graphs' 64 MiB room). X-KV's hold (pages x page bytes) then overstates what is free, the base
// goes negative, a negative free count is "unknown" and evicts nothing: the load's first-use graphs record into the memory the
// shrink gave back, one window after another. X-KV2 books the physical bytes instead.
std::vector<size_t> w6_arrays() {
  std::vector<size_t> pp;
  for (int i = 0; i < 8; ++i) pp.push_back(30011 + 37 * i);   // K / V of the big layers
  for (int i = 0; i < 8; ++i) pp.push_back(9013 + 11 * i);    // scales
  for (int i = 0; i < 10; ++i) pp.push_back(4703 + 3 * i);    // compressed keys
  return pp;
}

struct W6Result {
  int boot = 0;
  int64_t nominal = 0, released = 0, base_mib = 0;
  bool back_ok = false;
  std::string back_why;
  std::vector<int> lands;
  int64_t used_growth = 0;  // physical bytes the graphs took across the sequence
  int64_t free_end = 0;
};

W6Result run_w6(int mode) {
  W6Result r;
  constexpr int64_t kMost = 16384;
  SimCard c(40 * kGiB, 0, kMost, 4096, 1.0, 3 * kGiB / 8, w6_arrays(), mode, 64 * kMiB);
  c.other = c.total - static_cast<int64_t>(c.be->physical_used()) - c.cost(kMost) - 41 * kMiB - 1;  // the boot pool takes all of kMost, 41 MiB are left
  r.boot = boot_pool_leaving(c, 41 * kMiB);
  c.peak_phys = c.committed();
  c.record_graphs(0);
  if (mode >= 2) c.note_peak(true), c.peak = r.boot;
  const int64_t graphs0 = static_cast<int64_t>(c.be->physical_used());
  mem::KvResizeAsk shrink, fit, back;
  shrink.blocks = r.boot / 2;
  fit.kind = mem::KvResizeAsk::Kind::fit;
  back.blocks = r.boot;
  const int64_t used0 = static_cast<int64_t>(c.be->physical_used());
  const mem::KvResizeResult s0 = c.run(shrink);
  r.nominal = static_cast<int64_t>(r.boot - r.boot / 2) * c.page_bytes();
  r.released = used0 - static_cast<int64_t>(c.be->physical_used());
  r.base_mib = static_cast<int64_t>(c.hold_base / kMiB);
  c.record_graphs(40 * kMiB);
  const mem::KvResizeResult g0 = c.run(back);
  r.back_ok = s0.ok && g0.ok && c.kp.pool_pages() == r.boot;
  r.back_why = g0.verdict + ": " + g0.reason;
  if (!r.back_ok && g0.verdict == "refused") c.run(fit);
  for (int i = 0; i < 5; ++i) {
    c.run(shrink);
    c.record_graphs(40 * kMiB);
    c.run(fit);
    r.lands.push_back(c.kp.pool_pages());
  }
  r.used_growth = static_cast<int64_t>(c.be->physical_used()) - used0;
  r.free_end = c.free_bytes();
  (void)graphs0;
  return r;
}

void test_w6_sequence() {
  const W6Result a = run_w6(1), b = run_w6(2);
  auto join = [](const std::vector<int> &v) {
    std::string s;
    for (int x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
    return s;
  };
  std::printf("  X-KV : boot %d, shrink gave back %lld MiB of %lld nominal, base %lld MiB; back: %s (%s); cycles %s; used +%lld MiB; free end %lld MiB\n", a.boot,
              static_cast<long long>(a.released / kMiB), static_cast<long long>(a.nominal / kMiB), static_cast<long long>(a.base_mib), a.back_ok ? "ok" : "REFUSED", a.back_why.c_str(),
              join(a.lands).c_str(), static_cast<long long>(a.used_growth / kMiB), static_cast<long long>(a.free_end / kMiB));
  std::printf("  X-KV2: boot %d, shrink gave back %lld MiB of %lld nominal, base %lld MiB; back: %s (%s); cycles %s; used +%lld MiB; free end %lld MiB\n", b.boot,
              static_cast<long long>(b.released / kMiB), static_cast<long long>(b.nominal / kMiB), static_cast<long long>(b.base_mib), b.back_ok ? "ok" : "REFUSED", b.back_why.c_str(),
              join(b.lands).c_str(), static_cast<long long>(b.used_growth / kMiB), static_cast<long long>(b.free_end / kMiB));
  expect(a.released < a.nominal, "w6: a shrink gives back less than the pages it drops (the straddling objects stay): " + std::to_string(a.released / kMiB) + " of " +
                                   std::to_string(a.nominal / kMiB) + " MiB");
  expect(a.base_mib < 0, "w6, X-KV: pages x page bytes held back more than was freed, the base is negative (" + std::to_string(a.base_mib) + " MiB): no room count, no eviction");
  expect(!a.back_ok, "w6, X-KV: the way back to the boot pool is refused (" + a.back_why + ")");
  bool drift = !a.lands.empty();
  for (size_t i = 1; i < a.lands.size(); ++i) drift = drift && a.lands[i] < a.lands[i - 1];
  expect(drift && a.used_growth > 0, "w6, X-KV: fit cycles land lower each time (" + join(a.lands) + ") while the card's used memory grows " + std::to_string(a.used_growth / kMiB) + " MiB");
  expect(b.base_mib >= 0, "w6, X-KV2: the hold is the physical bytes given back, the base is what the card had free (" + std::to_string(b.base_mib) + " MiB)");
  expect(b.back_ok, "w6, X-KV2: a shrink, then the way back to the boot pool " + std::to_string(b.boot) + ": " + b.back_why);
  bool stable = !b.lands.empty();
  for (int v : b.lands) stable = stable && v == b.boot;
  expect(stable, "w6, X-KV2: every shrink + fit lands on the boot pool (" + join(b.lands) + ")");
  expect(b.used_growth <= 0, "w6, X-KV2: no graph recorded into the memory the shrink gave back (used " + std::to_string(b.used_growth / kMiB) + " MiB)");
}

// ---- the engine ---------------------------------------------------------------------------------------------------------

constexpr int32_t kEos = 0;
constexpr int kVocab = 64;

// A stub model whose KV pool is a real KvPages and resizes like the qwen38 one: shrink refused over held pages, grow limited by `fit`.
class PoolModel final : public core::StepModel {
 public:
  PoolModel(int slots, int64_t cap, int pool_pages, int64_t fit_pages, bool resizable = true)
      : kvp_(slots, static_cast<int>(cap / 64), pool_pages, true), hist_(static_cast<size_t>(slots)), cap_(cap), fit_(fit_pages), resizable_(resizable) {}
  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return cap_; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 4; }
  int prefill_chunk() const override { return 64; }
  void begin(int s) override {
    hist_.at(static_cast<size_t>(s)).clear();
    kvp_.release(s);
  }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    auto &h = hist_.at(static_cast<size_t>(s));
    h.insert(h.end(), t, t + n);
    pf_slot_ = s;
  }
  int32_t prefill_pick() override { return static_cast<int32_t>(10 + hist_.at(static_cast<size_t>(pf_slot_)).size() % 40); }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(static_cast<size_t>(kVocab), 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(step_ms_));
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(sl[i]));
      h.push_back(t[i]);
      picks_.push_back(static_cast<int32_t>(10 + h.size() % 40));
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  int64_t kv_pool_tokens() const override { return kvp_.pool_tokens(); }
  int64_t kv_free_tokens() const override { return kvp_.free_tokens(); }
  bool kv_reserve(int s, int64_t tokens) override { return kvp_.reserve(s, tokens); }
  void kv_release(int s) override { kvp_.release(s); }
  int64_t kv_held_tokens(int s) const override { return static_cast<int64_t>(kvp_.held_pages(s)) * 64; }
  bool kv_resizable() const override { return resizable_; }
  mem::KvResizeState kv_resize_state() override {
    mem::KvResizeState s;
    s.pool = kvp_.pool_pages(), s.high_water = kvp_.high_water(), s.least = kvp_.slot_pages(), s.most = static_cast<int64_t>(slots()) * kvp_.slot_pages(), s.fit = fit_;
    return s;
  }
  KvResizeDone kv_resize_to(int64_t pages) override {
    ++resizes_;
    const int cur = kvp_.pool_pages();
    KvResizeDone d;
    if (pages > cur) d.ok = kvp_.grow(static_cast<int>(pages));
    else d.ok = kvp_.shrink(static_cast<int>(pages)), d.released_bytes = d.ok ? (cur - pages) * 4096 : 0;
    if (!d.ok) d.reason = "the page pool refused";
    d.committed_bytes = static_cast<int64_t>(kvp_.pool_pages()) * 4096;
    return d;
  }
  int kv_slot_high_pages(int s) const override { return kvp_.slot_high(s); }
  int64_t kv_committed_bytes() const override { return static_cast<int64_t>(kvp_.pool_pages()) * 4096; }

  KvPages kvp_;
  int resizes_ = 0, step_ms_ = 2;

 private:
  std::vector<std::vector<int32_t>> hist_;
  int64_t cap_, fit_;
  bool resizable_;
  int pf_slot_ = 0;
  std::vector<int32_t> picks_;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, core::Finish> fin;
  std::map<uint64_t, size_t> toks;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      toks[e[i].id] += e[i].n;
      if (e[i].finish != core::Finish::none) fin[e[i].id] = e[i].finish;
    }
    cv.notify_all();
  }
  bool wait(const std::vector<uint64_t> &ids, double s = 30) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] {
      for (uint64_t id : ids)
        if (!fin.count(id)) return false;
      return true;
    });
  }
};

std::vector<int32_t> prompt_of(int len) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 20 + (k * 7) % 30;
  return p;
}

core::SamplingParams greedy(int max_tokens) {
  core::SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = max_tokens;
  return p;
}

core::BatchConfig bcfg() {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  return bc;
}

mem::KvResizeAsk blocks(int64_t n, bool partial = false, bool evict = false) { return ask(n, partial, evict); }

void test_engine() {
  // 4 slots x 1024 tokens (16 pages a slot), a pool of 40 pages that may be 64; the cards hold 56
  PoolModel m(4, 1024, 40, 56);
  core::BatchEngine e(m, bcfg());
  Collect sink;
  // before start(): answered on the caller's thread
  mem::KvResizeResult r = e.kv_resize(blocks(48));
  expect(r.ok && r.verdict == "grow" && r.blocks_before == 40 && r.blocks_after == 48 && e.stats().kv_pool_tokens == 48 * 64 && e.stats().kv_resize_grows == 1,
         "engine: a resize before start() runs at once; Stats follow (pool " + std::to_string(e.stats().kv_pool_tokens) + " tokens)");
  e.start(&sink);
  // two running requests: 600-token prompts (10 pages each), long generations
  e.submit(1, prompt_of(600), greedy(300));
  e.submit(2, prompt_of(600), greedy(300));
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  r = e.kv_resize(blocks(16));
  expect(!r.ok && r.verdict == "refused" && r.blocks_after == 48 && r.reason.find("held") != std::string::npos && e.stats().kv_pool_tokens == 48 * 64,
         "engine: a shrink under running requests is refused with the reason, the pool unchanged (" + r.reason + ")");
  r = e.kv_resize(blocks(16, true));
  expect(r.ok && r.partial && r.blocks_after >= 20 && r.blocks_after < 48, "engine: partial shrinks to the held blocks (" + std::to_string(r.blocks_after) + ")");
  r = e.kv_resize(blocks(60));
  expect(!r.ok && r.reason.find("56") != std::string::npos && e.stats().kv_pool_tokens == r.blocks_before * 64, "engine: a grow past what the cards hold is refused with the figure (" + r.reason + ")");
  r = e.kv_resize(blocks(60, true));
  expect(r.ok && r.partial && r.blocks_after == 56, "engine: partial grows to what the cards hold (56)");
  mem::KvResizeAsk fit;
  fit.kind = mem::KvResizeAsk::Kind::fit;
  r = e.kv_resize(fit);
  expect(r.ok && r.verdict == "unchanged" && r.blocks_after == 56, "engine: fit at the cards' limit changes nothing");
  expect(sink.wait({1, 2}) && sink.fin[1] == core::Finish::length && sink.toks[1] == 300 && sink.toks[2] == 300,
         "engine: the running requests finished all 300 tokens beside the resizes (nothing preempted, nothing lost)");
  expect(e.stats().preemptions == 0, "engine: no request was preempted by a resize");
  // idle: shrink all the way to one context, then fit back
  r = e.kv_resize(blocks(16));
  expect(r.ok && r.verdict == "shrink" && r.blocks_after == 16 && r.released_bytes > 0, "engine: idle, a shrink to one context gives the memory back (" + std::to_string(r.released_bytes) + " bytes)");
  e.submit(3, prompt_of(900), greedy(40));  // 15 pages: fits the one-context pool
  expect(sink.wait({3}) && sink.toks[3] == 40, "engine: a request still runs in a pool of one context");
  r = e.kv_resize(fit);
  expect(r.ok && r.verdict == "grow" && r.blocks_after == 56 && e.stats().kv_pool_tokens == 56 * 64, "engine: fit takes the cards' room back (56 blocks)");
  r = e.kv_resize(blocks(8));
  expect(!r.ok && r.reason.find("one context") != std::string::npos, "engine: below one context is refused");
  r = e.kv_resize(blocks(56, false, true));
  expect(r.ok && r.verdict == "unchanged" && r.evicted_parked == 0, "engine: evict_parked on a pool with no prefix cache drops nothing");
  const core::Stats st = e.stats();
  expect(st.kv_resize_grows >= 3 && st.kv_resize_shrinks >= 2 && st.kv_resize_refusals >= 3 && st.kv_committed_bytes == 56 * 4096,
         "engine: Stats count the resizes (" + std::to_string(st.kv_resize_grows) + " grown, " + std::to_string(st.kv_resize_shrinks) + " shrunk, " + std::to_string(st.kv_resize_refusals) +
             " refused) and the memory held");
  e.stop();
  r = e.kv_resize(blocks(32));
  expect(r.ok && r.blocks_after == 32, "engine: after stop() a resize runs on the caller's thread (nothing is running)");
}

void test_engine_fixed() {
  PoolModel m(4, 1024, 40, 56, false);
  core::BatchEngine e(m, bcfg());
  const mem::KvResizeResult r = e.kv_resize(blocks(48));
  expect(!r.ok && r.reason.find("not extensible") != std::string::npos && m.resizes_ == 0 && e.stats().kv_resize_refusals == 1,
         "engine: a fixed pool refuses, the model never asked (" + r.reason + ")");
  struct Plain final : core::Engine {
    void start(core::EventSink *) override {}
    void stop() override {}
    void submit(uint64_t, std::vector<int32_t>, const core::SamplingParams &) override {}
    void cancel(uint64_t) override {}
    core::Stats stats() const override { return {}; }
    const core::ModelInfo &model() const override { return info; }
    core::ModelInfo info;
  } plain;
  const mem::KvResizeResult p = plain.kv_resize(blocks(48));
  expect(!p.ok && p.reason.find("cannot be resized") != std::string::npos, "engine: an engine without a pool says so");
}

}  // namespace

int main() {
  test_sizing_tp2_qfn();
  test_grow_keeps_graph_room();
  test_plan();
  test_regrow();
  test_kv_pages_shrink();
  test_vmm_release();
  test_lend_relayout();
  test_pool_protocol();
  test_shrink_fit_cycles();
  test_w6_sequence();
  test_engine();
  test_engine_fixed();
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "all passed", g_failures);
  return g_failures ? 1 : 0;
}
