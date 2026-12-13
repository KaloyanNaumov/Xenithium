// Xenithium · resizing the KV pool while serving (vLLM's runtime control: kv.resize, kv.fit), host side.
// The pool is extensible (memory/kv_sizing.hpp, rt/vmm.hpp): it holds `pool` pages of the `most` its address range was
// reserved for. A tenant that needs the room (more experts in VRAM, a vision tower, another process) asks it to shrink; when
// the room is back it grows again. The rules, which the engine applies between steps:
//   1. blocks are returned only when free: a page that a running request, a parked prefix-cache sequence or a save in flight
//      holds keeps the pool above it (high_water). A shrink below it is refused, with the reason, unless the caller allows a
//      partial shrink (as far as the held pages leave) or lets the engine drop the parked sequences above the target first
//      (evict_parked: their pages are a cache, as vLLM's cached-free blocks). A running request is never preempted for a shrink.
//   2. a grow is limited by what the cards hold under --gpu-memory-utilization and the reserve (memory/kv_sizing.hpp, measured
//      at the time of the call): more is refused, or, with `partial`, grown as far as it fits.
//   3. `fit` is a grow to everything the cards hold now (never a shrink): the pool takes back what a tenant gave up.
//      A grow back to a size the pool already ran at (`regrow`: the largest pool it held, as far as the memory it gave back is
//      still free) is not held to the keep-free floor: the pool held those pages at boot with whatever the cards then left, and
//      the floor guards growth past that.
//   4. the pool never goes below one context (`least`) nor above slots x context (`most`).
// plan_kv_resize decides what to do from the numbers; the model does it (commit / release of the physical pages, the page
// pool, the lend layout) and the engine reports the result.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace xenithium::memory {

struct KvResizeAsk {
  enum class Kind : uint8_t { blocks, fit };
  Kind kind = Kind::blocks;
  int64_t blocks = 0;        // Kind::blocks: the pool wanted, in 64-token blocks (pages)
  bool partial = false;      // go as far as the held pages / the cards' memory allow instead of refusing
  bool evict_parked = false; // shrink: first drop the parked prefix-cache sequences that hold pages above the target
};

struct KvResizeState {
  int64_t pool = 0;        // pages now
  int64_t high_water = 0;  // the lowest page count from which every page above is free
  int64_t least = 1;       // one context
  int64_t most = 0;        // slots x context: the reservation
  int64_t fit = 0;         // the pool the cards could hold now under the ceiling and the reserve (>= pool when memory is free)
  int64_t regrow = 0;      // the pool the cards hold again of a size it ran at before (<= that size): free memory under the ceiling,
                           // the graphs' room alone kept (memory/kv_sizing.hpp kv_regrow_pages); 0 = not known
};

enum class KvResizeVerdict : uint8_t { unchanged, grow, shrink, refused };

struct KvResizePlan {
  KvResizeVerdict verdict = KvResizeVerdict::unchanged;
  int64_t pages = 0;        // the pool to go to (the current one when unchanged / refused)
  bool clamped = false;     // the ask was cut to [least, most]
  bool partial = false;     // the pool lands short of the ask (held pages / memory)
  std::string reason;       // refused: why; partial or clamped: what cut it
};

inline const char *kv_resize_verdict_name(KvResizeVerdict v) {
  switch (v) {
    case KvResizeVerdict::unchanged: return "unchanged";
    case KvResizeVerdict::grow: return "grow";
    case KvResizeVerdict::shrink: return "shrink";
    case KvResizeVerdict::refused: return "refused";
  }
  return "?";
}

inline KvResizePlan plan_kv_resize(const KvResizeState &s, const KvResizeAsk &a) {
  KvResizePlan p;
  p.pages = s.pool;
  const int64_t least = std::max<int64_t>(s.least, 1), most = std::max(s.most, least);
  auto refuse = [&](std::string why) {
    p.verdict = KvResizeVerdict::refused;
    p.reason = std::move(why);
    return p;
  };
  const int64_t reach = std::max(s.fit, s.regrow);  // what a grow may take: the fit, or the way back to a size held before
  int64_t want = a.kind == KvResizeAsk::Kind::fit ? std::max(s.pool, std::min(reach, most)) : a.blocks;
  if (a.kind == KvResizeAsk::Kind::blocks) {
    if (want < least)
      return refuse("below one context: the pool holds at least " + std::to_string(least) + " blocks, " + std::to_string(want) + " asked");
    if (want > most) {
      want = most;
      p.clamped = true;
      p.reason = "cut to " + std::to_string(most) + " blocks, the slots' whole contexts";
    }
  }
  if (want == s.pool) {
    p.verdict = KvResizeVerdict::unchanged;
    return p;
  }
  if (want > s.pool) {
    if (want > reach) {
      if (!a.partial || reach <= s.pool)
        return refuse(std::to_string(want) + " blocks asked, the cards hold " + std::to_string(std::max(reach, s.pool)) +
                      " under the utilization ceiling and the reserve");
      want = reach;
      p.partial = true;
      p.reason = "grown to what the cards hold: " + std::to_string(want) + " blocks";
    }
    p.verdict = KvResizeVerdict::grow;
    p.pages = want;
    return p;
  }
  // a shrink: only free pages go
  if (s.high_water > want) {
    const int64_t floor = std::max(s.high_water, least);
    if (!a.partial || floor >= s.pool)
      return refuse("pages up to block " + std::to_string(s.high_water) + " are held (running requests, parked sequences or saves in flight): " +
                    std::to_string(want) + " blocks asked");
    want = floor;
    p.partial = true;
    p.reason = "shrunk to the held pages: " + std::to_string(want) + " blocks";
  }
  p.verdict = KvResizeVerdict::shrink;
  p.pages = want;
  return p;
}

// The VRAM a first-use graph recording may count as free while the pool is smaller than it was: the memory the pool gave back
// stays the pool's (a graph recorded into it would be the pool's next refusal). `free` is what the card reports, `hold` what the
// pool gave back, `base` what the card had free without it (free less hold, measured when the pool moved). What a tenant took
// of it, or a recording, has already left `free`, so the hold is what is still there: the recording sees `base`, as it did
// before the shrink. MiB, any unit as long as the three agree.
inline double kv_graph_free(double free, double hold, double base) {
  if (hold <= 0) return free;
  return free - std::clamp(free - base, 0.0, hold);
}

// What the pool gave back, from the books: the physical bytes it held at its largest, less what it maps now. Not the page count
// times a page: a physical object is given back whole, so the chunk that straddles the pool's end stays mapped and a shrink returns
// less than the pages it dropped (W6: 2.25 GiB of 2.74 GiB nominal at 16384 -> 8192). The hold of kv_graph_free is this, so the
// base (free less hold) stays what the card had free before the shrink instead of going negative.
inline int64_t kv_given_back_bytes(int64_t peak_phys, int64_t phys) { return std::max<int64_t>(0, peak_phys - phys); }

// What a grow back to the largest pool keeps free on a card: the graphs' room, but never more than the card had left when the pool
// stood at that size (the commit leaves what the cards have under the granule rounding, which can be less than the room: W6 left
// 41 MiB against a room of 64). `left_at_peak` < 0: not known, the room alone.
inline int64_t kv_regrow_floor_bytes(int64_t graph_room, int64_t left_at_peak) {
  return left_at_peak < 0 ? graph_room : std::clamp<int64_t>(left_at_peak, 0, graph_room);
}

// The largest page count in [lo, hi] for which `ok(pages)` holds (ok is monotone: true up to some count). lo when none above does.
template <class Ok>
inline int64_t kv_pages_within(int64_t lo, int64_t hi, Ok ok) {
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo + 1) / 2;
    if (ok(mid)) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// What the engine reports of a resize (and /runtime_control answers).
struct KvResizeResult {
  bool ok = false;           // the pool is where the ask put it (a partial landing is ok with `partial`)
  bool partial = false;
  bool clamped = false;
  std::string verdict = "refused";
  std::string reason;
  int64_t blocks_before = 0, blocks_after = 0, blocks_asked = 0;
  int64_t block_tokens = 64;
  int64_t released_bytes = 0;   // physical memory given back, per card (the tightest)
  int64_t committed_bytes = 0;  // physical memory the pool holds now, per card (the tightest)
  int evicted_parked = 0;       // parked sequences dropped for the shrink
  double ms = 0;
};

}  // namespace xenithium::memory
