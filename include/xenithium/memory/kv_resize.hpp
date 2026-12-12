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
  int64_t want = a.kind == KvResizeAsk::Kind::fit ? std::max(s.pool, std::min(s.fit, most)) : a.blocks;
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
    if (want > s.fit) {
      if (!a.partial || s.fit <= s.pool)
        return refuse(std::to_string(want) + " blocks asked, the cards hold " + std::to_string(std::max(s.fit, s.pool)) +
                      " under the utilization ceiling and the reserve");
      want = s.fit;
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
