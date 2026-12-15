// Xenithium · the step-graph cache's events, for the engine's stats (the server turns them into xenithium:graph_*).
// vLLM has no counterpart (it has no recorded step graphs), so the names keep the `xenithium:` prefix.
//
// A model that keeps recorded graphs (decode steps, the drafter's passes, prompt calls, speculative verifies) holds one
// GraphTrail per cache: the engine thread alone records, evicts and reads it, so nothing here locks. The trail remembers
// the keys it evicted, which is how a recording of a shape that had been recorded before reads as "re-recorded".
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <set>

namespace xenithium::core {

// What a graph is for. The label `kind` of xenithium:graph_*_total and xenithium:graphs_resident.
enum class GraphKind : uint8_t { decode = 0, drafter = 1, prefill = 2, verify = 3 };
inline constexpr int kGraphKinds = 4;
inline constexpr const char *graph_kind_name(int k) {
  constexpr const char *names[kGraphKinds] = {"decode", "drafter", "prefill", "verify"};
  return k >= 0 && k < kGraphKinds ? names[k] : "";
}

struct GraphCounts {
  uint64_t recorded = 0;    // recordings completed (first capture of a shape, and every capture after an eviction)
  uint64_t evicted = 0;     // graphs dropped from the cache (LRU at a cap, or for VRAM room)
  uint64_t rerecorded = 0;  // recordings of a shape that had been evicted before (a subset of `recorded`)
  uint32_t resident = 0;    // graphs held now (a gauge: recordings less evictions)
  GraphCounts &operator+=(const GraphCounts &o) {
    recorded += o.recorded, evicted += o.evicted, rerecorded += o.rerecorded, resident += o.resident;
    return *this;
  }
};

struct GraphCacheInfo {
  GraphCounts kind[kGraphKinds];  // by GraphKind
  GraphCounts &of(GraphKind k) { return kind[static_cast<int>(k)]; }
  const GraphCounts &of(GraphKind k) const { return kind[static_cast<int>(k)]; }
};

// The events of one graph cache whose entries are keyed by `Key` (ordered). Engine thread only.
template <class Key>
class GraphTrail {
 public:
  void recorded(GraphKind k, const Key &key) {
    GraphCounts &n = n_[static_cast<int>(k)];
    ++n.recorded;
    ++n.resident;
    if (gone_[static_cast<int>(k)].erase(key)) ++n.rerecorded;
  }
  void evicted(GraphKind k, const Key &key) {
    const int i = static_cast<int>(k);
    ++n_[i].evicted;
    if (n_[i].resident > 0) --n_[i].resident;
    if (gone_[i].size() >= kGoneMax) gone_[i].clear();  // bounded: past it a shape evicted long ago reads as new
    gone_[i].insert(key);
  }
  const GraphCounts &counts(GraphKind k) const { return n_[static_cast<int>(k)]; }

 private:
  static constexpr size_t kGoneMax = 8192;
  GraphCounts n_[kGraphKinds];
  std::set<Key> gone_[kGraphKinds];
};

// A card the KV pool filled has no VRAM for a recording: one that finds none fails (level_zero
// UR_RESULT_ERROR_OUT_OF_RESOURCES) and, uncaught, ends the engine. Below `room_mib` of free VRAM on the tighter card
// (free_mib < 0: unknown, nothing to judge) a new graph replaces one held: a destroyed graph's memory goes back to the
// driver's pool, which the next recording reuses. Returns how many to drop first (0 or 1; never the last one's absence).
inline size_t graphs_to_drop_for_room(double free_mib, double room_mib, size_t held) {
  return free_mib >= 0 && free_mib < room_mib && held > 0 ? 1 : 0;
}

// Record a graph; when the recording fails, drop every held graph (`drop_all`) and try once more; when that fails too,
// `on_fail(what)` and an empty result: the caller runs the work without a graph. Only std::exception is caught (a
// sycl::exception is one); the retry has the whole pool the dropped graphs held.
template <class Entry, class Record, class DropAll, class OnFail>
std::optional<Entry> record_with_room(Record &&record, DropAll &&drop_all, OnFail &&on_fail) {
  try {
    return record();
  } catch (const std::exception &) {
    drop_all();
  }
  try {
    return record();
  } catch (const std::exception &y) {
    on_fail(y.what());
    return std::nullopt;
  }
}

}  // namespace xenithium::core
