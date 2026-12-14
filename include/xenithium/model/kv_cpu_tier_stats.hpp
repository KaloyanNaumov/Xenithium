// Xenithium · the CPU primary tier's numbers, in the shapes vLLM's CPU offloading manager publishes them
// (vllm/v1/kv_offload/cpu/common.py CPUOffloadingMetrics, cpu/manager.py get_stats, cpu/spec.py build_metric_definitions).
// Plain data with no dependencies: the byte store (model/kv_spill.hpp) fills it, the engine's Stats carries it and
// /metrics (server/kv_offload_metrics.hpp) prints it.
//
// A "chunk" here is one slot of the pinned arena (KvCpuTierStats::chunk_bytes). vLLM's chunk is a run of GPU blocks; a
// record of this store (one sequence's KV image or its snapshot) takes as many slots as it has bytes for, so the
// occupancy gauges divide by the slot count, as vLLM's divide by cpu_num_chunks.
#pragma once

#include <cstdint>
#include <iterator>

namespace xenithium::model {

// One slot of the pinned pool (the store's unit; a record takes as many as its bytes need).
inline constexpr uint64_t kCpuSlotBytes = 2ull << 20;

// vllm/v1/kv_offload/cpu/spec.py
inline constexpr double kCpuAllocationSizeBounds[] = {1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144};
inline constexpr double kCpuChunkAgeBounds[] = {1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 14400, 86400};
inline constexpr double kCpuFirstDemandBounds[] = {0.1, 0.5, 1, 5, 15, 60, 300, 1800, 3600, 14400};

// A histogram that is plain counters (the store has no Stats of the engine): `bucket[i]` per bucket, not cumulative, the
// last is +Inf.
template <const auto &Bounds>
struct CpuHist {
  static constexpr int kBounds = static_cast<int>(std::size(Bounds));
  static constexpr const auto &bounds = Bounds;
  uint64_t bucket[kBounds + 1] = {};
  double sum = 0;
  uint64_t count = 0;
  void observe(double v) {
    int i = 0;
    while (i < kBounds && v > Bounds[i]) ++i;
    ++bucket[i];
    sum += v;
    ++count;
  }
};

struct KvCpuTierStats {
  bool on = false;
  uint64_t chunk_bytes = 0;  // one arena slot
  uint64_t num_chunks = 0;   // slots in the arena (vllm cpu_num_chunks)
  uint64_t resident_chunks = 0;       // allocated: committed records and records being written
  uint64_t write_pinned_chunks = 0;   // slots of the records being written now
  uint64_t read_pinned_chunks = 0;    // slots of the records being read now
  uint64_t evicted_used_chunks = 0;   // vllm:kv_offload_cpu_chunk_evictions{ever_used="true"}: slots a reload had asked for
  uint64_t evicted_unused_chunks = 0; // ... {ever_used="false"}
  uint64_t allocation_failures = 0;   // vllm:kv_offload_allocation_failure: stores the arena could not take (the record cannot fit, nothing left to give up)
  uint64_t demoted_chunks = 0;        // slots whose record moved on to the file-system tier instead of going (a subset of the evictions)
  CpuHist<kCpuAllocationSizeBounds> allocation_size;       // slots asked per store
  CpuHist<kCpuChunkAgeBounds> lifetime_eviction;           // seconds a residency lasted, at its capacity eviction
  CpuHist<kCpuChunkAgeBounds> idle_before_evict;           // seconds since the last demand, for an evicted record that was used
  CpuHist<kCpuFirstDemandBounds> time_to_first_demand;     // seconds from ready to the first demand
};

}  // namespace xenithium::model
