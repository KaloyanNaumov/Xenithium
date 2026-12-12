// Xenithium · the KV offloading tiers' numbers, in the shapes vLLM's offloading metrics take
// (vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py, vllm/v1/kv_offload/tiering/base.py), so that
// /metrics feeds the same Prometheus series and the same dashboards.
//
// The tiers here: the CPU primary tier is a pinned host-RAM pool that retains what the cards give up (vLLM's native
// backend, --kv-offloading-size); the file system is the one optional secondary tier (`fs`) behind it. A record is one
// sequence's state at one position (a recurrent snapshot and the KV image of [0, pos)); it counts as one "chunk" in the
// tiering counters (design: runs/.../P-bline-port-plan.md §3, XK-extensible-kv.md §3 XK4).
#pragma once

#include <cstdint>
#include <string>

#include "xenithium/model/kv_cpu_tier_stats.hpp"

namespace xenithium::core {

// vLLM's TRANSFER_SIZE_BUCKETS (bytes), for vllm:kv_offload_{store,load}_size.
inline constexpr double kOffloadSizeBounds[] = {1e6, 5e6, 10e6, 20e6, 40e6, 60e6, 80e6, 100e6, 150e6, 200e6};

// Cumulative transfer counters of the model's offload store (StepModel::spill_io), since the store opened. "store" and
// "load" are the GPU <-> offload-buffer side (vllm:kv_offload_store_* / _load_*); "tier" is the offload buffer <-> file
// system side (vllm:kv_offload_tiering_write_* / _read_*, label tier="1:fs").
struct KvOffloadIo {
  uint64_t store_bytes = 0, load_bytes = 0;
  double store_s = 0, load_s = 0;
  uint64_t tier_write_bytes = 0, tier_read_bytes = 0;
  double tier_write_s = 0, tier_read_s = 0;
  uint64_t stores_dropped = 0;  // saves that did not commit (the writer failed, the snapshot record was gone, no buffer)
  // Writes of the file-system tier dropped because its bounded staging or its queue was full (vLLM's
  // vllm:kv_offload_tiering_backpressure_stores_dropped): the engine thread never waits for the writers, the record is not
  // stored and the sequence's next turn prefills cold. Counts a save refused at the writer's door and a demotion the RAM tier
  // dropped instead of staging.
  uint64_t backpressure_dropped = 0;
  // The I/O workers' queues now (gauges, not cumulative): records staged or being written, the staging they hold; records
  // read ahead or being read ahead, the staging they hold (xenithium:kv_offload_fs_*).
  uint64_t write_queue_records = 0, write_staged_bytes = 0, read_queue_records = 0, read_staged_bytes = 0;
  // Saves of a slot's KV image into the CPU tier made off the engine thread (StepModel::kv_spill_async): how many, the wall
  // seconds they took summed (the worker's time, not the scheduler's), the seconds the scheduler waited for one (the engine
  // needed pages a save still held; expect 0 unless the pool is under pressure), and the saves in flight now (a gauge).
  uint64_t saves_async = 0;
  double save_wall_s = 0, save_wait_s = 0;
  uint64_t saves_inflight = 0;
};

// What vllm:kv_offload_config_info carries as labels: the static configuration of this engine's offload tiers.
struct KvOffloadInfo {
  bool on = false;
  bool ram_on = false;                   // the CPU primary tier is on
  bool fs_on = false;                    // the file-system tier is on
  uint64_t cpu_kv_cache_size_bytes = 0;  // --kv-offloading-size (the pool's slots, in bytes)
  uint64_t cpu_num_chunks = 0;           // the pool's slots
  int64_t cpu_blocks_per_chunk = 0;      // 0: a record is not block-addressed (a slot is a run of bytes, not of KV blocks)
  int64_t cpu_kv_cache_size_tokens = -1; // KV tokens the pool holds (its bytes over the cards' bytes per token); -1 = unknown
  std::string tier_type = "fs";          // the secondary tier's type
  std::string access_mode = "readwrite";
  int n_read_threads = 0, n_write_threads = 0;  // the reader / writer threads of the file-system tier (vLLM's names; applied)
  int queue_depth = 0;                          // records in flight to the writers at most
  uint64_t stage_bytes = 0;                     // the bound of each side's staging (writes, read-ahead)
  int n_dirs = 0;                               // directories the tier stripes over
  uint64_t max_bytes = 0;                // xen_max_bytes
  int max_records = 0;                   // xen_max_records
  int64_t min_tokens = 0;                // xen_min_tokens
};

}  // namespace xenithium::core
