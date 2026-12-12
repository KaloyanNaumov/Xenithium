// Xenithium · KV offloading's configuration, in vLLM's shape (host only; the server's --kv-offloading-size,
// --kv-offloading-backend and --kv-transfer-config, parsed once and judged here).
//
// vLLM (vllm/config/cache.py, vllm/config/vllm.py _post_init_kv_transfer_config): `--kv-offloading-size GiB` turns offloading
// on and sizes the CPU primary tier (`cpu_bytes_to_use` of the OffloadingConnector); `--kv-offloading-backend` picks the
// engine behind it (native | lmcache); `--kv-transfer-config` is the connector's JSON, whose `kv_connector_extra_config`
// carries `secondary_tiers`: the tiers behind the CPU one (type `fs`: root_dir, n_read_threads, n_write_threads,
// access_mode). This line takes that JSON as a subset and refuses every key it does not apply.
//
//   --kv-offloading-size 8
//   --kv-offloading-backend native
//   --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":
//       {"spec_name":"TieringOffloadingSpec","secondary_tiers":[{"type":"fs","root_dir":"/var/lib/xenithium/kv",
//        "n_read_threads":16,"n_write_threads":16,"access_mode":"readwrite",
//        "xen_max_bytes":68719476736,"xen_max_records":64,"xen_min_tokens":1024}]}}'
//
// What this build does with it (design: XK-extensible-kv.md §3 XK4, P-bline-port-plan.md §3). The two tiers are independent
// capabilities, each with its own switch; all four combinations run (none, CPU, file system, CPU + file system):
//   - the CPU tier is on when `--kv-offloading-size` is > 0. The file-system tier is on when `--kv-fs-dir` names a directory (the
//     native switch, with `--kv-fs-gib`, `--kv-fs-records`, `--kv-fs-min-tokens`) or when `--kv-transfer-config` has a `secondary_tiers`
//     entry of type `fs` (vLLM's spelling, accepted as the alias; naming the tier both ways is refused). Neither needs the other.
//   - `--kv-offloading-size` is the CPU primary tier: a pinned host-RAM pool, allocated once at start, that retains the
//     KV pages and the snapshot state of sequences the cards give up (a parked conversation evicted for pages, a preempted
//     request) and reloads them over PCIe when the next request starts with the same tokens, instead of prefilling them
//     again. As in vLLM it does not extend the live pool. The pool is checked against MemAvailable (check_kv_ram_tier).
//   - with both on, the file-system tier sits behind the pool: a record the RAM tier would drop is written to a file first, and
//     stays reloadable from there. The file-system tier alone is the directory store of model/kv_spill.hpp (T1b): records written
//     to files from the cards, its pinned staging from XEN_SPILL_ASYNC / XEN_SPILL_STAGE_MIB.
//     vLLM's fs tier is uncapped; ours is capped by default (`xen_max_bytes`, 64 GiB; 0 = uncapped) and bounded in records
//     (`xen_max_records`; the RAM-only tier has no record bound, the pool is its bound); `xen_min_tokens` (1024) skips
//     sequences too short to be worth a write. These three have no vLLM counterpart and carry its `xen_` prefix.
//   - n_read_threads / n_write_threads are accepted as vLLM spells them and reported in vllm:kv_offload_config_info; the
//     store reads on the engine thread, so the numbers do not change the I/O.
//   - the directory holds users' prompts and replies: it must be absolute, not inside the model directory, not on a
//     shared mount (NFS, SMB, Ceph, FUSE ...), not /dev/shm; the store itself then refuses one that is not the server's
//     own or is reachable by group or others.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace xenithium::model {

inline constexpr uint64_t kKvOffloadDefaultMaxBytes = 64ull << 30;  // the tier's byte cap when the config names none
inline constexpr double kKvOffloadMinGiB = 0.125;                    // the CPU tier: at least 0.125 GiB
inline constexpr uint64_t kKvRamFloorBytes = 16ull << 30;            // host memory the pool leaves free (the estate's ramguard floor)

struct KvOffloadPlan {
  bool on = false;           // offloading asked for: the CPU tier, the file-system tier, or both
  bool ram = false;          // the CPU primary tier (--kv-offloading-size > 0)
  bool fs = false;           // the file-system tier (--kv-fs-dir, or the secondary_tiers alias)
  double size_gib = 0;       // --kv-offloading-size (or the config's cpu_bytes_to_use)
  uint64_t ram_bytes = 0;    // the same in bytes: the pinned host pool
  std::string root_dir;      // the fs tier's directory (empty without the fs tier)
  std::string access_mode = "readwrite";
  int n_read_threads = 16, n_write_threads = 16;  // vLLM's defaults
  bool threads_given = false;                     // the config named one of them
  uint64_t max_bytes = kKvOffloadDefaultMaxBytes;
  int max_records = 64;
  bool max_records_given = false;  // the config named xen_max_records (else the RAM-only tier is bound by its pool alone)
  int64_t min_tokens = 1024;
};

// Parses and judges the three settings. `size_gib` 0 = the flag is unset. true: `out` holds the plan (out.on false = no
// offloading asked for); false: `err` says why it is refused, naming the key. `model_dir` is the checkpoint's folder
// (the tier's directory may not sit inside it); empty = not checked.
[[nodiscard]] bool plan_kv_offload(double size_gib, std::string_view backend, std::string_view transfer_config, std::string_view model_dir,
                                   KvOffloadPlan &out, std::string &err);

// The native switch of the file-system tier (--kv-fs-dir and its settings); dir empty = not named this way.
struct KvFsNative {
  std::string dir;
  double gib = 64;             // the directory's byte cap (0 = uncapped)
  long long records = 0;       // sequences held (0 = no bound: the byte cap and the pool bound them)
  long long min_tokens = 1024;
};
[[nodiscard]] bool plan_kv_offload(double size_gib, std::string_view backend, std::string_view transfer_config, std::string_view model_dir,
                                   const KvFsNative &fs, KvOffloadPlan &out, std::string &err);

// What the host has, for check_kv_ram_tier.
struct KvRamBudget {
  uint64_t mem_total = 0;      // MemTotal
  uint64_t mem_available = 0;  // MemAvailable (free memory plus the page cache that can be dropped)
  uint64_t ple_cache_bytes = 0;  // the n-gram (PLE) table's page cache the engine reads rows from (0 = none)
  uint64_t floor_bytes = kKvRamFloorBytes;
};

// MemTotal / MemAvailable of /proc/meminfo; false when it cannot be read.
[[nodiscard]] bool read_host_memory(uint64_t &mem_total, uint64_t &mem_available);

// The pinned pool must leave the PLE table's page cache and the floor in what the host still has available: pinning takes
// memory the page cache would otherwise keep, and a PLE table that no longer stays cached is read from the drive on every
// step. false: the pool does not fit; `err` carries the numbers (what is asked, what is available, what is reserved, the
// largest size that fits).
[[nodiscard]] bool check_kv_ram_tier(uint64_t ram_bytes, const KvRamBudget &b, std::string &err);

// The directory rules alone (also what plan_kv_offload applies to `root_dir`): absolute, not under /dev/shm, not inside
// `model_dir`, not on a shared mount, and when it exists a directory of the server's own with no group or other access.
[[nodiscard]] bool check_kv_offload_dir(const std::string &root_dir, std::string_view model_dir, std::string &err);

}  // namespace xenithium::model
