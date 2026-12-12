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
// What this build does with it (design: P-bline-port-plan.md §3):
//   - the CPU primary tier is not here yet (a pinned pool that retains records): `--kv-offloading-size` sizes the pinned
//     offload buffer the file-system tier is written and read through (the background writer's staging chunks), a
//     pass-through stage. So the size alone (a CPU-only configuration) is refused, and so is a tier without a size.
//   - the file-system tier is the store of model/kv_spill.hpp: one file per record, a record = one sequence's state at one
//     position, matched by token history. vLLM's fs tier is uncapped; ours is capped by default (`xen_max_bytes`, 64 GiB;
//     0 = uncapped) and bounded in records (`xen_max_records`, 64; 0 = no bound); `xen_min_tokens` (1024) skips sequences
//     too short to be worth a write. These three have no vLLM counterpart and carry its `xen_` prefix.
//   - n_read_threads / n_write_threads are accepted as vLLM spells them and reported in vllm:kv_offload_config_info; the
//     store reads on the engine thread and writes on one background thread, so the numbers do not change the I/O.
//   - the directory holds users' prompts and replies: it must be absolute, not inside the model directory, not on a
//     shared mount (NFS, SMB, Ceph, FUSE ...), not /dev/shm; the store itself then refuses one that is not the server's
//     own or is reachable by group or others.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace xenithium::model {

inline constexpr uint64_t kKvOffloadDefaultMaxBytes = 64ull << 30;  // the tier's byte cap when the config names none
inline constexpr double kKvOffloadMinGiB = 0.125;                    // the pinned offload buffer: at least two 64 MiB staging chunks

struct KvOffloadPlan {
  bool on = false;
  double size_gib = 0;       // --kv-offloading-size (or the config's cpu_bytes_to_use)
  uint64_t stage_bytes = 0;  // the same in bytes: the pinned offload buffer
  std::string root_dir;      // the fs tier's directory
  std::string access_mode = "readwrite";
  int n_read_threads = 16, n_write_threads = 16;  // vLLM's defaults
  bool threads_given = false;                     // the config named one of them
  uint64_t max_bytes = kKvOffloadDefaultMaxBytes;
  int max_records = 64;
  int64_t min_tokens = 1024;
};

// Parses and judges the three settings. `size_gib` 0 = the flag is unset. true: `out` holds the plan (out.on false = no
// offloading asked for); false: `err` says why it is refused, naming the key. `model_dir` is the checkpoint's folder
// (the tier's directory may not sit inside it); empty = not checked.
[[nodiscard]] bool plan_kv_offload(double size_gib, std::string_view backend, std::string_view transfer_config, std::string_view model_dir,
                                   KvOffloadPlan &out, std::string &err);

// The directory rules alone (also what plan_kv_offload applies to `root_dir`): absolute, not under /dev/shm, not inside
// `model_dir`, not on a shared mount, and when it exists a directory of the server's own with no group or other access.
[[nodiscard]] bool check_kv_offload_dir(const std::string &root_dir, std::string_view model_dir, std::string &err);

}  // namespace xenithium::model
