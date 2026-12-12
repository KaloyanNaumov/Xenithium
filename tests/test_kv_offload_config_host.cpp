// Host-only gate: --kv-offloading-size / --kv-offloading-backend / --kv-transfer-config, vLLM's shape (model/kv_offload_plan.hpp).
//   1. off by default; the vLLM JSON subset parses to the plan, the defaults are the capped ones (64 GiB, 64 records, 1024 tokens);
//   2. the two tiers are independent capabilities, each with its own switch; all four combinations: none, the size alone (the CPU
//      primary tier, a pinned host pool), the file-system tier alone (the native --kv-fs-dir, or vLLM's secondary_tiers entry as
//      its alias), and both (the pool above the directory); the flag's size replaces the config's cpu_bytes_to_use (vLLM's rule);
//   2b. the pool is judged against the host's memory: MemAvailable less the n-gram table's page cache and the floor, refused with
//      the numbers;
//   3. every key the build does not apply is refused by name (the connector, the role, the spec, the tier type, access_mode,
//      a misspelt key); numbers are validated;
//   4. the directory holds conversations: refused when relative, under /dev/shm, inside the model directory, existing with
//      group or other access; accepted when absent or 0700.
// No GPU, no checkpoint.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "xenithium/model/kv_offload_plan.hpp"

namespace fs = std::filesystem;
using xenithium::model::KvOffloadPlan;
using xenithium::model::plan_kv_offload;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string cfg(const std::string &root, const std::string &tier_extra = "", const std::string &extra_cfg = "") {
  return "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\"" + extra_cfg +
         ",\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"" + root + "\"" + tier_extra + "}]}}";
}

// refused with a message that contains `needle`
void refused(double size, const std::string &backend, const std::string &json, const std::string &needle, const std::string &what, const std::string &model_dir = "") {
  KvOffloadPlan p;
  std::string err;
  const bool ok = plan_kv_offload(size, backend, json, model_dir, p, err);
  expect(!ok && err.find(needle) != std::string::npos, what + (ok ? " (accepted)" : " (\"" + err + "\")"));
}

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("kvoffload-cfg-" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  const std::string root = (tmp / "tier").string();
  const std::string model = (tmp / "model").string();
  fs::create_directories(model);
  ::chmod(tmp.c_str(), 0700);

  // 1. off, and the subset
  {
    KvOffloadPlan p;
    std::string err;
    expect(plan_kv_offload(0, "native", "", "", p, err) && !p.on, "nothing given: off");
    expect(plan_kv_offload(0, "", "", "", p, err) && !p.on, "an empty backend word: off");
    expect(plan_kv_offload(8, "native", cfg(root), model, p, err), "size 8 + an fs tier: accepted (" + err + ")");
    expect(p.on && p.fs && p.size_gib == 8 && p.ram_bytes == (8ull << 30) && p.root_dir == root, "the plan: 8 GiB pool, the fs tier behind it with its root_dir");
    expect(!p.max_records_given, "xen_max_records not named: not given (the pool bounds the index)");
    expect(p.max_bytes == (64ull << 30) && p.max_records == 64 && p.min_tokens == 1024, "the defaults are capped: 64 GiB, 64 records, 1024 tokens");
    expect(p.n_read_threads == 16 && p.n_write_threads == 16 && !p.threads_given && p.access_mode == "readwrite", "vLLM's defaults: 16 / 16 threads, readwrite");
    expect(plan_kv_offload(8, "native",
                           cfg(root, ",\"n_read_threads\":4,\"n_write_threads\":2,\"access_mode\":\"readwrite\",\"xen_max_bytes\":1073741824,"
                                     "\"xen_max_records\":10,\"xen_min_tokens\":256"),
                           model, p, err),
           "every key of the subset: accepted (" + err + ")");
    expect(p.n_read_threads == 4 && p.n_write_threads == 2 && p.threads_given && p.max_bytes == (1ull << 30) && p.max_records == 10 && p.max_records_given && p.min_tokens == 256,
           "the tier's keys land in the plan");
    expect(plan_kv_offload(8, "native", cfg(root, ",\"xen_max_bytes\":0,\"xen_max_records\":0"), model, p, err) && p.max_bytes == 0 && p.max_records == 0,
           "xen_max_bytes 0 / xen_max_records 0 = uncapped / unbound, asked for explicitly");
    // vLLM: the flag's size replaces the config's cpu_bytes_to_use; with the flag unset, cpu_bytes_to_use sizes it
    expect(plan_kv_offload(4, "native", cfg(root, "", ",\"cpu_bytes_to_use\":17179869184"), model, p, err) && p.size_gib == 4, "the flag's size wins over cpu_bytes_to_use");
    expect(plan_kv_offload(0, "native", cfg(root, "", ",\"cpu_bytes_to_use\":17179869184"), model, p, err) && p.on && p.fs && p.size_gib == 16,
           "no flag: cpu_bytes_to_use sizes the pool (16 GiB)");
  }

  // 2. the size alone is the CPU primary tier; the size plus the fs tier is both
  {
    KvOffloadPlan p;
    std::string err;
    expect(plan_kv_offload(8, "native", "", "", p, err), "a size alone: accepted, the CPU tier (" + err + ")");
    expect(p.on && !p.fs && p.root_dir.empty() && p.size_gib == 8 && p.ram_bytes == (8ull << 30), "size alone: on, 8 GiB pool, no fs tier, no directory");
    expect(plan_kv_offload(8, "", "", "", p, err) && p.on && !p.fs, "size alone with an empty backend word: the same");
    expect(plan_kv_offload(8, "native", "{\"kv_connector\":\"OffloadingConnector\"}", "", p, err) && p.on && !p.fs,
           "a connector object with a size and no tiers: the CPU tier alone");
    expect(plan_kv_offload(0, "native", "{\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":8589934592}}", "", p, err) && p.on && !p.fs && p.size_gib == 8,
           "cpu_bytes_to_use alone sizes the CPU tier (8 GiB)");
    expect(plan_kv_offload(0.125, "native", "", "", p, err) && p.on, "0.125 GiB is the least pool");
    expect(plan_kv_offload(8, "native", cfg(root), model, p, err) && p.on && p.ram && p.fs && p.ram_bytes == (8ull << 30) && p.root_dir == root,
           "size plus the fs tier (the alias): both (" + err + ")");
  }

  // 2a. the four combinations, by their own switches
  {
    using xenithium::model::KvFsNative;
    KvOffloadPlan p;
    std::string err;
    const std::string nroot = (tmp / "native-tier").string();
    KvFsNative none;
    expect(plan_kv_offload(0, "native", "", model, none, p, err) && !p.on && !p.ram && !p.fs, "none: nothing named, off");
    expect(plan_kv_offload(8, "native", "", model, none, p, err) && p.on && p.ram && !p.fs && p.ram_bytes == (8ull << 30), "RAM only: the size alone");
    KvFsNative n{nroot, 64, 0, 1024};
    expect(plan_kv_offload(0, "native", "", model, n, p, err) && p.on && !p.ram && p.fs && p.root_dir == nroot && p.ram_bytes == 0,
           "NVMe only, native switch: --kv-fs-dir alone, no size needed (" + err + ")");
    expect(p.max_bytes == (64ull << 30) && p.max_records == 0 && p.max_records_given && p.min_tokens == 1024, "its settings: 64 GiB cap, no record bound, 1024 tokens");
    expect(plan_kv_offload(0, "native", cfg(root), model, none, p, err) && p.on && !p.ram && p.fs && p.root_dir == root && p.max_records == 64 && !p.max_records_given,
           "NVMe only, the alias: secondary_tiers alone, no size needed, T1b's defaults (64 records)");
    expect(plan_kv_offload(8, "native", "", model, n, p, err) && p.on && p.ram && p.fs && p.root_dir == nroot && p.ram_bytes == (8ull << 30),
           "RAM + NVMe, native switches: size and --kv-fs-dir");
    expect(plan_kv_offload(8, "native", cfg(root), model, none, p, err) && p.on && p.ram && p.fs, "RAM + NVMe, the alias: size and secondary_tiers");
    KvFsNative capped{nroot, 0, 10, 4096};
    expect(plan_kv_offload(0, "native", "", model, capped, p, err) && p.max_bytes == 0 && p.max_records == 10 && p.min_tokens == 4096, "--kv-fs-gib 0 = uncapped; records and min tokens land");
    // the tier's own I/O: threads, staging, queue depth (vLLM's n_read_threads / n_write_threads are applied), several directories
    expect(p.n_read_threads == 16 && p.n_write_threads == 16 && p.stage_bytes == (4096ull << 20) && p.queue_depth == 16 && p.root_dirs.size() == 1,
           "native defaults: 16 / 16 threads, 4 GiB of staging a side, queue depth 16, one directory");
    KvFsNative io{nroot, 64, 0, 1024, 4, 2, 512, 3};
    expect(plan_kv_offload(0, "native", "", model, io, p, err) && p.n_read_threads == 4 && p.n_write_threads == 2 && p.stage_bytes == (512ull << 20) && p.queue_depth == 3,
           "--kv-fs-read-threads / --kv-fs-write-threads / --kv-fs-stage-mib / --kv-fs-queue-depth land in the plan (" + err + ")");
    KvFsNative zero{nroot, 64, 0, 1024, 0, 2, 512, 3};
    expect(!plan_kv_offload(0, "native", "", model, zero, p, err) && err.find("--kv-fs-read-threads") != std::string::npos, "zero reader threads are refused, naming the flag");
    KvFsNative tiny{nroot, 64, 0, 1024, 4, 2, 8, 3};
    expect(!plan_kv_offload(0, "native", "", model, tiny, p, err) && err.find("--kv-fs-stage-mib") != std::string::npos, "staging under 64 MiB is refused, naming the flag");
    const std::string second = (tmp / "native-tier-2").string();
    KvFsNative multi{nroot + "," + second, 64, 0, 1024};
    expect(plan_kv_offload(0, "native", "", model, multi, p, err) && p.root_dirs.size() == 2 && p.root_dirs[0] == nroot && p.root_dirs[1] == second && p.root_dir == nroot,
           "--kv-fs-dir takes a comma-separated list: two directories, the first is the tier's own (" + err + ")");
    KvFsNative dup{nroot + "," + nroot, 64, 0, 1024};
    expect(!plan_kv_offload(0, "native", "", model, dup, p, err) && err.find("named twice") != std::string::npos, "a directory named twice in the list is refused");
    KvFsNative bad2{nroot + ",relative", 64, 0, 1024};
    expect(!plan_kv_offload(0, "native", "", model, bad2, p, err) && err.find("absolute") != std::string::npos, "every directory of the list is judged by the directory rules");
    // naming the tier twice, bad numbers, the directory rules still hold
    expect(!plan_kv_offload(0, "native", cfg(root), model, n, p, err) && err.find("named twice") != std::string::npos, "--kv-fs-dir and a secondary_tiers entry: refused as one tier named twice (" + err + ")");
    KvFsNative neg{nroot, -1, 0, 1024};
    expect(!plan_kv_offload(0, "native", "", model, neg, p, err) && err.find("--kv-fs-gib") != std::string::npos, "a negative --kv-fs-gib is refused");
    KvFsNative rel{"relative/dir", 64, 0, 1024};
    expect(!plan_kv_offload(0, "native", "", model, rel, p, err) && err.find("absolute") != std::string::npos, "a relative --kv-fs-dir is refused");
    KvFsNative shm{"/dev/shm/kv", 64, 0, 1024};
    expect(!plan_kv_offload(0, "native", "", model, shm, p, err) && err.find("/dev/shm") != std::string::npos, "--kv-fs-dir under /dev/shm is refused");
    expect(!plan_kv_offload(0.05, "native", "", model, n, p, err) && err.find("least the CPU tier takes") != std::string::npos, "a pool under 0.125 GiB is refused even with the directory named");
    expect(!plan_kv_offload(0, "lmcache", "", model, n, p, err), "the lmcache backend is refused with the directory named");
  }
  refused(0, "native", "{\"kv_connector\":\"OffloadingConnector\"}", "nothing to offload to", "a connector with nothing in it: refused");
  refused(0.05, "native", "", "least the CPU tier takes", "a pool under 0.125 GiB is refused");
  refused(0.05, "native", cfg(root), "least the CPU tier takes", "a pool under 0.125 GiB is refused with the fs tier too");
  refused(8, "lmcache", "", "native backend only", "--kv-offloading-backend lmcache is refused");
  refused(8, "lmcache", cfg(root), "native backend only", "--kv-offloading-backend lmcache is refused with the fs tier too");
  refused(-1, "native", "", "size in GiB >= 0", "a negative size is refused");

  // 2b. the pool against the host's memory (pure arithmetic over what /proc/meminfo would say)
  {
    using xenithium::model::check_kv_ram_tier;
    using xenithium::model::KvRamBudget;
    constexpr uint64_t G = 1ull << 30;
    KvRamBudget b;
    b.mem_total = 250 * G;
    b.mem_available = 200 * G;
    b.ple_cache_bytes = 95 * G;
    std::string e;
    expect(check_kv_ram_tier(32 * G, b, e), "32 GiB beside a 95 GiB table cache and the 16 GiB floor in 200 GiB available fits");
    expect(check_kv_ram_tier(89 * G, b, e), "89 GiB is exactly what fits (200 - 95 - 16)");
    expect(!check_kv_ram_tier(90 * G, b, e), "90 GiB does not fit");
    expect(e.find("90.00 GiB") != std::string::npos && e.find("200.00 GiB") != std::string::npos && e.find("95.00 GiB") != std::string::npos &&
               e.find("16.00 GiB") != std::string::npos && e.find("89.00 GiB") != std::string::npos,
           "the refusal names what is asked, what is available, the table's cache, the floor and the largest pool that fits (\"" + e + "\")");
    b.ple_cache_bytes = 0;
    expect(check_kv_ram_tier(120 * G, b, e), "with no table cache to protect, 120 GiB fits in 200 GiB less the floor");
    b.mem_available = 10 * G;
    expect(!check_kv_ram_tier(1 * G, b, e) && e.find("0.00 GiB") != std::string::npos, "an available memory below the floor: nothing fits, the largest pool is 0");
    uint64_t t = 0, a = 0;
    expect(!xenithium::model::read_host_memory(t, a) || (t > 0 && a > 0 && a <= t), "read_host_memory: a true answer carries MemTotal and MemAvailable (the chroot has no /proc: false is fine)");
  }

  // 3. the subset is closed
  refused(8, "native", "[1]", "not a JSON object", "a JSON array is refused");
  refused(8, "native", "{not json", "not a JSON object", "bad JSON is refused");
  refused(8, "native", "{\"kv_connector\":\"LMCacheMPConnector\"}", "kv_connector must be \"OffloadingConnector\"", "another connector is refused");
  refused(8, "native", "{\"kv_role\":\"kv_producer\"}", "kv_role must be \"kv_both\"", "another role is refused");
  refused(8, "native", "{\"kv_ip\":\"x\"}", "the key \"kv_ip\"", "an unknown top-level key is refused by name");
  refused(8, "native", "{\"kv_connector_extra_config\":{\"block_size\":64}}", "the key \"block_size\"", "an unknown extra-config key is refused by name");
  refused(8, "native", "{\"kv_connector_extra_config\":{\"spec_name\":\"CPUOffloadingSpec\"}}", "spec_name must be \"TieringOffloadingSpec\"", "another spec is refused");
  refused(8, "native", cfg(root, ",\"enable_kv_events\":true"), "the key \"enable_kv_events\"", "an unknown tier key is refused by name");
  refused(8, "native", cfg(root, ",\"xen_max_byte\":1"), "the key \"xen_max_byte\"", "a misspelt xen_ key is refused");
  refused(8, "native", cfg(root, ",\"access_mode\":\"read\""), "not in this build", "access_mode read is refused");
  refused(8, "native", cfg(root, ",\"access_mode\":\"rw\""), "must be \"read\", \"write\" or \"readwrite\"", "a bad access_mode is refused");
  refused(8, "native", cfg(root, ",\"n_write_threads\":0"), "n_write_threads must be an integer >= 1", "zero threads are refused");
  refused(8, "native", cfg(root, ",\"xen_max_bytes\":-5"), "xen_max_bytes must be an integer >= 0", "a negative cap is refused");
  refused(8, "native", cfg(root, ",\"xen_min_tokens\":1.5"), "xen_min_tokens must be an integer >= 0", "a fractional token count is refused");
  refused(8, "native", "{\"kv_connector_extra_config\":{\"secondary_tiers\":[{\"type\":\"kvcr\",\"root_dir\":\"/x\"}]}}", "type must be \"fs\"", "another tier type is refused");
  refused(8, "native",
          "{\"kv_connector_extra_config\":{\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"/a\"},{\"type\":\"fs\",\"root_dir\":\"/b\"}]}}",
          "exactly one tier", "two tiers are refused");
  refused(8, "native", "{\"kv_connector_extra_config\":{\"secondary_tiers\":[{\"type\":\"fs\"}]}}", "root_dir is required", "a tier without root_dir is refused");

  // 4. the directory
  refused(8, "native", cfg("relative/dir"), "must be an absolute path", "a relative root_dir is refused");
  refused(8, "native", cfg("/dev/shm/kv"), "under /dev/shm", "/dev/shm is refused");
  refused(8, "native", cfg(model + "/kv"), "inside the model directory", "a root_dir inside the model directory is refused", model);
  refused(8, "native", cfg(model), "inside the model directory", "the model directory itself is refused", model);
  {
    KvOffloadPlan p;
    std::string err;
    expect(plan_kv_offload(8, "native", cfg((tmp / "model-kv").string()), model, p, err), "a sibling of the model directory is fine (" + err + ")");
    const std::string open = (tmp / "open").string();
    fs::create_directories(open);
    ::chmod(open.c_str(), 0755);
    refused(8, "native", cfg(open), "accessible by group or others", "an existing 0755 directory is refused");
    ::chmod(open.c_str(), 0700);
    expect(plan_kv_offload(8, "native", cfg(open), model, p, err), "the same directory at 0700 is accepted (" + err + ")");
    const std::string file = (tmp / "afile").string();
    if (FILE *f = std::fopen(file.c_str(), "w")) std::fclose(f);
    refused(8, "native", cfg(file), "not a directory", "a root_dir that is a file is refused");
  }

  std::error_code ec;
  fs::remove_all(tmp, ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
