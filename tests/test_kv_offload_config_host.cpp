// Host-only gate: --kv-offloading-size / --kv-offloading-backend / --kv-transfer-config, vLLM's shape (model/kv_offload_plan.hpp).
//   1. off by default; the vLLM JSON subset parses to the plan, the defaults are the capped ones (64 GiB, 64 records, 1024 tokens);
//   2. the CPU primary tier is not in this build: a size without the fs tier is refused with its reason, and so is the tier
//      without a size; the flag's size replaces the config's cpu_bytes_to_use (vLLM's rule);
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
    expect(p.on && p.size_gib == 8 && p.stage_bytes == (8ull << 30) && p.root_dir == root, "the plan: 8 GiB, the root_dir");
    expect(p.max_bytes == (64ull << 30) && p.max_records == 64 && p.min_tokens == 1024, "the defaults are capped: 64 GiB, 64 records, 1024 tokens");
    expect(p.n_read_threads == 16 && p.n_write_threads == 16 && !p.threads_given && p.access_mode == "readwrite", "vLLM's defaults: 16 / 16 threads, readwrite");
    expect(plan_kv_offload(8, "native",
                           cfg(root, ",\"n_read_threads\":4,\"n_write_threads\":2,\"access_mode\":\"readwrite\",\"xen_max_bytes\":1073741824,"
                                     "\"xen_max_records\":10,\"xen_min_tokens\":256"),
                           model, p, err),
           "every key of the subset: accepted (" + err + ")");
    expect(p.n_read_threads == 4 && p.n_write_threads == 2 && p.threads_given && p.max_bytes == (1ull << 30) && p.max_records == 10 && p.min_tokens == 256,
           "the tier's keys land in the plan");
    expect(plan_kv_offload(8, "native", cfg(root, ",\"xen_max_bytes\":0,\"xen_max_records\":0"), model, p, err) && p.max_bytes == 0 && p.max_records == 0,
           "xen_max_bytes 0 / xen_max_records 0 = uncapped / unbound, asked for explicitly");
    // vLLM: the flag's size replaces the config's cpu_bytes_to_use; with the flag unset, cpu_bytes_to_use sizes it
    expect(plan_kv_offload(4, "native", cfg(root, "", ",\"cpu_bytes_to_use\":17179869184"), model, p, err) && p.size_gib == 4, "the flag's size wins over cpu_bytes_to_use");
    expect(plan_kv_offload(0, "native", cfg(root, "", ",\"cpu_bytes_to_use\":17179869184"), model, p, err) && p.on && p.size_gib == 16,
           "no flag: cpu_bytes_to_use sizes the buffer (16 GiB)");
  }

  // 2. the CPU primary tier is T2
  refused(8, "native", "", "CPU-only offloading is not in this build", "a size alone is refused: CPU-only offloading");
  refused(0, "native", cfg(root), "behind the CPU primary tier", "the fs tier without a size is refused");
  refused(8, "native", "{\"kv_connector\":\"OffloadingConnector\"}", "CPU-only offloading is not in this build", "a connector without tiers and a size: refused");
  refused(0, "native", "{\"kv_connector\":\"OffloadingConnector\"}", "nothing to offload to", "a connector with nothing in it: refused");
  refused(0.05, "native", cfg(root), "two staging chunks", "a buffer under two staging chunks is refused");
  refused(8, "lmcache", cfg(root), "native backend only", "--kv-offloading-backend lmcache is refused");
  refused(-1, "native", "", "size in GiB >= 0", "a negative size is refused");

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
