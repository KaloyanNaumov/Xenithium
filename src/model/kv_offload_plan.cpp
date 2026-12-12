// Xenithium · KV offloading's configuration (include/xenithium/model/kv_offload_plan.hpp): vLLM's flags and its
// kv_transfer_config JSON, parsed as a subset, every other key refused.
#include "xenithium/model/kv_offload_plan.hpp"

#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "xenithium/util/json.hpp"

namespace xenithium::model {

namespace {

namespace fs = std::filesystem;

constexpr double kGiB = 1073741824.0;

// Filesystems another machine or user may reach (the directory would hold conversations): network and cluster file systems
// and user-space ones (FUSE: sshfs, juicefs, a shared volume's driver).
struct FsMagic {
  long magic;
  const char *name;
};
constexpr FsMagic kShared[] = {
    {0x6969, "NFS"},          {0x517B, "SMB"},      {0xFF534D42, "CIFS"}, {0xFE534D42, "SMB2"}, {0x00C36400, "Ceph"},
    {0x65735546, "FUSE"},     {0x01021997, "9p"},   {0x5346414F, "AFS"},  {0x0BD00BD0, "Lustre"}, {0x47504653, "GPFS"},
    {0x013111A8, "OCFS2"},    {0x01161970, "GFS2"}, {0x73757245, "Coda"},
};

bool unknown_keys(const json::Value &o, std::initializer_list<std::string_view> allowed, const std::string &where, std::string &err) {
  for (const auto &kv : o.obj) {
    if (std::find(allowed.begin(), allowed.end(), kv.first) != allowed.end()) continue;
    err = "--kv-transfer-config: " + where + " has the key \"" + kv.first + "\", which this build does not apply (it takes:";
    for (const auto &a : allowed) err += " " + std::string(a);
    err += ")";
    return true;
  }
  return false;
}

bool want_string(const json::Value &o, const char *key, const std::string &where, const char *expect, std::string &err) {
  const json::Value *v = o.get(key);
  if (!v) return true;
  if (!v->is_string() || (expect && v->str != expect)) {
    err = "--kv-transfer-config: " + where + "." + key + (expect ? std::string(" must be \"") + expect + "\" here" : " must be a string");
    return false;
  }
  return true;
}

// A non-negative integer member (JSON number written without a fraction); false with err set when present and not one.
bool want_uint(const json::Value &o, const char *key, const std::string &where, int64_t lo, bool &given, double &out, std::string &err) {
  given = false;
  const json::Value *v = o.get(key);
  if (!v) return true;
  if (!v->is_number() || !(v->num >= static_cast<double>(lo)) || v->num > 9.0e18 || v->num != std::floor(v->num)) {
    err = "--kv-transfer-config: " + where + "." + key + " must be an integer >= " + std::to_string(lo);
    return false;
  }
  given = true;
  out = v->num;
  return true;
}

}  // namespace

bool check_kv_offload_dir(const std::string &root_dir, std::string_view model_dir, std::string &err) {
  const std::string what = "the file-system tier's root_dir " + root_dir;
  if (root_dir.empty() || root_dir[0] != '/') {
    err = what + " must be an absolute path (the directory holds users' prompts and replies)";
    return false;
  }
  if (root_dir == "/dev/shm" || root_dir.rfind("/dev/shm/", 0) == 0) {
    err = what + " is under /dev/shm: that is host memory, not a tier (and the pages would be pinned twice)";
    return false;
  }
  std::error_code ec;
  const fs::path root = fs::weakly_canonical(root_dir, ec);
  if (ec) {
    err = what + " cannot be resolved: " + ec.message();
    return false;
  }
  if (!model_dir.empty()) {
    const fs::path m = fs::weakly_canonical(fs::path(std::string(model_dir)), ec);
    if (!ec && !m.empty()) {
      const auto rel = root.lexically_relative(m);
      const bool inside = !rel.empty() && *rel.begin() != "..";  // root == m gives "."
      if (inside) {
        err = what + " is inside the model directory " + m.string() +
              ": the model directory is shared with every process that reads the weights, and the records are conversations";
        return false;
      }
    }
  }
  // the filesystem the directory is (or will be) on: the nearest existing ancestor
  fs::path probe = root;
  while (!probe.empty() && !fs::exists(probe, ec) && probe.has_parent_path() && probe != probe.parent_path()) probe = probe.parent_path();
  struct statfs sf {};
  if (::statfs(probe.c_str(), &sf) == 0) {
    for (const FsMagic &f : kShared)
      if (static_cast<long>(sf.f_type) == f.magic) {
        err = what + " is on a shared mount (" + f.name + "): every host that mounts it could read the conversations; use a local disk";
        return false;
      }
  }
  struct stat st {};
  if (::lstat(root_dir.c_str(), &st) == 0) {
    if (!S_ISDIR(st.st_mode)) {
      err = what + " exists and is not a directory";
      return false;
    }
    if (st.st_uid != ::geteuid()) {
      err = what + " is not owned by the server's user";
      return false;
    }
    if ((st.st_mode & 077) != 0) {
      err = what + " is accessible by group or others (mode " + std::to_string(st.st_mode & 0777) + "): chmod 700 it";
      return false;
    }
  }
  return true;
}

bool plan_kv_offload(double size_gib, std::string_view backend, std::string_view transfer_config, std::string_view model_dir,
                     KvOffloadPlan &out, std::string &err) {
  return plan_kv_offload(size_gib, backend, transfer_config, model_dir, KvFsNative{}, out, err);
}

bool plan_kv_offload(double size_gib, std::string_view backend, std::string_view transfer_config, std::string_view model_dir,
                     const KvFsNative &fsn, KvOffloadPlan &out, std::string &err) {
  out = KvOffloadPlan{};
  err.clear();
  if (!(size_gib >= 0) || !std::isfinite(size_gib)) {
    err = "--kv-offloading-size takes a size in GiB >= 0 (0 = no offloading)";
    return false;
  }
  if (!backend.empty() && backend != "native") {
    err = "--kv-offloading-backend " + std::string(backend) + ": this build has the native backend only (vLLM's lmcache is another process)";
    return false;
  }
  if (size_gib == 0 && transfer_config.empty() && fsn.dir.empty()) return true;  // off

  json::Value cfg;
  bool have_tier = false;
  double cpu_bytes = 0;
  if (!transfer_config.empty()) {
    std::string perr;
    if (!json::parse(transfer_config, cfg, &perr) || !cfg.is_object()) {
      err = "--kv-transfer-config is not a JSON object" + (perr.empty() ? std::string() : ": " + perr);
      return false;
    }
    if (unknown_keys(cfg, {"kv_connector", "kv_role", "kv_connector_extra_config"}, "the object", err)) return false;
    if (!want_string(cfg, "kv_connector", "the object", "OffloadingConnector", err)) return false;
    if (!want_string(cfg, "kv_role", "the object", "kv_both", err)) return false;
    if (const json::Value *x = cfg.get("kv_connector_extra_config")) {
      if (!x->is_object()) {
        err = "--kv-transfer-config: kv_connector_extra_config must be an object";
        return false;
      }
      if (unknown_keys(*x, {"spec_name", "cpu_bytes_to_use", "secondary_tiers"}, "kv_connector_extra_config", err)) return false;
      if (!want_string(*x, "spec_name", "kv_connector_extra_config", "TieringOffloadingSpec", err)) return false;
      bool given = false;
      if (!want_uint(*x, "cpu_bytes_to_use", "kv_connector_extra_config", 1, given, cpu_bytes, err)) return false;
      if (const json::Value *tiers = x->get("secondary_tiers")) {
        if (!tiers->is_array() || tiers->arr.size() != 1 || !tiers->arr[0].is_object()) {
          err = "--kv-transfer-config: secondary_tiers must list exactly one tier, an object of type \"fs\"";
          return false;
        }
        const json::Value &t = tiers->arr[0];
        const std::string where = "secondary_tiers[0]";
        if (unknown_keys(t, {"type", "root_dir", "n_read_threads", "n_write_threads", "access_mode", "xen_max_bytes", "xen_max_records", "xen_min_tokens"},
                         where, err))
          return false;
        const json::Value *type = t.get("type");
        if (!type || !type->is_string() || type->str != "fs") {
          err = "--kv-transfer-config: " + where + ".type must be \"fs\" (the only secondary tier this build has)";
          return false;
        }
        const json::Value *root = t.get("root_dir");
        if (!root || !root->is_string() || root->str.empty()) {
          err = "--kv-transfer-config: " + where + ".root_dir is required (the directory of the file-system tier)";
          return false;
        }
        out.root_dir = root->str;
        if (const json::Value *m = t.get("access_mode")) {
          if (!m->is_string() || (m->str != "read" && m->str != "write" && m->str != "readwrite")) {
            err = "--kv-transfer-config: " + where + ".access_mode must be \"read\", \"write\" or \"readwrite\"";
            return false;
          }
          if (m->str != "readwrite") {
            err = "--kv-transfer-config: " + where + ".access_mode \"" + m->str + "\" is not in this build: the tier both saves and reloads (\"readwrite\")";
            return false;
          }
        }
        double v = 0;
        bool g = false;
        if (!want_uint(t, "n_read_threads", where, 1, g, v, err)) return false;
        if (g) out.n_read_threads = static_cast<int>(std::min(v, 1024.0)), out.threads_given = true;
        if (!want_uint(t, "n_write_threads", where, 1, g, v, err)) return false;
        if (g) out.n_write_threads = static_cast<int>(std::min(v, 1024.0)), out.threads_given = true;
        if (!want_uint(t, "xen_max_bytes", where, 0, g, v, err)) return false;
        if (g) out.max_bytes = static_cast<uint64_t>(v);
        if (!want_uint(t, "xen_max_records", where, 0, g, v, err)) return false;
        if (g) out.max_records = static_cast<int>(std::min(v, 1.0e9)), out.max_records_given = true;
        if (!want_uint(t, "xen_min_tokens", where, 0, g, v, err)) return false;
        if (g) out.min_tokens = static_cast<int64_t>(v);
        have_tier = true;
      }
    }
  }
  // vLLM: the flag's size replaces the config's cpu_bytes_to_use
  if (size_gib > 0) out.size_gib = size_gib;
  else if (cpu_bytes > 0) out.size_gib = cpu_bytes / kGiB;
  // the file-system tier is its own switch: the native --kv-fs-dir, or vLLM's secondary_tiers entry as its alias; both together are
  // one tier named twice, which is refused rather than merged
  if (!fsn.dir.empty()) {
    if (have_tier) {
      err = "the file-system tier is named twice: --kv-fs-dir and a secondary_tiers entry of --kv-transfer-config (its alias). Use one";
      return false;
    }
    if (!(fsn.gib >= 0) || !std::isfinite(fsn.gib)) {
      err = "--kv-fs-gib takes a size in GiB >= 0 (0 = uncapped)";
      return false;
    }
    if (fsn.records < 0 || fsn.min_tokens < 0) {
      err = "--kv-fs-records and --kv-fs-min-tokens take integers >= 0";
      return false;
    }
    if (fsn.read_threads < 1 || fsn.write_threads < 1 || fsn.read_threads > 1024 || fsn.write_threads > 1024) {
      err = "--kv-fs-read-threads and --kv-fs-write-threads take 1..1024";
      return false;
    }
    if (fsn.stage_mib < 64 || fsn.queue_depth < 1) {
      err = "--kv-fs-stage-mib takes at least 64 MiB and --kv-fs-queue-depth at least 1";
      return false;
    }
    out.root_dir = fsn.dir;
    out.n_read_threads = fsn.read_threads;
    out.n_write_threads = fsn.write_threads;
    out.stage_bytes = static_cast<uint64_t>(fsn.stage_mib) << 20;
    out.queue_depth = fsn.queue_depth;
    out.max_bytes = static_cast<uint64_t>(fsn.gib * kGiB);
    out.max_records = static_cast<int>(std::min<long long>(fsn.records, 1000000000));
    out.max_records_given = true;
    out.min_tokens = fsn.min_tokens;
    have_tier = true;
  }
  if (out.size_gib <= 0 && !have_tier) {  // a connector object with nothing in it
    err = "--kv-transfer-config names no secondary_tiers and no size: nothing to offload to";
    return false;
  }
  if (out.size_gib > 0 && out.size_gib < kKvOffloadMinGiB) {
    err = "--kv-offloading-size " + std::to_string(out.size_gib) + " GiB is below the least the CPU tier takes (0.125 GiB)";
    return false;
  }
  if (out.size_gib > 0) {  // the CPU primary tier: a pinned host pool
    out.ram = true;
    out.ram_bytes = static_cast<uint64_t>(out.size_gib * kGiB);
  }
  if (have_tier) {  // the file-system tier: with the pool above it, or alone (the T1b store)
    // one directory, or a comma-separated list (several NVMes: records are striped over them by key, each judged by the same rules)
    out.root_dirs.clear();
    for (size_t i = 0; i <= out.root_dir.size();) {
      const size_t j = std::min(out.root_dir.find(',', i), out.root_dir.size());
      std::string d = out.root_dir.substr(i, j - i);
      while (!d.empty() && d.front() == ' ') d.erase(d.begin());
      while (!d.empty() && d.back() == ' ') d.pop_back();
      if (d.empty()) {
        err = "the file-system tier's directory list has an empty entry: " + out.root_dir;
        return false;
      }
      out.root_dirs.push_back(std::move(d));
      i = j + 1;
    }
    for (size_t i = 0; i < out.root_dirs.size(); ++i) {
      if (std::find(out.root_dirs.begin(), out.root_dirs.begin() + static_cast<std::ptrdiff_t>(i), out.root_dirs[i]) != out.root_dirs.begin() + static_cast<std::ptrdiff_t>(i)) {
        err = "the file-system tier's directory " + out.root_dirs[i] + " is named twice";
        return false;
      }
      if (!check_kv_offload_dir(out.root_dirs[i], model_dir, err)) return false;
    }
    out.root_dir = out.root_dirs[0];  // the first is the tier's own (index.bin)
    out.fs = true;
  }
  out.on = true;
  return true;
}

bool read_host_memory(uint64_t &mem_total, uint64_t &mem_available) {
  FILE *f = std::fopen("/proc/meminfo", "r");
  if (!f) return false;
  char line[256];
  bool t = false, a = false;
  while (std::fgets(line, sizeof line, f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) mem_total = kb << 10, t = true;
    else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) mem_available = kb << 10, a = true;
  }
  std::fclose(f);
  return t && a;
}

bool check_kv_ram_tier(uint64_t ram_bytes, const KvRamBudget &b, std::string &err) {
  const uint64_t reserve = b.ple_cache_bytes + b.floor_bytes;
  const uint64_t need = ram_bytes + reserve;
  if (need <= b.mem_available) return true;
  const uint64_t fit = b.mem_available > reserve ? b.mem_available - reserve : 0;
  char buf[640];
  std::snprintf(buf, sizeof buf,
                "--kv-offloading-size %.2f GiB does not fit the host: MemAvailable is %.2f GiB of %.2f GiB, and the pinned pool must leave the n-gram "
                "table's page cache (%.2f GiB) and the %.2f GiB floor free (%.2f GiB reserved), so it needs %.2f GiB available. The largest pool that "
                "fits now is %.2f GiB",
                static_cast<double>(ram_bytes) / kGiB, static_cast<double>(b.mem_available) / kGiB, static_cast<double>(b.mem_total) / kGiB,
                static_cast<double>(b.ple_cache_bytes) / kGiB, static_cast<double>(b.floor_bytes) / kGiB, static_cast<double>(reserve) / kGiB,
                static_cast<double>(need) / kGiB, static_cast<double>(fit) / kGiB);
  err = buf;
  return false;
}

}  // namespace xenithium::model
