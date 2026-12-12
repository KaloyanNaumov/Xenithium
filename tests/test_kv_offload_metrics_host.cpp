// Host-only gate: /metrics names KV offloading the way vLLM does, so a Prometheus fed by vLLM reads this engine's series.
//
// Decision D1 (runs/2026-W50/2026-12-08-xenithium/decisions.md): the tiers take vLLM's offloading vocabulary. This test
// holds the list: every series the engine emits for the tier, its type, its labels and its units, against the names in
// vLLM's own sources (vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py, vllm/v1/kv_offload/tiering/base.py,
// vllm/v1/metrics/loggers.py: Loom code-vllm-upstream). It also holds what must NOT appear: b-line's old xenithium:kv_spill_*
// names (this line never emitted them) and vLLM's CPU-tier series (vllm:kv_offload_cpu_*, cell T2: absent until the tier exists).
//   1. tier off: only the external prefix cache counters (vLLM registers them always), no offloading series.
//   2. tier on: exactly the list below; the tiering series carry tier="1:fs"; counters end in _total, the sizes are
//      histograms with vLLM's TRANSFER_SIZE_BUCKETS; the config info is one series with value 1 and the tier's keys as labels.
//   3. the values are the Stats fields (bytes, seconds, queries, hits).
//   4. the exposition parses: every sample line belongs to a # TYPE of its base name, counters never decrease name types.
// No GPU, no server, no network.
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/server/kv_offload_metrics.hpp"

namespace core = xenithium::core;
namespace server = xenithium::server;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct Sample {
  std::string name, labels;
  double value = 0;
};

struct Parsed {
  std::map<std::string, std::string> type;  // base name -> type
  std::vector<Sample> samples;
  std::set<std::string> bases() const {
    std::set<std::string> s;
    for (const auto &[k, v] : type) s.insert(k);
    return s;
  }
};

Parsed parse(const std::string &text) {
  Parsed p;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("# TYPE ", 0) == 0) {
      std::istringstream l(line.substr(7));
      std::string n, t;
      l >> n >> t;
      p.type[n] = t;
    } else if (!line.empty() && line[0] != '#') {
      Sample s;
      const size_t sp = line.rfind(' ');
      const std::string head = line.substr(0, sp);
      s.value = std::stod(line.substr(sp + 1));
      const size_t br = head.find('{');
      s.name = head.substr(0, br);
      if (br != std::string::npos) s.labels = head.substr(br);
      p.samples.push_back(s);
    }
  }
  return p;
}

const Sample *find(const Parsed &p, const std::string &name, const std::string &label_part = "") {
  for (const Sample &s : p.samples)
    if (s.name == name && s.labels.find(label_part) != std::string::npos) return &s;
  return nullptr;
}

core::Stats sample_stats() {
  core::Stats st;
  st.kv_offload.on = true;
  st.kv_offload.cpu_kv_cache_size_bytes = 8ull << 30;
  st.kv_offload.n_read_threads = 16;
  st.kv_offload.n_write_threads = 16;
  st.kv_offload.max_bytes = 64ull << 30;
  st.kv_offload.max_records = 64;
  st.kv_offload.min_tokens = 1024;
  st.kv_offload_io = {.store_bytes = 3000000,
                      .load_bytes = 2000000,
                      .store_s = 1.5,
                      .load_s = 0.5,
                      .tier_write_bytes = 4000000,
                      .tier_read_bytes = 1000000,
                      .tier_write_s = 2.25,
                      .tier_read_s = 0.75,
                      .stores_dropped = 2};
  st.kv_offload_store_size.observe(3e6);
  st.kv_offload_store_size.observe(150e6);
  st.kv_offload_store_size.observe(900e6);  // past the last bound: +Inf
  st.kv_offload_load_size.observe(2e6);
  st.spill_queries = 7;
  st.spill_hits = 3;
  st.external_prefix_queries = 9000;
  st.external_prefix_hits = 4096;
  st.spill_bytes = 123456;
  st.spill_evictions = 5;
  st.spill_index_moved = 1;
  return st;
}

}  // namespace

int main() {
  const std::string label = "{model_name=\"m\"}";

  // 1. off
  {
    core::Stats st;
    std::string s;
    server::append_kv_offload_metrics(s, st, label);
    const Parsed p = parse(s);
    const std::set<std::string> want = {"vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total"};
    expect(p.bases() == want, "tier off: only vllm:external_prefix_cache_{queries,hits}_total (vLLM registers them always)");
    expect(s.find("kv_offload") == std::string::npos, "tier off: no kv_offload series");
  }

  // 2. on: the exact list
  const core::Stats st = sample_stats();
  std::string s;
  server::append_kv_offload_metrics(s, st, label);
  const Parsed p = parse(s);
  const std::map<std::string, std::string> want = {
      // vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py: GPU <-> offload storage
      {"vllm:kv_offload_load_bytes_total", "counter"},
      {"vllm:kv_offload_load_time_total", "counter"},
      {"vllm:kv_offload_load_size", "histogram"},
      {"vllm:kv_offload_store_bytes_total", "counter"},
      {"vllm:kv_offload_store_time_total", "counter"},
      {"vllm:kv_offload_store_size", "histogram"},
      // vllm/v1/kv_offload/tiering/base.py (TieringOffloadingMetrics): primary <-> secondary tier, label tier
      {"vllm:kv_offload_tiering_read_bytes_total", "counter"},
      {"vllm:kv_offload_tiering_read_time_total", "counter"},
      {"vllm:kv_offload_tiering_write_bytes_total", "counter"},
      {"vllm:kv_offload_tiering_write_time_total", "counter"},
      {"vllm:kv_offload_tiering_chunk_queries_total", "counter"},
      {"vllm:kv_offload_tiering_chunk_hits_total", "counter"},
      {"vllm:kv_offload_tiering_backpressure_stores_dropped_total", "counter"},
      // vllm/v1/metrics/loggers.py: the connector's prefix cache, in tokens
      {"vllm:external_prefix_cache_queries_total", "counter"},
      {"vllm:external_prefix_cache_hits_total", "counter"},
      // static configuration
      {"vllm:kv_offload_config_info", "gauge"},
      // no vLLM counterpart: the engine's own (decision D1)
      {"xenithium:kv_offload_fs_bytes", "gauge"},
      {"xenithium:kv_offload_fs_evictions_total", "counter"},
      {"xenithium:kv_offload_index_moved_total", "counter"},
  };
  expect(p.type == want, "tier on: exactly the vLLM series and the three xenithium: ones, with their types (" + std::to_string(p.type.size()) + " of " +
                             std::to_string(want.size()) + ")");
  for (const auto &[n, t] : want)
    expect(p.type.count(n) == 1 && p.type.at(n) == t, "series " + n + " is a " + t);
  for (const auto &[n, t] : p.type) {
    expect(n.find("kv_spill") == std::string::npos, "no b-line name: " + n);
    expect(n.find("kv_offload_cpu_") == std::string::npos, "no CPU primary tier series before the tier exists: " + n);
    if (t == "counter") expect(n.size() > 6 && n.compare(n.size() - 6, 6, "_total") == 0, "counter " + n + " ends in _total (the Prometheus client's suffix)");
  }

  // the tier label on every tiering series, none on the transfer series
  for (const Sample &x : p.samples) {
    const bool tiering = x.name.rfind("vllm:kv_offload_tiering_", 0) == 0;
    expect(tiering == (x.labels.find("tier=\"1:fs\"") != std::string::npos) || x.name == "vllm:kv_offload_config_info",
           "sample " + x.name + ": tier=\"1:fs\" exactly on the tiering series");
    expect(x.labels.find("model_name=\"m\"") != std::string::npos, "sample " + x.name + " carries the model label");
  }

  // 3. the values
  auto val = [&](const std::string &n, const std::string &lab = "") {
    const Sample *x = find(p, n, lab);
    return x ? x->value : -1.0;
  };
  expect(val("vllm:kv_offload_store_bytes_total") == 3000000 && val("vllm:kv_offload_load_bytes_total") == 2000000, "store / load bytes");
  expect(val("vllm:kv_offload_store_time_total") == 1.5 && val("vllm:kv_offload_load_time_total") == 0.5, "store / load time in seconds");
  expect(val("vllm:kv_offload_tiering_write_bytes_total") == 4000000 && val("vllm:kv_offload_tiering_read_bytes_total") == 1000000, "tier write / read bytes");
  expect(val("vllm:kv_offload_tiering_write_time_total") == 2.25 && val("vllm:kv_offload_tiering_read_time_total") == 0.75, "tier write / read time in seconds");
  expect(val("vllm:kv_offload_tiering_chunk_queries_total") == 7 && val("vllm:kv_offload_tiering_chunk_hits_total") == 3, "chunk queries and hits");
  expect(val("vllm:kv_offload_tiering_backpressure_stores_dropped_total") == 2, "stores dropped");
  expect(val("vllm:external_prefix_cache_queries_total") == 9000 && val("vllm:external_prefix_cache_hits_total") == 4096, "external prefix cache tokens");
  expect(val("xenithium:kv_offload_fs_bytes") == 123456 && val("xenithium:kv_offload_fs_evictions_total") == 5 && val("xenithium:kv_offload_index_moved_total") == 1,
         "the engine's own series");

  // the histograms: vLLM's TRANSFER_SIZE_BUCKETS (bytes), cumulative, count and sum
  {
    const double bounds[] = {1e6, 5e6, 10e6, 20e6, 40e6, 60e6, 80e6, 100e6, 150e6, 200e6};
    expect(std::size(core::kOffloadSizeBounds) == std::size(bounds), "TRANSFER_SIZE_BUCKETS: 10 bounds");
    bool same = true;
    for (size_t i = 0; i < std::size(bounds); ++i) same = same && core::kOffloadSizeBounds[i] == bounds[i];
    expect(same, "the bounds are vLLM's TRANSFER_SIZE_BUCKETS, in bytes");
    size_t buckets = 0;
    double last = -1, inf = -1;
    for (const Sample &x : p.samples)
      if (x.name == "vllm:kv_offload_store_size_bucket") {
        ++buckets;
        expect(x.value >= last, "store size buckets are cumulative");
        last = x.value;
        if (x.labels.find("le=\"+Inf\"") != std::string::npos) inf = x.value;
      }
    expect(buckets == std::size(bounds) + 1 && inf == 3, "store size: 11 buckets, +Inf holds all 3 observations");
    expect(val("vllm:kv_offload_store_size_count") == 3 && val("vllm:kv_offload_store_size_sum") == 3e6 + 150e6 + 900e6, "store size: count and sum");
    expect(val("vllm:kv_offload_store_size_bucket", "le=\"1e+06\"") == 0 && val("vllm:kv_offload_store_size_bucket", "le=\"5e+06\"") == 1 &&
               val("vllm:kv_offload_store_size_bucket", "le=\"1.5e+08\"") == 2,
           "store size: 3e6 lands in the 5e6 bucket, 150e6 in the 150e6 one");
    expect(val("vllm:kv_offload_load_size_count") == 1, "load size: one observation");

    // `le` text is prometheus_client's floatToGoString (Python repr, Go-style exponent past 6 integer digits), byte for byte
    const char *le[] = {"1e+06", "5e+06", "1e+07", "2e+07", "4e+07", "6e+07", "8e+07", "1e+08", "1.5e+08", "2e+08"};
    bool texts = true;
    for (size_t i = 0; i < std::size(le); ++i) texts = texts && s.find(std::string("vllm:kv_offload_store_size_bucket{model_name=\"m\",le=\"") + le[i] + "\"}") != std::string::npos;
    expect(texts, "store size: le text is prometheus_client's, byte for byte");
    expect(server::prom_le(1.0) == "1.0" && server::prom_le(10.0) == "10.0" && server::prom_le(0.001) == "0.001" && server::prom_le(0.5) == "0.5" &&
               server::prom_le(100000.0) == "100000.0" && server::prom_le(1e6) == "1e+06" && server::prom_le(1234567.5) == "1.2345675e+06" &&
               server::prom_le(3e-5) == "3e-05" && server::prom_le(1e16) == "1e+16" && server::prom_le(0.0) == "0.0" &&
               server::prom_le(std::numeric_limits<double>::infinity()) == "+Inf",
           "prom_le follows floatToGoString on the shapes Python prints");
  }

  // the config info: one series, value 1, the tier's keys as labels
  {
    size_t n = 0;
    std::string labels;
    for (const Sample &x : p.samples)
      if (x.name == "vllm:kv_offload_config_info") ++n, labels = x.labels;
    expect(n == 1 && val("vllm:kv_offload_config_info") == 1, "config info: one series, value 1");
    for (const char *k : {"cpu_kv_cache_size_bytes=\"8589934592\"", "tier=\"1:fs\"", "tier_type=\"fs\"", "access_mode=\"readwrite\"", "n_read_threads=\"16\"",
                          "n_write_threads=\"16\"", "xen_max_bytes=\"68719476736\"", "xen_max_records=\"64\"", "xen_min_tokens=\"1024\""})
      expect(labels.find(k) != std::string::npos, std::string("config info label ") + k);
  }

  // 4. every sample belongs to a typed base name
  for (const Sample &x : p.samples) {
    std::string base = x.name;
    for (const char *suf : {"_bucket", "_sum", "_count"})
      if (base.size() > std::string(suf).size() && base.compare(base.size() - std::string(suf).size(), std::string(suf).size(), suf) == 0 &&
          p.type.count(base.substr(0, base.size() - std::string(suf).size())) && p.type.at(base.substr(0, base.size() - std::string(suf).size())) == "histogram") {
        base = base.substr(0, base.size() - std::string(suf).size());
        break;
      }
    expect(p.type.count(base) == 1, "sample " + x.name + " has a # TYPE");
  }

  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
