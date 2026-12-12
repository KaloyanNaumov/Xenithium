// Xenithium · /metrics series of KV offloading, under vLLM's names so a vLLM dashboard reads them (header only: the
// server's metrics_body appends it, and tests/test_kv_offload_metrics_host.cpp checks every name against the list).
//
// Names, labels and units are vLLM's, from its sources (vllm at 46d586a3f, Loom code-vllm-upstream):
//   vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py  vllm:kv_offload_{store,load}_{bytes,time,size},
//                                                                        vllm:kv_offload_config_info (TRANSFER_SIZE_BUCKETS)
//   vllm/v1/kv_offload/tiering/base.py (TieringOffloadingMetrics)        vllm:kv_offload_tiering_*, label tier="<n>:<type>"
//   vllm/v1/metrics/loggers.py                                           vllm:external_prefix_cache_{queries,hits}
// Counters carry the `_total` suffix the Prometheus client adds to them (as every counter of this server); times are
// seconds, sizes bytes. A record is one chunk. What vLLM has and this store does not: the CPU primary tier's gauges and
// evictions (vllm:kv_offload_cpu_*, cell T2), lookup latency histograms, the promotion and cascade job metrics.
// Series with no vLLM counterpart keep `xenithium:` (decision D1): the directory's bytes, its evictions, the index moves.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

inline constexpr const char *kKvOffloadTierLabel = "1:fs";  // vLLM's tier_label: "<index + 1>:<tier type>"

// A bucket bound as prometheus_client prints `le`: floatToGoString(d) = Python repr(float(d)), except that a value whose
// repr has its dot past the sixth character is cut to Go's mantissa-and-exponent form ("1e+06", "1.5e+08"). repr is the
// shortest text that reads back as the same double, fixed notation for exponents -4..15 (always with a dot), else
// "d.ddde+XX". Byte-identical `le` text makes the series of the two engines the same series.
inline std::string prom_le(double d) {
  if (std::isinf(d)) return d > 0 ? "+Inf" : "-Inf";
  if (std::isnan(d)) return "NaN";
  char e[40];
  for (int p = 1; p <= 17; ++p) {
    std::snprintf(e, sizeof e, "%.*e", p - 1, d);
    if (std::strtod(e, nullptr) == d) break;
  }
  std::string t = e;  // [-]d[.ddd]e[+-]XX
  std::string sign;
  if (!t.empty() && t[0] == '-') sign = "-", t.erase(0, 1);
  const size_t epos = t.find('e');
  const int exp10 = std::atoi(t.c_str() + epos + 1);
  std::string digits;
  for (size_t i = 0; i < epos; ++i)
    if (t[i] != '.') digits += t[i];
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  std::string r;
  if (digits == "0") {
    r = "0.0";
  } else if (exp10 < -4 || exp10 >= 16) {
    r = digits.substr(0, 1);
    if (digits.size() > 1) r += "." + digits.substr(1);
    char x[16];
    std::snprintf(x, sizeof x, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    r += x;
  } else if (exp10 < 0) {
    r = "0." + std::string(static_cast<size_t>(-exp10 - 1), '0') + digits;
  } else if (static_cast<int>(digits.size()) <= exp10 + 1) {
    r = digits + std::string(static_cast<size_t>(exp10 + 1) - digits.size(), '0') + ".0";
  } else {
    r = digits.substr(0, static_cast<size_t>(exp10) + 1) + "." + digits.substr(static_cast<size_t>(exp10) + 1);
  }
  const size_t dot = r.find('.');
  if (d > 0 && dot != std::string::npos && dot > 6 && r.find('e') == std::string::npos) {
    std::string m = r.substr(0, 1) + "." + r.substr(1, dot - 1) + r.substr(dot + 1);
    while (!m.empty() && (m.back() == '0' || m.back() == '.')) m.pop_back();
    r = m + "e+0" + std::to_string(dot - 1);
  }
  return sign + r;
}

// Appends the series to `s`. `label` is the server's model label (`{model_name="..."}`). The offloading series appear only
// when the tier is on (as in vLLM, where the connector registers them); the external prefix cache counters always do.
inline void append_kv_offload_metrics(std::string &s, const core::Stats &st, const std::string &label) {
  auto head = [&](const char *name, const char *type, const char *help) {
    s += "# HELP ";
    s += name;
    s += " ";
    s += help;
    s += "\n# TYPE ";
    s += name;
    s += " ";
    s += type;
    s += "\n";
  };
  auto num = [&](const char *name, const std::string &labels, double v) {
    s += name;
    s += labels;
    char b[48];
    std::snprintf(b, sizeof b, " %.17g\n", v);
    s += b;
  };
  // the label set with one more label: {model_name="x"} -> {model_name="x",tier="1:fs"}
  auto with = [&](const std::string &extra) { return label.substr(0, label.size() - 1) + "," + extra + "}"; };
  auto metric = [&](const char *name, const char *type, const char *help, double v) {
    head(name, type, help);
    num(name, label, v);
  };
  auto tier_metric = [&](const char *name, const char *type, const char *help, double v) {
    head(name, type, help);
    num(name, with(std::string("tier=\"") + kKvOffloadTierLabel + "\""), v);
  };
  auto histogram = [&](const char *name, const char *help, const auto &h) {
    head(name, "histogram", help);
    uint64_t cum = 0;
    char b[48];
    for (int i = 0; i <= h.kBounds; ++i) {
      cum += h.bucket[i];
      s += name;
      s += "_bucket";
      s += label.substr(0, label.size() - 1);
      s += ",le=\"" + (i < h.kBounds ? prom_le(h.bounds[i]) : std::string("+Inf")) + "\"}";
      std::snprintf(b, sizeof b, " %llu\n", static_cast<unsigned long long>(cum));
      s += b;
    }
    num((std::string(name) + "_sum").c_str(), label, h.sum);
    num((std::string(name) + "_count").c_str(), label, static_cast<double>(h.count));
  };

  metric("vllm:external_prefix_cache_queries_total", "counter",
         "External prefix cache queries from KV connector cross-instance cache sharing, in terms of number of queried tokens.",
         static_cast<double>(st.external_prefix_queries));
  metric("vllm:external_prefix_cache_hits_total", "counter",
         "External prefix cache hits from KV connector cross-instance cache sharing, in terms of number of cached tokens.",
         static_cast<double>(st.external_prefix_hits));
  if (!st.kv_offload.on) return;

  const core::KvOffloadIo &io = st.kv_offload_io;
  metric("vllm:kv_offload_load_bytes_total", "counter", "Total bytes loaded from offload storage to GPU.", static_cast<double>(io.load_bytes));
  metric("vllm:kv_offload_load_time_total", "counter", "Total load time from offload storage to GPU, in seconds.", io.load_s);
  histogram("vllm:kv_offload_load_size", "Histogram of KV offload load operation size, in bytes.", st.kv_offload_load_size);
  metric("vllm:kv_offload_store_bytes_total", "counter", "Total bytes stored from GPU to offload storage.", static_cast<double>(io.store_bytes));
  metric("vllm:kv_offload_store_time_total", "counter", "Total store time from GPU to offload storage, in seconds.", io.store_s);
  histogram("vllm:kv_offload_store_size", "Histogram of KV offload store operation size, in bytes.", st.kv_offload_store_size);

  tier_metric("vllm:kv_offload_tiering_read_bytes_total", "counter", "Total bytes read from secondary tiers into the primary tier, labeled by tier.",
              static_cast<double>(io.tier_read_bytes));
  tier_metric("vllm:kv_offload_tiering_read_time_total", "counter",
              "Total time spent reading from secondary tiers into the primary tier, in seconds, labeled by tier.", io.tier_read_s);
  tier_metric("vllm:kv_offload_tiering_write_bytes_total", "counter",
              "Total bytes written from the primary tier to secondary tiers, labeled by tier.", static_cast<double>(io.tier_write_bytes));
  tier_metric("vllm:kv_offload_tiering_write_time_total", "counter",
              "Total time spent writing from the primary tier to secondary tiers, in seconds, labeled by tier.", io.tier_write_s);
  tier_metric("vllm:kv_offload_tiering_chunk_queries_total", "counter", "Number of chunk lookup queries sent to a tier, labeled by tier.",
              static_cast<double>(st.spill_queries));
  tier_metric("vllm:kv_offload_tiering_chunk_hits_total", "counter", "Number of chunk lookup hits in a tier, labeled by tier.",
              static_cast<double>(st.spill_hits));
  tier_metric("vllm:kv_offload_tiering_backpressure_stores_dropped_total", "counter",
              "Number of store operations dropped due to back-pressure on a secondary tier (here: saves the tier did not commit).",
              static_cast<double>(io.stores_dropped));

  // vllm:kv_offload_config_info: the static configuration as labels, value 1 (the tier's own keys, as vLLM's tier config spells them)
  {
    const core::KvOffloadInfo &k = st.kv_offload;
    const char *name = "vllm:kv_offload_config_info";
    head(name, "gauge",
         "Static configuration of the KV offload managers of this engine instance. Each engine reports its own configuration, not the instance total.");
    std::string l = label.substr(0, label.size() - 1);
    auto add = [&](const char *key, const std::string &v) { l += std::string(",") + key + "=\"" + v + "\""; };
    add("cpu_kv_cache_size_bytes", std::to_string(k.cpu_kv_cache_size_bytes));
    add("tier", kKvOffloadTierLabel);
    add("tier_type", k.tier_type);
    add("access_mode", k.access_mode);
    add("n_read_threads", std::to_string(k.n_read_threads));
    add("n_write_threads", std::to_string(k.n_write_threads));
    add("xen_max_bytes", std::to_string(k.max_bytes));
    add("xen_max_records", std::to_string(k.max_records));
    add("xen_min_tokens", std::to_string(k.min_tokens));
    num(name, l + "}", 1);
  }

  metric("xenithium:kv_offload_fs_bytes", "gauge", "Payload bytes the file-system tier's directory holds now.", static_cast<double>(st.spill_bytes));
  metric("xenithium:kv_offload_fs_evictions_total", "counter", "Records the file-system tier's byte cap or record bound removed.",
         static_cast<double>(st.spill_evictions));
  metric("xenithium:kv_offload_index_moved_total", "counter",
         "Reloads whose record had moved in the index between its choice and its reload (found again by its id).",
         static_cast<double>(st.spill_index_moved));
}

}  // namespace xenithium::server
