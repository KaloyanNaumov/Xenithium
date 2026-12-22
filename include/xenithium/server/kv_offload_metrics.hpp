// Xenithium · /metrics series of KV offloading, under vLLM's names so a vLLM dashboard reads them (header only: the
// server's metrics_body appends it, and tests/test_kv_offload_metrics_host.cpp checks every name against the list).
//
// Names, labels and units are vLLM's, from its sources (vllm at 6bd44f0c2, Loom code-vllm-upstream):
//   vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py  vllm:kv_offload_{store,load}_{bytes,time,size},
//                                                                        vllm:kv_offload_config_info (TRANSFER_SIZE_BUCKETS)
//   vllm/v1/kv_offload/cpu/common.py (CPUOffloadingMetrics), cpu/spec.py  vllm:kv_offload_cpu_cache_{usage,write_usage,read_usage,
//                                                                        resident,retained}_perc, vllm:kv_offload_cpu_allocation_size,
//                                                                        vllm:kv_offload_cpu_chunk_{evictions,lifetime_seconds,
//                                                                        idle_before_evict_seconds,time_to_first_demand_seconds}
//   vllm/v1/kv_offload/tiering/base.py (TieringOffloadingMetrics)        vllm:kv_offload_tiering_*, label tier="<n>:<type>"
//   vllm/v1/metrics/loggers.py                                           vllm:external_prefix_cache_{queries,hits}
// Counters carry the `_total` suffix the Prometheus client adds to them (as every counter of this server); times are
// seconds, sizes bytes. A record is one chunk of the tiering counters; a pool slot (core::kCpuSlotBytes, 2 MiB) is one
// chunk of the CPU gauges and evictions, as vLLM's gauges divide by cpu_num_chunks. What vLLM has and this store does not:
// retention leases (the retained gauge reads 0), lookup latency histograms, the promotion and cascade job metrics, the
// chunk_lifetime reason "invalidation" (nothing invalidates a record here). The lookup delays: the sync one is the time of the
// placement's prefix lookup (RAM and tier), the async one the wait for a record's read-ahead; allocation failures are the CPU
// tier's refused stores (ram_reserve).
// Series with no vLLM counterpart keep `xenithium:` (decision D1): the pool's and the directory's bytes, the directory's
// evictions, the index moves.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

inline constexpr const char *kKvOffloadTierLabel = "1:fs";            // vLLM's tier_label: "<index + 1>:<tier type>"
inline constexpr const char *kKvOffloadPrimaryLabel = "0:primary";     // TieringOffloadingSpec's label of the CPU primary tier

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
  // `extra` = one more label of every series (`reason="eviction"`); `with_head` false: another series of a histogram already declared
  auto histogram = [&](const char *name, const char *help, const auto &h, const std::string &extra = "", bool with_head = true) {
    if (with_head) head(name, "histogram", help);
    const std::string lab = extra.empty() ? label : with(extra);
    uint64_t cum = 0;
    char b[48];
    for (int i = 0; i <= h.kBounds; ++i) {
      cum += h.bucket[i];
      s += name;
      s += "_bucket";
      s += lab.substr(0, lab.size() - 1);
      s += ",le=\"" + (i < h.kBounds ? prom_le(h.bounds[i]) : std::string("+Inf")) + "\"}";
      std::snprintf(b, sizeof b, " %llu\n", static_cast<unsigned long long>(cum));
      s += b;
    }
    num((std::string(name) + "_sum").c_str(), lab, h.sum);
    num((std::string(name) + "_count").c_str(), lab, static_cast<double>(h.count));
  };

  metric("vllm:external_prefix_cache_queries_total", "counter",
         "External prefix cache queries from KV connector cross-instance cache sharing, in terms of number of queried tokens.",
         static_cast<double>(st.external_prefix_queries));
  metric("vllm:external_prefix_cache_hits_total", "counter",
         "External prefix cache hits from KV connector cross-instance cache sharing, in terms of number of cached tokens.",
         static_cast<double>(st.external_prefix_hits));
  if (!st.kv_offload.on) return;

  const core::KvOffloadIo &io = st.kv_offload_io;
  // the connector's own series (offloading/metrics.py): lookups and failed store allocations
  histogram("vllm:kv_offload_lookup_sync_delay_seconds", "Histogram of the time spent in a single offload lookup call, in seconds.", st.lookup_sync);
  histogram("vllm:kv_offload_lookup_async_delay_seconds",
            "Histogram of time between a request's offload lookup first deferring (its record still being read ahead) and the placement that "
            "followed, in seconds.",
            st.lookup_async);
  metric("vllm:kv_offload_allocation_failure_total", "counter", "Number of KV offload store allocation attempts that failed (the CPU tier's arena could not take the record).",
         static_cast<double>(st.kv_cpu.allocation_failures));
  metric("vllm:kv_offload_load_bytes_total", "counter", "Total bytes loaded from offload storage to GPU.", static_cast<double>(io.load_bytes));
  metric("vllm:kv_offload_load_time_total", "counter", "Total load time from offload storage to GPU, in seconds.", io.load_s);
  histogram("vllm:kv_offload_load_size", "Histogram of KV offload load operation size, in bytes.", st.kv_offload_load_size);
  metric("vllm:kv_offload_store_bytes_total", "counter", "Total bytes stored from GPU to offload storage.", static_cast<double>(io.store_bytes));
  metric("vllm:kv_offload_store_time_total", "counter", "Total store time from GPU to offload storage, in seconds.", io.store_s);
  histogram("vllm:kv_offload_store_size", "Histogram of KV offload store operation size, in bytes.", st.kv_offload_store_size);

  const core::KvOffloadInfo &k = st.kv_offload;
  if (k.fs_on) {  // the file-system tier behind the pool: vLLM's TieringOffloadingMetrics, label tier="1:fs"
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
                "Number of store operations dropped due to back-pressure on a secondary tier (here: writes the bounded staging or the writer queue had no room "
                "for; the engine thread never waits for them).",
                static_cast<double>(io.backpressure_dropped));
  }

  // the CPU primary tier (vllm/v1/kv_offload/cpu): occupancy by chunks (pool slots), evictions by whether a reload ever asked for them
  if (const model::KvCpuTierStats &c = st.kv_cpu; k.ram_on && c.on) {
    const double n = c.num_chunks > 0 ? static_cast<double>(c.num_chunks) : 1.0;
    const double wr = static_cast<double>(c.write_pinned_chunks) / n, rd = static_cast<double>(c.read_pinned_chunks) / n;
    metric("vllm:kv_offload_cpu_cache_usage_perc", "gauge",
           "Fraction of CPU KV-cache space currently pinned by active transfers (0.0 = idle, 1.0 = saturated). Sustained high values indicate "
           "transfers (stores or promotions) may be dropped due to insufficient capacity.",
           wr + rd);
    metric("vllm:kv_offload_cpu_cache_write_usage_perc", "gauge", "Fraction of CPU KV-cache space currently pinned by active stores.", wr);
    metric("vllm:kv_offload_cpu_cache_read_usage_perc", "gauge", "Fraction of CPU KV-cache space currently pinned by active loads.", rd);
    metric("vllm:kv_offload_cpu_cache_retained_perc", "gauge",
           "Fraction of the CPU KV-cache pool whose chunks carry a live retention lease (this store has no leases: always 0).", 0.0);
    metric("vllm:kv_offload_cpu_cache_resident_perc", "gauge",
           "Fraction of the CPU KV-cache pool that holds KV at all: allocated chunks minus the free ones (0.0 = empty, 1.0 = the pool is full).",
           static_cast<double>(c.resident_chunks) / n);
    histogram("vllm:kv_offload_cpu_allocation_size", "Histogram of the number of CPU chunks requested by each KV offload prepare_store call.",
              c.allocation_size);
    head("vllm:kv_offload_cpu_chunk_evictions_total", "counter", "Capacity evictions by whether a GPU load or a peer ever demanded the chunk.");
    num("vllm:kv_offload_cpu_chunk_evictions_total", with("ever_used=\"true\""), static_cast<double>(c.evicted_used_chunks));
    num("vllm:kv_offload_cpu_chunk_evictions_total", with("ever_used=\"false\""), static_cast<double>(c.evicted_unused_chunks));
    histogram("vllm:kv_offload_cpu_chunk_lifetime_seconds",
              "Seconds from CPU chunk readiness to its removal, by whether a capacity eviction or a cpu.invalidate hint removed it.",
              c.lifetime_eviction, "reason=\"eviction\"");
    histogram("vllm:kv_offload_cpu_chunk_idle_before_evict_seconds",
              "Seconds since the last demand of a used chunk, at its capacity eviction (an unused chunk's idle time equals its lifetime, so it is not observed).",
              c.idle_before_evict);
    histogram("vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds", "Seconds from CPU chunk readiness to its first demand.",
              c.time_to_first_demand);
  }

  // vllm:kv_offload_config_info: the static configuration as labels, value 1. One series per tier, as TieringOffloadingSpec declares
  // them (tier="0:primary" holds the cpu_ labels, tier="1:fs" the tier's own); a label another series owns reads empty.
  {
    const char *name = "vllm:kv_offload_config_info";
    head(name, "gauge",
         "Static configuration of the KV offload managers of this engine instance. Each engine reports its own configuration, not the instance total.");
    const auto series = [&](const char *tier, bool primary) {
      std::string l = label.substr(0, label.size() - 1);
      const auto add = [&](const char *key, const std::string &v) { l += std::string(",") + key + "=\"" + v + "\""; };
      add("tier", tier);
      add("cpu_num_chunks", primary ? std::to_string(k.cpu_num_chunks) : "");
      add("cpu_blocks_per_chunk", primary ? std::to_string(k.cpu_blocks_per_chunk) : "");
      add("cpu_kv_cache_size_bytes", primary ? std::to_string(k.cpu_kv_cache_size_bytes) : "");
      add("cpu_kv_cache_size_tokens", primary && k.cpu_kv_cache_size_tokens >= 0 ? std::to_string(k.cpu_kv_cache_size_tokens) : "");
      add("tier_type", primary ? "" : k.tier_type);
      add("access_mode", primary ? "" : k.access_mode);
      add("n_read_threads", primary ? "" : std::to_string(k.n_read_threads));
      add("n_write_threads", primary ? "" : std::to_string(k.n_write_threads));
      add("xen_max_bytes", primary ? "" : std::to_string(k.max_bytes));
      add("xen_max_records", primary ? "" : std::to_string(k.max_records));
      add("xen_min_tokens", primary ? "" : std::to_string(k.min_tokens));
      num(name, l + "}", 1);
    };
    if (k.ram_on) series(kKvOffloadPrimaryLabel, true);
    if (k.fs_on) series(kKvOffloadTierLabel, false);
  }

  if (k.ram_on) metric("xenithium:kv_offload_cpu_bytes", "gauge", "Payload bytes the CPU tier's records hold now.", static_cast<double>(st.cpu_bytes));
  if (k.ram_on) {  // a slot's KV image saved off the scheduler thread (the model's copy worker)
    metric("xenithium:kv_offload_saves_async_total", "counter", "KV images saved into the CPU tier by the copy worker, off the scheduler thread.",
           static_cast<double>(io.saves_async));
    metric("xenithium:kv_offload_save_wall_seconds_total", "counter", "Wall seconds those saves took (the worker's time, not the scheduler's).", io.save_wall_s);
    metric("xenithium:kv_offload_save_wait_seconds_total", "counter",
           "Seconds the scheduler waited for a save in flight (it needed pages the save still held). 0 unless the KV pool is under pressure.", io.save_wait_s);
    metric("xenithium:kv_offload_saves_inflight", "gauge", "KV images being copied into the CPU tier now.", static_cast<double>(io.saves_inflight));
  }
  if (k.fs_on) {
    metric("xenithium:kv_offload_fs_bytes", "gauge", "Payload bytes the file-system tier's directory holds now.", static_cast<double>(st.spill_bytes));
    metric("xenithium:kv_offload_fs_evictions_total", "counter", "Records the file-system tier's byte cap or record bound removed.",
           static_cast<double>(st.spill_evictions));
    metric("xenithium:kv_offload_fs_write_queue_records", "gauge", "Records staged or being written by the file-system tier's writer threads now.",
           static_cast<double>(io.write_queue_records));
    metric("xenithium:kv_offload_fs_write_staged_bytes", "gauge", "Staging bytes the writes in flight hold now.", static_cast<double>(io.write_staged_bytes));
    metric("xenithium:kv_offload_fs_read_queue_records", "gauge", "Records being read ahead, or read ahead and not yet used, by the file-system tier now.",
           static_cast<double>(io.read_queue_records));
    metric("xenithium:kv_offload_fs_read_staged_bytes", "gauge", "Staging bytes the read-ahead holds now.", static_cast<double>(io.read_staged_bytes));
    metric("xenithium:kv_offload_fs_index_write_failures_total", "counter",
           "Writes of the file-system tier's index (index.bin, on its own thread) that failed; the file keeps the last index written.",
           static_cast<double>(st.spill_index_write_failures));
  }
  metric("xenithium:kv_offload_index_moved_total", "counter",
         "Reloads whose record had moved in the index between its choice and its reload (found again by its id).",
         static_cast<double>(st.spill_index_moved));
  // the store policy (kv.set store_policy / store_after_requests): what it is, what it copied, what it left alone, what eviction found
  {
    const char *name = "xenithium:kv_store_policy_info";
    head(name, "gauge", "The KV store policy now (fast, ahead or evict) and the request count at which ahead first copies a sequence; value 1.");
    num(name, with("policy=\"" + st.store_policy + "\",after_requests=\"" + std::to_string(st.store_after_requests) + "\""), 1);
  }
  {
    const char *name = "xenithium:kv_offload_store_copies_total";
    head(name, "counter", "Sequences copied into the offload tier: when=ahead, a write-ahead copy of a parked sequence; when=evict, a copy made at eviction or preemption.");
    num(name, with("when=\"ahead\""), static_cast<double>(st.store_copies_ahead));
    num(name, with("when=\"evict\""), static_cast<double>(st.store_copies_evict));
  }
  metric("xenithium:kv_offload_store_skipped_total", "counter",
         "Parked sequences store_policy ahead left uncopied because they had served fewer than store_after_requests requests (one-shot prompts).",
         static_cast<double>(st.store_skipped_one_shot));
  {
    const char *name = "xenithium:kv_offload_evictions_total";
    head(name, "counter",
         "Sequences whose GPU state was dropped (an eviction for pages or a slot, a preemption), by whether the offload tier held a copy of that state: copy=held, copy=none.");
    num(name, with("copy=\"held\""), static_cast<double>(st.evictions_with_copy));
    num(name, with("copy=\"none\""), static_cast<double>(st.evictions_without_copy));
  }
  metric("xenithium:kv_offload_reloads_total", "counter", "Sequences reloaded from the offload tier onto a slot (a request that continued one).",
         static_cast<double>(st.spill_restores));
}

}  // namespace xenithium::server
