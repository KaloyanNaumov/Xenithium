// Xenithium · /metrics series every vLLM server exports for requests and the prompt, under vLLM's names, labels and buckets, so a
// dashboard or recording rule written for vLLM reads this engine unchanged (standing rule: vLLM's names and semantics wherever a
// consumer uses them; engine-only facts keep `xenithium:`). Header only: the server's metrics_body appends it, and
// tests/test_vllm_parity_metrics_host.cpp checks every name, label and the sums.
//
// From vLLM's sources (Loom code-vllm-upstream):
//   vllm/v1/metrics/stats.py PromptTokenStats, loggers.py   vllm:prompt_tokens_by_source_total{source=local_compute|local_cache_hit|
//                                                            external_kv_transfer}: computed + local_cache_hit + external_kv_transfer
//                                                            = prompt tokens; local_cache_hit + external_kv_transfer = the tokens
//                                                            skipped in prefill
//   loggers.py                                              vllm:num_requests_waiting_by_reason{reason=capacity|deferred}: the two
//                                                            add up to vllm:num_requests_waiting
//                                                            vllm:request_prompt_tokens, vllm:request_prefill_kv_computed_tokens
//                                                            (per finished request; 1-2-5 buckets to max_model_len)
//                                                            vllm:request_success_total{finished_reason}
//                                                            vllm:inter_token_latency_seconds (one sample per request per event)
//                                                            vllm:iteration_tokens_total (a histogram, as vLLM names it)
// What each means here: a prompt token is counted once, when its prefill call ends (a recompute after a preemption adds none).
// local_cache_hit = the prefix a parked slot's live state or a snapshot continued; external_kv_transfer = the prefix an offload
// record (the RAM or the file-system tier) put back onto the slot; local_compute = the rest. `deferred` waiting requests are the ones
// held for a running request's prefill of their common prefix; the rest wait for a slot or KV pages. finished_reason `abort` is a
// cancelled request and a queue-deadline expiry (vLLM has no separate reason for it). The finished-request histograms see the
// requests that held a slot; one that ended in the queue counts in request_success_total only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <utility>

#include "xenithium/core/engine.hpp"
#include "xenithium/server/kv_offload_metrics.hpp"

namespace xenithium::server {

inline void append_vllm_parity_metrics(std::string &s, const core::Stats &st, const std::string &label) {
  const std::string base = label.substr(0, label.size() - 1);  // {model_name="x"  (one more label opens with a comma)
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
  auto num = [&](const std::string &name, const std::string &labels, double v) {
    s += name;
    s += labels;
    char b[48];
    std::snprintf(b, sizeof b, " %.17g\n", v);
    s += b;
  };
  auto split = [&](const char *name, const char *type, const char *help, const char *key,
                   std::initializer_list<std::pair<const char *, double>> values) {
    head(name, type, help);
    for (const auto &[value, v] : values) num(name, base + "," + key + "=\"" + value + "\"}", v);
  };
  auto histogram = [&](const char *name, const char *help, const auto &h) {
    head(name, "histogram", help);
    uint64_t cum = 0;
    char b[48];
    for (int i = 0; i <= h.kBounds; ++i) {
      cum += h.bucket[i];
      s += name;
      s += "_bucket";
      s += base + ",le=\"" + (i < h.kBounds ? prom_le(h.bounds[i]) : std::string("+Inf")) + "\"}";
      std::snprintf(b, sizeof b, " %llu\n", static_cast<unsigned long long>(cum));
      s += b;
    }
    num(std::string(name) + "_sum", label, h.sum);
    num(std::string(name) + "_count", label, static_cast<double>(h.count));
  };

  split("vllm:prompt_tokens_by_source_total", "counter",
        "Number of prompt tokens by source: local_compute (prefilled by the model), local_cache_hit (continued from the prefix cache), "
        "external_kv_transfer (reloaded from an offload record).",
        "source",
        {{"local_compute", static_cast<double>(st.prompt_src_compute)},
         {"local_cache_hit", static_cast<double>(st.prompt_src_local)},
         {"external_kv_transfer", static_cast<double>(st.prompt_src_external)}});

  const double deferred = std::min<double>(st.waiting_deferred, st.waiting);
  split("vllm:num_requests_waiting_by_reason", "gauge",
        "Number of waiting requests by reason. Reason labels: 'capacity' = waiting for a slot or KV pages; 'deferred' = held for a "
        "running request's prefill of their common prefix. Sum of all reasons equals vllm:num_requests_waiting.",
        "reason", {{"capacity", st.waiting - deferred}, {"deferred", deferred}});

  histogram("vllm:request_prompt_tokens", "Number of prefill tokens processed.", st.request_prompt_tokens);
  histogram("vllm:request_prefill_kv_computed_tokens", "Histogram of new KV tokens computed during prefill (excluding cached tokens).",
            st.request_prefill_computed);

  const auto ended = [&](core::Finish f) { return static_cast<double>(st.finished_by[static_cast<int>(f)]); };
  split("vllm:request_success_total", "counter", "Count of successfully processed requests, by finish reason (stop, length, abort, error).",
        "finished_reason",
        {{"stop", ended(core::Finish::stop)},
         {"length", ended(core::Finish::length)},
         {"abort", ended(core::Finish::cancelled) + ended(core::Finish::expired)},
         {"error", ended(core::Finish::error)}});

  histogram("vllm:inter_token_latency_seconds", "Histogram of inter-token latency in seconds.", st.inter_token);
  histogram("vllm:iteration_tokens_total", "Histogram of number of tokens per engine_step.", st.iteration_tokens);
}

}  // namespace xenithium::server
