// Host-only gate: /metrics carries what vLLM exports for the prompt and for requests, under vLLM's names, labels and buckets, so a
// Grafana dashboard or recording rule written for vLLM reads this engine unchanged (standing rule of the Xenithium line).
// Sources (Loom code-vllm-upstream): vllm/v1/metrics/stats.py (PromptTokenStats), loggers.py (prompt_tokens_by_source,
// num_requests_waiting_by_reason, request_prefill_kv_computed_tokens, request_success, inter_token_latency, iteration_tokens),
// buckets.py, vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py (lookup delays, allocation failure).
//   1. the exact series list, their types and labels;
//   2. prompt_tokens_by_source: three sources that add up to the prompt tokens; waiting_by_reason adds up to waiting;
//   3. the histograms: vLLM's buckets (prom_le text), cumulative counts, sum and count;
//   4. request_success_total: the four reasons, abort = cancelled + expired;
//   5. the offload connector's series appear with the tier on (lookup delays, allocation failure) and not with it off.
// No GPU, no server, no network.
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/server/vllm_parity_metrics.hpp"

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
  std::map<std::string, std::string> type;
  std::vector<Sample> samples;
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

double val(const Parsed &p, const std::string &name, const std::string &lab = "") {
  for (const Sample &x : p.samples)
    if (x.name == name && x.labels.find(lab) != std::string::npos) return x.value;
  return -1;
}

}  // namespace

int main() {
  const std::string label = "{model_name=\"m\"}";
  core::Stats st;
  st.prompt_tokens = 1000;
  st.prompt_src_compute = 300;
  st.prompt_src_local = 500;
  st.prompt_src_external = 200;
  st.waiting = 5;
  st.waiting_deferred = 2;
  st.finished_by[static_cast<int>(core::Finish::stop)] = 7;
  st.finished_by[static_cast<int>(core::Finish::length)] = 3;
  st.finished_by[static_cast<int>(core::Finish::cancelled)] = 2;
  st.finished_by[static_cast<int>(core::Finish::expired)] = 1;
  st.finished_by[static_cast<int>(core::Finish::error)] = 4;
  st.request_prompt_tokens.observe(100);
  st.request_prompt_tokens.observe(70000);
  st.request_prompt_tokens.observe(900000);  // past the last bound: +Inf
  st.request_prefill_computed.observe(30);
  st.inter_token.observe(0.03);
  st.inter_token.observe(0.03);
  st.iteration_tokens.observe(1);
  st.iteration_tokens.observe(40);

  std::string s;
  server::append_vllm_parity_metrics(s, st, label);
  const Parsed p = parse(s);

  const std::map<std::string, std::string> want = {
      {"vllm:prompt_tokens_by_source_total", "counter"},
      {"vllm:num_requests_waiting_by_reason", "gauge"},
      {"vllm:request_prompt_tokens", "histogram"},
      {"vllm:request_prefill_kv_computed_tokens", "histogram"},
      {"vllm:request_success_total", "counter"},
      {"vllm:inter_token_latency_seconds", "histogram"},
      {"vllm:iteration_tokens_total", "histogram"},
  };
  expect(p.type == want, "exactly vLLM's request and prompt series, with their types (" + std::to_string(p.type.size()) + " of " + std::to_string(want.size()) + ")");
  for (const Sample &x : p.samples) expect(x.labels.find("model_name=\"m\"") != std::string::npos, "sample " + x.name + " carries the model label");

  // 2. the sources add up to the prompt tokens; the reasons to the waiting requests
  const double c = val(p, "vllm:prompt_tokens_by_source_total", "source=\"local_compute\""), l = val(p, "vllm:prompt_tokens_by_source_total", "source=\"local_cache_hit\""),
               e = val(p, "vllm:prompt_tokens_by_source_total", "source=\"external_kv_transfer\"");
  expect(c == 300 && l == 500 && e == 200 && c + l + e == static_cast<double>(st.prompt_tokens), "prompt_tokens_by_source: local_compute + local_cache_hit + external_kv_transfer = prompt tokens");
  size_t n_src = 0;
  for (const Sample &x : p.samples) n_src += x.name == "vllm:prompt_tokens_by_source_total";
  expect(n_src == 3, "prompt_tokens_by_source: exactly three source series");
  expect(val(p, "vllm:num_requests_waiting_by_reason", "reason=\"capacity\"") == 3 && val(p, "vllm:num_requests_waiting_by_reason", "reason=\"deferred\"") == 2,
         "waiting_by_reason: capacity 3 + deferred 2 = waiting 5");
  {
    core::Stats z;
    z.waiting = 1;
    z.waiting_deferred = 4;  // a stale deferred count never exceeds waiting
    std::string t;
    server::append_vllm_parity_metrics(t, z, label);
    const Parsed q = parse(t);
    expect(val(q, "vllm:num_requests_waiting_by_reason", "reason=\"capacity\"") == 0 && val(q, "vllm:num_requests_waiting_by_reason", "reason=\"deferred\"") == 1,
           "waiting_by_reason: the sum stays equal to waiting when deferred is stale");
  }

  // 4. request_success_total
  expect(val(p, "vllm:request_success_total", "finished_reason=\"stop\"") == 7 && val(p, "vllm:request_success_total", "finished_reason=\"length\"") == 3 &&
             val(p, "vllm:request_success_total", "finished_reason=\"abort\"") == 3 && val(p, "vllm:request_success_total", "finished_reason=\"error\"") == 4,
         "request_success_total: stop 7, length 3, abort 3 (cancelled 2 + expired 1), error 4");

  // 3. histograms: vLLM's buckets, le text as prometheus_client prints it
  expect(s.find("vllm:request_prompt_tokens_bucket{model_name=\"m\",le=\"1.0\"} 0\n") != std::string::npos &&
             s.find("vllm:request_prompt_tokens_bucket{model_name=\"m\",le=\"100.0\"} 1\n") != std::string::npos &&
             s.find("vllm:request_prompt_tokens_bucket{model_name=\"m\",le=\"100000.0\"} 2\n") != std::string::npos &&
             s.find("vllm:request_prompt_tokens_bucket{model_name=\"m\",le=\"200000.0\"} 2\n") != std::string::npos &&
             s.find("vllm:request_prompt_tokens_bucket{model_name=\"m\",le=\"+Inf\"} 3\n") != std::string::npos,
         "request_prompt_tokens: 1-2-5 buckets to 200000, 100 in le=100, 70000 in le=100000, 900000 in +Inf");
  expect(val(p, "vllm:request_prompt_tokens_count") == 3 && val(p, "vllm:request_prompt_tokens_sum") == 100 + 70000 + 900000, "request_prompt_tokens: count and sum");
  expect(val(p, "vllm:request_prefill_kv_computed_tokens_count") == 1 && s.find("vllm:request_prefill_kv_computed_tokens_bucket{model_name=\"m\",le=\"50.0\"} 1\n") != std::string::npos,
         "request_prefill_kv_computed_tokens: 30 lands in le=50");
  expect(s.find("vllm:inter_token_latency_seconds_bucket{model_name=\"m\",le=\"0.025\"} 0\n") != std::string::npos &&
             s.find("vllm:inter_token_latency_seconds_bucket{model_name=\"m\",le=\"0.05\"} 2\n") != std::string::npos &&
             s.find("vllm:inter_token_latency_seconds_bucket{model_name=\"m\",le=\"80.0\"} 2\n") != std::string::npos && val(p, "vllm:inter_token_latency_seconds_count") == 2,
         "inter_token_latency_seconds: vLLM's INTER_TOKEN_LATENCY_BUCKETS (0.01 ... 80) kept, two 30 ms events in le=0.05");
  {  // every ms from 1 to 50 besides vLLM's bounds (b-line 27789900): the 30 ms events land in le=0.03, not before
    const std::string b = "vllm:inter_token_latency_seconds_bucket{model_name=\"m\",le=\"";
    size_t n_le = 0;
    for (const Sample &x : p.samples) n_le += x.name == "vllm:inter_token_latency_seconds_bucket";
    expect(s.find(b + "0.001\"} 0\n") != std::string::npos && s.find(b + "0.029\"} 0\n") != std::string::npos &&
               s.find(b + "0.03\"} 2\n") != std::string::npos && s.find(b + "0.049\"} 2\n") != std::string::npos && n_le == 66 + 1,
           "inter_token_latency_seconds: 1 ms bounds from 1 to 50 ms, 66 bounds + Inf (" + std::to_string(n_le) + " buckets)");
  }
  expect(s.find("vllm:iteration_tokens_total_bucket{model_name=\"m\",le=\"1.0\"} 1\n") != std::string::npos &&
             s.find("vllm:iteration_tokens_total_bucket{model_name=\"m\",le=\"64.0\"} 2\n") != std::string::npos &&
             s.find("vllm:iteration_tokens_total_bucket{model_name=\"m\",le=\"16384.0\"} 2\n") != std::string::npos && val(p, "vllm:iteration_tokens_total_sum") == 41,
         "iteration_tokens_total: ITERATION_TOKENS_BUCKETS (1, 8, ... 16384); 1 in le=1, 40 in le=64");
  {  // cumulative and monotone
    double last = -1;
    bool mono = true;
    for (const Sample &x : p.samples)
      if (x.name == "vllm:request_prompt_tokens_bucket") mono = mono && x.value >= last, last = x.value;
    expect(mono, "request_prompt_tokens buckets are cumulative");
  }

  // 5. the offload connector's series: on with the tier, absent without
  {
    core::Stats off;
    std::string t;
    server::append_kv_offload_metrics(t, off, label);
    expect(t.find("lookup_sync_delay") == std::string::npos && t.find("allocation_failure") == std::string::npos, "tier off: no lookup delay and no allocation failure series");
    core::Stats on;
    on.kv_offload.on = true;
    on.kv_offload.ram_on = true;
    on.kv_cpu.on = true;
    on.kv_cpu.num_chunks = 8;
    on.kv_cpu.allocation_failures = 6;
    on.lookup_sync.observe(0.0003);
    on.lookup_async.observe(2.0);
    std::string u;
    server::append_kv_offload_metrics(u, on, label);
    const Parsed q = parse(u);
    expect(q.type.count("vllm:kv_offload_lookup_sync_delay_seconds") && q.type.at("vllm:kv_offload_lookup_sync_delay_seconds") == "histogram" &&
               q.type.count("vllm:kv_offload_lookup_async_delay_seconds") && q.type.at("vllm:kv_offload_lookup_async_delay_seconds") == "histogram" &&
               q.type.count("vllm:kv_offload_allocation_failure_total") && q.type.at("vllm:kv_offload_allocation_failure_total") == "counter",
           "tier on: the lookup delay histograms and the allocation failure counter");
    expect(val(q, "vllm:kv_offload_allocation_failure_total") == 6, "allocation failures are the CPU tier's refused stores");
    expect(u.find("vllm:kv_offload_lookup_sync_delay_seconds_bucket{model_name=\"m\",le=\"0.0005\"} 1\n") != std::string::npos &&
               u.find("vllm:kv_offload_lookup_sync_delay_seconds_bucket{model_name=\"m\",le=\"0.0001\"} 0\n") != std::string::npos,
           "lookup_sync_delay: vLLM's buckets (1e-05 ... 1), 0.3 ms in le=0.0005");
    expect(u.find("vllm:kv_offload_lookup_async_delay_seconds_bucket{model_name=\"m\",le=\"5.0\"} 1\n") != std::string::npos &&
               u.find("vllm:kv_offload_lookup_async_delay_seconds_bucket{model_name=\"m\",le=\"1.0\"} 0\n") != std::string::npos,
           "lookup_async_delay: vLLM's buckets (0.0001 ... 10), 2 s in le=5");
  }

  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
