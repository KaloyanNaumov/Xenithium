// Xenithium · /metrics series of the recorded step graphs' cache (header only: the server's metrics_body appends it, and
// tests/test_server.cpp checks the render over the stub engine). vLLM has no counterpart (it has no recorded step graphs),
// so the names keep the `xenithium:` prefix (decision D1). Labels: model_name and kind (decode, drafter, prefill, verify).
//   xenithium:graph_recorded_total{kind}     counter  graph recordings completed (the first capture of a shape, and the ones after an eviction)
//   xenithium:graph_evicted_total{kind}      counter  graphs dropped from the cache (the LRU at a cap, or for VRAM room)
//   xenithium:graph_rerecorded_total{kind}   counter  recordings of a shape that had been evicted before (a subset of recorded)
//   xenithium:graphs_resident{kind}          gauge    graphs held now
// Every series is there with every kind, zeros included: a model without recorded graphs (or a kind it does not keep) reads 0.
#pragma once

#include <cstdint>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

// `label` is the server's model label (`{model_name="..."}`).
inline void append_graph_cache_metrics(std::string &s, const core::Stats &st, const std::string &label) {
  const std::string base = label.empty() ? std::string("{") : label.substr(0, label.size() - 1) + ",";
  auto series = [&](const char *name, const char *type, const char *help, auto pick) {
    s += "# HELP ";
    s += name;
    s += " ";
    s += help;
    s += "\n# TYPE ";
    s += name;
    s += " ";
    s += type;
    s += "\n";
    for (int k = 0; k < core::kGraphKinds; ++k) {
      s += name;
      s += base;
      s += "kind=\"";
      s += core::graph_kind_name(k);
      s += "\"} ";
      s += std::to_string(static_cast<uint64_t>(pick(st.graph_cache.kind[k])));
      s += "\n";
    }
  };
  series("xenithium:graph_recorded_total", "counter", "Step-graph recordings completed, by kind (decode, drafter, prefill, verify).",
         [](const core::GraphCounts &c) { return c.recorded; });
  series("xenithium:graph_evicted_total", "counter", "Step graphs dropped from the graph cache (the LRU at a cap, or for VRAM room), by kind.",
         [](const core::GraphCounts &c) { return c.evicted; });
  series("xenithium:graph_rerecorded_total", "counter", "Recordings of a step-graph shape that had been evicted before (a subset of recorded), by kind.",
         [](const core::GraphCounts &c) { return c.rerecorded; });
  series("xenithium:graphs_resident", "gauge", "Step graphs held in the graph cache now, by kind.",
         [](const core::GraphCounts &c) { return c.resident; });
}

}  // namespace xenithium::server
