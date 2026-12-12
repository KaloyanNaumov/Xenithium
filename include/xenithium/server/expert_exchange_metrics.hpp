// Xenithium · /metrics series of the live expert exchange (header only: the server's metrics_body appends it, and
// tests/test_expert_exchange_metrics_host.cpp checks the render). vLLM has no counterpart (it never swaps experts between
// VRAM and host), so the names keep the `xenithium:` prefix (decision D1).
//   xenithium:expert_exchange_rounds_total          counter  rounds that moved experts
//   xenithium:expert_exchange_swaps_total           counter  experts moved (each swap brings one cold expert in, sends one hot out)
//   xenithium:expert_exchange_deferred_total        counter  rounds put off
//   xenithium:expert_exchange_bytes_total{direction} counter  blob bytes copied, all cards: "in" host -> card, "out" card -> host
//   xenithium:experts_hot                           gauge    experts in VRAM now
//   xenithium:experts_total                         gauge    all routed experts
// The series appear only when the exchange is on. A per-step view is the rate of the counters against
// xenithium:engine_steps_total.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

// `label` is the server's model label (`{model_name="..."}`).
inline void append_expert_exchange_metrics(std::string &s, const core::Stats &st, const std::string &label) {
  const core::ExpertExchangeInfo &x = st.expert_exchange;
  if (!x.on) return;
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
  auto line = [&](const char *name, const std::string &labels, uint64_t v) {
    s += name;
    s += labels;
    s += " ";
    s += std::to_string(v);
    s += "\n";
  };
  auto one = [&](const char *name, const char *type, const char *help, uint64_t v) {
    head(name, type, help);
    line(name, label, v);
  };
  one("xenithium:expert_exchange_rounds_total", "counter", "Expert exchange rounds that moved experts.", x.rounds);
  one("xenithium:expert_exchange_swaps_total", "counter", "Experts moved by the exchange: each swap brings one cold expert into VRAM and sends one hot expert out.", x.swaps);
  one("xenithium:expert_exchange_deferred_total", "counter", "Exchange rounds put off (a split prompt call in flight, or the copies not done at a step boundary).", x.deferred);
  const char *bytes = "xenithium:expert_exchange_bytes_total";
  head(bytes, "counter", "Expert blob bytes the exchange copied, all cards: direction in = host to card, out = card to host.");
  const std::string base = label.empty() ? std::string("{") : label.substr(0, label.size() - 1) + ",";
  line(bytes, base + "direction=\"in\"}", x.bytes_in);
  line(bytes, base + "direction=\"out\"}", x.bytes_out);
  one("xenithium:experts_hot", "gauge", "Routed experts in VRAM now (the others are read from host RAM).", x.hot_experts);
  one("xenithium:experts_total", "gauge", "All routed experts (layers x experts per layer).", x.experts);
}

}  // namespace xenithium::server
