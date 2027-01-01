// Xenithium · what the expert planner reports to the outside (header only: the server's metrics_body and its console route
// use it, and tests/test_expert_plan_view_host.cpp checks the render).
// The planner (model/expert_planner.hpp) measures how often each routed expert is read and where the hot set (the experts
// in VRAM) stands against that. vLLM has no counterpart for the tier (its EPLB balances expert-parallel ranks), so the names
// keep the `xenithium:` prefix (decision D1).
//   xenithium:expert_load_window_reads         gauge  reads in the load window (decayed)
//   xenithium:expert_load_window_steps         gauge  decode steps the window holds
//   xenithium:expert_hot_hit_ratio             gauge  share of the window's reads that hit an expert in VRAM
//   xenithium:expert_hot_hit_ratio_best        gauge  what the best set of the same size would hit
//   xenithium:expert_layer_hot_hit_ratio{layer} gauge the hit ratio of one layer
//   xenithium:expert_hot_budget_blobs{card}    gauge  blobs the card's VRAM could hold hot (the VRAM plan's count)
//   xenithium:expert_hot_budget_unused_blobs   gauge  blobs the richer cards leave beyond the smallest card's (one set for all)
//   xenithium:expert_hot_for_hit_blobs{target} gauge  hot experts (per card) that would reach this hit ratio (0.95, 0.99)
//   xenithium:expert_round_moves               gauge  swaps in the last round that moved experts
//   xenithium:expert_round_bytes               gauge  bytes one card copied in one direction in that round
//   xenithium:expert_phase_hot_hit_ratio{phase} gauge share of the decode steps' / the prompt calls' reads that hit VRAM now
//   xenithium:expert_phase_window_reads{phase} gauge  reads of each phase in the window (unweighted, decayed)
//   xenithium:expert_reads_total{phase}        counter reads counted since the start (decode: one per expert per step; prefill: one per routed pick)
//   xenithium:expert_load_weight{phase}        gauge  what the planning load multiplies each phase by (decode_token_weight, prefill_token_weight)
//   xenithium:expert_planner_paused            gauge  1 while no round runs and the ranking file is not rewritten
//   xenithium:expert_rounds_deferred_prefill_total counter rounds put off for a prompt call (0: a round may start between its parts)
//   xenithium:expert_state_saves_total         counter the ranking file's writes
//   xenithium:expert_state_age_seconds         gauge  since the last write (absent before the first)
// The series appear whenever the load is measured (also with the exchange off or every expert in VRAM). The movement
// counters of the exchange itself are expert_exchange_metrics.hpp's.
// GET /xenithium/v1/experts renders the same plus the load and the placement: expert_plan_json().
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "xenithium/core/engine.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server {

inline void append_expert_plan_metrics(std::string &s, const core::Stats &st, const std::string &label) {
  const core::ExpertPlanInfo *p = st.expert_exchange.plan.get();
  if (!p) return;
  const std::string base = label.empty() ? std::string("{") : label.substr(0, label.size() - 1) + ",";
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
  auto num = [](double v) {
    char b[48];
    if (v == std::floor(v) && std::fabs(v) < 1e15) std::snprintf(b, sizeof b, "%.0f", v);  // whole numbers as they are (bytes, blobs)
    else std::snprintf(b, sizeof b, "%.6g", v);
    return std::string(b);
  };
  auto line = [&](const char *name, const std::string &labels, const std::string &v) {
    s += name;
    s += labels;
    s += " ";
    s += v;
    s += "\n";
  };
  auto one = [&](const char *name, const char *type, const char *help, double v) {
    head(name, type, help);
    line(name, label, num(v));
  };
  one("xenithium:expert_load_window_reads", "gauge", "Expert reads in the measured load window (decayed).", p->window_reads);
  one("xenithium:expert_load_window_steps", "gauge", "Decode steps the measured load window holds.", p->window_steps);
  one("xenithium:expert_hot_hit_ratio", "gauge", "Share of the window's expert reads served by experts in VRAM.", p->hit_ratio);
  one("xenithium:expert_hot_hit_ratio_best", "gauge", "Share the best set of as many experts in VRAM would serve.", p->hit_ratio_best);
  head("xenithium:expert_layer_hot_hit_ratio", "gauge", "Share of one layer's expert reads served by experts in VRAM.");
  for (size_t l = 0; l < p->layer_hit.size(); ++l) line("xenithium:expert_layer_hot_hit_ratio", base + "layer=\"" + std::to_string(l) + "\"}", num(p->layer_hit[l]));
  head("xenithium:expert_hot_budget_blobs", "gauge", "Expert blobs a card's VRAM could hold hot (the VRAM plan's count).");
  for (size_t c = 0; c < p->budget_blobs.size(); ++c) line("xenithium:expert_hot_budget_blobs", base + "card=\"" + std::to_string(c) + "\"}", num(static_cast<double>(p->budget_blobs[c])));
  one("xenithium:expert_hot_budget_unused_blobs", "gauge", "Blobs the cards with more room leave unused beside the smallest card's count (one hot set for all cards).",
      static_cast<double>(p->unused_blobs));
  head("xenithium:expert_hot_for_hit_blobs", "gauge", "Hot experts a card would need for the window's reads to hit VRAM at this ratio.");
  line("xenithium:expert_hot_for_hit_blobs", base + "target=\"0.95\"}", num(static_cast<double>(p->hot_for_95)));
  line("xenithium:expert_hot_for_hit_blobs", base + "target=\"0.99\"}", num(static_cast<double>(p->hot_for_99)));
  one("xenithium:expert_round_moves", "gauge", "Swaps in the last planner round that moved experts.", static_cast<double>(p->round_moves));
  one("xenithium:expert_round_bytes", "gauge", "Bytes one card copied in one direction in the last round that moved experts.", static_cast<double>(p->round_bytes));
  head("xenithium:expert_phase_hot_hit_ratio", "gauge", "Share of one phase's reads served by experts in VRAM now.");
  line("xenithium:expert_phase_hot_hit_ratio", base + "phase=\"decode\"}", num(p->hit_ratio_decode));
  line("xenithium:expert_phase_hot_hit_ratio", base + "phase=\"prefill\"}", num(p->hit_ratio_prefill));
  head("xenithium:expert_phase_window_reads", "gauge", "Reads of one phase in the load window (unweighted, decayed).");
  line("xenithium:expert_phase_window_reads", base + "phase=\"decode\"}", num(p->reads_decode));
  line("xenithium:expert_phase_window_reads", base + "phase=\"prefill\"}", num(p->reads_prefill));
  head("xenithium:expert_reads_total", "counter", "Expert reads counted since the start (decode: one per expert per step; prefill: one per routed pick of a prompt row).");
  line("xenithium:expert_reads_total", base + "phase=\"decode\"}", num(static_cast<double>(p->decode_reads_total)));
  line("xenithium:expert_reads_total", base + "phase=\"prefill\"}", num(static_cast<double>(p->prefill_reads_total)));
  head("xenithium:expert_load_weight", "gauge", "What the planning load multiplies one phase's reads by.");
  line("xenithium:expert_load_weight", base + "phase=\"decode\"}", num(p->decode_weight));
  line("xenithium:expert_load_weight", base + "phase=\"prefill\"}", num(p->prefill_weight));
  one("xenithium:expert_planner_paused", "gauge", "1 while the planner is paused: the load is measured, no round runs, the ranking file is kept.", p->paused ? 1 : 0);
  one("xenithium:expert_rounds_deferred_prefill_total", "counter", "Planner rounds put off for a prompt call: 0, a round may start between the parts of one.", static_cast<double>(p->deferred_prefill));
  if (!p->state_path.empty()) {
    one("xenithium:expert_state_saves_total", "counter", "Writes of the ranking file (the load, for the next start).", static_cast<double>(p->state_saves));
    if (p->state_age_s >= 0) one("xenithium:expert_state_age_seconds", "gauge", "Seconds since the ranking file was last written.", p->state_age_s);
  }
}

// GET /xenithium/v1/experts: the planner's view. detail=true adds the load and the hot set of every (layer, expert).
inline json::Value expert_plan_json(const core::Stats &st, bool detail) {
  using json::Value;
  Value o = Value::object();
  o.set("schema", Value::string("xenithium.experts/1"));
  const core::ExpertPlanInfo *p = st.expert_exchange.plan.get();
  if (!p) {
    o.set("on", Value::boolean(false));
    o.set("reason", Value::string("the expert load is not measured: this server has no routed experts it counts, or the ranking is off (--hot-rank empty) with --expert-exchange off"));
    return o;
  }
  o.set("on", Value::boolean(true));
  o.set("exchange", Value::boolean(p->exchange));
  o.set("scope", Value::string(p->scope));
  o.set("layout", Value::string(p->layout));
  Value w = Value::object();
  w.set("steps", Value::real(p->window_steps));
  w.set("reads", Value::real(p->window_reads));
  w.set("half_life_steps", Value::real(p->half_life));
  w.set("reads_decode", Value::real(p->reads_decode));
  w.set("reads_prefill", Value::real(p->reads_prefill));
  o.set("window", std::move(w));
  Value ph = Value::object();
  ph.set("decode_weight", Value::real(p->decode_weight));
  ph.set("prefill_weight", Value::real(p->prefill_weight));
  ph.set("hit_ratio_decode", Value::real(p->hit_ratio_decode));
  ph.set("hit_ratio_prefill", Value::real(p->hit_ratio_prefill));
  ph.set("decode_reads_total", Value::integer(static_cast<int64_t>(p->decode_reads_total)));
  ph.set("prefill_reads_total", Value::integer(static_cast<int64_t>(p->prefill_reads_total)));
  o.set("phases", std::move(ph));
  Value hot = Value::object();
  hot.set("now", Value::integer(p->hot_now));
  hot.set("total", Value::integer(p->hot_total));
  hot.set("hit_ratio", Value::real(p->hit_ratio));
  hot.set("hit_ratio_best", Value::real(p->hit_ratio_best));
  hot.set("for_95", Value::integer(p->hot_for_95));
  hot.set("for_99", Value::integer(p->hot_for_99));
  o.set("hot", std::move(hot));
  Value b = Value::object();
  Value per = Value::array();
  for (int64_t v : p->budget_blobs) per.push(Value::integer(v));
  b.set("per_card_blobs", std::move(per));
  b.set("shared_blobs", Value::integer(p->shared_budget));
  b.set("unused_blobs", Value::integer(p->unused_blobs));
  b.set("blob_bytes", Value::integer(static_cast<int64_t>(p->stride)));
  o.set("budget", std::move(b));
  Value lay = Value::array();
  for (size_t l = 0; l < p->layer_hit.size(); ++l) {
    Value e = Value::object();
    e.set("layer", Value::integer(static_cast<int64_t>(l)));
    e.set("reads", Value::real(p->layer_reads[l]));
    e.set("hot", Value::integer(p->layer_hot[l]));
    e.set("hit_ratio", Value::real(p->layer_hit[l]));
    lay.push(std::move(e));
  }
  o.set("layers", std::move(lay));
  Value cv = Value::array();
  for (const auto &c : p->curve) {
    Value e = Value::object();
    e.set("hot", Value::integer(c.first));
    e.set("best_hit_ratio", Value::real(c.second));
    cv.push(std::move(e));
  }
  o.set("curve", std::move(cv));
  Value r = Value::object();
  r.set("rounds", Value::integer(static_cast<int64_t>(p->rounds)));
  r.set("last_moves", Value::integer(static_cast<int64_t>(p->round_moves)));
  r.set("last_bytes_per_card", Value::integer(static_cast<int64_t>(p->round_bytes)));
  r.set("swaps_total", Value::integer(static_cast<int64_t>(st.expert_exchange.swaps)));
  r.set("deferred_total", Value::integer(static_cast<int64_t>(st.expert_exchange.deferred)));
  r.set("deferred_prefill_total", Value::integer(static_cast<int64_t>(p->deferred_prefill)));
  r.set("paused", Value::boolean(p->paused));
  o.set("planner", std::move(r));
  Value sv = Value::object();
  sv.set("path", Value::string(p->state_path));
  sv.set("seeded_from_file", Value::boolean(p->state_loaded));
  sv.set("saves", Value::integer(static_cast<int64_t>(p->state_saves)));
  if (p->state_age_s >= 0) sv.set("age_s", Value::real(p->state_age_s));
  o.set("state", std::move(sv));
  if (detail) {
    Value d = Value::object();
    d.set("layers", Value::integer(p->layers));
    d.set("experts_per_layer", Value::integer(p->experts));
    Value loads = Value::array(), hotv = Value::array();
    for (float v : p->loads) loads.push(Value::real(static_cast<double>(v)));
    for (uint8_t v : p->hot) hotv.push(Value::integer(v));
    d.set("loads", std::move(loads));  // [layer * experts_per_layer + expert]
    d.set("hot", std::move(hotv));     // 1 = in VRAM
    o.set("detail", std::move(d));
  }
  return o;
}

}  // namespace xenithium::server
