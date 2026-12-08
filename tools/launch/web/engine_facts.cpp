// Xenithium · what a console job reads from the engine it measures (engine_facts.hpp).
#include "engine_facts.hpp"

#include "api_error.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

// The vendor word card names start with; the console shows the model ("Arc Pro B70"), as the machine card does.
constexpr std::string_view kVendorPrefix = "Intel ";
constexpr double kMsPerSecond = 1000;

}  // namespace

std::string card_model_name(std::string_view driver_name) {
  return std::string(driver_name.starts_with(kVendorPrefix) ? driver_name.substr(kVendorPrefix.size()) : driver_name);
}

std::optional<json::Value> engine_json(const EngineClient &engine, std::string_view target, std::string_view client_name) {
  const EngineReply reply = engine.get(target, client_name);
  if (!reply.reachable || reply.status != status::kOk) return std::nullopt;
  json::Value v = reply.json();
  return v.is_object() ? std::optional<json::Value>(std::move(v)) : std::nullopt;
}

ServedFacts served_facts(const json::Value &status) {
  ServedFacts f;
  f.version = string_at(status, "version");
  f.commit = string_at(status, "commit");
  if (const json::Value *model = status.get_object("model")) f.weights_id = string_at(*model, "weights_id");
  if (const json::Value *cards = status.get_array("cards"); cards && !cards->arr.empty()) {
    f.cards = static_cast<int>(cards->arr.size());
    if (const std::optional<std::string> name = string_at(cards->arr.front(), "name")) f.gpu = card_model_name(*name);
    if (const std::optional<int64_t> index = int_at(cards->arr.front(), "index")) f.first_card_index = static_cast<int>(*index);
  }
  if (const json::Value *kv = status.get_object("kv")) f.kv_pool_tokens = int_at(*kv, "pool_tokens");
  f.exact = bool_at(status, "exact");
  return f;
}

Values settings_of_config(const json::Value &config) {
  Values out;
  const json::Value *list = config.get_array("settings");
  if (!list) return out;
  for (const json::Value &s : list->arr) {
    const std::optional<std::string> key = string_at(s, "key");
    const std::optional<std::string> value = string_at(s, "value");
    if (key && value && string_at(s, "source") != "default") out[*key] = *value;
  }
  return out;
}

std::optional<StatsSnapshot> stats_snapshot(const json::Value &stats) {
  const json::Value *counters = stats.get_object("counters");
  if (!counters) return std::nullopt;
  StatsSnapshot s;
  s.generation_tokens = int_at(*counters, "generation_tokens_total").value_or(0);
  s.spec_drafts = int_at(*counters, "spec_decode_num_drafts_total").value_or(0);
  s.spec_accepted_tokens = int_at(*counters, "spec_decode_num_accepted_tokens_total").value_or(0);
  if (const json::Value *histograms = stats.get_object("histograms"))
    if (const json::Value *steps = histograms->get_object("step_seconds")) {
      s.step_seconds_sum = number_at(*steps, "sum_s").value_or(0);
      s.steps = int_at(*steps, "count").value_or(0);
    }
  if (const json::Value *spec = stats.get_object("spec"))
    if (const json::Value *positions = spec->get_array("positions"))
      for (const json::Value &p : positions->arr)
        s.positions.push_back({.drafted = int_at(p, "drafted").value_or(0), .accepted = int_at(p, "accepted").value_or(0)});
  return s;
}

StatsSpan stats_span(const StatsSnapshot &before, const StatsSnapshot &after) {
  StatsSpan span;
  const int64_t steps = after.steps - before.steps;
  if (steps > 0) {
    span.step_ms = (after.step_seconds_sum - before.step_seconds_sum) * kMsPerSecond / static_cast<double>(steps);
    span.tokens_per_step = static_cast<double>(after.generation_tokens - before.generation_tokens) / static_cast<double>(steps);
  }
  if (const int64_t drafts = after.spec_drafts - before.spec_drafts; drafts > 0)
    span.accepted_per_step = static_cast<double>(after.spec_accepted_tokens - before.spec_accepted_tokens) / static_cast<double>(drafts);
  if (after.positions.empty() || after.positions.size() != before.positions.size()) return span;
  for (size_t i = 0; i < after.positions.size(); ++i) {
    const int64_t drafted_i = after.positions[i].drafted - before.positions[i].drafted;
    const int64_t accepted_i = after.positions[i].accepted - before.positions[i].accepted;
    span.acceptance.push_back(drafted_i > 0 ? std::optional<double>(static_cast<double>(accepted_i) / static_cast<double>(drafted_i)) : std::nullopt);
  }
  return span;
}

std::optional<StatsSnapshot> read_stats(const EngineClient &engine, std::string_view client_name) {
  const std::optional<json::Value> stats = engine_json(engine, "/xenithium/v1/stats", client_name);
  return stats ? stats_snapshot(*stats) : std::nullopt;
}

}  // namespace xenithium::launch::web
