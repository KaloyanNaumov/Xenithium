// Xenithium · what a console job reads from the engine it measures (docs/engine-endpoints.md): the status, the
// settings the server read (the config endpoint, kept whole in a benchmark run as `server_config`) and the
// counters (the stats endpoint), whose difference over a span gives the mean decode step, the tokens per step and
// the drafts accepted per position.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine_client.hpp"
#include "settings.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// The engine's JSON object on `target`; nullopt when it is unreachable, answers another status than 200 or no object
// (an engine from before the endpoint: the job goes on without what it would have said).
[[nodiscard]] std::optional<json::Value> engine_json(const EngineClient &engine, std::string_view target, std::string_view client_name);

// A card's name as the console shows it: without the vendor word ("Intel Arc Pro B70" -> "Arc Pro B70").
[[nodiscard]] std::string card_model_name(std::string_view driver_name);

// The status endpoint's facts a benchmark run records.
struct ServedFacts {
  std::optional<std::string> version{};
  std::optional<std::string> commit{};
  std::optional<std::string> weights_id{};
  std::optional<std::string> gpu{};  // the first card's name, without the vendor ("Arc Pro B70")
  std::optional<int> first_card_index{};
  int cards = 0;  // 0 = not reported
  std::optional<int64_t> kv_pool_tokens{};
  std::optional<bool> exact{};
};
[[nodiscard]] ServedFacts served_facts(const json::Value &status);

// The config endpoint's settings as a settings file would set them: every key whose value did not come from the
// default. A secret is listed with a null value and stays out. The app's preset import reads `server_config` by the same rule.
[[nodiscard]] Values settings_of_config(const json::Value &config);

// The stats counters a span's difference is taken from.
struct StatsSnapshot {
  struct Position {
    int64_t drafted = 0;
    int64_t accepted = 0;
  };
  double step_seconds_sum = 0;
  int64_t steps = 0;  // decode steps: the step_seconds histogram's count
  int64_t generation_tokens = 0;
  int64_t spec_drafts = 0;  // speculative steps, one per request that drafted (all drafters, all depths)
  int64_t spec_accepted_tokens = 0;  // the drafts those steps accepted, however deep
  std::vector<Position> positions{};  // spec.positions; empty without a drafter
};
[[nodiscard]] std::optional<StatsSnapshot> stats_snapshot(const json::Value &stats);

// What happened between two snapshots; each nullopt when nothing of it happened (no decode step, no drafter).
struct StatsSpan {
  std::optional<double> step_ms{};  // the mean decode step
  std::optional<double> tokens_per_step{};  // generated tokens per decode step: at one stream, that stream's
  // Drafts accepted per speculative step (a request's step that drafted), from the totals: the listed positions are
  // cut at the mean row count of all drafts, so a tree or block drafter can accept deeper than they go. At one stream
  // with every step drafting, tokens_per_step is this plus the one token the model adds.
  std::optional<double> accepted_per_step{};
  std::vector<std::optional<double>> acceptance{};  // per draft position: accepted / drafted
};
[[nodiscard]] StatsSpan stats_span(const StatsSnapshot &before, const StatsSnapshot &after);

// The stats counters now, as a snapshot; nullopt for an engine without it.
[[nodiscard]] std::optional<StatsSnapshot> read_stats(const EngineClient &engine, std::string_view client_name);

}  // namespace xenithium::launch::web
