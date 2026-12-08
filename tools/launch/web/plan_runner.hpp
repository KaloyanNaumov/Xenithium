// Xenithium · the memory plan as the console's API gives it (POST /api/plan): the server's own
// `--plan` run through scripts/start-server.sh on a launch settings file (run_plan, read_plan and plan_issues: the
// terminal launcher's calls), its parts per card, the KV pool, the pinned host RAM, its findings as problems, and the
// command the launch would run. Several value sets plan in parallel: one process each.
#pragma once

#include <atomic>
#include <optional>
#include <string>
#include <vector>

#include "settings.hpp"
#include "xenithium/memory/plan.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// One plan: the API's object, or why the plan could not run at all. A value set the server refuses is a plan too, one
// that does not load (refused_plan): its reason is an answer about the values, not a failure of the console.
struct PlanOutcome {
  std::optional<json::Value> plan{};
  std::string error{};  // why no plan ran (timed out, no server binary, killed); "" when there is a plan
  [[nodiscard]] bool loads() const;  // the plan ran and refuses nothing
  [[nodiscard]] std::string refusal() const;  // its first error's text, else the error ("" when it loads)
};

// A memory::Plan as the API's Plan. `server_running`: the plan was made on idle cards and a running server's
// host RAM is counted in what is free (plan_issues' rule), so neither refuses the load.
[[nodiscard]] json::Value plan_json(const memory::Plan &p, bool server_running, const std::string &command);

// The plan of values the server refused before planning: no cards, no pool, `why` as its one error problem naming
// `setting` (null when the reason names none).
[[nodiscard]] json::Value refused_plan(const std::optional<std::string> &setting, const std::string &why);

// The catalogue key whose server flag the server's reason starts with ("--kv int8-v4h: ..." -> XEN_KV). Where keys
// share a flag (each arch's card count is --tp), the one this arch reads; nullopt when the reason names no flag.
[[nodiscard]] std::optional<std::string> setting_of_reason(const Catalog &cat, std::string_view arch, const Values &values, std::string_view reason);

class PlanRunner {
 public:
  PlanRunner(std::string root, std::string state_dir, const Catalog &cat);

  // The plan of a launch with these values (every setting: SettingsFiles::launch_values_for). While a server runs it
  // plans on idle cards, as a launch that stops it first would find them.
  [[nodiscard]] PlanOutcome plan_of(const ModelInfo &m, const Values &launch_values, bool server_running) const;
  // The same for several value sets at once, in order.
  [[nodiscard]] std::vector<PlanOutcome> plans_of(const ModelInfo &m, const std::vector<Values> &launch_values, bool server_running) const;

 private:
  [[nodiscard]] std::string next_env_file() const;

  std::string root_;
  std::string state_dir_;
  const Catalog &cat_;
  mutable std::atomic<uint64_t> serial_{0};
};

}  // namespace xenithium::launch::web
