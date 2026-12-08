// Xenithium · a benchmark preset's scenario steps: the bench library's scenarios and suites as the console lists
// them (read from bench::all_scenarios() and bench::suites(), never copied), one step read from a spec and checked
// against its scenario's declared parameters, and why a step cannot run on a model's context.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "scenario.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// The bench's scenarios, made once: their objects only describe and run, they hold no state.
[[nodiscard]] const std::vector<std::unique_ptr<bench::Scenario>> &bench_scenarios();
[[nodiscard]] const bench::Scenario *find_scenario(std::string_view id);

// The value a parameter takes, as its default is written: a number ("2", "1.5"), a list of numbers ("1,4,8"), or
// text ("code", "auto", "" for a list of names). The app shows and checks the input by it.
enum class ParamForm { number, numbers, text };
[[nodiscard]] ParamForm form_of(const bench::ParamSpec &spec);

// GET /api/bench/options' `scenarios`: [{id, title, about, params: [{key, default, about, form}]}], in report order.
[[nodiscard]] json::Value scenarios_json();
// ... and `suites`: [{id, about, minutes, steps: [{scenario, params}]}].
[[nodiscard]] json::Value suites_json();

// spec.steps[index]: {"scenario": "prefill", "params": {"depths": "8000,32000"}}. A value may be a JSON string or
// number. Throws ApiError 400 `invalid` for an unknown scenario (listing the scenarios), an unknown parameter (listing
// the scenario's), a value not of its parameter's form, or one the scenario's own check refuses (its message).
[[nodiscard]] bench::SuiteStep step_from_json(const json::Value &v, size_t index);
[[nodiscard]] json::Value step_to_json(const bench::SuiteStep &step);
// Every parameter of a checked step: its scenario's defaults with the step's values over them.
[[nodiscard]] bench::Params merged_params(const bench::SuiteStep &step);

// Why the step cannot run on a model whose longest request is max_context tokens (0 = not known); nullopt when it can.
[[nodiscard]] std::optional<std::string> step_refusal(const bench::SuiteStep &step, int64_t max_context);

// The parameters step_refusal reads: one request's context length and the parameter whose tokens come on top of it
// ("" = none). A list of lengths (prefill's depths) is skipped value by value by its scenario past the context, so
// such a step is refused only when no value fits.
struct ContextLength {
  std::string_view scenario;
  std::string_view key;
  std::string_view added_key;
};
[[nodiscard]] std::span<const ContextLength> context_lengths();

}  // namespace xenithium::launch::web
