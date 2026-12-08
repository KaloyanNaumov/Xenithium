// Xenithium · a benchmark preset's scenario steps (bench_steps.hpp).
#include "bench_steps.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "api_error.hpp"
#include "format.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

// The parameters that hold one request's context length, by scenario (tools/bench/scenarios/*.cpp kParams), with the
// parameter whose tokens the same request adds: a reply, or what an agent produces on top of its document. A test
// checks that every entry names a declared parameter.
constexpr ContextLength kContextLengths[] = {
    {.scenario = "prefill", .key = "depths", .added_key = "reply_tokens"},
    {.scenario = "deep-decode", .key = "depths", .added_key = "reply_tokens"},
    {.scenario = "needle", .key = "depths", .added_key = "reply_tokens"},
    {.scenario = "burst", .key = "depth", .added_key = "reply_tokens"},
    {.scenario = "late-arrival", .key = "depth", .added_key = "reply_tokens"},
    {.scenario = "mixed", .key = "depth", .added_key = "reply_tokens"},
    {.scenario = "prefill-decode", .key = "depth", .added_key = "reply_tokens"},
    {.scenario = "prefill-decode", .key = "decoder_depth", .added_key = "stream_tokens"},
    {.scenario = "turns", .key = "start_tokens", .added_key = "reply_tokens"},
    {.scenario = "quality", .key = "context_tokens", .added_key = "reply_tokens"},
    {.scenario = "repeat", .key = "cache_depth", .added_key = "reply_tokens"},
    {.scenario = "autocomplete", .key = "prefix_tokens", .added_key = "reply_tokens"},
    {.scenario = "long-agents", .key = "depth", .added_key = "produce_tokens"},
    {.scenario = "long-reply", .key = "reply_tokens", .added_key = ""},
};

// The parameter that sets how many requests a scenario has in flight at once (tools/bench/scenarios/*.cpp), by scenario.
// `beside` counts the requests that run with them: the late prompt, the long document, the prompt read beside the
// decoders. A scenario not listed runs one request at a time, or (arrivals) at a rate that holds no fixed number. A test
// checks that every entry names a declared parameter.
constexpr StreamCount kStreamCounts[] = {
    {.scenario = "concurrency", .key = "levels", .beside = 0},
    {.scenario = "rag", .key = "concurrency", .beside = 0},
    {.scenario = "chat-sessions", .key = "users", .beside = 0},
    {.scenario = "autocomplete", .key = "developers", .beside = 0},
    {.scenario = "long-agents", .key = "agents", .beside = 0},
    {.scenario = "burst", .key = "requests", .beside = 0},
    {.scenario = "late-arrival", .key = "streams", .beside = 1},
    {.scenario = "mixed", .key = "short_streams", .beside = 1},
    {.scenario = "prefill-decode", .key = "decoders", .beside = 1},
};

[[noreturn]] void invalid(const std::string &message) { throw ApiError(status::kBadRequest, "invalid", message); }

std::string_view form_name(ParamForm form) {
  switch (form) {
    case ParamForm::number: return "number";
    case ParamForm::numbers: return "numbers";
    case ParamForm::text: return "text";
  }
  return "text";
}

const bench::ParamSpec *find_param(const bench::Scenario &scenario, std::string_view key) {
  for (const bench::ParamSpec &p : scenario.params())
    if (p.key == key) return &p;
  return nullptr;
}

std::string scenario_ids() {
  std::string out;
  for (const auto &s : bench_scenarios()) out += (out.empty() ? "" : ", ") + std::string(s->id());
  return out;
}

std::string param_keys(const bench::Scenario &scenario) {
  std::string out;
  for (const bench::ParamSpec &p : scenario.params()) out += (out.empty() ? "" : ", ") + std::string(p.key);
  return out;
}

json::Value params_json(const bench::Params &params) {
  json::Value o = json::Value::object();
  for (const auto &[key, value] : params.all()) o.set(key, jstr(value));
  return o;
}

bool non_negative(double x) { return std::isfinite(x) && x >= 0; }

// True for a number or a list of numbers that takes whole numbers only (text takes no number).
bool is_whole(const bench::ParamSpec &spec) { return form_of(spec) != ParamForm::text && spec.kind == bench::ParamKind::whole; }

// What a number parameter takes, as the messages name it: "whole number" or "number".
std::string_view noun_of(const bench::ParamSpec &spec) { return spec.kind == bench::ParamKind::whole ? "whole number" : "number"; }

// What is wrong with `value` for the parameter `spec`, in the bench's words where its getters say it; nullopt when
// it reads as the parameter's form.
std::optional<std::string> value_problem(const bench::ParamSpec &spec, const std::string &value) {
  const std::string key(spec.key);
  const std::string example = "for example " + std::string(spec.fallback);
  const std::string noun(noun_of(spec));
  if (value.empty()) {
    if (spec.fallback.empty()) return std::nullopt;
    return "parameter " + key + " is empty: leave it out to use its default, " + std::string(spec.fallback) + ".";
  }
  const bench::Params one{{key, value}};
  try {
    bench::check_value(spec, value);
    switch (form_of(spec)) {
      case ParamForm::number:
        if (!non_negative(one.real(key))) return "parameter " + key + " takes a " + noun + " of 0 or more, " + example + ".";
        break;
      case ParamForm::numbers: {
        const std::vector<double> numbers = one.reals(key);
        if (!std::ranges::all_of(numbers, non_negative)) return "parameter " + key + " takes " + noun + "s of 0 or more separated by commas, " + example + ".";
        break;
      }
      case ParamForm::text: break;
    }
  } catch (const std::invalid_argument &e) {
    return std::string(e.what()) + ": enter " + (form_of(spec) == ParamForm::numbers ? noun + "s separated by commas, " : "a " + noun + ", ") + example + ".";
  }
  return std::nullopt;
}

std::string param_text(const std::string &where, const json::Member &m) {
  if (m.second.is_string()) return m.second.str;
  if (m.second.is_number()) return m.second.str;  // the number's lexeme, as written
  invalid(where + ".params." + m.first + " takes text or a number, for example \"2\".");
}

// Throws ApiError 400 for a parameter the scenario does not declare, a value not of its form, or a combination the
// scenario's own check refuses.
void check_step(const bench::Scenario &scenario, const bench::SuiteStep &step, const std::string &where) {
  const std::string id(scenario.id());
  for (const auto &[key, value] : step.params.all()) {
    const bench::ParamSpec *spec = find_param(scenario, key);
    if (!spec) invalid(where + ": " + id + " has no parameter \"" + key + "\". Its parameters: " + param_keys(scenario) + ".");
    if (const std::optional<std::string> why = value_problem(*spec, value)) invalid(where + " (" + id + "): " + *why);
  }
  try {
    scenario.check(bench::Params::merged(scenario.params(), step.params));
  } catch (const std::invalid_argument &e) {
    invalid(where + " (" + id + "): " + e.what() + ".");
  }
}

// The whole numbers of a parameter; nullopt when its value is not one ("auto", a fraction).
std::optional<std::vector<int64_t>> whole_numbers(const bench::Params &params, std::string_view key) {
  try {
    return params.integers(key);
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
}

std::string listed(const std::vector<int64_t> &numbers) {
  std::string out;
  for (const int64_t n : numbers) out += (out.empty() ? "" : ", ") + bench::with_thousands(n);
  return out;
}

std::optional<std::string> length_refusal(const bench::Scenario &scenario, const bench::Params &params, const ContextLength &c, int64_t max_context) {
  const bench::ParamSpec *spec = find_param(scenario, c.key);
  const std::optional<std::vector<int64_t>> lengths = whole_numbers(params, c.key);
  if (!spec || !lengths || lengths->empty()) return std::nullopt;
  const std::optional<std::vector<int64_t>> added = c.added_key.empty() ? std::vector<int64_t>{0} : whole_numbers(params, c.added_key);
  const int64_t extra = added && !added->empty() ? added->front() : 0;
  const auto fits = [&](int64_t n) { return n + extra <= max_context; };
  const std::string key(c.key);
  const std::string limit = " this model supports (" + bench::with_thousands(max_context) + ")";
  const std::string with_added = c.added_key.empty() ? std::string() : " with " + std::string(c.added_key) + " " + bench::with_thousands(extra);
  if (form_of(*spec) == ParamForm::numbers) {
    if (std::ranges::any_of(*lengths, fits)) return std::nullopt;
    return "no value of " + key + " (" + listed(*lengths) + ") fits" + limit + with_added + ". Add a shorter one or remove the step.";
  }
  if (fits(lengths->front())) return std::nullopt;
  return key + " " + bench::with_thousands(lengths->front()) + with_added + " is more than" + limit + ". Lower " + key + " or remove the step.";
}

}  // namespace

const std::vector<std::unique_ptr<bench::Scenario>> &bench_scenarios() {
  static const std::vector<std::unique_ptr<bench::Scenario>> scenarios = bench::all_scenarios();
  return scenarios;
}

const bench::Scenario *find_scenario(std::string_view id) {
  for (const auto &s : bench_scenarios())
    if (s->id() == id) return s.get();
  return nullptr;
}

json::Value scenarios_json() {
  json::Value list = jarr();
  for (const auto &s : bench_scenarios()) {
    json::Value params = jarr();
    for (const bench::ParamSpec &p : s->params())
      params.push(jobj({{"key", jstr(p.key)}, {"default", jstr(p.fallback)}, {"about", jstr(p.about)}, {"form", jstr(form_name(form_of(p)))}, {"whole", jbool(is_whole(p))}}));
    list.push(jobj({{"id", jstr(s->id())}, {"title", jstr(s->title())}, {"about", jstr(s->about())}, {"params", params}}));
  }
  return list;
}

json::Value suites_json() {
  json::Value list = jarr();
  for (const bench::Suite &suite : bench::suites()) {
    json::Value steps = jarr();
    for (const bench::SuiteStep &step : suite.steps) steps.push(step_to_json(step));
    list.push(jobj({{"id", jstr(suite.id)}, {"about", jstr(suite.about)}, {"minutes", jint(suite.minutes)}, {"steps", steps}}));
  }
  return list;
}

bench::SuiteStep step_from_json(const json::Value &v, size_t index) {
  const std::string where = "spec.steps[" + std::to_string(index) + "]";
  if (!v.is_object()) invalid(where + " takes {\"scenario\": \"decode\", \"params\": {\"passes\": \"2\"}}.");
  const std::string id = string_at(v, "scenario").value_or("");
  const bench::Scenario *scenario = find_scenario(id);
  if (!scenario) invalid(where + ".scenario \"" + id + "\" is not a scenario of the bench. Choose one of: " + scenario_ids() + ".");
  bench::SuiteStep step{.scenario = id, .params = {}};
  if (const json::Value *params = v.get("params"); params && !params->is_null()) {
    if (!params->is_object()) invalid(where + ".params takes an object of parameter values, for example {\"passes\": \"2\"}.");
    for (const json::Member &m : params->obj) step.params.set(m.first, param_text(where, m));
  }
  check_step(*scenario, step, where);
  return step;
}

json::Value step_to_json(const bench::SuiteStep &step) { return jobj({{"scenario", jstr(step.scenario)}, {"params", params_json(step.params)}}); }

bench::Params merged_params(const bench::SuiteStep &step) {
  const bench::Scenario *scenario = find_scenario(step.scenario);
  if (!scenario) throw std::invalid_argument("no scenario \"" + step.scenario + "\"");
  return bench::Params::merged(scenario->params(), step.params);
}

std::optional<std::string> step_refusal(const bench::SuiteStep &step, int64_t max_context) {
  const bench::Scenario *scenario = find_scenario(step.scenario);
  if (max_context <= 0 || !scenario) return std::nullopt;
  const bench::Params params = merged_params(step);
  for (const ContextLength &c : kContextLengths)
    if (c.scenario == step.scenario)
      if (const std::optional<std::string> why = length_refusal(*scenario, params, c, max_context)) return step.scenario + ": " + *why;
  return std::nullopt;
}

std::span<const ContextLength> context_lengths() { return kContextLengths; }

int64_t step_streams(const bench::SuiteStep &step) {
  for (const StreamCount &c : kStreamCounts) {
    if (c.scenario != step.scenario) continue;
    const std::optional<std::vector<int64_t>> counts = whole_numbers(merged_params(step), c.key);
    if (!counts || counts->empty()) break;
    return std::ranges::max(*counts) + c.beside;
  }
  return 1;
}

std::span<const StreamCount> stream_counts() { return kStreamCounts; }

}  // namespace xenithium::launch::web
