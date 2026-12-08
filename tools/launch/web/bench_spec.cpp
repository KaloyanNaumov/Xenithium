// Xenithium · what a benchmark measures and how it maps onto the bench library's scenarios (bench_spec.hpp).
#include "bench_spec.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <span>
#include <stdexcept>

#include "api_error.hpp"
#include "bench_steps.hpp"
#include "corpus.hpp"
#include "format.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

// Requests per stream count and repeat in a simple spec's sweep; the concurrency scenario sends at least
// kSweepMinRequestsPerStream per stream ("at least four per stream are sent", its `requests` parameter).
constexpr int kSweepRequestsPerRepeat = 8;
constexpr double kSweepMinRequestsPerStream = 4;
// The estimate's assumptions for a model without a run here: a slow single stream and prompt rate, so a first run
// takes less than it said; all streams together grow as the stream count to this power (a step serves every stream,
// but costs more with each).
constexpr double kAssumedDecodeTps = 20;
constexpr double kAssumedPrefillTps = 1000;
constexpr double kAssumedStreamScaling = 0.75;
// The bench's own short prompts are counted at about four characters a token (English and code).
constexpr double kAssumedCharsPerToken = 4;
// The endpoint's probe and the documents' calibration before the first phase.
constexpr double kSetupSeconds = 15;
constexpr double kSecondsPerMinute = 60;
// The simple form's members that a scenario spec's steps replace.
constexpr std::string_view kSimpleOnlyKeys[] = {"streams", "depths_tokens", "repeats"};

// The names the app shows for the embedded sets.
struct CorpusName {
  std::string_view set;
  std::string_view name;
};
constexpr CorpusName kCorpusNames[] = {{"engine", "the engine's own code and docs"}, {"generic", "generic code and prose"}};

std::string corpus_name(std::string_view set) {
  for (const CorpusName &n : kCorpusNames)
    if (n.set == set) return std::string(n.name);
  return std::string(set);
}

[[noreturn]] void invalid(const std::string &message) { throw ApiError(status::kBadRequest, "invalid", message); }

int64_t positive_int(const json::Value &v, std::string_view key, std::string_view example) {
  const json::Value *x = v.get(key);
  if (!x || !x->is_number() || !x->is_int() || x->num < 1) invalid("spec." + std::string(key) + " takes a whole number of tokens above 0, for example " + std::string(example) + ".");
  return static_cast<int64_t>(x->num);
}

// A list of whole numbers above 0, ascending without repeats.
std::vector<int64_t> positive_list(const json::Value &v, std::string_view key, std::string_view example) {
  const json::Value *x = v.get_array(key);
  if (!x) invalid("spec." + std::string(key) + " takes a list of whole numbers, for example " + std::string(example) + ".");
  std::set<int64_t> out;
  for (const json::Value &n : x->arr) {
    if (!n.is_number() || !n.is_int() || n.num < 1) invalid("spec." + std::string(key) + " holds " + json::dump(n) + ": enter whole numbers above 0, for example " + std::string(example) + ".");
    out.insert(static_cast<int64_t>(n.num));
  }
  return {out.begin(), out.end()};
}

std::string joined(const std::vector<int64_t> &numbers) {
  std::string out;
  for (const int64_t n : numbers) out += (out.empty() ? "" : ",") + std::to_string(n);
  return out;
}

json::Value int_array(const std::vector<int64_t> &numbers) {
  json::Value a = jarr();
  for (const int64_t n : numbers) a.push(jint(n));
  return a;
}

bool present(const json::Value &v, std::string_view key) {
  const json::Value *x = v.get(key);
  return x && !x->is_null();
}

DocumentPrompts document_prompts_of(const json::Value &v) {
  DocumentPrompts d{.prompt_tokens = positive_int(v, "prompt_tokens", "2048"), .output_tokens = positive_int(v, "output_tokens", "256")};
  if (d.output_tokens < kMinOutputTokens)
    invalid("spec.output_tokens: at least " + std::to_string(kMinOutputTokens) + " tokens: shorter replies measure the first token only.");
  return d;
}

SimpleForm simple_form_of(const json::Value &v) {
  SimpleForm f;
  f.streams = positive_list(v, "streams", "[1, 4, 16]");
  if (f.streams.empty()) invalid("Enter at least one stream count (spec.streams).");
  if (f.streams.back() > kMaxStreams) invalid("At most " + bench::with_thousands(kMaxStreams) + " streams (spec.streams).");
  f.documents = document_prompts_of(v);
  f.depths_tokens = positive_list(v, "depths_tokens", "[8192, 131072]");
  const std::optional<int64_t> repeats = int_at(v, "repeats");
  if (!repeats || *repeats < 1 || *repeats > kMaxRepeats) invalid("spec.repeats takes a whole number from 1 to " + std::to_string(kMaxRepeats) + ".");
  f.repeats = *repeats;
  return f;
}

ScenarioForm scenario_form_of(const json::Value &v) {
  for (const std::string_view key : kSimpleOnlyKeys)
    if (present(v, key)) invalid("spec.steps replaces spec." + std::string(key) + ": remove " + std::string(key) + ", or remove steps for the simple form.");
  const json::Value *steps = v.get_array("steps");
  if (!steps) invalid(R"(spec.steps takes a list of steps, for example [{"scenario": "decode", "params": {"passes": "2"}}].)");
  if (steps->arr.empty()) invalid("Add at least one scenario (spec.steps is empty).");
  ScenarioForm f;
  for (size_t i = 0; i < steps->arr.size(); ++i) f.steps.push_back(step_from_json(steps->arr[i], i));
  const bool prompt = present(v, "prompt_tokens");
  if (prompt != present(v, "output_tokens"))
    invalid("spec.prompt_tokens and spec.output_tokens go together: give both to send corpus documents as the short prompts, or neither to send the bench's own.");
  if (prompt) f.documents = document_prompts_of(v);
  return f;
}

std::optional<std::string> documents_refusal(const DocumentPrompts &d, int64_t max_context) {
  if (d.prompt_tokens + d.output_tokens <= max_context) return std::nullopt;
  return bench::with_thousands(d.prompt_tokens) + " and a " + bench::with_thousands(d.output_tokens) + "-token reply are more than this model supports (" +
         bench::with_thousands(max_context) + ").";
}

std::vector<BenchPhase> simple_phases(const SimpleForm &f) {
  const std::string repeats = std::to_string(f.repeats);
  std::vector<BenchPhase> phases;
  phases.push_back({.name = "Decode", .step = {.scenario = "decode", .params = {{"passes", repeats}}}, .units = static_cast<int>(f.repeats)});
  if (std::ranges::any_of(f.streams, [](int64_t n) { return n > 1; }))
    phases.push_back({.name = "Concurrency sweep",
                      .step = {.scenario = "concurrency", .params = {{"levels", joined(f.streams)}, {"requests", std::to_string(kSweepRequestsPerRepeat * f.repeats)}}},
                      .units = static_cast<int>(f.streams.size())});
  if (!f.depths_tokens.empty()) {
    const std::string depths = joined(f.depths_tokens);
    const int units = static_cast<int>(f.depths_tokens.size());
    phases.push_back({.name = "Prefill by depth", .step = {.scenario = "prefill", .params = {{"depths", depths}, {"runs", repeats}}}, .units = units});
    phases.push_back({.name = "Decode at depth",
                      .step = {.scenario = "deep-decode",
                               .params = {{"depths", depths}, {"repeats", repeats}, {"reply_tokens", std::to_string(f.documents.output_tokens)}}},
                      .units = units});
  }
  return phases;
}

// A step is one unit: its scenario reports no count the console could promise before it runs.
std::vector<BenchPhase> scenario_phases(const ScenarioForm &f) {
  std::vector<BenchPhase> phases;
  for (const bench::SuiteStep &step : f.steps) {
    const bench::Scenario *scenario = find_scenario(step.scenario);
    phases.push_back({.name = scenario ? std::string(scenario->title()) : step.scenario, .step = step, .units = 1});
  }
  return phases;
}

// ---- the estimate

// One short prompt as the estimate counts it.
struct ShortPromptSize {
  std::string category{};
  double prompt_tokens = 0;
  double reply_tokens = 0;
};

double chars_of(const bench::ShortPrompt &p) {
  double chars = static_cast<double>(p.text.size());
  for (const bench::EarlierTurn &t : p.earlier) chars += static_cast<double>(t.text.size());
  return chars;
}

std::vector<ShortPromptSize> short_prompt_sizes(const std::optional<DocumentPrompts> &documents) {
  if (documents)
    return std::vector<ShortPromptSize>(kSpecPromptCount, {.category = std::string(kSpecDocumentCategory),
                                                           .prompt_tokens = static_cast<double>(documents->prompt_tokens),
                                                           .reply_tokens = static_cast<double>(documents->output_tokens)});
  std::vector<ShortPromptSize> out;
  for (const bench::ShortPrompt &p : bench::measured_prompts())
    out.push_back({.category = std::string(p.category), .prompt_tokens = chars_of(p) / kAssumedCharsPerToken, .reply_tokens = static_cast<double>(p.max_tokens)});
  return out;
}

// All streams' decode rate at `streams`: measured, else the single stream's grown by the assumed scaling.
double decode_tps_at(const ModelSpeed &speed, int64_t streams) {
  if (const auto it = speed.decode_tps_by_streams.find(streams); it != speed.decode_tps_by_streams.end() && it->second > 0) return it->second;
  return speed.decode_tps * std::pow(static_cast<double>(streams), kAssumedStreamScaling);
}

double request_s(const ShortPromptSize &p, const ModelSpeed &speed) { return p.prompt_tokens / speed.prefill_tps + p.reply_tokens / speed.decode_tps; }

// The prompts' mean size; zeros for none.
ShortPromptSize mean_of(std::span<const ShortPromptSize> prompts) {
  ShortPromptSize mean;
  if (prompts.empty()) return mean;
  for (const ShortPromptSize &p : prompts) {
    mean.prompt_tokens += p.prompt_tokens;
    mean.reply_tokens += p.reply_tokens;
  }
  mean.prompt_tokens /= static_cast<double>(prompts.size());
  mean.reply_tokens /= static_cast<double>(prompts.size());
  return mean;
}

// decode: every wanted prompt `passes` times, after `warmup` requests per category.
double decode_seconds(const bench::Params &p, std::span<const ShortPromptSize> prompts, const ModelSpeed &speed) {
  const std::vector<std::string> only = p.list("categories");
  std::vector<ShortPromptSize> wanted;
  std::set<std::string> categories;
  for (const ShortPromptSize &s : prompts)
    if (only.empty() || std::ranges::find(only, s.category) != only.end()) {
      wanted.push_back(s);
      categories.insert(s.category);
    }
  double pass_s = 0;
  for (const ShortPromptSize &s : wanted) pass_s += request_s(s, speed);
  const double warmups = static_cast<double>(p.integer("warmup") * static_cast<int64_t>(categories.size()));
  return static_cast<double>(p.integer("passes")) * pass_s + warmups * request_s(mean_of(wanted), speed);
}

// concurrency: `warmup` requests, then per level its requests: the prompts read once each, the replies at all streams'
// decode rate.
double sweep_seconds(const bench::Params &p, std::span<const ShortPromptSize> prompts, const ModelSpeed &speed) {
  const ShortPromptSize mean = mean_of(prompts);
  double seconds = static_cast<double>(p.integer("warmup")) * request_s(mean, speed);
  const double requests = static_cast<double>(p.integer("requests"));
  for (const int64_t level : p.integers("levels")) {
    const double sent = std::max(requests, kSweepMinRequestsPerStream * static_cast<double>(level));
    seconds += sent * (mean.prompt_tokens / speed.prefill_tps + mean.reply_tokens / decode_tps_at(speed, level));
  }
  return seconds;
}

// prefill: per kind and depth, `warmup` + `runs` prompts read and a short reply.
double prefill_seconds(const bench::Params &p, std::span<const ShortPromptSize>, const ModelSpeed &speed) {
  const double prompts_per_depth = static_cast<double>((p.integer("warmup") + p.integer("runs")) * static_cast<int64_t>(p.list("kinds").size()));
  const double reply_s = static_cast<double>(p.integer("reply_tokens")) / speed.decode_tps;
  double seconds = 0;
  for (const int64_t depth : p.integers("depths")) seconds += prompts_per_depth * (static_cast<double>(depth) / speed.prefill_tps + reply_s);
  return seconds;
}

// deep-decode: per depth the document read once, then the first request and `repeats` more reply from the cache.
double deep_decode_seconds(const bench::Params &p, std::span<const ShortPromptSize>, const ModelSpeed &speed) {
  const double replies_s = static_cast<double>(1 + p.integer("repeats")) * static_cast<double>(p.integer("reply_tokens")) / speed.decode_tps;
  double seconds = 0;
  for (const int64_t depth : p.integers("depths")) seconds += static_cast<double>(depth) / speed.prefill_tps + replies_s;
  return seconds;
}

using StepSeconds = double (*)(const bench::Params &, std::span<const ShortPromptSize>, const ModelSpeed &);
struct StepTimeModel {
  std::string_view scenario;
  StepSeconds seconds;
};
// The scenarios whose time the estimate models: the ones a simple spec runs.
constexpr StepTimeModel kStepTimeModels[] = {
    {.scenario = "decode", .seconds = decode_seconds},
    {.scenario = "concurrency", .seconds = sweep_seconds},
    {.scenario = "prefill", .seconds = prefill_seconds},
    {.scenario = "deep-decode", .seconds = deep_decode_seconds},
};

// A step's seconds; nullopt for a scenario without a model, or a value its model cannot read (a fraction where the
// scenario reads a whole number: the run itself would refuse it).
std::optional<double> step_seconds(const bench::SuiteStep &step, std::span<const ShortPromptSize> prompts, const ModelSpeed &speed) {
  const auto model = std::ranges::find(kStepTimeModels, step.scenario, &StepTimeModel::scenario);
  if (model == std::ranges::end(kStepTimeModels)) return std::nullopt;
  try {
    return model->seconds(merged_params(step), prompts, speed);
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
}

}  // namespace

std::optional<DocumentPrompts> BenchSpec::documents() const {
  if (const auto *simple = std::get_if<SimpleForm>(&form)) return simple->documents;
  return std::get<ScenarioForm>(form).documents;
}

json::Value BenchSpec::to_json() const {
  if (const auto *simple = std::get_if<SimpleForm>(&form))
    return jobj({{"corpus_id", jstr(corpus_id)},
                 {"streams", int_array(simple->streams)},
                 {"prompt_tokens", jint(simple->documents.prompt_tokens)},
                 {"output_tokens", jint(simple->documents.output_tokens)},
                 {"depths_tokens", int_array(simple->depths_tokens)},
                 {"repeats", jint(simple->repeats)}});
  const ScenarioForm &scenarios = std::get<ScenarioForm>(form);
  json::Value steps = jarr();
  for (const bench::SuiteStep &step : scenarios.steps) steps.push(step_to_json(step));
  json::Value out = jobj({{"corpus_id", jstr(corpus_id)}, {"steps", steps}});
  if (scenarios.documents) {
    out.set("prompt_tokens", jint(scenarios.documents->prompt_tokens));
    out.set("output_tokens", jint(scenarios.documents->output_tokens));
  }
  return out;
}

BenchSpec spec_from_json(const json::Value &v) {
  if (!v.is_object())
    invalid("spec must be an object: {corpus_id, streams, prompt_tokens, output_tokens, depths_tokens, repeats}, or {corpus_id, steps} for chosen scenarios.");
  BenchSpec s;
  s.corpus_id = string_at(v, "corpus_id").value_or("");
  if (s.corpus_id.empty()) invalid("Choose a corpus (spec.corpus_id).");
  if (!find_corpus(s.corpus_id)) invalid("spec.corpus_id " + s.corpus_id + " is not a corpus of this console. Choose one from GET /api/bench/options.");
  if (present(v, "steps")) s.form = scenario_form_of(v);
  else s.form = simple_form_of(v);
  return s;
}

std::optional<std::string> spec_refusal(const BenchSpec &s, int64_t max_context) {
  if (max_context <= 0) return std::nullopt;
  if (const std::optional<DocumentPrompts> documents = s.documents())
    if (std::optional<std::string> why = documents_refusal(*documents, max_context)) return why;
  if (const auto *simple = std::get_if<SimpleForm>(&s.form)) {
    for (const int64_t depth : simple->depths_tokens)
      if (depth > max_context) return bench::with_thousands(depth) + " is more than this model supports (" + bench::with_thousands(max_context) + ").";
    return std::nullopt;
  }
  for (const bench::SuiteStep &step : std::get<ScenarioForm>(s.form).steps)
    if (std::optional<std::string> why = step_refusal(step, max_context)) return why;
  return std::nullopt;
}

int64_t peak_streams(const BenchSpec &s) {
  int64_t peak = 1;
  for (const BenchPhase &phase : phases_of(s)) peak = std::max(peak, step_streams(phase.step));
  return peak;
}

const std::vector<CorpusOption> &bench_corpora() {
  static const std::vector<CorpusOption> corpora = [] {
    std::vector<CorpusOption> out;
    for (const bench::CorpusSet &set : bench::corpus_sets())
      out.push_back({.id = std::string(set.name), .name = corpus_name(set.name), .hash = bench::Corpus::from_embedded(set.name).hash()});
    return out;
  }();
  return corpora;
}

const CorpusOption *find_corpus(std::string_view id) {
  for (const CorpusOption &c : bench_corpora())
    if (c.id == id) return &c;
  return nullptr;
}

std::vector<BenchPhase> phases_of(const BenchSpec &s) {
  if (const auto *simple = std::get_if<SimpleForm>(&s.form)) return simple_phases(*simple);
  return scenario_phases(std::get<ScenarioForm>(s.form));
}

json::Value phases_json(const BenchSpec &s) {
  json::Value steps = jarr();
  for (const BenchPhase &phase : phases_of(s)) {
    json::Value step = step_to_json(phase.step);
    step.set("title", jstr(phase.name));
    steps.push(std::move(step));
  }
  return steps;
}

ModelSpeed assumed_speed() { return {.decode_tps = kAssumedDecodeTps, .prefill_tps = kAssumedPrefillTps, .decode_tps_by_streams = {}}; }

Estimate estimate_of(const BenchSpec &s, const ModelSpeed &speed) {
  const std::vector<ShortPromptSize> prompts = short_prompt_sizes(s.documents());
  double seconds = kSetupSeconds;
  Estimate e;
  for (const BenchPhase &phase : phases_of(s)) {
    if (const std::optional<double> step_s = step_seconds(phase.step, prompts, speed)) seconds += *step_s;
    else if (std::ranges::find(e.unestimated, phase.step.scenario) == e.unestimated.end()) e.unestimated.push_back(phase.step.scenario);
  }
  e.seconds = seconds;
  e.minutes = std::max(1, static_cast<int>(std::ceil(seconds / kSecondsPerMinute)));
  return e;
}

json::Value estimate_json(const Estimate &e) {
  json::Value unestimated = jarr();
  for (const std::string &id : e.unestimated) unestimated.push(jstr(id));
  return jobj({{"minutes", jint(e.minutes)}, {"unestimated", unestimated}});
}

}  // namespace xenithium::launch::web
