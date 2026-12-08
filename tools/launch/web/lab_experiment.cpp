// Xenithium · one Lab experiment, the body of its job (lab_experiment.hpp).
#include "lab_experiment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>

#include "admin_token.hpp"
#include "bench_endpoint.hpp"
#include "bench_spec.hpp"
#include "clock.hpp"
#include "corpus.hpp"
#include "engine_facts.hpp"
#include "format.hpp"
#include "job_server.hpp"
#include "json_out.hpp"
#include "runner.hpp"
#include "session.hpp"
#include "stats.hpp"

namespace xenithium::launch::web {

namespace {

// Greedy prompts per arm: the bench's open short prompts (every kind of output), enough that a numerics change shows.
constexpr size_t kLabPrompts = 16;
// Tokens per greedy reply: long enough for a difference in the numerics to surface in the text.
constexpr int kLabReplyTokens = 128;
// Decode by context: a short, a medium and a long document (those past the served context are left out).
constexpr int64_t kLabContexts[] = {8192, 32768, 131072};
// Changed replies an experiment lists; the count says how many there were.
constexpr size_t kDivergedShown = 5;
// The settings groups whose values trade speed, memory or output (src/settings/catalog/).
constexpr settings::Group kLabGroups[] = {settings::Group::capacity, settings::Group::speculative, settings::Group::prompt, settings::Group::numerics};
// Settings of those groups that make the cards stand in for other cards (their Xe cores' launch shapes, their memory)
// for testing: an experiment on them would measure an emulation, not a choice for this machine. The catalog marks no
// such setting, so they are named here.
constexpr std::string_view kEmulationSettings[] = {"XEN_EMU_CARD", "XEN_LAUNCH_PROFILE"};
constexpr std::string_view kMinus = "\xE2\x88\x92";  // U+2212, as the app writes a drop
constexpr std::string_view kArrow = " \xE2\x86\x92 ";  // U+2192
constexpr std::string_view kNone = "\xE2\x80\x94";  // U+2014: a cell without a value
constexpr double kSecondsPerMinute = 60;
constexpr double kPercent = 100;
constexpr int kUnitsPerArmServer = 1;

// What one value of the setting measured.
struct Arm {
  std::string value{};
  std::vector<std::optional<std::string>> replies{};  // per prompt; nullopt = not answered
  std::vector<double> decode_tps{};
  std::map<int64_t, double> by_context{};  // depth -> decode tok/s
  StatsSpan span{};  // The engine's counters (the stats endpoint) over the greedy prompts
  std::optional<int64_t> kv_pool_tokens{};
};

std::span<const bench::ShortPrompt> lab_prompts() {
  const std::span<const bench::ShortPrompt> open = bench::short_prompts(bench::PromptSet::open);
  return open.first(std::min(open.size(), kLabPrompts));
}

std::vector<int64_t> contexts_that_fit(int64_t max_model_len) {
  std::vector<int64_t> out;
  for (const int64_t depth : kLabContexts)
    if (max_model_len <= 0 || depth + kLabReplyTokens <= max_model_len) out.push_back(depth);
  return out;
}

std::optional<double> median_of(const std::vector<double> &v) { return v.empty() ? std::nullopt : std::optional<double>(bench::summarize(v).median); }

// Decode by context through the bench library's decode at depth: one request per depth after the document's read.
std::map<int64_t, double> decode_by_context(bench::Session &session, const std::vector<int64_t> &depths) {
  std::string list;
  for (const int64_t d : depths) list += (list.empty() ? "" : ",") + std::to_string(d);
  const bench::RunPlan plan = bench::make_plan("", "deep-decode", {"deep-decode.depths=" + list, "deep-decode.repeats=1", "deep-decode.reply_tokens=" + std::to_string(kLabReplyTokens)});
  const bench::Run part = bench::execute(plan, session, bench::RunInfo{}, nullptr);
  std::map<int64_t, double> out;
  for (const bench::ScenarioResult &s : part.scenarios)
    for (const bench::Row &row : s.rows) {
      std::string depth_digits;
      for (const auto &[k, v] : row.labels)
        if (k == "depth") std::ranges::copy_if(v, std::back_inserter(depth_digits), [](char ch) { return ch >= '0' && ch <= '9'; });
      for (const bench::Metric &m : row.metrics)
        if (m.name == bench::metric::kDecode && !m.samples.empty() && !depth_digits.empty()) out[std::atoll(depth_digits.c_str())] = bench::summarize(m.samples).median;
    }
  return out;
}

Arm measure_arm(Console &c, JobServer &server, const LabRequest &r, const std::string &value, std::string_view label, PhaseMeter &meter, const Job &job) {
  Arm arm{.value = value};
  const std::string setting = r.dimension.key + "=" + value;
  meter.begin(std::string(label) + ": starting the server with " + setting, kUnitsPerArmServer);
  if (const std::optional<std::string> why = server.serve({.model_id = r.model_id, .preset_name = "Lab " + r.experiment_id + ", " + setting, .overrides = {{r.dimension.key, value}}}))
    throw std::runtime_error(r.model_id + " did not serve with " + setting + ": " + *why);
  meter.unit_done();
  job.stop_if_cancelled();
  if (const std::optional<json::Value> status = engine_json(c.engine, "/xenithium/v1/status", client::kLab)) arm.kv_pool_tokens = served_facts(*status).kv_pool_tokens;
  std::string err;
  const std::optional<ServedEndpoint> ep = open_served_endpoint(c.engine.base_url(), admin_token(c.store), err);
  if (!ep) throw std::runtime_error("the engine did not take the experiment's requests: " + err);
  const bench::Corpus corpus = bench::Corpus::from_embedded(r.corpus_id);
  bench::SessionOptions options;
  options.context_tokens = ep->model.max_model_len;
  options.kv_pool_tokens = ep->client.capabilities().kv_pool_tokens;
  options.progress = meter.session_progress();
  options.reply_length = bench::ReplyLength::fixed;
  bench::Session session(ep->client, corpus, options);

  const std::span<const bench::ShortPrompt> prompts = lab_prompts();
  meter.begin(std::string(label) + ": greedy replies", static_cast<int>(prompts.size()));
  const std::optional<StatsSnapshot> before = read_stats(c.engine, client::kLab);
  for (const bench::ShortPrompt &p : prompts) {
    const bench::Sample s = ep->client.chat(session.greedy(std::string(p.text), kLabReplyTokens));
    arm.replies.push_back(s.ok ? std::optional<std::string>(s.text) : std::nullopt);
    if (s.ok && s.decode_tps() > 0) arm.decode_tps.push_back(s.decode_tps());
    meter.unit_done();
    job.stop_if_cancelled();
  }
  if (before)
    if (const std::optional<StatsSnapshot> after = read_stats(c.engine, client::kLab)) arm.span = stats_span(*before, *after);

  meter.begin(std::string(label) + ": decode by context", static_cast<int>(std::size(kLabContexts)));
  if (const std::vector<int64_t> depths = contexts_that_fit(ep->model.max_model_len); !depths.empty()) arm.by_context = decode_by_context(session, depths);
  job.stop_if_cancelled();
  return arm;
}

// ---- the experiment's body (LabExperiment)

std::optional<double> relative(const std::optional<double> &a, const std::optional<double> &b) {
  if (!a || !b || *a == 0) return std::nullopt;
  return (*b - *a) / *a;
}

std::string change_text(const std::optional<double> &share) {
  if (!share) return "n/a";
  const long pct = std::lround(*share * kPercent);
  return (pct < 0 ? std::string(kMinus) : std::string("+")) + std::to_string(std::labs(pct)) + "%";
}

std::string number_text(const std::optional<double> &v) { return v ? bench::format_number(*v) : std::string("not reported"); }

json::Value headline(std::string_view label, const std::optional<double> &a, const std::optional<double> &b, std::string_view unit) {
  const std::string note = !a && !b ? std::string("not reported by the engine") : number_text(a) + std::string(kArrow) + number_text(b) + (unit.empty() ? "" : " " + std::string(unit));
  return jobj({{"label", jstr(label)}, {"value", jstr(change_text(relative(a, b)))}, {"note", jstr(note)}});
}

std::optional<double> as_double(const std::optional<int64_t> &v) { return v ? std::optional<double>(static_cast<double>(*v)) : std::nullopt; }

json::Value number_or_null(const std::optional<double> &v, int digits) { return v ? jround(*v, digits) : jnull(); }

json::Value by_context_of(const Arm &base, const Arm &cand, std::string_view corpus_name) {
  json::Value contexts = jarr(), baseline = jarr(), candidate = jarr();
  for (const auto &[depth, tps] : base.by_context)
    if (const auto it = cand.by_context.find(depth); it != cand.by_context.end()) {
      contexts.push(jint(depth));
      baseline.push(jround(tps, 1));
      candidate.push(jround(it->second, 1));
    }
  if (contexts.arr.empty()) return jnull();
  return jobj({{"contexts_tokens", contexts},
               {"baseline_tok_s", baseline},
               {"candidate_tok_s", candidate},
               {"note", jstr("1 stream, " + std::to_string(kLabReplyTokens) + "-token replies after a document of " + std::string(corpus_name) + ".")}});
}

json::Value acceptance_of(const Arm &base, const Arm &cand) {
  const size_t positions = std::max(base.span.acceptance.size(), cand.span.acceptance.size());
  if (positions == 0) return jnull();
  json::Value at = jarr(), baseline = jarr(), candidate = jarr();
  for (size_t i = 0; i < positions; ++i) {
    at.push(jint(static_cast<int64_t>(i + 1)));
    baseline.push(i < base.span.acceptance.size() ? number_or_null(base.span.acceptance[i], 2) : jnull());
    candidate.push(i < cand.span.acceptance.size() ? number_or_null(cand.span.acceptance[i], 2) : jnull());
  }
  return jobj({{"positions", at}, {"baseline", baseline}, {"candidate", candidate}});
}

json::Value step_of(const Arm &base, const Arm &cand) {
  const StatsSpan &a = base.span;
  const StatsSpan &b = cand.span;
  if (!a.step_ms || !b.step_ms || !a.tokens_per_step || !b.tokens_per_step) return jnull();
  return jobj({{"baseline_ms", jround(*a.step_ms, 2)},
               {"candidate_ms", jround(*b.step_ms, 2)},
               {"baseline_tokens_per_step", jround(*a.tokens_per_step, 2)},
               {"candidate_tokens_per_step", jround(*b.tokens_per_step, 2)}});
}

json::Value quality_row(std::string_view measure, const std::string &baseline, const std::string &candidate, std::optional<std::pair<std::string, bool>> limit) {
  return jobj({{"measure", jstr(measure)},
               {"reference", jstr(kNone)},
               {"baseline", jstr(baseline)},
               {"candidate", jstr(candidate)},
               {"limit", limit ? jobj({{"text", jstr(limit->first)}, {"level", jstr(limit->second ? "ok" : "error")}}) : jnull()}});
}

size_t answered(const Arm &a) { return static_cast<size_t>(std::ranges::count_if(a.replies, [](const auto &r) { return r.has_value(); })); }

struct Comparison {
  size_t prompts = 0;
  size_t identical = 0;
  std::vector<size_t> changed{};  // prompts both answered differently
};

Comparison compare_replies(const Arm &base, const Arm &cand) {
  Comparison cmp{.prompts = std::min(base.replies.size(), cand.replies.size())};
  for (size_t i = 0; i < cmp.prompts; ++i) {
    if (!base.replies[i] || !cand.replies[i]) continue;
    if (*base.replies[i] == *cand.replies[i]) ++cmp.identical;
    else cmp.changed.push_back(i);
  }
  return cmp;
}

json::Value verdict_of(const LabRequest &r, const Arm &base, const Arm &cand, const Comparison &cmp, bool changes_output_by_design) {
  const std::optional<double> base_tps = median_of(base.decode_tps);
  const std::optional<double> cand_tps = median_of(cand.decode_tps);
  const std::string b = r.dimension.key + "=" + base.value;
  const std::string k = r.dimension.key + "=" + cand.value;
  const std::string n = std::to_string(cmp.prompts);
  const std::string speed = " One stream decodes " + change_text(relative(base_tps, cand_tps)) + " (" + number_text(base_tps) + std::string(kArrow) + number_text(cand_tps) + " tok/s).";
  const bool identical = cmp.prompts > 0 && cmp.identical == cmp.prompts;
  std::string title;
  std::string text;
  if (identical) {
    title = "Output identical on all " + n + " prompts";
    text = "Greedy replies with " + k + " match " + b + " token for token on all " + n + " prompts." + speed;
  } else if (!cmp.changed.empty()) {
    title = "Output changed on " + std::to_string(cmp.changed.size()) + " of " + n + " prompts";
    text = "Greedy replies with " + k + " differ from " + b + " on " + std::to_string(cmp.changed.size()) + " of " + n + " prompts; the first are listed below." +
           (changes_output_by_design ? " " + r.dimension.key + " is a setting that changes output by design." : std::string()) + " Judge them before applying it." + speed;
  } else {
    title = "Output not verified";
    text = std::to_string(cmp.prompts - cmp.identical) + " of " + n + " prompts were not answered by one of the two, so the output could not be compared. Check the log." + speed;
  }
  json::Value lines = jarr();
  lines.push(headline("Per stream, 1 stream", base_tps, cand_tps, "tok/s"));
  lines.push(headline("Tokens per step", base.span.tokens_per_step, cand.span.tokens_per_step, ""));
  lines.push(headline("Step time", base.span.step_ms, cand.span.step_ms, "ms"));
  lines.push(headline("KV pool", as_double(base.kv_pool_tokens), as_double(cand.kv_pool_tokens), "tokens"));
  return jobj({{"exactness", jstr(identical ? "identical" : "over_limits")},
               {"prompts_verified", identical ? jint(static_cast<int64_t>(cmp.prompts)) : jnull()},
               {"title", jstr(title)},
               {"text", jstr(text)},
               {"headline", lines}});
}

json::Value quality_of(const Arm &base, const Arm &cand, const Comparison &cmp) {
  const std::string of = " of " + std::to_string(cmp.prompts);
  json::Value rows = jarr();
  rows.push(quality_row("Greedy replies identical to the baseline's", std::to_string(answered(base)) + of, std::to_string(cmp.identical) + of,
                        std::pair<std::string, bool>{"all identical", cmp.identical == cmp.prompts}));
  rows.push(quality_row("Requests answered", std::to_string(answered(base)) + of, std::to_string(answered(cand)) + of,
                        std::pair<std::string, bool>{"all", answered(base) == cmp.prompts && answered(cand) == cmp.prompts}));
  return rows;
}

json::Value diverged_of(const Arm &base, const Arm &cand, const Comparison &cmp) {
  const std::span<const bench::ShortPrompt> prompts = lab_prompts();
  json::Value out = jarr();
  for (size_t i = 0; i < cmp.changed.size() && i < kDivergedShown; ++i) {
    const size_t at = cmp.changed[i];
    out.push(jobj({{"prompt", jstr(prompts[at].text)}, {"baseline", jstr(*base.replies[at])}, {"candidate", jstr(*cand.replies[at])}}));
  }
  return out;
}

json::Value experiment_of(const LabRequest &r, const Arm &base, const Arm &cand, int minutes, bool changes_output_by_design) {
  const CorpusOption *corpus = find_corpus(r.corpus_id);
  const std::string corpus_name = corpus ? corpus->name : r.corpus_id;
  const Comparison cmp = compare_replies(base, cand);
  return jobj({{"id", jstr(r.experiment_id)},
               {"model_id", jstr(r.model_id)},
               {"name", jstr(r.dimension.name)},
               {"key", jstr(r.dimension.key)},
               {"baseline", jstr(r.baseline)},
               {"candidate", jstr(r.candidate)},
               {"reference", jnull()},
               {"corpus", jstr(corpus_name + ", same prompts, greedy")},
               {"state", jstr("done")},
               {"minutes", jint(minutes)},
               {"finished_at_ms", jint(unix_now_ms())},
               {"verdict", verdict_of(r, base, cand, cmp, changes_output_by_design)},
               {"by_context", by_context_of(base, cand, corpus_name)},
               {"acceptance", acceptance_of(base, cand)},
               {"step", step_of(base, cand)},
               {"quality", quality_of(base, cand, cmp)},
               {"diverged", diverged_of(base, cand, cmp)}});
}

bool changes_output(const Catalog &catalog, const std::string &key) {
  const Spec *spec = catalog.find(key);
  const settings::Setting *entry = spec ? catalog_entry(*spec) : nullptr;
  return entry && entry->output != settings::Output::same;
}

}  // namespace

std::vector<LabDimension> lab_dimensions(const Catalog &catalog, std::string_view arch) {
  std::vector<LabDimension> out;
  for (const Spec &s : catalog.specs) {
    if (s.kind != Kind::Choice || s.choices.size() < 2 || s.hidden || !applies(s, arch)) continue;
    const settings::Setting *entry = catalog_entry(s);
    if (!entry || entry->delivery == settings::Delivery::front_end || std::ranges::find(kLabGroups, entry->group) == std::end(kLabGroups)) continue;
    if (std::ranges::find(kEmulationSettings, s.key) != std::end(kEmulationSettings)) continue;
    out.push_back({.key = s.key, .name = s.label, .values = s.choices});
  }
  return out;
}

void run_experiment(Console &c, LabStore &store, const LabRequest &r, Job &job, const ServerControl::Lease &lease) {
  const auto started = std::chrono::steady_clock::now();
  const int units_per_arm = kUnitsPerArmServer + static_cast<int>(lab_prompts().size()) + static_cast<int>(std::size(kLabContexts));
  PhaseMeter meter(job, 2 * units_per_arm);
  job.log(LogLevel::info, "lab " + r.experiment_id + ": " + r.model_id + ", " + r.dimension.key + " " + r.baseline + " against " + r.candidate);
  JobServer server(c.server, lease);
  const ServerRestorer restorer(server, job, c.activity, "lab experiment " + r.experiment_id);
  const Arm base = measure_arm(c, server, r, r.baseline, "Baseline", meter, job);
  const Arm cand = measure_arm(c, server, r, r.candidate, "Candidate", meter, job);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  const json::Value experiment = experiment_of(r, base, cand, std::max(1, static_cast<int>(std::ceil(seconds / kSecondsPerMinute))), changes_output(c.catalog, r.dimension.key));
  store.save(experiment);
  const json::Value *verdict = experiment.get_object("verdict");
  const std::string title = verdict ? string_at(*verdict, "title").value_or("") : std::string();
  job.log(LogLevel::ok, "lab " + r.experiment_id + " finished: " + title);
  c.activity.note(ActivityLevel::ok, "Lab experiment " + r.experiment_id + " finished: " + title);
}

}  // namespace xenithium::launch::web
