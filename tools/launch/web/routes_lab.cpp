// Xenithium · the Lab module: experiments comparing two values of one setting on the same
// prompts (lab_experiment.hpp), their options (the settings that can be varied, the corpora), the experiments kept,
// and their progress as `lab` events. The request trace is not part of this console: its screen is hidden in the app.
#include <memory>

#include "bench_spec.hpp"
#include "console.hpp"
#include "job_runner.hpp"
#include "job_server.hpp"
#include "json_out.hpp"
#include "lab_experiment.hpp"
#include "lab_store.hpp"
#include "modules.hpp"
#include "sse.hpp"

namespace xenithium::launch::web {

namespace {

// The module's state, shared by its routes: when the router goes (the console's end), a running experiment is asked
// to stop and waited for.
struct LabModule {
  explicit LabModule(Console &console) : c(console), store(join_path(console.paths.console_dir, "lab")), jobs(console.events, console.log, "lab", "experiment_id") {}
  Console &c;
  LabStore store;
  JobRunner jobs;
};

// The model's arch for the dimensions; "" (every setting applies) for no model or one the shelf does not hold.
std::string arch_of(const Console &c, const std::optional<std::string> &model_id) {
  if (!model_id) return {};
  const std::optional<ModelInfo> m = c.models.find(*model_id);
  return m ? m->arch : std::string();
}

json::Value options_body(const Console &c, const std::optional<std::string> &model_id) {
  json::Value dimensions = jarr();
  for (const LabDimension &d : lab_dimensions(c.catalog, arch_of(c, model_id))) {
    json::Value values = jarr();
    for (const std::string &v : d.values) values.push(jstr(v));
    // No reference arm is run: the baseline is what the candidate's output is compared with.
    dimensions.push(jobj({{"key", jstr(d.key)}, {"name", jstr(d.name)}, {"values", values}, {"reference", jnull()}}));
  }
  json::Value corpora = jarr();
  for (const CorpusOption &o : bench_corpora()) corpora.push(jobj({{"id", jstr(o.id)}, {"name", jstr(o.name)}}));
  return jobj({{"dimensions", dimensions}, {"corpora", corpora}});
}

std::string required(const json::Value &body, std::string_view key, std::string_view what) {
  std::optional<std::string> v = string_at(body, key);
  if (!v || v->empty()) throw ApiError(status::kBadRequest, "invalid", "Name " + std::string(what) + ": {\"" + std::string(key) + "\": \"...\"}.");
  return *v;
}

// The settings check refuses a value it cannot load with (a value this model's arch or limits do not take).
void check_value(const Console &c, const ModelInfo &model, const std::string &key, const std::string &value) {
  Values values = defaults_of(c.catalog);
  values[key] = value;
  for (const Issue &i : validate(values, model.arch, c.paths.root, max_context_of(model)))
    if (i.error && i.key == key) throw ApiError(status::kBadRequest, "invalid", key + "=" + value + " cannot be used with " + model.name + ": " + i.msg);
}

// Every check of POST /api/lab/experiments before the server is reserved.
LabRequest request_of(const Console &c, const json::Value &body) {
  LabRequest r;
  r.model_id = required(body, "model_id", "the model");
  const std::optional<ModelInfo> model = c.models.find(r.model_id);
  if (!model) throw ApiError(status::kNotFound, "not_found", r.model_id + " is not in " + tilde(c.models.dir()) + ". Pick a model from the list.");
  const std::string key = required(body, "key", "the setting to vary");
  const std::vector<LabDimension> dims = lab_dimensions(c.catalog, model->arch);
  const auto dim = std::ranges::find_if(dims, [&](const LabDimension &d) { return d.key == key; });
  if (dim == dims.end()) throw ApiError(status::kBadRequest, "invalid", key + " is not a setting the Lab can vary for " + r.model_id + ". Pick one from GET /api/lab/options.");
  r.dimension = *dim;
  r.baseline = required(body, "baseline", "the baseline value");
  r.candidate = required(body, "candidate", "the candidate value");
  for (const std::string &v : {r.baseline, r.candidate})
    if (std::ranges::find(dim->values, v) == dim->values.end()) throw ApiError(status::kBadRequest, "invalid", v + " is not a value of " + key + ". Pick one of its values.");
  if (r.baseline == r.candidate) throw ApiError(status::kBadRequest, "invalid", "The baseline and the candidate are both " + r.baseline + ". Pick two different values.");
  check_value(c, *model, key, r.baseline);
  check_value(c, *model, key, r.candidate);
  r.corpus_id = required(body, "corpus_id", "the corpus");
  if (!find_corpus(r.corpus_id)) throw ApiError(status::kBadRequest, "invalid", r.corpus_id + " is not a corpus of this console. Pick one from GET /api/lab/options.");
  return r;
}

void start_experiment(const std::shared_ptr<LabModule> &m, Call &call) {
  LabRequest request = request_of(m->c, call.body());
  ServerControl::Lease lease = reserve_for_job(m->c.server, "lab experiment");
  request.experiment_id = m->store.next_id();
  // By pointer: the module's JobRunner joins the job before the module goes (see routes_bench.cpp).
  m->jobs.start(jstr(request.experiment_id), std::move(lease),
                [self = m.get(), request](Job &job, const ServerControl::Lease &held) { run_experiment(self->c, self->store, request, job, held); });
  reply_json(call.res, status::kAccepted, jobj({{"experiment_id", jstr(request.experiment_id)}}));
}

}  // namespace

void add_lab_routes(Router &router, Console &c) {
  const auto m = std::make_shared<LabModule>(c);
  c.on_stream_open([m](Subscriber &s) {
    if (const std::optional<json::Value> now = m->jobs.current()) s.push(sse_frame("lab", json::dump(*now)));
  });
  router.add("GET", "/api/lab/options", [m](Call &call) { reply_json(call.res, status::kOk, options_body(m->c, call.query("model_id"))); });
  router.add("GET", "/api/lab/experiments", [m](Call &call) {
    json::Value list = jarr();
    for (json::Value &e : m->store.experiments(call.query("model_id"))) list.push(std::move(e));
    reply_json(call.res, status::kOk, jobj({{"experiments", list}}));
  });
  router.add("POST", "/api/lab/experiments", [m](Call &call) { start_experiment(m, call); });
  // A running experiment is cancelled (it stops after the step it is in); a kept one is deleted.
  router.add("DELETE", "/api/lab/experiments/{id}", [m](Call &call) {
    const std::string id = call.param("id");
    if (m->jobs.cancel(jstr(id))) m->c.log.add(LogLevel::info, LogSource::bench, "lab " + id + ": cancel asked; it stops after the step it is in");
    else m->store.remove(id);
    reply_no_content(call.res);
  });
}

}  // namespace xenithium::launch::web
