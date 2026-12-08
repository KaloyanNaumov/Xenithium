// Xenithium · the presets module: built-in presets (the shipped files, read only), the user's, the ones from
// benchmarks, import and apply (GET/POST /api/presets, PATCH/DELETE /api/presets/{id}, POST /api/presets/import, POST
// /api/presets/{id}/apply). Export is the browser's: the file is a preset without its id,
// source, hidden flag and save time (export_json). Apply writes the model's settings file and never restarts the server.
#include "catalogue.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "modules.hpp"

namespace xenithium::launch::web {

namespace {

std::string required_text(const json::Value &body, std::string_view key, std::string_view what) {
  std::optional<std::string> v = string_at(body, key);
  while (v && !v->empty() && v->back() == ' ') v->pop_back();
  while (v && !v->empty() && v->front() == ' ') v->erase(v->begin());
  if (!v || v->empty()) throw ApiError(status::kBadRequest, "invalid", std::string(what));
  return *v;
}

std::string required_model(const json::Value &body) { return required_text(body, "model_id", "Name the model the preset is for: {\"model_id\": \"...\"}."); }

// The weights id of the checkpoint the server serves, when it serves this model (the engine's /v1/models/{id}, its
// arch and weights_id); nullopt while it is stopped or serves another model.
std::optional<std::string> served_weights_id(Console &c, const std::string &model_id) {
  if (c.server.state() != ServerState::serving || c.server.model_id() != model_id) return std::nullopt;
  const ModelInfo m = c.settings_files->model(model_id);
  const Values launch = c.settings_files->launch_values_for(m, c.settings_files->read(model_id).values);
  const auto served = launch.find("XEN_SERVED_NAME");
  if (served == launch.end() || served->second.empty()) return std::nullopt;
  const json::Value card = c.engine.get("/v1/models/" + served->second).json();
  return card.is_object() ? string_at(card, "weights_id") : std::nullopt;
}

// A preset's model with the served checkpoint's weights id filled in where the file has none.
void stamp_weights_id(Console &c, const std::string &model_id, PresetFile &f) {
  if (f.model.is_object() && string_at(f.model, "weights_id")) return;
  const std::optional<std::string> id = served_weights_id(c, model_id);
  if (!id) return;
  if (!f.model.is_object()) f.model = jobj({{"id", jstr(model_id)}, {"arch", jnull()}, {"weights_id", jnull()}});
  f.model.set("weights_id", jstr(*id));
}

json::Value create_preset(Console &c, const json::Value &body) {
  const std::string model_id = required_model(body);
  const json::Value *settings = body.get("settings");
  if (!settings || !settings->is_object()) throw ApiError(status::kBadRequest, "invalid", "Send the preset's settings as an object: {\"settings\": {\"XEN_SLOTS\": \"16\"}}.");
  PresetFile file = preset_fields(body, "preset");
  file.name = required_text(body, "name", "Name the preset.");
  stamp_weights_id(c, model_id, file);
  const json::Value *results = body.get_object("results");
  const std::optional<int64_t> run = results ? int_at(*results, "run_id") : std::nullopt;
  const Preset p = c.presets->create({.model_id = model_id, .source = PresetOrigin::user, .file = std::move(file), .file_name = std::nullopt, .foreign_model = std::nullopt, .run_id = run});
  if (bool_at(body, "make_active").value_or(false)) c.settings_files->set_preset(model_id, ActivePreset{.id = p.id, .name = p.name, .applied = std::nullopt});
  return to_json(p);
}

bool on_this_machine(Console &c, const std::string &model_id) {
  try {
    (void)c.settings_files->model(model_id);
    return true;
  } catch (const ApiError &) {
    return false;
  }
}

// After a preset is deleted, its model's settings stop naming it; their values stay as they are.
void forget_active_preset(Console &c, const std::string &model_id, const std::string &preset_id) {
  if (!on_this_machine(c, model_id)) return;  // a foreign preset's model has no settings here
  const SavedSettings s = c.settings_files->read(model_id);
  if (s.preset && s.preset->id == preset_id) (void)c.settings_files->set_preset(model_id, std::nullopt);
}

json::Value import_preset(Console &c, const json::Value &body) {
  const std::string file_name = required_text(body, "file_name", "Send the file's name: {\"file_name\": \"...\", \"content\": {...}}.");
  const json::Value *content = body.get("content");
  std::variant<PresetFile, std::string> parsed = parse_preset_file(content ? *content : jnull(), file_name);
  if (const std::string *why = std::get_if<std::string>(&parsed)) throw ApiError(status::kBadRequest, "invalid", *why);
  PresetFile &file = std::get<PresetFile>(parsed);
  // Filed under the model it names when this machine has it; else under the model asked from, waiting as foreign.
  const bool known = file.model_id && on_this_machine(c, *file.model_id);
  const std::optional<std::string> asked = string_at(body, "model_id");
  if (!known && (!asked || asked->empty()))
    throw ApiError(status::kBadRequest, "invalid", "This file is for " + file.model_id.value_or("no named model") + ", which is not on this machine. Import it from a model's presets.");
  const std::string under = known ? *file.model_id : *asked;
  const std::optional<std::string> foreign = file.model_id && !known ? file.model_id : std::nullopt;
  const Preset p = c.presets->create({.model_id = under, .source = PresetOrigin::import, .file = std::move(file), .file_name = file_name, .foreign_model = foreign, .run_id = std::nullopt});
  return jobj({{"preset", to_json(p)}, {"filed_under", jstr(under)}});
}

json::Value apply_preset(Console &c, const std::string &id, const json::Value &body) {
  const std::optional<Preset> p = c.presets->find(id);
  if (!p) throw ApiError(status::kNotFound, "not_found", "This preset no longer exists. Reload the list.");
  if (p->foreign_model) throw ApiError(status::kConflict, "foreign_model", "This preset is for " + *p->foreign_model + ", which is not on this machine. Nothing was applied.");
  const std::string model_id = required_model(body);
  const std::optional<int64_t> base = int_at(body, "base_version");
  if (!base) throw ApiError(status::kBadRequest, "invalid", "Send the version the changes start from: {\"base_version\": N}.");
  const json::Value *changes_json = body.get("changes");
  const Values changes = values_from_json(c.catalog, changes_json ? *changes_json : jnull(), "changes");
  const SavedSettings now = c.settings_files->read(model_id);
  if (*base != now.version) throw ApiError(status::kConflict, "stale_version", now.file + " changed since it was loaded. Check the changes again.");
  Values next = now.values;
  for (const auto &[k, v] : changes) next[k] = v;
  const ModelInfo m = c.settings_files->model(model_id);
  // The plan again for this machine: a refusal stops the write; a plan that cannot run (no server binary) does not.
  const PlanOutcome plan = c.plans.plan_of(m, c.settings_files->launch_values_for(m, next), c.server.state() != ServerState::stopped);
  if (plan.plan && !plan.loads())
    throw ApiError(status::kUnprocessable, "will_not_load", "The memory plan says it will not load with these changes. Untick the change it names.", plan.refusal());
  const auto ticked = static_cast<int64_t>(changes.size());
  const int64_t total = int_at(body, "total").value_or(ticked);
  const ActivePreset active{.id = p->id,
                            .name = p->run_id && p->source == PresetOrigin::bench ? "Run " + std::to_string(*p->run_id) : p->name,
                            .applied = ticked < total ? std::optional<AppliedPart>(AppliedPart{.ticked = ticked, .total = total}) : std::nullopt};
  return to_json(c.settings_files->write(model_id, *base, next, active));
}

}  // namespace

void add_presets_routes(Router &router, Console &c) {
  // A job that relaunches the server with a preset (a benchmark of it) reads its settings here.
  c.set_preset_source([presets = c.presets, &cat = c.catalog](const std::string &model_id, const std::string &preset_id) -> std::optional<PresetSettings> {
    const std::optional<Preset> p = presets->find(preset_id);
    if (!p || p->model_id != model_id) return std::nullopt;
    return PresetSettings{.name = p->name, .values = known_values(cat, p->settings)};
  });

  router.add("GET", "/api/presets", [&c](Call &call) {
    const std::optional<std::string> id = call.query("model_id");
    if (!id || id->empty()) throw ApiError(status::kBadRequest, "invalid", "Name the model: /api/presets?model_id=...");
    json::Value list = jarr();
    for (const Preset &p : c.presets->list(*id)) list.push(to_json(p));
    reply_json(call.res, status::kOk, jobj({{"presets", list}}));
  });

  router.add("POST", "/api/presets", [&c](Call &call) { reply_json(call.res, status::kCreated, create_preset(c, call.body())); });

  router.add("POST", "/api/presets/import", [&c](Call &call) { reply_json(call.res, status::kCreated, import_preset(c, call.body())); });

  router.add("PATCH", "/api/presets/{id}", [&c](Call &call) {
    const std::string id = call.param("id");
    const json::Value body = call.body();
    if (const std::optional<bool> hidden = bool_at(body, "hidden")) {
      reply_json(call.res, status::kOk, to_json(c.presets->set_hidden(id, *hidden)));
      return;
    }
    reply_json(call.res, status::kOk, to_json(c.presets->rename(id, required_text(body, "name", "Send {\"name\": \"...\"} or {\"hidden\": true}."))));
  });

  router.add("DELETE", "/api/presets/{id}", [&c](Call &call) {
    const std::string id = call.param("id");
    const std::optional<Preset> gone = c.presets->find(id);
    c.presets->remove(id);
    if (gone) forget_active_preset(c, gone->model_id, id);
    reply_no_content(call.res);
  });

  router.add("POST", "/api/presets/{id}/apply", [&c](Call &call) { reply_json(call.res, status::kOk, apply_preset(c, call.param("id"), call.body())); });
}

}  // namespace xenithium::launch::web
