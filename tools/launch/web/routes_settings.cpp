// Xenithium · the settings module: the launcher's catalogue as JSON, the per-model settings files with versions and
// undo, and the memory plan with variants (GET /api/catalogue, GET/PUT /api/settings/{model_id}, POST
// /api/settings/{model_id}/undo, POST /api/plan). It also gives GET /api/server
// the saved preset's label and what a restart would change (settings_status.hpp). Nothing here restarts the server.
#include <memory>

#include "catalogue.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "modules.hpp"
#include "settings_status.hpp"

namespace xenithium::launch::web {

namespace {

// One /api/plan request plans at most this many variants beside its own values (the Configure value table lists a
// setting's values, the drafted and the saved one; the terminal launcher's table keeps 8).
constexpr size_t kMaxVariants = 16;

std::string required_model_id(const json::Value &body) {
  const std::optional<std::string> id = string_at(body, "model_id");
  if (!id || id->empty()) throw ApiError(status::kBadRequest, "invalid", "Name the model: {\"model_id\": \"...\"}.");
  return *id;
}

int64_t required_version(const json::Value &body) {
  const std::optional<int64_t> v = int_at(body, "base_version");
  if (!v) throw ApiError(status::kBadRequest, "invalid", "Send the version the changes start from: {\"base_version\": N} from GET /api/settings.");
  return *v;
}

const json::Value &required_object(const json::Value &body, std::string_view key) {
  const json::Value *v = body.get(key);
  if (!v || !v->is_object()) throw ApiError(status::kBadRequest, "invalid", "Send \"" + std::string(key) + "\" as an object of settings: {\"XEN_SLOTS\": \"16\"}.");
  return *v;
}

// A plan request's {"key", "values"}: other values of one setting to plan beside the request's own.
struct Variants {
  std::string key{};
  std::vector<std::string> values{};
};

std::optional<Variants> variants_of(const Catalog &cat, const json::Value &body) {
  const json::Value *v = body.get("variants");
  if (!v || v->is_null()) return std::nullopt;
  const std::optional<std::string> key = v->is_object() ? string_at(*v, "key") : std::nullopt;
  const json::Value *values = v->is_object() ? v->get_array("values") : nullptr;
  if (!key || !values) throw ApiError(status::kBadRequest, "invalid", "Send variants as {\"key\": \"XEN_...\", \"values\": [\"...\"]}.");
  if (values->arr.size() > kMaxVariants)
    throw ApiError(status::kBadRequest, "invalid",
                   "At most " + std::to_string(kMaxVariants) + " variants plan at once; this request has " + std::to_string(values->arr.size()) + ". Send fewer.");
  const Spec &s = setting_named(cat, *key, "variants");
  Variants out{.key = s.key, .values = {}};
  for (const json::Value &value : values->arr) out.values.push_back(setting_value(s, value));
  return out;
}

json::Value plan_reply(Console &c, const json::Value &body) {
  const std::string model_id = required_model_id(body);
  const ModelInfo m = c.settings_files->model(model_id);
  const Values values = body.get("values") ? values_from_json(c.catalog, required_object(body, "values"), "values") : c.settings_files->read(model_id).values;
  const std::optional<Variants> variants = variants_of(c.catalog, body);
  std::vector<Values> runs{c.settings_files->launch_values_for(m, values)};
  if (variants)
    for (const std::string &v : variants->values) {
      Values with = values;
      with[variants->key] = v;
      runs.push_back(c.settings_files->launch_values_for(m, with));
    }
  const bool server_running = c.server.state() != ServerState::stopped;
  const std::vector<PlanOutcome> plans = c.plans.plans_of(m, runs, server_running);
  // A plan the server refuses is a plan that does not load (200); only a plan that could not run at all is a 503.
  if (!plans.front().plan)
    throw ApiError(status::kUnavailable, "plan_unavailable", "The memory plan for " + model_id + " could not run: " + plans.front().error + ". It runs again on the next edit.",
                   plans.front().error);
  // A variant whose plan could not run (one timed out) is shown as not loading, the variant's own setting named.
  json::Value rows = jarr();
  for (size_t i = 1; i < plans.size(); ++i)
    rows.push(jobj({{"value", jstr(variants->values[i - 1])}, {"plan", plans[i].plan ? *plans[i].plan : refused_plan(variants->key, plans[i].error)}}));
  return jobj({{"plan", *plans.front().plan}, {"variants", rows}});
}

}  // namespace

// The folders a path setting lists for a model: its block drafters beside the models folder, and the MTP drafters
// that fit the model itself (none without a model).
namespace {
FoundFolders folders_for(const Console &c, const ModelInfo *model) {
  return FoundFolders{.block_drafters = c.models.block_drafters(),
                      .mtp_drafters = model ? mtp_drafters_of(model->path) : std::vector<ModelInfo>{}};
}
}  // namespace

void add_settings_routes(Router &router, Console &c) {
  const auto status = std::make_shared<SettingsStatus>(c.catalog, c.settings_files, c.presets, c.engine);
  c.server.set_hooks({.decorate_info = [status](json::Value &info) { status->decorate(info); },
                      .preset_name_of = [status](const std::string &model_id) { return status->launch_preset_name(model_id); }});

  router.add("GET", "/api/catalogue", [&c](Call &call) {
    const std::optional<std::string> id = call.query("model_id");
    if (!id || id->empty()) {
      reply_json(call.res, status::kOk, catalogue_json(c.catalog, nullptr, {}, folders_for(c, nullptr)));
      return;
    }
    const ModelInfo m = c.settings_files->model(*id);
    reply_json(call.res, status::kOk, catalogue_json(c.catalog, &m, c.settings_files->read(*id).values, folders_for(c, &m)));
  });

  router.add("GET", "/api/settings/{model_id}", [&c](Call &call) { reply_json(call.res, status::kOk, to_json(c.settings_files->read(call.param("model_id")))); });

  router.add("PUT", "/api/settings/{model_id}", [&c](Call &call) {
    const std::string id = call.param("model_id");
    const json::Value body = call.body();
    const int64_t base = required_version(body);
    const Values values = values_from_json(c.catalog, required_object(body, "values"), "values");
    // An edit keeps the preset the values came from: the label then reads "<preset> + N changes".
    reply_json(call.res, status::kOk, to_json(c.settings_files->write(id, base, values, c.settings_files->read(id).preset)));
  });

  router.add("POST", "/api/settings/{model_id}/undo",
             [&c](Call &call) { reply_json(call.res, status::kOk, to_json(c.settings_files->undo(call.param("model_id")))); });

  router.add("POST", "/api/plan", [&c](Call &call) { reply_json(call.res, status::kOk, plan_reply(c, call.body())); });
}

}  // namespace xenithium::launch::web
