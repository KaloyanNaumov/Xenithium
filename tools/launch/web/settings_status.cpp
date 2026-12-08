// Xenithium · what GET /api/server gains from the settings and presets modules (settings_status.hpp).
#include "settings_status.hpp"

#include <algorithm>
#include <iterator>

#include "api_error.hpp"
#include "catalogue.hpp"
#include "json_out.hpp"
#include "server_control.hpp"
#include "shipped_presets.hpp"

namespace xenithium::launch::web {

namespace {

// Settings a running server's config endpoint lists that no settings file decides: secrets and the name a launch passes.
constexpr std::string_view kLaunchOnlyKeys[] = {"XEN_PRESET_NAME", "XEN_ADMIN_TOKEN"};
// The keys file setting a console launch fills in when the file leaves it empty (use_console_keys_file).
constexpr std::string_view kKeysFileKey = "XEN_API_KEYS_FILE";

std::string plural(size_t n, std::string_view word) { return std::to_string(n) + " " + std::string(word) + (n == 1 ? "" : "s"); }

bool is_live(std::string_view state) { return state == name_of(ServerState::serving) || state == name_of(ServerState::warming) || state == name_of(ServerState::draining); }

// The settings a preset and a file differ in, the ones a preset never carries left out (the checkpoint's path).
size_t edits_between(const Catalog &cat, const Values &defaults, const Values &preset, const Values &file) {
  size_t n = 0;
  for (const std::string &key : changed_keys(cat, defaults, preset, file))
    if (const Spec *s = cat.find(key); s && !kept_out_of_presets(*s)) ++n;
  return n;
}

}  // namespace

std::string preset_label(const std::optional<ActivePreset> &preset, size_t edits) {
  if (!preset) return edits > 0 ? plural(edits, "unsaved change") : "No preset";
  std::string base = preset->name;
  if (preset->applied && preset->applied->ticked < preset->applied->total)
    base += ", " + std::to_string(preset->applied->ticked) + " of " + std::to_string(preset->applied->total) + " changes";
  return edits > 0 ? base + " + " + plural(edits, "change") : base;
}

SettingsStatus::SettingsStatus(const Catalog &cat, std::shared_ptr<SettingsFiles> files, std::shared_ptr<PresetShelf> presets, EngineClient &engine)
    : cat_(cat), files_(std::move(files)), presets_(std::move(presets)), engine_(engine) {}

json::Value SettingsStatus::preset_of(const ModelInfo &m, const SavedSettings &saved) {
  size_t edits = 0;
  if (saved.preset && !saved.preset->applied)
    if (const std::optional<Preset> p = presets_->find(saved.preset->id); p && p->source != PresetOrigin::bench)
      edits = edits_between(cat_, files_->defaults(), p->settings, saved.values);
  bool exact = true;
  for (const Spec &s : cat_.specs) {
    const auto v = saved.values.find(s.key);
    if (v != saved.values.end() && applies(s, m.arch) && changes_output(s, v->second)) exact = false;
  }
  return jobj({{"label", jstr(preset_label(saved.preset, edits))}, {"id", saved.preset ? jstr(saved.preset->id) : jnull()}, {"exact", jbool(exact)}});
}

std::optional<Values> SettingsStatus::running_values(int64_t pid) {
  std::lock_guard<std::mutex> g(mu_);
  if (read_pid_ == pid) return running_;
  const auto now = std::chrono::steady_clock::now();
  if (now < next_try_) return std::nullopt;
  const EngineReply r = engine_.get("/xenithium/v1/config", client::kConsole, kConfigTimeout);
  if (!r.reachable || (r.status != status::kOk && r.status != status::kNotFound)) {
    next_try_ = now + kRetryAfter;
    return std::nullopt;
  }
  read_pid_ = pid;
  running_.reset();
  const json::Value body = r.json();
  if (const json::Value *list = r.status == status::kOk && body.is_object() ? body.get_array("settings") : nullptr) {
    Values v;
    for (const json::Value &e : list->arr)
      if (const std::optional<std::string> key = string_at(e, "key"), value = string_at(e, "value"); key && value) v[*key] = *value;
    running_ = std::move(v);
  }
  return running_;
}

size_t SettingsStatus::pending_changes(const ModelInfo &m, const SavedSettings &saved, int64_t pid) {
  const std::optional<Values> running = running_values(pid);
  if (!running) return 0;
  const Values launch = files_->launch_values_for(m, saved.values);
  size_t n = 0;
  for (const auto &[key, value] : *running) {
    const Spec *s = cat_.find(key);
    const auto next = launch.find(key);
    if (!s || next == launch.end() || std::ranges::find(kLaunchOnlyKeys, key) != std::end(kLaunchOnlyKeys)) continue;
    // A setting this server does not read goes at its default whatever the file says: a restart changes nothing there.
    if (!unused_reason(*s, m.arch, launch).empty()) continue;
    // A file without a keys file: a console launch names its own (use_console_keys_file), which is no change either.
    if (key == kKeysFileKey && next->second.empty()) continue;
    if (normalised_value(*s, expand_home(value)) != normalised_value(*s, expand_home(next->second))) ++n;
  }
  return n;
}

void SettingsStatus::decorate(json::Value &info) {
  const std::optional<std::string> model_id = string_at(info, "model_id");
  if (!model_id) return;
  try {
    const ModelInfo m = files_->model(*model_id);
    const SavedSettings saved = files_->read(*model_id);
    info.set("preset", preset_of(m, saved));
    const std::optional<int64_t> pid = int_at(info, "pid");
    const size_t pending = pid && is_live(string_at(info, "state").value_or("")) ? pending_changes(m, saved, *pid) : 0;
    info.set("restart_pending", jbool(pending > 0));
    info.set("pending_changes", jint(static_cast<int64_t>(pending)));
  } catch (const ApiError &) {  // a model no longer in the models folder: nothing to add
  }
}

std::string SettingsStatus::launch_preset_name(const std::string &model_id) {
  try {
    files_->note_launch(model_id);
    const SavedSettings saved = files_->read(model_id);
    return saved.preset ? saved.preset->name : std::string();
  } catch (const ApiError &) {
    return "";
  }
}

}  // namespace xenithium::launch::web
