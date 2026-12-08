// Xenithium · a model's settings files as the console keeps them: models/<id>.env (and, for an arch with setups, the
// setup's models/<id>.tp<N>.env) read and written the way the terminal launcher saves them, every write numbered, the
// files before each of the last 20 writes kept under models/console/versions/<model-id>/ for undo, the active preset
// recorded beside them, and a `settings` event for every change, made here or on disk (a changed file is noticed the
// next time it is read). Nothing here restarts the server.
#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "events.hpp"
#include "models.hpp"
#include "settings.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct ConsolePaths;

// A preset applied in part: `ticked` of its `total` changes.
struct AppliedPart {
  int64_t ticked = 0;
  int64_t total = 0;
};

// The preset a model's settings came from.
struct ActivePreset {
  std::string id{};
  std::string name{};
  std::optional<AppliedPart> applied{};  // nullopt: applied whole
};

// GET /api/settings/{model_id}.
struct SavedSettings {
  std::string model_id{};
  std::string file{};  // the model's file as the API names it: relative to the root ("models/<id>.env")
  int64_t version = 0;
  int64_t saved_at_ms = 0;
  Values values{};  // what the files set (catalog keys); every other setting is at its default
  std::optional<ActivePreset> preset{};
  std::string setup{};  // the setup these values run (the setup key's value); "" for an arch without setups
};
[[nodiscard]] json::Value to_json(const SavedSettings &s);
[[nodiscard]] json::Value to_json(const std::optional<ActivePreset> &p);

class SettingsFiles {
 public:
  SettingsFiles(const ConsolePaths &paths, const Catalog &cat, const ModelShelf &shelf, EventHub &hub);

  // The checkpoint of a model id; ApiError 404 when the models folder has none.
  [[nodiscard]] ModelInfo model(std::string_view id);
  [[nodiscard]] SavedSettings read(std::string_view model_id);
  // Makes the files set `values` (a key left out goes back to its default). 409 stale_version unless `base_version` is
  // the current version; 400 invalid when the settings library refuses a value that changes (its reason).
  SavedSettings write(std::string_view model_id, int64_t base_version, const Values &values, std::optional<ActivePreset> preset);
  // The files as they are, with another active preset.
  SavedSettings set_preset(std::string_view model_id, std::optional<ActivePreset> preset);
  // The files before the last write. 409 nothing_to_undo when no write is kept, or a launch used the files since.
  SavedSettings undo(std::string_view model_id);
  // A launch used the current version: undo stops at it.
  void note_launch(std::string_view model_id);

  // Every setting as a launch with these file values would use it: the defaults under them, the checkpoint and its
  // served name filled in (read_model_settings' rules), unused settings back at their default (launch_values_of).
  [[nodiscard]] Values launch_values_for(const ModelInfo &m, const Values &file_values) const;
  [[nodiscard]] const Values &defaults() const { return defaults_; }
  // The user's path of a model's settings file (models/<id>.env; it may not exist yet).
  [[nodiscard]] std::string model_file(const ModelInfo &m) const;

  // The writes kept for undo (20 versions).
  static constexpr size_t kKeptVersions = 20;

 private:
  struct Files;  // the files as read now
  struct State;  // the version record (versions/<model-id>/state.json)
  struct Snapshot;  // the files before one write
  struct Synced;

  [[nodiscard]] Files read_files(const ModelInfo &m) const;
  [[nodiscard]] Synced sync_locked(const ModelInfo &m);
  [[nodiscard]] SavedSettings saved_of(const ModelInfo &m, const Synced &s) const;
  // The defaults with the file values over them and the checkpoint filled in.
  [[nodiscard]] Values full_values(const ModelInfo &m, const Values &file_values) const;
  void refuse_invalid(const ModelInfo &m, const Values &before, const Values &after) const;
  [[nodiscard]] std::string model_file_text(const ModelInfo &m, const Files &now, const Values &full) const;
  [[nodiscard]] std::string setup_file_text(const ModelInfo &m, const std::string &setup_path, const std::string &setup, const Values &full,
                                            const Values &model_file_values) const;
  // Path -> new text of every file a write of `values` changes: the model's file, and its setup's file when it has setups.
  [[nodiscard]] std::vector<std::pair<std::string, std::string>> texts_for(const ModelInfo &m, const Files &now, const Values &values) const;
  void keep_for_undo(std::string_view model_id, State &st, const std::vector<std::pair<std::string, std::string>> &texts) const;
  [[nodiscard]] std::string versions_dir(std::string_view model_id) const;
  [[nodiscard]] State load_state(std::string_view model_id) const;
  void save_state(std::string_view model_id, const State &st) const;
  void publish(std::string_view model_id, int64_t version);

  std::string root_;
  std::string model_envs_dir_;
  std::string console_dir_;
  const Catalog &cat_;
  const ModelShelf &shelf_;
  EventHub &hub_;
  Values defaults_;

  std::mutex mu_;
  std::vector<ModelInfo> scanned_{};
  std::chrono::steady_clock::time_point scanned_at_{};
};

}  // namespace xenithium::launch::web
