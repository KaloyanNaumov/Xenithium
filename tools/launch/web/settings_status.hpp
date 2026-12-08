// Xenithium · what GET /api/server gains from the settings and presets modules (ServerControl::Hooks): the saved
// settings' preset label ("Shipped, 4 cards + 1 change", "Run 151, 2 of 3 changes"), whether they change output, and
// how many settings the running server runs otherwise (restart_pending, pending_changes: the engine's config endpoint
// /xenithium/v1/config against the launch values of the saved files). Also the preset name a launch passes
// (XEN_PRESET_NAME), noting the launch so undo stops there.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "engine_client.hpp"
#include "preset_shelf.hpp"
#include "settings.hpp"
#include "settings_files.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// "Balanced", "Balanced + 1 change", "Run 151, 2 of 3 changes", "No preset" (presets.ts / settings.ts presetLabel).
[[nodiscard]] std::string preset_label(const std::optional<ActivePreset> &preset, size_t edits);

class SettingsStatus {
 public:
  SettingsStatus(const Catalog &cat, std::shared_ptr<SettingsFiles> files, std::shared_ptr<PresetShelf> presets, EngineClient &engine);

  // Fills `preset`, `restart_pending` and `pending_changes` of a GET /api/server body.
  void decorate(json::Value &info);
  // The active preset's name for XEN_PRESET_NAME ("" = none); the launch is noted (undo stops at this version).
  [[nodiscard]] std::string launch_preset_name(const std::string &model_id);

  // A failed config read is tried again after this (a server still loading has no endpoint yet).
  static constexpr std::chrono::seconds kRetryAfter{2};
  static constexpr std::chrono::milliseconds kConfigTimeout{1000};

 private:
  [[nodiscard]] json::Value preset_of(const ModelInfo &m, const SavedSettings &saved);
  [[nodiscard]] size_t pending_changes(const ModelInfo &m, const SavedSettings &saved, int64_t pid);
  [[nodiscard]] std::optional<Values> running_values(int64_t pid);

  const Catalog &cat_;
  std::shared_ptr<SettingsFiles> files_;
  std::shared_ptr<PresetShelf> presets_;
  EngineClient &engine_;

  std::mutex mu_;
  int64_t read_pid_ = 0;  // the server whose config answer is kept
  std::optional<Values> running_{};  // its settings; nullopt with read_pid_ set: an engine without the config endpoint
  std::chrono::steady_clock::time_point next_try_{};
};

}  // namespace xenithium::launch::web
