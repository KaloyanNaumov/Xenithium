// Xenithium · a model's presets: the shipped ones
// (read only: hidden, never edited), the user's, the ones from benchmarks and the imported ones, each a
// `xenithium.preset/1` file under models/user-presets/<model-id>/, plus a benchmark run's settings (a results.json under
// models/console/bench/runs/ that records them) while no saved preset carries that run. Diffing and the checks run in
// the browser (presets.ts); the backend reads, files and writes.
//
// Ids: "builtin:<model>[:tp<N>]", "user:<model>:<file>", "bench:<model>:<file>", "import:<model>:<file>" and
// "bench:<model>:run_<run id>" for a run's settings not saved as a preset.
#pragma once

#include <optional>
#include <mutex>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "settings.hpp"
#include "store.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct ConsolePaths;
class SettingsFiles;

enum class PresetOrigin { builtin, user, bench, import };
[[nodiscard]] std::string_view name_of(PresetOrigin s);

struct Preset {
  std::string id{};
  PresetOrigin source = PresetOrigin::user;
  std::string name{};
  std::optional<std::string> description{};
  std::optional<std::string> tag{};
  std::optional<std::string> file_name{};  // an imported file's name
  std::optional<int64_t> saved_at_ms{};
  std::optional<int64_t> run_id{};  // the benchmark run it came from
  bool hidden = false;
  std::optional<std::string> foreign_model{};  // imported for a model this machine does not have
  json::Value model{};  // {id, arch, weights_id}; null when the file names none
  json::Value machine{};  // {cards, gpu, vram_gib}; null when not known
  json::Value engine{};  // {version, commit}; null when not known
  Values settings{};  // as the file writes them: a former or unknown key stays (the browser's diff says which)
  json::Value results{};  // {corpus, run_id, tokens_per_step, streams}; null without results
  std::string model_id{};  // the model it is filed under
  std::string file{};  // its file; "" for a shipped preset and a run's settings
};
[[nodiscard]] json::Value to_json(const Preset &p);  // The API's Preset
[[nodiscard]] json::Value export_json(const Preset &p);  // the xenithium.preset/1 file import reads

// What import (and a benchmark run's settings) reads from a file: a preset, a xenithium.bench/1 result with
// server_config, or the config endpoint's settings list. The rules of the browser's parsePresetFile (presets.ts).
struct PresetFile {
  std::string name{};
  std::optional<std::string> model_id{};
  json::Value model{}, machine{}, engine{}, results{};
  Values settings{};
  bool bench = false;  // a benchmark result
};
// The file, or why it cannot be imported (in the interface's voice).
[[nodiscard]] std::variant<PresetFile, std::string> parse_preset_file(const json::Value &content, std::string_view file_name);
// The same fields of a JSON object without asking for settings (a new preset of a model at its defaults has none).
[[nodiscard]] PresetFile preset_fields(const json::Value &content, std::string_view file_name);

// console.json's "presets" section: the presets hidden from the list.
struct HiddenPresets {
  static constexpr std::string_view kSection = "presets";
  std::vector<std::string> hidden{};
  [[nodiscard]] static HiddenPresets from_json(const json::Value &v);
  [[nodiscard]] json::Value to_json() const;
};

// A new preset to file: from Configure ("Save current settings"), a copy, a benchmark run or an import.
struct NewPreset {
  std::string model_id{};
  PresetOrigin source = PresetOrigin::user;
  PresetFile file{};
  std::optional<std::string> file_name{};
  std::optional<std::string> foreign_model{};
  std::optional<int64_t> run_id{};
};

class PresetShelf {
 public:
  PresetShelf(const ConsolePaths &paths, const Catalog &cat, ConsoleStore &store, SettingsFiles &files);

  // Built-in first, then the user's, from benchmarks, imported; hidden ones flagged, not left out.
  [[nodiscard]] std::vector<Preset> list(std::string_view model_id);
  // nullopt when no such preset exists (any model's).
  [[nodiscard]] std::optional<Preset> find(std::string_view id);

  // Files it under its model; 409 exists for a user preset whose name is taken.
  Preset create(NewPreset p);
  // ApiError 409 read_only for a built-in preset and a run's settings; 409 exists for a taken name.
  Preset rename(std::string_view id, std::string_view name);
  Preset set_hidden(std::string_view id, bool hidden);
  void remove(std::string_view id);

 private:
  [[nodiscard]] std::string folder_of(std::string_view model_id) const;
  [[nodiscard]] std::vector<Preset> saved(std::string_view model_id) const;
  [[nodiscard]] std::vector<Preset> runs(std::string_view model_id, const std::vector<Preset> &saved) const;
  [[nodiscard]] Preset require(std::string_view id);
  void write(const Preset &p) const;
  void mark_hidden(Preset &p) const;

  std::string user_presets_dir_;
  std::string runs_dir_;
  const Catalog &cat_;
  ConsoleStore &store_;
  SettingsFiles &files_;
  std::mutex write_mu_;  // one change of the preset files (and the hidden list) at a time
};

}  // namespace xenithium::launch::web
