// Xenithium · a settings preset as a console job relaunches the server with it (a benchmark of a preset): its name
// (passed as XEN_PRESET_NAME, and the run's name) and the settings it sets over the model's saved ones. The presets
// module answers through Console::set_preset_source; without it, a job runs only with the saved settings.
#pragma once

#include <functional>
#include <optional>
#include <string>

#include "settings.hpp"

namespace xenithium::launch::web {

struct PresetSettings {
  std::string name{};
  Values values{};
};

// A model's preset by id; nullopt when the model has none of that id.
using PresetSource = std::function<std::optional<PresetSettings>(const std::string &model_id, const std::string &preset_id)>;

}  // namespace xenithium::launch::web
