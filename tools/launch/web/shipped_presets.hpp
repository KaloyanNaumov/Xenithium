// Xenithium · a model's built-in presets: the shipped settings files models/presets/<id>.env and <id>.tp<N>.env
// (docs/launcher.md, "Files"), never written. A model with setups gets one preset per shipped setup file (the model's
// file with that setup's file over it, the setup key set to N); a model without setups gets its one file.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "settings.hpp"

namespace xenithium::launch::web {

struct ShippedPreset {
  std::string id{};  // "builtin:<model id>" or "builtin:<model id>:tp<N>"
  std::string name{};  // "Shipped", "Shipped, 4 cards"
  std::optional<std::string> description{};  // the setup file's own comment
  std::string setup{};  // the setup key's value; "" for a model without setups
  Values settings{};  // catalog keys only, the checkpoint path left out (a preset says how a model runs, not which)
};

// `model_file` is the user's path of the model's settings file (read_model_settings().file).
[[nodiscard]] std::vector<ShippedPreset> shipped_presets(const Catalog &cat, const std::string &model_file, const ModelInfo &model);

// The shipped preset a model's values stand for while it has no file of the user's: the one of its setup.
[[nodiscard]] std::optional<ShippedPreset> shipped_preset_of_setup(const Catalog &cat, const std::string &model_file, const ModelInfo &model,
                                                                   const std::string &setup);

// Keys a preset never carries: the checkpoint it runs and the models folder (this machine's paths, not a setup).
[[nodiscard]] bool kept_out_of_presets(const Spec &s);

// The setup a setup file is for: "models/x.tp4.env" -> "4"; "" for any other name.
[[nodiscard]] std::string setup_of_file(const std::string &setup_file);

}  // namespace xenithium::launch::web
