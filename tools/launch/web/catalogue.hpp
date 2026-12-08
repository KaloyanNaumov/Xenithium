// Xenithium · the settings catalogue as the console's API gives it (GET /api/catalogue): the launcher's
// catalog rows (settings.hpp, from src/settings/catalog/) with the four price lines split out of each brief, the values
// that change output, and what applies to one model. Also the value rules every settings route shares: how a value
// is written for the engine, and which keys a body may name.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "settings.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// A value as the engine reads it, however it is written: "786,432" and "786432", "0.50" and "0.5", "on" / "true" and
// "1" for a switch. Other text is trimmed only (paths, words).
[[nodiscard]] std::string normalised_value(const Spec &s, std::string_view raw);

// The values of `s` that change the output bits: every listed value other than the default, when the catalog says a
// non-default value does (settings::Output numerics or run_to_run); none otherwise.
[[nodiscard]] std::vector<std::string> inexact_values(const Spec &s);
[[nodiscard]] bool changes_output(const Spec &s, std::string_view value);

// The keys whose value differs between two sets of values (a key missing from a set is at its default), in catalog
// order.
[[nodiscard]] std::vector<std::string> changed_keys(const Catalog &cat, const Values &defaults, const Values &from, const Values &to);

// The folders on disk that path settings offer as their values, so a user picks one instead of typing it (the
// launcher's drafter list).
struct FoundFolders {
  std::vector<ModelInfo> block_drafters{};  // XEN_DRAFTER_MODEL: DFlash 2 and DSpine checkpoints of the models folder
  std::vector<ModelInfo> mtp_drafters{};    // XEN_MTP: the MTP drafter folders that fit the model (drafters_for)
};

// The catalogue for one model (nullptr: no model, every setting applies). `saved` are the values its settings file
// sets: a hidden setting (a diagnostic) is listed when they move it off its default.
[[nodiscard]] json::Value catalogue_json(const Catalog &cat, const ModelInfo *model, const Values &saved, const FoundFolders &found);

// The values among `values` that are settings of this engine (a former key becomes its key, an unknown key is left
// out), each normalised: what a preset file's settings mean to a launch.
[[nodiscard]] Values known_values(const Catalog &cat, const Values &values);

// A body's {"XEN_KEY": value} object as values: catalog keys only (a former key becomes its key), a value written as
// text, a number or a boolean, each normalised. ApiError 400 `invalid` naming the key otherwise; `what` names the
// object in the message ("values", "changes").
[[nodiscard]] Values values_from_json(const Catalog &cat, const json::Value &object, std::string_view what);
// One key of such an object (a former key finds its setting), and one value; the same refusals.
[[nodiscard]] const Spec &setting_named(const Catalog &cat, std::string_view key, std::string_view what);
[[nodiscard]] std::string setting_value(const Spec &s, const json::Value &value);

}  // namespace xenithium::launch::web
