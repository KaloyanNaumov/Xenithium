// Xenithium · judging a configuration: one value against its setting (the value stage), which settings a front end
// lists.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/finding.hpp"

namespace xenithium::settings {

// How a finding names a setting: by its key (files, front ends) or its flag (a command line).
enum class Spelling : uint8_t { key, flag };

[[nodiscard]] std::string_view name_of(const Setting &s, Spelling spelling);

// The value stage: `value` against the setting's kind and bounds alone (no other value, no model, no disk). An empty
// optional = a value of the setting. A path is not looked up here (the model stage does it).
[[nodiscard]] std::optional<Finding> check_value(const Setting &s, std::string_view value);

// The same for a command-line flag: the value is one of the setting's when any entry with this flag takes it (the two
// runtimes' card keys share --tp / --card; the arch's own entry is checked again at the model stage).
[[nodiscard]] std::optional<Finding> check_flag_value(std::string_view flag, std::string_view value);

struct ListOptions {
  bool show_hidden = false;
};

// Whether a front end lists this setting now. A hidden setting is listed when the user asked for hidden ones, when its
// value is not its default (a changed value must be visible), or when a finding names it (an error must be).
[[nodiscard]] bool listed(const Setting &s, const Values &values, const Report &report, const ListOptions &opt);

struct Profile;

// What `check` judges: the values (ids the caller has; a missing id is at its default), the arch profile, the folder
// relative paths resolve against, the last stage to run (value, settings or model: plan and load are the server's).
struct CheckInput {
  const Values &values;
  const Profile &profile;
  std::string root{};
  Stage upto = Stage::model;
  Spelling spelling = Spelling::key;  // findings name XEN_SLOTS (files, front ends) or --slots (a command line)
  // The settings the command line names as flags (their ids). A non-default value of one the arch does not read is
  // refused there: a flag is a decision for this run. From a file or the environment it is only warned of: one file
  // may serve several models (server.env holds XEN_TP beside XEN_Q38_TP).
  std::span<const std::string> command_line{};
};

// Every finding of the configuration, stage by stage: each used setting's value, its arch's tighter form and its
// path; a non-default value the arch does not read (refused or said once); the arch's and the generic rules. A
// `refuses` / `warns` rule is skipped while one of its keys is unused (a greyed value is launched at its default).
[[nodiscard]] Report check(const CheckInput &in);

// One setting's value as a front end judges it while it is edited: its kind and bounds, the arch's tighter form, its
// file or folder. No other value is read: whether the setting is used, and the rules across settings, are check()'s.
[[nodiscard]] std::optional<Finding> check_setting(const Setting &s, std::string_view value, const Profile &p, const std::string &root);

// Why the setting does nothing with these values ("" = it is used): the arch does not read it, the stub engine does not,
// or the first unmet `needs` rule (the arch's, then the generic ones).
[[nodiscard]] std::string unused_reason(const Setting &s, const Values &values, const Profile &profile);

// The values a launch gets: every unused setting at its default.
[[nodiscard]] Values launch_values(const Values &values, const Profile &profile);

// `values` with every catalog id it lacks at its default.
[[nodiscard]] Values with_defaults(const Values &values);

// The server's values: every bound entry from its field (a field at its initialiser: the entry's default text), every
// environment entry from the process environment.
[[nodiscard]] Values values_of(const serve::Options &o);

// "--slots 24: between 1 and 8", and the fix on its own line when there is one: how a finding is printed.
[[nodiscard]] std::string headline_of(const Finding &f, Spelling spelling);

}  // namespace xenithium::settings
