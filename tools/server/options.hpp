// xenithium-server's command line: the flags of the settings catalog, each value checked against its setting
// (serve::Options holds the values), then the configuration judged against the model's arch profile.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/serve/options.hpp"

namespace xenithium::server_cli {

// Set on the server's second start after it put a settings file's environment switches into its environment (--settings).
inline constexpr std::string_view kSettingsApplied = "XEN_SETTINGS_APPLIED";

// Parses argv into `o`, and into `command_line` the ids of the settings it names as flags (check_settings refuses a
// flag the model's arch does not read). Returns -1 to go on, else the exit code (0 after --help, 2 on a bad option;
// the message is printed).
int parse(int argc, char **argv, serve::Options &o, std::vector<std::string> &command_line);

// Judges the options as a whole against the arch of --model's checkpoint (settings::check up to the model stage):
// prints every finding (errors, warnings, values that are not used) and returns -1 to go on, else 2.
int check_settings(const serve::Options &o, std::span<const std::string> command_line);

}  // namespace xenithium::server_cli
