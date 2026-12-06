// Xenithium · what a check of a configuration found: one finding per failed check, naming the failing value and the fix.
// The server prints them (exit 2 on an error), the launcher shows them beside the setting, `--check --json` returns them.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::settings {

// When a check can run, by what it reads: one value; the other values; the arch profile and the disk; the memory plan
// (no device); the cards.
enum class Stage : uint8_t { value, settings, model, plan, load };

enum class Severity : uint8_t { error, warning, unused, notice };

struct Finding {
  std::string rule{};  // a rule's id, or value.* / file.* (finding ids of the library's own checks)
  Severity severity = Severity::error;
  std::vector<std::string> keys{};  // keys[0]: the setting a front end attaches it to
  std::string value{};  // keys[0]'s value as given
  std::string message{};  // what is wrong, in the words a front end shows beside the setting
  std::string fix{};  // what to change; empty when the message says it
  Stage stage = Stage::value;

  // "XEN_SLOTS 24: 8-row steps hold at most 8 streams: XEN_SLOTS 1..8": the setting, its value, the message.
  [[nodiscard]] std::string headline(std::string_view name) const;
};

struct Report {
  std::vector<Finding> findings{};
  [[nodiscard]] bool ok() const;  // no error
  [[nodiscard]] const Finding *first_error() const;
  [[nodiscard]] bool names(std::string_view key) const;  // a finding (any severity but unused) names the key
};

[[nodiscard]] std::string_view stage_name(Stage s);
[[nodiscard]] std::string_view severity_name(Severity s);

}  // namespace xenithium::settings
