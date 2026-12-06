#pragma once
// Reads of the process environment: the server's environment switches (XEN_PF_LOG, XEN_STEP_GRAPHS...) and a few
// host variables (HOME, PATH). Every read goes through these helpers, one per meaning of "set", so the meaning a
// switch's read gives its value is named at the call (tests/test_settings.cpp holds that std::getenv appears only here
// and that every XEN_ name read through them is a catalog entry). A number is read with std::atoll / std::atof, so a
// text that is not a number reads 0, as the switches always did.
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>

namespace xenithium::util {

// The variable's text; nullopt when it is unset (set to the empty string: "").
[[nodiscard]] inline std::optional<std::string_view> env_text(const char *name) {
  const char *v = std::getenv(name);
  return v ? std::optional<std::string_view>(v) : std::nullopt;
}

// Set to a non-empty text.
[[nodiscard]] inline bool env_set(const char *name) { return !env_text(name).value_or("").empty(); }

// The switch's value, or nullptr when it is unset, empty or "0": a script that passes `XEN_PF_PROFILE=${PROF:-}` sets
// it to the empty string, which must not turn the switch on.
[[nodiscard]] inline const char *env_value(const char *name) {
  const char *v = std::getenv(name);
  if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) return nullptr;
  return v;
}

// On when set to a non-empty text other than "0".
[[nodiscard]] inline bool env_flag(const char *name) { return env_value(name) != nullptr; }

// On when the text is exactly "1".
[[nodiscard]] inline bool env_is_one(const char *name) { return env_text(name) == "1"; }

// On when the text starts with "1" ("1", "10"): the reading of the older switches.
[[nodiscard]] inline bool env_starts_with_one(const char *name) { return env_text(name).value_or("").starts_with('1'); }

// On unless the text is exactly "0": unset and empty are on (a switch that is on by default).
[[nodiscard]] inline bool env_unless_zero(const char *name) { return env_text(name) != "0"; }

// The number; nullopt when unset or empty (empty = the switch's default, as docs/server-env.md says).
[[nodiscard]] inline std::optional<long long> env_int(const char *name) {
  const char *v = std::getenv(name);
  return v && *v ? std::optional<long long>(std::atoll(v)) : std::nullopt;
}
[[nodiscard]] inline std::optional<double> env_real(const char *name) {
  const char *v = std::getenv(name);
  return v && *v ? std::optional<double>(std::atof(v)) : std::nullopt;
}

// The number, or `fallback` when unset or empty.
[[nodiscard]] inline int env_int_or(const char *name, int fallback) {
  return static_cast<int>(env_int(name).value_or(fallback));
}
[[nodiscard]] inline double env_real_or(const char *name, double fallback) { return env_real(name).value_or(fallback); }

}  // namespace xenithium::util
