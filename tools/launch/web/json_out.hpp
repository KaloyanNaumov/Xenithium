// Xenithium · building the console's JSON answers in a line each: jobj({{"state", jstr("serving")}, {"pid", jint(4127)}}).
// Thin wrappers over util's JSON DOM, which keeps insertion order (the answers read in the order the contract lists).
#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

[[nodiscard]] inline json::Value jnull() { return {}; }
[[nodiscard]] inline json::Value jstr(std::string_view s) { return json::Value::string(s); }
[[nodiscard]] inline json::Value jint(int64_t v) { return json::Value::integer(v); }
[[nodiscard]] inline json::Value jnum(double v) { return json::Value::real(v); }
[[nodiscard]] inline json::Value jbool(bool v) { return json::Value::boolean(v); }

[[nodiscard]] inline json::Value jobj(std::initializer_list<std::pair<std::string_view, json::Value>> members) {
  json::Value o = json::Value::object();
  for (const auto &[k, v] : members) o.set(k, v);
  return o;
}
[[nodiscard]] inline json::Value jarr() { return json::Value::array(); }

// null for an absent value: the contract's "unknown" (never 0, never a missing key).
[[nodiscard]] inline json::Value jstr_or_null(const std::optional<std::string> &s) { return s ? jstr(*s) : jnull(); }
[[nodiscard]] inline json::Value jint_or_null(const std::optional<int64_t> &v) { return v ? jint(*v) : jnull(); }
[[nodiscard]] inline json::Value jnum_or_null(const std::optional<double> &v) { return v ? jnum(*v) : jnull(); }

// A number rounded to `digits` decimals (sizes in GiB, watts): 31.85 rather than 31.849999999999998.
[[nodiscard]] json::Value jround(double v, int digits);

// Readers of a parsed body: nullopt when the key is absent or of another type.
[[nodiscard]] std::optional<std::string> string_at(const json::Value &o, std::string_view key);
[[nodiscard]] std::optional<int64_t> int_at(const json::Value &o, std::string_view key);
[[nodiscard]] std::optional<double> number_at(const json::Value &o, std::string_view key);
[[nodiscard]] std::optional<bool> bool_at(const json::Value &o, std::string_view key);

}  // namespace xenithium::launch::web
