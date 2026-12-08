// Xenithium · building and reading the console's JSON (json_out.hpp).
#include "json_out.hpp"

#include <cmath>

namespace xenithium::launch::web {

json::Value jround(double v, int digits) {
  const double scale = std::pow(10.0, digits);
  return jnum(std::round(v * scale) / scale);
}

std::optional<std::string> string_at(const json::Value &o, std::string_view key) {
  const std::string *s = o.is_object() ? o.get_string(key) : nullptr;
  return s ? std::optional<std::string>(*s) : std::nullopt;
}

std::optional<int64_t> int_at(const json::Value &o, std::string_view key) {
  const json::Value *v = o.is_object() ? o.get(key) : nullptr;
  if (!v || !v->is_number()) return std::nullopt;
  return static_cast<int64_t>(std::llround(v->num));
}

std::optional<double> number_at(const json::Value &o, std::string_view key) {
  const json::Value *v = o.is_object() ? o.get(key) : nullptr;
  return v && v->is_number() ? std::optional<double>(v->num) : std::nullopt;
}

std::optional<bool> bool_at(const json::Value &o, std::string_view key) {
  const json::Value *v = o.is_object() ? o.get(key) : nullptr;
  return v && v->is_bool() ? std::optional<bool>(v->b) : std::nullopt;
}

}  // namespace xenithium::launch::web
