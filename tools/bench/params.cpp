#include "params.hpp"

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <type_traits>

namespace xenithium::bench {
namespace {

std::invalid_argument bad(std::string_view key, std::string_view why) { return std::invalid_argument("parameter " + std::string(key) + ": " + std::string(why)); }

template <typename T>
T number(std::string_view key, std::string_view text) {
  T value{};
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) throw bad(key, "\"" + std::string(text) + (std::is_integral_v<T> ? "\" is not a whole number" : "\" is not a number"));
  return value;
}

template <typename T>
bool reads_as(std::string_view text) {
  T value{};
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc{} && end == text.data() + text.size();
}

bool reads_as_list(std::string_view text) {
  if (text.empty()) return false;
  for (size_t at = 0; at < text.size();) {
    const size_t comma = std::min(text.find(',', at), text.size());
    if (comma > at && !reads_as<double>(text.substr(at, comma - at))) return false;
    at = comma + 1;
  }
  return true;
}

}  // namespace

Params::Params(std::initializer_list<std::pair<std::string, std::string>> values) {
  for (const auto &[key, value] : values) values_[key] = value;
}

std::string Params::text(std::string_view key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) throw bad(key, "not declared by the scenario");
  return it->second;
}

int64_t Params::integer(std::string_view key) const { return number<int64_t>(key, text(key)); }
double Params::real(std::string_view key) const { return number<double>(key, text(key)); }

std::vector<std::string> Params::list(std::string_view key) const {
  const std::string all = text(key);
  std::vector<std::string> items;
  for (size_t at = 0; at < all.size();) {
    const size_t comma = std::min(all.find(',', at), all.size());
    if (comma > at) items.push_back(all.substr(at, comma - at));
    at = comma + 1;
  }
  return items;
}

std::vector<int64_t> Params::integers(std::string_view key) const {
  std::vector<int64_t> values;
  for (const std::string &item : list(key)) values.push_back(number<int64_t>(key, item));
  return values;
}

std::vector<double> Params::reals(std::string_view key) const {
  std::vector<double> values;
  for (const std::string &item : list(key)) values.push_back(number<double>(key, item));
  return values;
}

ParamForm form_of(const ParamSpec &spec) {
  if (spec.fallback.empty()) return ParamForm::text;
  if (reads_as<double>(spec.fallback)) return ParamForm::number;
  if (reads_as_list(spec.fallback)) return ParamForm::numbers;
  return ParamForm::text;
}

void check_value(const ParamSpec &spec, std::string_view value) {
  const ParamForm form = form_of(spec);
  if (form == ParamForm::text) return;
  const Params one{{std::string(spec.key), std::string(value)}};
  const bool whole = spec.kind == ParamKind::whole;
  if (form == ParamForm::number) {
    if (whole) (void)one.integer(spec.key);
    else (void)one.real(spec.key);
    return;
  }
  const size_t count = whole ? one.integers(spec.key).size() : one.reals(spec.key).size();
  if (count == 0) throw bad(spec.key, "needs at least one number");
}

Params Params::merged(std::span<const ParamSpec> specs, const Params &over) {
  Params merged;
  for (const ParamSpec &spec : specs) merged.set(std::string(spec.key), std::string(spec.fallback));
  for (const auto &[key, value] : over.all()) {
    const auto spec = std::ranges::find_if(specs, [&](const ParamSpec &s) { return s.key == key; });
    if (spec == specs.end()) throw bad(key, "the scenario has no such parameter");
    check_value(*spec, value);
    merged.set(key, value);
  }
  return merged;
}

}  // namespace xenithium:bench
