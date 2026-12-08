// Xenithium · the tariff of the power screens (tariff.hpp).
#include "tariff.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "api_error.hpp"
#include "json_out.hpp"
#include "local_day.hpp"

namespace xenithium::launch::web {

namespace {

// The currencies the app formats (types.ts Currency).
constexpr std::array<std::string_view, 3> kCurrencies = {"USD", "EUR", "AZN"};
// A host estimate above this is a typing slip, not a machine (a large two-socket server draws about 2 kW).
constexpr double kMaxHostEstimateW = 5000;

// How a field that does not read is treated: a request is refused naming it; console.json keeps the default (a hand
// edit must not stop the power screen).
enum class Strictness { refuse, keep_default };

class FieldReader {
 public:
  FieldReader(const json::Value &o, Strictness s, std::string prefix = {}) : o_(o), strict_(s), prefix_(std::move(prefix)) {}

  void amount(std::string_view key, double &out, std::optional<double> max = std::nullopt) const {
    const json::Value *v = o_.is_object() ? o_.get(key) : nullptr;
    if (!v) return;
    if (v->is_number() && std::isfinite(v->num) && v->num >= 0 && (!max || v->num <= *max)) out = v->num;
    else bad(key, max ? "a number from 0 to " + std::to_string(static_cast<int>(*max)) : std::string("a number of 0 or more"));
  }
  void optional_amount(std::string_view key, std::optional<double> &out) const {
    const json::Value *v = o_.is_object() ? o_.get(key) : nullptr;
    if (!v) return;
    if (v->is_null()) out.reset();
    else if (v->is_number() && std::isfinite(v->num) && v->num >= 0) out = v->num;
    else bad(key, "null or a number of 0 or more");
  }
  void flag(std::string_view key, bool &out) const {
    if (const std::optional<bool> b = bool_at(o_, key)) out = *b;
    else if (o_.is_object() && o_.get(key)) bad(key, "true or false");
  }
  void clock(std::string_view key, int &minutes) const {
    const json::Value *v = o_.is_object() ? o_.get(key) : nullptr;
    if (!v) return;
    const std::optional<int> m = v->is_string() ? minutes_of_clock(v->str) : std::nullopt;
    if (m) minutes = *m;
    else bad(key, "a time of day as HH:MM, 23:00");
  }
  void currency(std::string_view key, std::string &out) const {
    const json::Value *v = o_.is_object() ? o_.get(key) : nullptr;
    if (!v) return;
    if (v->is_string() && std::ranges::find(kCurrencies, std::string_view(v->str)) != kCurrencies.end()) out = v->str;
    else bad(key, "USD, EUR or AZN");
  }
  void method(std::string_view key, CostMethod &out) const {
    const std::optional<std::string> s = string_at(o_, key);
    if (s == "energy") out = CostMethod::energy;
    else if (s == "tokens") out = CostMethod::tokens;
    else if (o_.is_object() && o_.get(key)) bad(key, "\"energy\" or \"tokens\"");
  }
  // A nested object's reader; a member that is not an object is refused like any other field.
  [[nodiscard]] FieldReader object(std::string_view key) const {
    const json::Value *v = o_.is_object() ? o_.get(key) : nullptr;
    if (v && !v->is_object()) bad(key, "an object");
    return FieldReader(v && v->is_object() ? *v : kEmpty, strict_, prefix_ + std::string(key) + ".");
  }

 private:
  void bad(std::string_view key, const std::string &takes) const {
    if (strict_ == Strictness::refuse) throw ApiError(status::kBadRequest, "invalid", prefix_ + std::string(key) + " takes " + takes + ".");
  }
  static inline const json::Value kEmpty = json::Value::object();
  const json::Value &o_;
  Strictness strict_;
  std::string prefix_;
};

PowerTariff read_tariff(const json::Value &v, Strictness strict, PowerTariff t) {
  const FieldReader r(v, strict);
  r.amount("price_per_kwh", t.price_per_kwh);
  r.currency("currency", t.currency);
  r.optional_amount("daily_budget", t.daily_budget);
  const FieldReader off = r.object("off_peak");
  off.flag("enabled", t.off_peak.enabled);
  off.amount("price_per_kwh", t.off_peak.price_per_kwh);
  off.clock("from", t.off_peak.from_minutes);
  off.clock("to", t.off_peak.to_minutes);
  r.flag("include_host", t.include_host);
  r.amount("host_estimate_w", t.host_estimate_w, kMaxHostEstimateW);
  r.method("method", t.method);
  const FieldReader list = r.object("token_prices");
  list.optional_amount("input", t.token_prices.input);
  list.optional_amount("input_cached", t.token_prices.input_cached);
  list.optional_amount("output", t.token_prices.output);
  return t;
}

}  // namespace

std::string_view name_of(CostMethod m) { return m == CostMethod::tokens ? "tokens" : "energy"; }

PowerTariff PowerTariff::from_json(const json::Value &v) { return read_tariff(v, Strictness::keep_default, PowerTariff{}); }

PowerTariff tariff_from_request(const json::Value &body, PowerTariff base) { return read_tariff(body, Strictness::refuse, std::move(base)); }

json::Value PowerTariff::to_json() const {
  return jobj({{"price_per_kwh", jnum(price_per_kwh)},
               {"currency", jstr(currency)},
               {"daily_budget", jnum_or_null(daily_budget)},
               {"off_peak", jobj({{"enabled", jbool(off_peak.enabled)},
                                  {"price_per_kwh", jnum(off_peak.price_per_kwh)},
                                  {"from", jstr(clock_of_minutes(off_peak.from_minutes))},
                                  {"to", jstr(clock_of_minutes(off_peak.to_minutes))}})},
               {"include_host", jbool(include_host)},
               {"host_estimate_w", jnum(host_estimate_w)},
               {"method", jstr(name_of(method))},
               {"token_prices", jobj({{"input", jnum_or_null(token_prices.input)},
                                      {"input_cached", jnum_or_null(token_prices.input_cached)},
                                      {"output", jnum_or_null(token_prices.output)}})}});
}

double PowerTariff::price_at(int64_t t_ms) const {
  if (!off_peak.enabled) return price_per_kwh;
  const int t = wall_minutes_of(t_ms);
  const int from = off_peak.from_minutes;
  const int to = off_peak.to_minutes;
  const bool inside = from <= to ? (t >= from && t < to) : (t >= from || t < to);
  return inside ? off_peak.price_per_kwh : price_per_kwh;
}

std::optional<TokenPrices> PowerTariff::list_prices() const {
  if (!token_prices.input || !token_prices.output) return std::nullopt;
  return TokenPrices{.prompt_read = token_prices.input,
                     .prompt_cached = token_prices.input_cached ? token_prices.input_cached : token_prices.input,
                     .output = token_prices.output};
}

CostMethod PowerTariff::method_in_use() const { return method == CostMethod::tokens && list_prices() ? CostMethod::tokens : CostMethod::energy; }

}  // namespace xenithium::launch::web
