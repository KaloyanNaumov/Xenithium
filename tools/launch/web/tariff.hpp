// Xenithium · the tariff of the power screens (GET/PUT /api/power/tariff): the price of a kWh, an off-peak price by
// the wall clock, the currency, a daily budget, whether the host counts and its estimate, and the operator's own price
// list per 1M tokens. Kept as the `tariff` section of console.json. Opt-in: no budget, no off-peak and
// the `energy` method until the operator sets them.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

enum class CostMethod { energy, tokens };
[[nodiscard]] std::string_view name_of(CostMethod m);

// Prices per 1M tokens by how the engine worked: prompt tokens computed (read), prompt tokens from the prefix cache
// (cached), output tokens. nullopt = unknown.
struct TokenPrices {
  std::optional<double> prompt_read{};
  std::optional<double> prompt_cached{};
  std::optional<double> output{};
};

// The operator's price list per 1M tokens, as API price lists write it. No cached price = cached input costs as input.
struct ListPrices {
  std::optional<double> input{};
  std::optional<double> input_cached{};
  std::optional<double> output{};
};

struct OffPeak {
  bool enabled = false;
  double price_per_kwh = 0.09;  // the contract's example
  int from_minutes = 23 * 60;  // wall clock, 23:00
  int to_minutes = 7 * 60;  // 07:00; before `from` = the window runs past midnight
};

struct PowerTariff {
  static constexpr std::string_view kSection = "tariff";

  // The contract's example tariff until the operator sets their own.
  double price_per_kwh = 0.15;
  std::string currency = "USD";
  std::optional<double> daily_budget{};
  OffPeak off_peak{};
  bool include_host = true;
  double host_estimate_w = 120;
  CostMethod method = CostMethod::energy;
  ListPrices token_prices{};

  [[nodiscard]] static PowerTariff from_json(const json::Value &v);  // what console.json holds; missing parts default
  [[nodiscard]] json::Value to_json() const;

  // The price of a kWh used at t: the off-peak one inside its window on the wall clock.
  [[nodiscard]] double price_at(int64_t t_ms) const;
  // The list as three usable prices; nullopt while input or output is missing (the app's listPrices).
  [[nodiscard]] std::optional<TokenPrices> list_prices() const;
  // `tokens` only when chosen and complete; else `energy`.
  [[nodiscard]] CostMethod method_in_use() const;
};

// A PUT /api/power/tariff body over `base` (a field the body leaves out keeps its value); ApiError 400 `invalid`
// naming the field and what it takes.
[[nodiscard]] PowerTariff tariff_from_request(const json::Value &body, PowerTariff base);

}  // namespace xenithium::launch::web
