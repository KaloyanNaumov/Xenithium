// Xenithium · the power module's alerts (the console's `alert` event): electricity
// projected over the daily budget, and a card whose energy counter stopped, so its energy is missing from today. Being
// over budget never stops serving: the alert says what the operator may do.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "alerts.hpp"
#include "energy_meter.hpp"
#include "tariff.hpp"

namespace xenithium::launch::web {

inline constexpr std::string_view kBudgetAlertId = "power-budget";

// The budget alert for today: electricity projected past the daily budget (or already past it, before a projection
// exists); nullopt while within it or with no budget set.
[[nodiscard]] std::optional<ConsoleAlert> budget_alert(const PowerTariff &tariff, std::optional<double> energy_cost_projected, double energy_cost_today);

// Watches each card's energy counter across samples: one that was read before and now cannot be read, or has not
// moved for kStalledS, is reported once until it moves again.
class CounterWatch {
 public:
  // A board's counter moves every few milliseconds even idle (tens of watts): a minute without a step is a fault.
  static constexpr double kStalledS = 60;

  struct Change {
    std::vector<ConsoleAlert> raise{};
    std::vector<std::string> clear{};  // alert ids
  };
  [[nodiscard]] Change update(const MeterSample &s);

 private:
  struct CardState {
    bool seen_ok = false;
    double still_s = 0;
    bool alerted = false;
  };
  std::map<size_t, CardState> cards_{};
};

}  // namespace xenithium::launch::web
