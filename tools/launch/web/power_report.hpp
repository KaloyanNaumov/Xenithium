// Xenithium · what the power screens show, worked out from a day's ledger and the tariff: energy and its cost, the split by loop phase, the electricity price per 1M tokens of each kind,
// the cost by the operator's token prices, what the prefix cache saved, the quarter hours and the clients; for today also
// the projection to midnight (the same weekday of the last four weeks, scaled to today) and the live readings.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "energy_log.hpp"
#include "energy_meter.hpp"
#include "tariff.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// A day is complete when the console measured all of it but this much (samples, restarts of the console).
inline constexpr double kCompleteSlackS = 300;
// Before this time of day there is not enough of today to project it: cost_projected is null.
inline constexpr int kProjectFromMinutes = 8 * 60;

struct TokenCost {
  double input = 0;
  double input_cached = 0;
  double output = 0;
  double total = 0;
};
// Tokens at prices per 1M; an unknown price counts as 0 (the app's tokenCost).
[[nodiscard]] TokenCost token_cost_of(const ClientTokens &tokens, const TokenPrices &prices);

struct DayFigures {
  PhaseArray board_kwh{};
  double host_kwh = 0;  // 0 when the tariff leaves the host out
  double energy_kwh = 0;
  double energy_cost = 0;  // each interval at the price of its own time
  double idle_cost = 0;
  TokenPrices prices_per_1m{};  // electricity: each phase's cost over the tokens it made
  ClientTokens tokens{};
  std::optional<TokenCost> token_cost{};  // at the operator's list, when in use
  CostMethod method = CostMethod::energy;
  double cost = 0;  // by `method`
  double cache_saved_cost = 0;
  double cache_saved_kwh = 0;
  int64_t requests = 0;
};
[[nodiscard]] DayFigures figures_of(const DayLedger &day, const PowerTariff &tariff);
// Whether the console measured all of the day up to `until_ms` (the day's end for a past day).
[[nodiscard]] bool measured_all(const DayLedger &day, int64_t until_ms);

// Average watts in one quarter hour.
struct QuarterWatts {
  PhaseArray board_w{};
  double host_w = 0;
};
// The same weekday of earlier weeks, averaged by quarter hour.
struct WeekdayProfile {
  std::vector<QuarterWatts> quarters{};
  int days = 0;
};
[[nodiscard]] WeekdayProfile weekday_profile(const std::vector<DayLedger> &same_weekdays);

// The rest of today, quarter by quarter (nullopt for quarters already past), and what it adds.
struct Projection {
  std::vector<std::optional<QuarterWatts>> quarters{};
  double energy_cost = 0;  // electricity, the rest of today
  double serving_j = 0;  // board energy of prefill, restore and decode, the rest of today
};
[[nodiscard]] Projection project_rest_of_day(const DayLedger &today, const WeekdayProfile &profile, const PowerTariff &tariff, int64_t now_ms);

// GET /api/power/days entry (PowerDay).
[[nodiscard]] json::Value day_entry_json(const DayLedger &day, const DayFigures &f, bool complete);
// GET /api/power/days/{date} for a past day (PowerDayDetail).
[[nodiscard]] json::Value day_detail_json(const DayLedger &day, const PowerTariff &tariff, bool complete);

// What today's body needs besides the ledger.
struct TodayInputs {
  const DayLedger &ledger;
  const PowerTariff &tariff;
  int64_t now_ms = 0;
  const MeterSample *last_sample = nullptr;  // null before the first reading
  const Projection &projection;
};
// GET /api/power/today (PowerToday), with boards_reason / host_reason saying why a figure is null or estimated.
[[nodiscard]] json::Value today_json(const TodayInputs &in);
// GET /api/power/days/{today}: today's body as a day detail (it carries the projected quarters).
[[nodiscard]] json::Value today_as_day_json(const json::Value &today, const DayLedger &ledger, bool complete);
// The `power` event (PowerNow) from today's body.
[[nodiscard]] json::Value power_now_json(const json::Value &today, const PowerTariff &tariff);

}  // namespace xenithium::launch::web
