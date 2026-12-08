// Xenithium · the power module's alerts (power_alerts.hpp).
#include "power_alerts.hpp"

#include <cstdio>

namespace xenithium::launch::web {

namespace {

std::string money(double v, const std::string &currency) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.2f %s", v, currency.c_str());
  return buf;
}

std::string counter_alert_id(size_t card) { return "energy-counter-" + std::to_string(card); }

}  // namespace

std::optional<ConsoleAlert> budget_alert(const PowerTariff &tariff, std::optional<double> energy_cost_projected, double energy_cost_today) {
  if (!tariff.daily_budget || *tariff.daily_budget <= 0) return std::nullopt;
  const double budget = *tariff.daily_budget;
  const double pace = energy_cost_projected.value_or(energy_cost_today);
  if (pace <= budget) return std::nullopt;
  const std::string title = energy_cost_projected
                                ? "At this pace today's electricity costs about " + money(pace, tariff.currency) + ", over the " + money(budget, tariff.currency) + " budget"
                                : "Today's electricity already cost " + money(pace, tariff.currency) + ", over the " + money(budget, tariff.currency) + " budget";
  return ConsoleAlert{.id = std::string(kBudgetAlertId),
                      .level = AlertLevel::warn,
                      .code = "budget_over",
                      .title = title,
                      .text = "Lower the power cap or the streams at once in Configure, or raise the budget in Power and cost. Serving continues either way.",
                      .setting = std::nullopt,
                      .at_ms = 0};
}

CounterWatch::Change CounterWatch::update(const MeterSample &s) {
  Change out;
  for (size_t i = 0; i < s.cards.size(); ++i) {
    const CardSample &c = s.cards[i];
    CardState &st = cards_[i];
    const bool moved = c.joules && *c.joules > 0;
    if (moved || (c.counter_ok && !st.seen_ok)) {
      st.seen_ok = st.seen_ok || c.counter_ok;
      st.still_s = 0;
      if (st.alerted && moved) {
        st.alerted = false;
        out.clear.push_back(counter_alert_id(i));
      }
      continue;
    }
    if (!st.seen_ok) continue;  // never read: the power screen says why, no alert
    st.still_s = c.counter_ok ? st.still_s + s.seconds : kStalledS;
    if (st.still_s >= kStalledS && !st.alerted) {
      st.alerted = true;
      out.raise.push_back({.id = counter_alert_id(i),
                           .level = AlertLevel::warn,
                           .code = "energy_counter_stopped",
                           .title = "Card " + std::to_string(i) + "'s energy counter stopped: its energy is missing from today",
                           .text = c.counter_ok ? "Its hwmon energy counter has not moved for a minute. Check the card and the xe driver in the log."
                                                : "Its hwmon energy counter can no longer be read. Check the card and the xe driver in the log.",
                           .setting = std::nullopt,
                           .at_ms = 0});
    }
  }
  return out;
}

}  // namespace xenithium::launch::web
