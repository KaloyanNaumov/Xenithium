// Xenithium · the local calendar of the power screens: a day runs from local
// midnight to the next one, so it holds 92, 96 or 100 quarter hours when the clocks change; dates read "YYYY-MM-DD".
// Times are Unix milliseconds; the time zone is the process's (TZ, else /etc/localtime).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace xenithium::launch::web {

// The energy log's and the charts' bucket: a quarter hour.
inline constexpr int64_t kQuarterMs = 15 * 60 * 1000;
inline constexpr int64_t kMsPerSecond = 1000;
inline constexpr int kMinutesPerDay = 24 * 60;

struct LocalDay {
  std::string date{};  // "2026-11-24"
  int64_t start_ms = 0;  // local midnight
  int64_t end_ms = 0;  // the next local midnight
  [[nodiscard]] int quarters() const;
  // The quarter hour that holds t, clamped into the day.
  [[nodiscard]] int quarter_of(int64_t t_ms) const;
  [[nodiscard]] int64_t quarter_start_ms(int quarter) const { return start_ms + quarter * kQuarterMs; }
  [[nodiscard]] bool contains(int64_t t_ms) const { return t_ms >= start_ms && t_ms < end_ms; }
};

[[nodiscard]] LocalDay local_day_of(int64_t t_ms);
// The day a "YYYY-MM-DD" names; nullopt when it is not a real date in that form.
[[nodiscard]] std::optional<LocalDay> local_day_named(std::string_view date);
// `date` moved by whole days ("2026-03-01", -1 -> "2026-02-28"); `date` must be valid.
[[nodiscard]] std::string add_days(std::string_view date, int days);
// Minutes since local midnight on the wall clock at t (07:30 -> 450): what off-peak hours are written in.
[[nodiscard]] int wall_minutes_of(int64_t t_ms);
// "07:30" -> 450; nullopt unless HH:MM with HH < 24 and MM < 60.
[[nodiscard]] std::optional<int> minutes_of_clock(std::string_view hh_mm);
// 450 -> "07:30".
[[nodiscard]] std::string clock_of_minutes(int minutes);

}  // namespace xenithium::launch::web
