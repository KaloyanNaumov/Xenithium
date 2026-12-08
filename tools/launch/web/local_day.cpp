// Xenithium · the local calendar of the power screens (local_day.hpp).
#include "local_day.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>

namespace xenithium::launch::web {

namespace {

constexpr int kTmBaseYear = 1900;
constexpr int kMinutesPerHour = 60;
constexpr int kHoursPerDay = 24;
// A date moved by days is computed at noon: no clock change happens then, so the day never slips.
constexpr int kNoon = 12;

std::tm local_tm(int64_t t_ms) {
  const std::time_t t = static_cast<std::time_t>(t_ms / kMsPerSecond - (t_ms % kMsPerSecond < 0 ? 1 : 0));
  std::tm tm{};
  localtime_r(&t, &tm);
  return tm;
}

// Local midnight of a calendar date (mktime normalises a day past the month's end); -1 when out of range.
int64_t midnight_ms(int year, int month, int day) {
  std::tm tm{};
  tm.tm_year = year - kTmBaseYear;
  tm.tm_mon = month - 1;
  tm.tm_mday = day;
  tm.tm_isdst = -1;  // the zone's own rule for that date
  const std::time_t t = std::mktime(&tm);
  return t == static_cast<std::time_t>(-1) ? -1 : static_cast<int64_t>(t) * kMsPerSecond;
}

std::string date_text(int year, int month, int day) {
  char buf[16];
  std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", year, month, day);
  return buf;
}

struct CivilDate {
  int year = 0;
  int month = 0;
  int day = 0;
};

std::optional<CivilDate> parse_date(std::string_view s) {
  if (s.size() != 10 || s[4] != '-' || s[7] != '-') return std::nullopt;
  for (const size_t i : {0u, 1u, 2u, 3u, 5u, 6u, 8u, 9u})
    if (s[i] < '0' || s[i] > '9') return std::nullopt;
  const auto num = [s](size_t at, size_t n) {
    int v = 0;
    for (size_t i = at; i < at + n; ++i) v = v * 10 + (s[i] - '0');
    return v;
  };
  const CivilDate d{.year = num(0, 4), .month = num(5, 2), .day = num(8, 2)};
  // A real date: normalising it changes nothing ("2026-02-30" would become March 2).
  std::tm tm{};
  tm.tm_year = d.year - kTmBaseYear;
  tm.tm_mon = d.month - 1;
  tm.tm_mday = d.day;
  tm.tm_hour = kNoon;
  tm.tm_isdst = -1;
  if (std::mktime(&tm) == static_cast<std::time_t>(-1)) return std::nullopt;
  if (tm.tm_year != d.year - kTmBaseYear || tm.tm_mon != d.month - 1 || tm.tm_mday != d.day) return std::nullopt;
  return d;
}

LocalDay day_of_date(const CivilDate &d) {
  return {.date = date_text(d.year, d.month, d.day), .start_ms = midnight_ms(d.year, d.month, d.day), .end_ms = midnight_ms(d.year, d.month, d.day + 1)};
}

}  // namespace

int LocalDay::quarters() const { return static_cast<int>((end_ms - start_ms + kQuarterMs - 1) / kQuarterMs); }

int LocalDay::quarter_of(int64_t t_ms) const {
  const int64_t q = (t_ms - start_ms) / kQuarterMs;
  return static_cast<int>(std::clamp<int64_t>(q, 0, quarters() - 1));
}

LocalDay local_day_of(int64_t t_ms) {
  const std::tm tm = local_tm(t_ms);
  return day_of_date({.year = tm.tm_year + kTmBaseYear, .month = tm.tm_mon + 1, .day = tm.tm_mday});
}

std::optional<LocalDay> local_day_named(std::string_view date) {
  const std::optional<CivilDate> d = parse_date(date);
  if (!d) return std::nullopt;
  return day_of_date(*d);
}

std::string add_days(std::string_view date, int days) {
  const CivilDate d = parse_date(date).value_or(CivilDate{});
  std::tm tm{};
  tm.tm_year = d.year - kTmBaseYear;
  tm.tm_mon = d.month - 1;
  tm.tm_mday = d.day + days;
  tm.tm_hour = kNoon;
  tm.tm_isdst = -1;
  std::mktime(&tm);
  return date_text(tm.tm_year + kTmBaseYear, tm.tm_mon + 1, tm.tm_mday);
}

int wall_minutes_of(int64_t t_ms) {
  const std::tm tm = local_tm(t_ms);
  return tm.tm_hour * kMinutesPerHour + tm.tm_min;
}

std::optional<int> minutes_of_clock(std::string_view s) {
  if (s.size() != 5 || s[2] != ':') return std::nullopt;
  for (const size_t i : {0u, 1u, 3u, 4u})
    if (s[i] < '0' || s[i] > '9') return std::nullopt;
  const int h = (s[0] - '0') * 10 + (s[1] - '0');
  const int m = (s[3] - '0') * 10 + (s[4] - '0');
  if (h >= kHoursPerDay || m >= kMinutesPerHour) return std::nullopt;
  return h * kMinutesPerHour + m;
}

std::string clock_of_minutes(int minutes) {
  const int m = ((minutes % kMinutesPerDay) + kMinutesPerDay) % kMinutesPerDay;
  char buf[8];
  std::snprintf(buf, sizeof buf, "%02d:%02d", m / kMinutesPerHour, m % kMinutesPerHour);
  return buf;
}

}  // namespace xenithium::launch::web
