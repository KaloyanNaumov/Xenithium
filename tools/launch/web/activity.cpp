// Xenithium · what happened, in a sentence each (activity.hpp).
#include "activity.hpp"

#include "clock.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

std::string_view name_of(ActivityLevel l) {
  switch (l) {
    case ActivityLevel::ok: return "ok";
    case ActivityLevel::info: return "info";
    case ActivityLevel::warn: return "warn";
    case ActivityLevel::error: return "error";
  }
  return "info";
}

LogLevel log_level_of(ActivityLevel l) {
  switch (l) {
    case ActivityLevel::ok: return LogLevel::ok;
    case ActivityLevel::info: return LogLevel::info;
    case ActivityLevel::warn: return LogLevel::warn;
    case ActivityLevel::error: return LogLevel::error;
  }
  return LogLevel::info;
}

}  // namespace

json::Value Activity::to_json() const { return jobj({{"at_ms", jint(at_ms)}, {"level", jstr(name_of(level))}, {"text", jstr(text)}}); }

ActivityLog::ActivityLog(EventHub &hub, LogBook &log) : hub_(hub), log_(log) {}

void ActivityLog::note(ActivityLevel level, std::string_view text) {
  const Activity a{.at_ms = unix_now_ms(), .level = level, .text = std::string(text)};
  {
    std::lock_guard<std::mutex> g(mu_);
    entries_.push_front(a);
    while (entries_.size() > kKeptEntries) entries_.pop_back();
  }
  hub_.publish("activity", a.to_json());
  log_.add(log_level_of(level), LogSource::console, text);
}

std::vector<Activity> ActivityLog::entries(size_t limit) const {
  std::lock_guard<std::mutex> g(mu_);
  const size_t n = std::min(limit, entries_.size());
  return {entries_.begin(), entries_.begin() + static_cast<std::ptrdiff_t>(n)};
}

}  // namespace xenithium::launch::web
