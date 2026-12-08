// Xenithium · what happened, in a sentence each (GET /api/activity, the `activity` event): launches, restarts, stops,
// crashes, access changes. Each entry is also a console line of the log.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "events.hpp"
#include "logbook.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

enum class ActivityLevel { ok, info, warn, error };

struct Activity {
  int64_t at_ms = 0;
  ActivityLevel level = ActivityLevel::info;
  std::string text{};
  [[nodiscard]] json::Value to_json() const;
};

class ActivityLog {
 public:
  static constexpr size_t kKeptEntries = 200;

  ActivityLog(EventHub &hub, LogBook &log);
  void note(ActivityLevel level, std::string_view text);
  // Newest first, at most `limit`.
  [[nodiscard]] std::vector<Activity> entries(size_t limit) const;

 private:
  EventHub &hub_;
  LogBook &log_;
  mutable std::mutex mu_;
  std::deque<Activity> entries_;  // newest first
};

}  // namespace xenithium::launch::web
