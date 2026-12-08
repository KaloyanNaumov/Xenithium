// Xenithium · the alerts of the events stream (GET /xenithium/v1/events `alert`): raised when something the operator
// should act on happens, cleared when it stops. Sources: KV preemptions, a full queue, queue-deadline expiries (each
// raised by its counter moving, cleared after kQuiet without a new one), low host RAM (while it lasts). Loop thread only.
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server {

struct Alert {
  std::string_view id;     // stable per source: one alert per source at a time
  std::string_view code;   // the console maps it to a title and an action
  std::string_view level;  // "warn" or "error"
  std::string text;        // what happened and what to do
  std::optional<std::string_view> setting;  // the setting to look at
  bool active = true;
  int64_t t_ms = 0;  // when it was raised or cleared
};

[[nodiscard]] json::Value alert_body(const Alert &a);

// What the alerts look at, read once per look.
struct AlertInputs {
  uint64_t preemptions = 0;
  uint64_t rejected = 0;  // requests refused with 429 (the queue was full)
  uint64_t expired = 0;   // requests that waited past the queue deadline
  bool host_ram_low = false;
};

class Alerts {
 public:
  using clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kQuiet{60};  // a counter alert clears after this long without a new event

  // The alerts raised or cleared since the last look (the first look only remembers the counters).
  [[nodiscard]] std::vector<Alert> update(const AlertInputs &in, clock::time_point now, int64_t now_ms);
  [[nodiscard]] std::vector<Alert> active() const;

 private:
  struct CounterAlert {
    uint64_t seen = 0;
    std::optional<clock::time_point> last_rise;  // set while raised
    Alert alert;
  };
  void look(CounterAlert &a, uint64_t value, std::string text, clock::time_point now, int64_t now_ms, std::vector<Alert> &changed);

  bool primed_ = false;
  CounterAlert preempted_, queue_full_, deadline_;
  std::optional<Alert> ram_;
};

}  // namespace xenithium::server
