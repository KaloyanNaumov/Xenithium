// Xenithium · the console's own alerts (the `alert` event, source "console"): a server that crashed or would not start,
// and what later modules raise (a power budget). Each is raised once and cleared once; a new stream gets the active
// ones on connect. The engine's own alerts arrive on its stream (engine.alert) and are not kept here.
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "events.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

enum class AlertLevel { warn, error };

struct ConsoleAlert {
  std::string id{};  // stable: raising the same id replaces it
  AlertLevel level = AlertLevel::warn;
  std::string code{};  // stable, for the app's mapping ("server_crashed")
  std::string title{};
  std::string text{};  // what happened, then what to do
  std::optional<std::string> setting{};  // the settings key it links to
  int64_t at_ms = 0;
  [[nodiscard]] json::Value to_json(bool active) const;
};

class ConsoleAlerts {
 public:
  explicit ConsoleAlerts(EventHub &hub);
  void raise(ConsoleAlert a);  // at_ms = now when 0
  void clear(const std::string &id);
  [[nodiscard]] std::vector<ConsoleAlert> active() const;

 private:
  EventHub &hub_;
  mutable std::mutex mu_;
  std::vector<ConsoleAlert> active_;
};

}  // namespace xenithium::launch::web
