// Xenithium · the console's own alerts (alerts.hpp).
#include "alerts.hpp"

#include <algorithm>

#include "clock.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

json::Value ConsoleAlert::to_json(bool active) const {
  return jobj({{"id", jstr(id)},
               {"active", jbool(active)},
               {"level", jstr(level == AlertLevel::error ? "error" : "warn")},
               {"code", jstr(code)},
               {"title", jstr(title)},
               {"text", jstr(text)},
               {"setting", jstr_or_null(setting)},
               {"at_ms", jint(at_ms)},
               {"source", jstr("console")}});
}

ConsoleAlerts::ConsoleAlerts(EventHub &hub) : hub_(hub) {}

void ConsoleAlerts::raise(ConsoleAlert a) {
  if (a.at_ms == 0) a.at_ms = unix_now_ms();
  {
    std::lock_guard<std::mutex> g(mu_);
    std::erase_if(active_, [&a](const ConsoleAlert &x) { return x.id == a.id; });
    active_.push_back(a);
  }
  hub_.publish("alert", a.to_json(true));
}

void ConsoleAlerts::clear(const std::string &id) {
  std::optional<ConsoleAlert> gone;
  {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = std::ranges::find(active_, id, &ConsoleAlert::id);
    if (it == active_.end()) return;
    gone = *it;
    active_.erase(it);
  }
  hub_.publish("alert", gone->to_json(false));
}

std::vector<ConsoleAlert> ConsoleAlerts::active() const {
  std::lock_guard<std::mutex> g(mu_);
  return active_;
}

}  // namespace xenithium::launch::web
