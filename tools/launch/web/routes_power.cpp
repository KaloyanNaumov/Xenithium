// Xenithium · the power and cost module: board energy from the hwmon counters, the host's (RAPL or the tariff's
// estimate), the split by the engine's loop_s, the energy log, the days, the hour, the tariff and the budget alert
// (GET /api/power/today, /days, /days/{date}, /hour, GET/PUT /api/power/tariff, and the `power` event every second).
// The sampler runs from the console's start to its stop; the routes read its account.
#include <chrono>
#include <memory>

#include "console.hpp"
#include "modules.hpp"
#include "power_monitor.hpp"
#include "sse.hpp"

namespace xenithium::launch::web {

namespace {

// The `power` event's period (every second) and the counters' reading.
constexpr std::chrono::milliseconds kSamplePeriod{1000};

}  // namespace

void add_power_routes(Router &router, Console &c) {
  const auto power = std::make_shared<PowerMonitor>(PowerServices{.store = c.store,
                                                                  .events = c.events,
                                                                  .alerts = c.alerts,
                                                                  .engine = c.engine,
                                                                  .log = c.log,
                                                                  .engine_connected = [&c] { return c.relay.connected(); }},
                                                    PowerMonitorOptions{.roots = {}, .log_dir = join_path(c.paths.console_dir, "energy"), .period = kSamplePeriod});
  c.add_worker({.begin = [power] { power->start(); }, .end = [power] { power->stop(); }});
  c.on_stream_open([power](Subscriber &s) { s.push(sse_frame("power", json::dump(power->now_event()))); });
  c.set_client_usage([power](const std::vector<std::string> &names) { return power->client_usage(names); });

  router.add("GET", "/api/power/today", [power](Call &call) { reply_json(call.res, status::kOk, power->today()); });
  router.add("GET", "/api/power/hour", [power](Call &call) { reply_json(call.res, status::kOk, power->hour()); });
  router.add("GET", "/api/power/days", [power](Call &call) { reply_json(call.res, status::kOk, power->days(call.query("from"), call.query("to"))); });
  router.add("GET", "/api/power/days/{date}", [power](Call &call) {
    const std::string date = call.param("date");
    const std::optional<json::Value> day = power->day(date);
    if (!day) throw ApiError(status::kNotFound, "not_found", "The energy log has nothing for " + date + ": the console did not run that day.");
    reply_json(call.res, status::kOk, *day);
  });
  router.add("GET", "/api/power/tariff", [power](Call &call) { reply_json(call.res, status::kOk, power->tariff().to_json()); });
  router.add("PUT", "/api/power/tariff", [power](Call &call) { reply_json(call.res, status::kOk, power->set_tariff(call.body()).to_json()); });
}

}  // namespace xenithium::launch::web
