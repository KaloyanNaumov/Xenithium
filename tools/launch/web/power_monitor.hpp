// Xenithium · the power module's live side: a sampler thread that reads the energy counters every second, splits what
// they measured by the engine's loop phases, counts the engine's finished requests per client, appends the energy log,
// keeps the last hour, raises the budget and counter alerts, and publishes the `power` event. It answers the power
// routes' reads (today, the hour, the days, one day, the tariff) from the same account.
//
// Threads: the sampler (meter, log, alerts, publishing), the event relay's (engine ticks and requests, through a
// listener that only adds to the account) and the HTTP threads (reads, the tariff). `mu_` guards the account, the last
// sample, the hour and the tariff; file reads for past days run outside it.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "alerts.hpp"
#include "client_usage.hpp"
#include "energy_account.hpp"
#include "energy_log.hpp"
#include "energy_meter.hpp"
#include "engine_client.hpp"
#include "events.hpp"
#include "logbook.hpp"
#include "power_alerts.hpp"
#include "power_report.hpp"
#include "store.hpp"
#include "tariff.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// The last hour of power, one point per 10 s (GET /api/power/hour): in memory only.
class HourTrace {
 public:
  static constexpr int64_t kPointMs = 10'000;
  static constexpr size_t kPoints = 360;

  // A sample read at t: its board energy (when any counter was read) and the host's (RAPL or the estimate).
  void add(int64_t t_ms, const MeterSample &s, double host_j);
  [[nodiscard]] json::Value to_json(bool include_host) const;

 private:
  struct Point {
    int64_t index = 0;  // t_ms / kPointMs
    int64_t t_ms = 0;  // the newest sample's
    std::optional<double> board_j{};
    double host_j = 0;
    double seconds = 0;
  };
  std::deque<Point> points_{};
};

// What the module needs of the console (tests give their own).
struct PowerServices {
  ConsoleStore &store;  // the tariff
  EventHub &events;  // the `power` event; the engine's ticks and requests come in from it
  ConsoleAlerts &alerts;
  EngineClient &engine;  // the requests the engine finished while the console was not listening
  LogBook &log;
  std::function<bool()> engine_connected{};  // the console's relay follows the engine's event stream
};

struct PowerMonitorOptions {
  EnergyRoots roots{};
  std::string log_dir{};  // models/console/energy
  std::chrono::milliseconds period{1000};
};

class PowerMonitor {
 public:
  // The most finished requests the engine returns at once (engine-endpoints.md, GET /xenithium/v1/requests).
  static constexpr int kCatchUpRequests = 1000;
  static constexpr int kWeeksProfiled = 4;
  static constexpr int kDaysPerWeek = 7;

  PowerMonitor(PowerServices services, PowerMonitorOptions options);
  ~PowerMonitor();
  PowerMonitor(const PowerMonitor &) = delete;
  PowerMonitor &operator=(const PowerMonitor &) = delete;

  void start();
  // Stops the sampler (when started) and writes what is still open to the log; a second call has nothing to write.
  void stop();

  [[nodiscard]] json::Value today() const;  // GET /api/power/today
  [[nodiscard]] json::Value now_event() const;  // the `power` event
  [[nodiscard]] json::Value hour() const;  // GET /api/power/hour
  // GET /api/power/days?from=&to= (both optional: the first day of the log, today). ApiError 400 for a bad date.
  [[nodiscard]] json::Value days(const std::optional<std::string> &from, const std::optional<std::string> &to) const;
  // GET /api/power/days/{date}; nullopt when the log has nothing for it. ApiError 400 for a bad date.
  [[nodiscard]] std::optional<json::Value> day(const std::string &date) const;
  [[nodiscard]] PowerTariff tariff() const;
  // PUT /api/power/tariff: the new tariff (applies from now; past intervals keep their price).
  PowerTariff set_tariff(const json::Value &body);
  [[nodiscard]] std::map<std::string, ClientUsage> client_usage(const std::vector<std::string> &names) const;

  // One sampler step (the thread's; tests call it with their own clock, without start()).
  void sample_once(int64_t now_ms, double steady_s);

 private:
  struct Snapshot {
    DayLedger ledger;
    PowerTariff tariff;
    std::optional<MeterSample> last;
  };
  [[nodiscard]] Snapshot snapshot() const;
  [[nodiscard]] json::Value today_of(const Snapshot &s, int64_t now_ms) const;
  [[nodiscard]] WeekdayProfile profile_for(const LocalDay &day) const;
  [[nodiscard]] std::optional<DayLedger> past_day(const LocalDay &day) const;
  [[nodiscard]] std::map<std::string, int64_t> earlier_last_requests(const std::vector<std::string> &names, const std::string &today) const;
  void run();
  void on_engine_event(std::string_view name, std::string_view data);
  // On the engine's (re)connection: the cards it uses and the requests it finished while nobody listened.
  void follow_engine_connection();
  // The cards the server reports (the status endpoint), so only their energy follows its loop phases.
  void read_served_cards();
  void catch_up_requests();
  void append(const std::vector<EnergyInterval> &closed);
  void update_alerts(const MeterSample &s, const json::Value &today, const PowerTariff &tariff);

  PowerServices services_;
  PowerMonitorOptions options_;
  EnergyMeter meter_;  // the sampler's only
  EnergyLog log_;
  CounterWatch counters_{};  // the sampler's only
  bool budget_raised_ = false;  // the sampler's only
  bool was_connected_ = false;  // the sampler's only
  bool log_failing_ = false;  // the sampler's only: a write error is said once

  mutable std::mutex mu_;
  PowerTariff tariff_;
  EnergyAccount account_;
  std::optional<MeterSample> last_sample_{};
  HourTrace hour_{};

  mutable std::mutex cache_mu_;
  mutable std::optional<std::pair<std::string, WeekdayProfile>> profile_{};  // for one date
  mutable std::map<std::string, std::pair<uintmax_t, DayLedger>> past_days_{};  // by date: the file size read
  mutable std::map<std::string, std::optional<int64_t>> earlier_last_{};  // by client: before `earlier_last_date_`
  mutable std::string earlier_last_date_{};

  std::mutex run_mu_;
  std::condition_variable wake_;
  std::atomic<bool> running_{false};
  std::thread thread_{};
  EventHub::Subscription engine_events_{};  // last: removed first, before what its listener uses
};

}  // namespace xenithium::launch::web
