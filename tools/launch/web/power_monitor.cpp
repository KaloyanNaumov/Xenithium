// Xenithium · the power module's live side (power_monitor.hpp).
#include "power_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>

#include "api_error.hpp"
#include "clock.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace fs = std::filesystem;

namespace {

// Watts to 0.1 W, as the other power answers.
constexpr int kWattDigits = 1;

DayLedger today_from_log(const EnergyLog &log, int64_t now_ms) {
  const LocalDay day = local_day_of(now_ms);
  return log.read_day(day).value_or(DayLedger(day));
}

LocalDay day_named_or_refuse(const std::string &date, std::string_view field) {
  const std::optional<LocalDay> d = local_day_named(date);
  if (!d) throw ApiError(status::kBadRequest, "invalid", std::string(field) + " " + date + " is not a date: write it as YYYY-MM-DD.");
  return *d;
}

bool has_figures(const DayLedger &d) { return d.total().measured_s > 0 || d.requests() > 0; }

}  // namespace

// ---- HourTrace

void HourTrace::add(int64_t t_ms, const MeterSample &s, double host_j) {
  const int64_t index = t_ms / kPointMs;
  if (points_.empty() || points_.back().index != index) points_.push_back(Point{.index = index, .t_ms = t_ms, .board_j = std::nullopt, .host_j = 0, .seconds = 0});
  Point &p = points_.back();
  p.t_ms = t_ms;
  if (const std::optional<double> j = s.board_joules()) p.board_j = p.board_j.value_or(0) + *j;
  p.host_j += host_j;
  p.seconds += s.seconds;
  while (points_.size() > kPoints) points_.pop_front();
}

json::Value HourTrace::to_json(bool include_host) const {
  json::Value points = jarr();
  for (const Point &p : points_) {
    if (p.seconds <= 0) continue;
    points.push(jobj({{"t_ms", jint(p.t_ms)},
                      {"boards_w", p.board_j ? jround(*p.board_j / p.seconds, kWattDigits) : jnull()},
                      {"host_w", include_host ? jround(p.host_j / p.seconds, kWattDigits) : jnull()}}));
  }
  return jobj({{"points", points}});
}

// ---- PowerMonitor

PowerMonitor::PowerMonitor(PowerServices services, PowerMonitorOptions options)
    : services_(std::move(services)),
      options_(std::move(options)),
      meter_(options_.roots),
      log_(options_.log_dir),
      tariff_(services_.store.get<PowerTariff>()),
      account_(today_from_log(log_, unix_now_ms())) {
  engine_events_ = services_.events.on_engine_event([this](std::string_view name, std::string_view data) { on_engine_event(name, data); });
}

PowerMonitor::~PowerMonitor() { stop(); }

void PowerMonitor::start() {
  if (running_.exchange(true)) return;
  thread_ = std::thread([this] { run(); });
}

void PowerMonitor::stop() {
  bool was_running = false;
  {
    // Under the sampler's lock: it is either waiting (and woken below) or sees the flag before it waits again.
    std::lock_guard<std::mutex> g(run_mu_);
    was_running = running_.exchange(false);
  }
  if (was_running) {
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  std::optional<EnergyInterval> last;
  {
    std::lock_guard<std::mutex> g(mu_);
    last = account_.close(unix_now_ms());
  }
  if (last) append({*last});
}

void PowerMonitor::run() {
  while (running_) {
    sample_once(unix_now_ms(), std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
    std::unique_lock<std::mutex> lk(run_mu_);
    wake_.wait_for(lk, options_.period, [this] { return !running_; });
  }
}

void PowerMonitor::sample_once(int64_t now_ms, double steady_s) {
  const MeterSample s = meter_.sample(steady_s);  // file reads: outside the lock
  follow_engine_connection();
  std::vector<EnergyInterval> closed;
  {
    std::lock_guard<std::mutex> g(mu_);
    const int64_t from_ms = now_ms - std::llround(s.seconds * kMsPerSecond);
    const SamplePricing pricing{.price_per_kwh = tariff_.price_at(from_ms), .host_estimate_w = tariff_.host_estimate_w};
    closed = account_.add_sample(now_ms, s, pricing);
    hour_.add(now_ms, s, s.host_joules.value_or(pricing.host_estimate_w * s.seconds));
    last_sample_ = s;
  }
  append(closed);
  const Snapshot snap = snapshot();
  const json::Value today = today_of(snap, now_ms);
  update_alerts(s, today, snap.tariff);
  services_.events.publish("power", power_now_json(today, snap.tariff));
}

void PowerMonitor::on_engine_event(std::string_view name, std::string_view data) {
  if (name != "tick" && name != "request") return;
  json::Value v;
  if (!json::parse(data, v)) return;
  if (name == "tick") {
    if (const std::optional<PhaseArray> loop = loop_seconds_of(v)) {
      std::lock_guard<std::mutex> g(mu_);
      account_.add_loop_seconds(*loop);
    }
  } else if (const std::optional<FinishedRequest> r = FinishedRequest::from_json(v)) {
    std::lock_guard<std::mutex> g(mu_);
    account_.add_request(*r);
  }
}

void PowerMonitor::follow_engine_connection() {
  const bool connected = services_.engine_connected && services_.engine_connected();
  const bool just_connected = connected && !was_connected_;
  was_connected_ = connected;
  if (!just_connected) return;
  read_served_cards();
  catch_up_requests();
}

void PowerMonitor::read_served_cards() {
  const EngineReply r = services_.engine.get("/xenithium/v1/status");
  const json::Value body = r.json();
  std::optional<ServedCards> cards = r.reachable && r.status == status::kOk ? ServedCards::from_status(body) : std::nullopt;
  std::lock_guard<std::mutex> g(mu_);
  account_.set_served_cards(std::move(cards));
}

void PowerMonitor::catch_up_requests() {
  // What the engine finished while nobody listened (the console started later, or the server restarted).
  int64_t since_ms = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    since_ms = std::max(account_.day().start_ms - 1, account_.today().last_request_ms());
  }
  const EngineReply r =
      services_.engine.get("/xenithium/v1/requests?since_ms=" + std::to_string(since_ms) + "&limit=" + std::to_string(kCatchUpRequests));
  const json::Value body = r.json();
  const json::Value *list = r.reachable && r.status == status::kOk && body.is_object() ? body.get_array("requests") : nullptr;
  if (!list) return;
  std::lock_guard<std::mutex> g(mu_);
  for (const json::Value &rec : list->arr)
    if (const std::optional<FinishedRequest> f = FinishedRequest::from_json(rec)) account_.add_request(*f);
}

void PowerMonitor::append(const std::vector<EnergyInterval> &closed) {
  for (const EnergyInterval &iv : closed) {
    try {
      log_.append(iv);
      log_failing_ = false;
    } catch (const std::runtime_error &e) {
      if (!log_failing_) services_.log.add(LogLevel::warn, LogSource::console, std::string("energy log: ") + e.what());
      log_failing_ = true;
    }
  }
}

void PowerMonitor::update_alerts(const MeterSample &s, const json::Value &today, const PowerTariff &tariff) {
  const CounterWatch::Change change = counters_.update(s);
  for (const ConsoleAlert &a : change.raise) services_.alerts.raise(a);
  for (const std::string &id : change.clear) services_.alerts.clear(id);
  const std::optional<ConsoleAlert> budget = budget_alert(tariff, number_at(today, "energy_cost_projected"), number_at(today, "energy_cost").value_or(0));
  if (budget && !budget_raised_) services_.alerts.raise(*budget);
  if (!budget && budget_raised_) services_.alerts.clear(std::string(kBudgetAlertId));
  budget_raised_ = budget.has_value();
}

PowerMonitor::Snapshot PowerMonitor::snapshot() const {
  std::lock_guard<std::mutex> g(mu_);
  return Snapshot{.ledger = account_.today(), .tariff = tariff_, .last = last_sample_};
}

WeekdayProfile PowerMonitor::profile_for(const LocalDay &day) const {
  {
    std::lock_guard<std::mutex> g(cache_mu_);
    if (profile_ && profile_->first == day.date) return profile_->second;
  }
  std::vector<DayLedger> same_weekdays;
  for (int week = 1; week <= kWeeksProfiled; ++week)
    if (const std::optional<LocalDay> d = local_day_named(add_days(day.date, -kDaysPerWeek * week)))
      if (std::optional<DayLedger> l = log_.read_day(*d)) same_weekdays.push_back(std::move(*l));
  WeekdayProfile p = weekday_profile(same_weekdays);
  std::lock_guard<std::mutex> g(cache_mu_);
  profile_ = std::make_pair(day.date, p);
  return p;
}

std::optional<DayLedger> PowerMonitor::past_day(const LocalDay &day) const {
  std::error_code ec;
  const uintmax_t size = fs::file_size(log_.path_of(day.date), ec);
  if (ec) return std::nullopt;
  {
    std::lock_guard<std::mutex> g(cache_mu_);
    if (const auto it = past_days_.find(day.date); it != past_days_.end() && it->second.first == size) return it->second.second;
  }
  std::optional<DayLedger> l = log_.read_day(day);
  if (l) {
    std::lock_guard<std::mutex> g(cache_mu_);
    past_days_.insert_or_assign(day.date, std::make_pair(size, *l));
  }
  return l;
}

json::Value PowerMonitor::today_of(const Snapshot &s, int64_t now_ms) const {
  const Projection projection = project_rest_of_day(s.ledger, profile_for(s.ledger.day()), s.tariff, now_ms);
  return today_json({.ledger = s.ledger, .tariff = s.tariff, .now_ms = now_ms, .last_sample = s.last ? &*s.last : nullptr, .projection = projection});
}

json::Value PowerMonitor::today() const { return today_of(snapshot(), unix_now_ms()); }

json::Value PowerMonitor::now_event() const {
  const Snapshot s = snapshot();
  return power_now_json(today_of(s, unix_now_ms()), s.tariff);
}

json::Value PowerMonitor::hour() const {
  std::lock_guard<std::mutex> g(mu_);
  return hour_.to_json(tariff_.include_host);
}

json::Value PowerMonitor::days(const std::optional<std::string> &from, const std::optional<std::string> &to) const {
  const Snapshot s = snapshot();
  const int64_t now_ms = unix_now_ms();
  const std::string &today = s.ledger.day().date;
  const std::vector<std::string> dates = log_.dates();
  std::optional<std::string> first = dates.empty() ? std::nullopt : std::optional<std::string>(dates.front());
  if (has_figures(s.ledger) && (!first || today < *first)) first = today;
  const std::string lo = from ? day_named_or_refuse(*from, "from").date : first.value_or(today);
  const std::string hi = to ? day_named_or_refuse(*to, "to").date : today;
  json::Value list = jarr();
  for (const std::string &date : dates) {
    if (date < lo || date > hi || date >= today) continue;
    if (const std::optional<DayLedger> l = past_day(*local_day_named(date)))
      list.push(day_entry_json(*l, figures_of(*l, s.tariff), measured_all(*l, l->day().end_ms)));
  }
  if (today >= lo && today <= hi && has_figures(s.ledger)) list.push(day_entry_json(s.ledger, figures_of(s.ledger, s.tariff), measured_all(s.ledger, now_ms)));
  return jobj({{"today", jstr(today)},
               {"first_date", jstr_or_null(first)},
               {"currency", jstr(s.tariff.currency)},
               {"method", jstr(name_of(s.tariff.method_in_use()))},
               {"days", list}});
}

std::optional<json::Value> PowerMonitor::day(const std::string &date) const {
  const LocalDay day = day_named_or_refuse(date, "The date");
  const Snapshot s = snapshot();
  if (day.date == s.ledger.day().date) {
    if (!has_figures(s.ledger)) return std::nullopt;
    const int64_t now_ms = unix_now_ms();
    return today_as_day_json(today_of(s, now_ms), s.ledger, measured_all(s.ledger, now_ms));
  }
  const std::optional<DayLedger> l = past_day(day);
  if (!l) return std::nullopt;
  return day_detail_json(*l, s.tariff, measured_all(*l, l->day().end_ms));
}

PowerTariff PowerMonitor::tariff() const {
  std::lock_guard<std::mutex> g(mu_);
  return tariff_;
}

PowerTariff PowerMonitor::set_tariff(const json::Value &body) {
  PowerTariff t;
  {
    std::lock_guard<std::mutex> g(mu_);
    t = tariff_from_request(body, tariff_);
    services_.store.put(t);
    tariff_ = t;
  }
  services_.events.publish("power", now_event());
  return t;
}

std::map<std::string, int64_t> PowerMonitor::earlier_last_requests(const std::vector<std::string> &names, const std::string &today) const {
  std::vector<std::string> unknown;
  std::map<std::string, int64_t> out;
  {
    std::lock_guard<std::mutex> g(cache_mu_);
    if (earlier_last_date_ != today) {
      earlier_last_.clear();
      earlier_last_date_ = today;
    }
    for (const std::string &n : names) {
      if (const auto it = earlier_last_.find(n); it == earlier_last_.end()) unknown.push_back(n);
      else if (it->second) out[n] = *it->second;
    }
  }
  if (unknown.empty()) return out;
  const std::map<std::string, int64_t> found = log_.last_requests(unknown, today);
  std::lock_guard<std::mutex> g(cache_mu_);
  for (const std::string &n : unknown) {
    const auto it = found.find(n);
    earlier_last_[n] = it == found.end() ? std::nullopt : std::optional<int64_t>(it->second);
    if (it != found.end()) out[n] = it->second;
  }
  return out;
}

std::map<std::string, ClientUsage> PowerMonitor::client_usage(const std::vector<std::string> &names) const {
  const Snapshot s = snapshot();
  const DayFigures f = figures_of(s.ledger, s.tariff);
  const std::optional<TokenPrices> list = f.method == CostMethod::tokens ? s.tariff.list_prices() : std::nullopt;
  const std::map<std::string, int64_t> earlier = earlier_last_requests(names, s.ledger.day().date);
  std::map<std::string, ClientUsage> out;
  for (const std::string &n : names) {
    ClientUsage &u = out[n];
    if (const auto e = earlier.find(n); e != earlier.end()) u.last_request_ms = e->second;
    const auto it = s.ledger.clients().find(n);
    if (it == s.ledger.clients().end()) continue;
    u.requests_today = it->second.requests;
    u.cost_today = token_cost_of(it->second, list ? *list : f.prices_per_1m).total;
    u.last_request_ms = it->second.last_request_ms;
  }
  return out;
}

}  // namespace xenithium::launch::web
