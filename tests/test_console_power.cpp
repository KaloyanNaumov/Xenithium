// Host-only gate for the web console's power and cost module (tools/launch/web): the counters' advance (wraparound,
// restart), the meter on a fake hwmon / RAPL tree (unreadable RAPL, no cards), the split of energy by the engine's loop
// phases, the quarter-hour intervals, the day rollover, the energy log round trip, the tariff (off-peak, cost, the
// token prices, the refusals), the projection, the budget alert, local days across clock changes, the monitor driven
// by hand, and the routes through the console.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "api_error.hpp"
#include "clock.hpp"
#include "console.hpp"
#include "energy_account.hpp"
#include "energy_log.hpp"
#include "energy_meter.hpp"
#include "http_server.hpp"
#include "json_out.hpp"
#include "local_day.hpp"
#include "power_alerts.hpp"
#include "power_monitor.hpp"
#include "power_report.hpp"
#include "tariff.hpp"
#include "upstream.hpp"

using namespace xenithium;
using namespace xenithium::launch;
using namespace xenithium::launch::web;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

fs::path scratch_dir(const std::string &name) {
  const fs::path p = fs::temp_directory_path() / ("xenithium-test-console-power-" + std::to_string(getpid())) / name;
  fs::create_directories(p);
  return p;
}

void write_file(const fs::path &p, const std::string &text) {
  fs::create_directories(p.parent_path());
  std::ofstream(p) << text;
}

// Unix ms of a local wall-clock time (the tests run in UTC unless they set another zone).
int64_t local_ms(int year, int month, int day, int hour, int minute, int second = 0) {
  std::tm tm{};
  tm.tm_year = year - 1900;
  tm.tm_mon = month - 1;
  tm.tm_mday = day;
  tm.tm_hour = hour;
  tm.tm_min = minute;
  tm.tm_sec = second;
  tm.tm_isdst = -1;
  return static_cast<int64_t>(std::mktime(&tm)) * 1000;
}

void use_zone(const char *tz) {
  setenv("TZ", tz, 1);
  tzset();
}

// ---- a fake sysfs: xe cards with hwmon, and RAPL zones

struct FakeSysfs {
  fs::path root;
  fs::path drm() const { return root / "drm"; }
  fs::path powercap() const { return root / "powercap"; }
  fs::path hwmon(int card) const { return drm() / ("card" + std::to_string(card)) / "device/hwmon" / ("hwmon" + std::to_string(card)); }

  void add_card(int card, uint64_t energy_uj) const {
    const fs::path h = hwmon(card);
    write_file(h / "name", "xe\n");
    write_file(h / "energy1_label", "card\n");
    write_file(h / "energy2_label", "pkg\n");
    write_file(h / "energy2_input", "1\n");
    write_file(h / "power1_cap", "220000000\n");
    write_file(h / "temp2_label", "pkg\n");
    write_file(h / "temp2_input", "61000\n");
    set_card(card, energy_uj);
  }
  void set_card(int card, uint64_t energy_uj) const { write_file(hwmon(card) / "energy1_input", std::to_string(energy_uj) + "\n"); }
  // A card whose device is linked to its PCI address, as the kernel links drm/cardN/device.
  void add_card_at(int card, const std::string &pci, uint64_t energy_uj) const {
    const fs::path device = root / "pci" / pci;
    const fs::path card_dir = drm() / ("card" + std::to_string(card));
    fs::create_directories(device);
    fs::create_directories(card_dir);
    fs::create_directory_symlink(device, card_dir / "device");
    add_card(card, energy_uj);
  }
  void add_package(uint64_t energy_uj, uint64_t range_uj) const {
    write_file(powercap() / "intel-rapl:0/name", "package-0\n");
    write_file(powercap() / "intel-rapl:0/max_energy_range_uj", std::to_string(range_uj) + "\n");
    write_file(powercap() / "intel-rapl:0:0/name", "core\n");  // a subzone: inside the package's count
    write_file(powercap() / "intel-rapl:0:0/energy_uj", "999999999\n");
    set_package(energy_uj);
  }
  void set_package(uint64_t energy_uj) const { write_file(powercap() / "intel-rapl:0/energy_uj", std::to_string(energy_uj) + "\n"); }
  EnergyRoots roots() const { return {.drm = drm().string(), .powercap = powercap().string()}; }
};

constexpr uint64_t kUjPerJ = 1'000'000;

// The fake cards' PCI addresses: card i at bus 3 + i, as a four-card machine numbers them.
std::string pci_of(size_t card) { return "0000:0" + std::to_string(3 + card) + ":00.0"; }

json::Value parsed(std::string_view text) {
  json::Value v;
  return json::parse(text, v) ? v : json::Value{};
}

// ---- the tests

void test_counter_advance() {
  expect(counter_advance_uj(100, 350) == 250, "counter: a reading above the last one advanced by the difference");
  expect(counter_advance_uj(5'000, 1'200) == 1'200, "counter: hwmon reading lower (no range) started again from zero");
  expect(counter_advance_uj(262'143'000'000, 500, 262'143'328'850) == 328'850 + 500, "counter: RAPL reading lower wrapped once at its range");
  expect(counter_advance_uj(7, 7) == 0, "counter: no movement is 0");
}

void test_meter() {
  const FakeSysfs fake{.root = scratch_dir("meter")};
  fake.add_card(0, 1'000 * kUjPerJ);
  fake.add_card(1, 2'000 * kUjPerJ);
  fake.add_package(10 * kUjPerJ, 262'143'328'850);
  EnergyMeter meter(fake.roots());
  const MeterSample first = meter.sample(100.0);
  expect(first.seconds == 0 && first.cards.size() == 2 && !first.board_joules() && first.cards[0].counter_ok && !first.host_joules,
         "meter: the first reading has counters but no energy yet");
  expect(first.cards[0].cap_w && near(*first.cards[0].cap_w, 220) && first.cards[0].temp_c && near(*first.cards[0].temp_c, 61),
         "meter: power cap and temperature read from hwmon (read only)");

  fake.set_card(0, 1'100 * kUjPerJ);
  fake.set_card(1, 2'050 * kUjPerJ);
  fake.set_package(40 * kUjPerJ);
  const MeterSample s = meter.sample(102.0);
  expect(near(s.seconds, 2) && near(*s.board_joules(), 150) && near(*s.boards_w(), 75) && near(*s.cards[0].watts, 50),
         "meter: board energy is the counters' difference (100 J + 50 J over 2 s = 75 W)");
  expect(s.host_joules && near(*s.host_joules, 30) && !s.host_reason, "meter: RAPL package energy read (subzones not counted twice)");

  fake.set_card(0, 30 * kUjPerJ);  // a driver reload: the counter starts again
  fake.set_package(5 * kUjPerJ);  // wrapped at its range
  const MeterSample wrapped = meter.sample(103.0);
  expect(near(*wrapped.cards[0].joules, 30) && near(*wrapped.cards[1].joules, 0), "meter: a card counter that went backwards counts from zero");
  expect(near(*wrapped.host_joules, (262'143'328'850 - 40 * kUjPerJ + 5 * kUjPerJ) / 1e6), "meter: RAPL wraparound adds the range");

  if (geteuid() != 0) {
    chmod((fake.powercap() / "intel-rapl:0/energy_uj").c_str(), 0);
    const MeterSample locked = meter.sample(104.0);
    expect(!locked.host_joules && locked.host_reason && locked.host_reason->find("root only") != std::string::npos,
           "meter: RAPL readable by root only gives no host figure, with the reason");
    chmod((fake.powercap() / "intel-rapl:0/energy_uj").c_str(), 0644);
  }

  const FakeSysfs empty{.root = scratch_dir("meter-empty")};
  EnergyMeter none(empty.roots());
  (void)none.sample(1.0);
  const MeterSample n = none.sample(2.0);
  expect(n.cards.empty() && !n.board_joules() && !n.boards_w() && n.boards_reason && n.host_reason, "meter: no cards and no RAPL: no figures, both reasons");
}

MeterSample sample_of(double seconds, std::vector<double> card_joules, std::optional<double> host_joules = std::nullopt) {
  MeterSample s;
  s.seconds = seconds;
  for (size_t i = 0; i < card_joules.size(); ++i)
    s.cards.push_back(CardSample{.drm_card = static_cast<int>(i), .pci = pci_of(i), .joules = card_joules[i], .watts = card_joules[i] / seconds, .cap_w = std::nullopt, .temp_c = std::nullopt, .counter_ok = true});
  s.host_joules = host_joules;
  return s;
}

void test_split_and_quarters() {
  const int64_t t0 = local_ms(2026, 11, 24, 0, 14, 58);
  EnergyAccount acc(DayLedger(local_day_of(t0)));
  const SamplePricing price{.price_per_kwh = 0.15, .host_estimate_w = 120};
  acc.add_loop_seconds({0.25, 0.0, 0.5, 0.25});
  std::vector<EnergyInterval> closed = acc.add_sample(t0 + 1000, sample_of(1, {60, 40}), price);
  expect(closed.empty(), "split: the first sample opens an interval");
  DayLedger today = acc.today();
  const EnergyTotals &q0 = today.quarters()[0];
  expect(near(q0.board_j[0], 25) && near(q0.board_j[1], 0) && near(q0.board_j[2], 50) && near(q0.board_j[3], 25),
         "split: 100 J of boards split by loop_s 0.25 / 0 / 0.5 / 0.25");
  expect(near(q0.host_j[0], 30) && near(q0.host_j[2], 60) && near(sum_of(q0.host_j), 120), "split: the host estimate (120 W x 1 s) split the same way");
  expect(today.card_j().size() == 2 && near(*today.card_j()[0], 60) && near(*today.card_j()[1], 40), "split: each card's energy kept");

  // No tick since: the next two seconds are all idle, and they start the next quarter hour (00:15:00).
  closed = acc.add_sample(t0 + 4000, sample_of(2, {200, 0}, 50.0), price);
  expect(closed.size() == 1 && closed[0].start_ms == t0 && near(sum_of(closed[0].board_j), 100), "quarters: crossing 00:15 closes the first quarter's interval");
  today = acc.today();
  const EnergyTotals &q1 = today.quarters()[1];
  expect(near(q1.board_j[3], 200) && near(sum_of(q1.board_j), 200) && near(q1.host_j[3], 50), "quarters: no engine ticks = idle; RAPL energy used when read");
  expect(near(today.total().measured_s, 3) && today.host_source() == HostSource::rapl, "quarters: the day's measured seconds and host source");

  // An interval stays open kCloseAfterMs at most.
  int64_t t = t0 + 4000;
  size_t closes = 0;
  for (int i = 0; i < 400; ++i) {
    t += 1000;
    closes += acc.add_sample(t, sample_of(1, {1, 1}, 1.0), price).size();
  }
  expect(closes == 1, "quarters: an interval is closed after five minutes open (a crash loses no more)");

  const MeterSample gap = sample_of(EnergyAccount::kMaxSampleGapS + 5, {9999, 9999});
  const double before = sum_of(acc.today().total().board_j);
  (void)acc.add_sample(t + 40'000, gap, price);
  expect(near(sum_of(acc.today().total().board_j), before), "quarters: a sample across a long gap (a suspended machine) is not counted");
}

void test_served_cards() {
  const json::Value status = parsed(R"({"cards":[{"index":0,"pci":"0000:03:00.0"},{"index":2,"pci":null}]})");
  const std::optional<ServedCards> served = ServedCards::from_status(status);
  const MeterSample s = sample_of(1, {1, 1, 1, 1});
  expect(served && served->serves(s.cards[0], 0) && !served->serves(s.cards[1], 1) && served->serves(s.cards[2], 2) && !served->serves(s.cards[3], 3),
         "served cards: named by PCI address, or by index where the engine read none");
  expect(!ServedCards::from_status(parsed(R"({"state":"serving"})")) && ServedCards::from_status(parsed(R"({"cards":[]})")),
         "served cards: a status without a cards list says nothing; an empty list is no card");

  const int64_t t0 = local_ms(2026, 11, 24, 10, 0, 0);
  EnergyAccount acc(DayLedger(local_day_of(t0)));
  const SamplePricing price{.price_per_kwh = 0.15, .host_estimate_w = 120};
  acc.set_served_cards(ServedCards{.pci = {pci_of(0)}, .positions = {}});
  acc.add_loop_seconds({0.25, 0.0, 0.5, 0.25});
  (void)acc.add_sample(t0 + 1000, sample_of(1, {60, 40}), price);
  const DayLedger first = acc.today();
  const EnergyTotals &q = first.quarters()[40];
  expect(near(q.board_j[0], 15) && near(q.board_j[2], 30) && near(q.board_j[3], 15 + 40), "split: only the server's card follows loop_s; the other card's 40 J is idle");
  expect(near(q.host_j[0], 30) && near(q.host_j[2], 60) && near(*first.card_j()[1], 40), "split: the host and each card's own figure as before");
  acc.set_served_cards(std::nullopt);
  acc.add_loop_seconds({0, 0, 1, 0});
  (void)acc.add_sample(t0 + 2000, sample_of(1, {10, 10}), price);
  expect(near(acc.today().quarters()[40].board_j[2], 30 + 20), "split: with the cards not known, every card follows loop_s");
}

void test_day_rollover_and_requests() {
  const int64_t t0 = local_ms(2026, 11, 24, 23, 59, 58);
  EnergyAccount acc(DayLedger(local_day_of(t0)));
  const SamplePricing price{.price_per_kwh = 0.2, .host_estimate_w = 0};
  const FinishedRequest r{.id = "chatcmpl-1", .client = "agent-runner", .finished_at_ms = t0, .prompt_tokens = 1000, .cached_tokens = 600, .completion_tokens = 50};
  expect(acc.add_request(r) && !acc.add_request(r), "requests: one id counts once");
  expect(!acc.add_request({.id = "old", .client = "x", .finished_at_ms = t0 - 86'400'000, .prompt_tokens = 1, .cached_tokens = 0, .completion_tokens = 1}),
         "requests: one finished before today is not counted");
  (void)acc.add_sample(t0 + 1000, sample_of(1, {10}), price);
  const DayLedger before = acc.today();
  const auto c = before.clients().find("agent-runner");
  expect(c != before.clients().end() && c->second.requests == 1 && c->second.prompt_read == 400 && c->second.prompt_cached == 600 && c->second.output == 50,
         "requests: tokens by client (read = prompt - cached)");
  const std::vector<EnergyInterval> closed = acc.add_sample(t0 + 4000, sample_of(2, {20}), price);  // from 00:00:00 the next day
  expect(closed.size() == 1 && local_day_of(closed[0].start_ms).date == "2026-11-24" && closed[0].clients.size() == 1,
         "rollover: the old day's interval closes into the old day");
  const DayLedger after = acc.today();
  expect(after.day().date == "2026-11-25" && near(sum_of(after.total().board_j), 20) && after.clients().empty(), "rollover: the new day starts empty but for its own energy");
}

void test_log_round_trip() {
  const fs::path dir = scratch_dir("log");
  const EnergyLog log(dir.string());
  const int64_t t0 = local_ms(2026, 11, 20, 10, 0);
  EnergyInterval a{.start_ms = t0, .end_ms = t0 + 60'000, .measured_s = 60, .board_j = {100, 10, 200, 50}, .host_j = {6, 1, 12, 3},
                   .host_source = HostSource::estimate, .card_j = {150.0, std::nullopt}, .price_per_kwh = 0.15, .clients = {}};
  a.clients["docs-qa"] = {.requests = 2, .prompt_read = 30, .prompt_cached = 70, .output = 9, .last_request_ms = t0 + 5};
  EnergyInterval b = a;
  b.start_ms = t0 + 3'600'000;
  b.end_ms = b.start_ms + 1000;
  b.price_per_kwh = 0.3;
  log.append(a);
  log.append(b);
  std::ofstream(log.path_of("2026-11-20"), std::ios::app) << "{\"start_ms\": 1";  // a line a crash cut short
  const std::optional<DayLedger> torn = log.read_day(local_day_of(t0));
  expect(torn && near(sum_of(torn->total().board_j), 720), "log: a line cut short is skipped");
  EnergyInterval c = b;
  c.start_ms = b.start_ms + 60'000;
  log.append(c);  // after the cut line: on a line of its own
  const std::optional<DayLedger> d = log.read_day(local_day_of(t0));
  expect(d && near(sum_of(d->total().board_j), 1080) && d->requests() == 6 && d->clients().at("docs-qa").last_request_ms == t0 + 5,
         "log: a day's lines summed; the next append after a cut line still reads");
  expect(d && near(sum_of(d->total().board_cost), 360 / 3.6e6 * 0.15 + 720 / 3.6e6 * 0.3), "log: each interval keeps the price of its own time");
  expect(d && d->quarters()[40].measured_s == 60 && d->quarters()[44].measured_s == 120, "log: intervals land in their quarter hours (10:00 = 40, 11:00 = 44)");
  expect(log.dates() == std::vector<std::string>{"2026-11-20"} && !log.read_day(local_day_of(t0 + 86'400'000)), "log: the dates it has; a day without a file is missing");
  const std::map<std::string, int64_t> last = log.last_requests({"docs-qa", "nobody"}, "2026-11-21");
  expect(last.size() == 1 && last.at("docs-qa") == t0 + 5, "log: the newest request of a client from earlier days");
}

PowerTariff tariff_with(double price) {
  PowerTariff t;
  t.price_per_kwh = price;
  return t;
}

void test_tariff_and_cost() {
  PowerTariff t = tariff_with(0.15);
  t.off_peak = {.enabled = true, .price_per_kwh = 0.09, .from_minutes = 23 * 60, .to_minutes = 7 * 60};
  expect(near(t.price_at(local_ms(2026, 11, 24, 23, 30)), 0.09) && near(t.price_at(local_ms(2026, 11, 24, 6, 59)), 0.09) && near(t.price_at(local_ms(2026, 11, 24, 12, 0)), 0.15),
         "tariff: the off-peak price inside its window across midnight");

  const LocalDay day = local_day_of(local_ms(2026, 11, 24, 12, 0));
  DayLedger d(day);
  EnergyInterval iv{.start_ms = day.start_ms + 3'600'000, .end_ms = day.start_ms + 3'660'000, .measured_s = 60,
                    .board_j = {0.4 * 3.6e6, 0.1 * 3.6e6, 1.0 * 3.6e6, 0.5 * 3.6e6}, .host_j = {0, 0, 0, 0.5 * 3.6e6},
                    .host_source = HostSource::estimate, .card_j = {}, .price_per_kwh = 0.15, .clients = {}};
  iv.clients["a"] = {.requests = 3, .prompt_read = 1'000'000, .prompt_cached = 2'000'000, .output = 500'000, .last_request_ms = 1};
  d.add(iv);
  const DayFigures f = figures_of(d, t);
  expect(near(f.energy_kwh, 2.5) && near(f.energy_cost, 2.5 * 0.15) && near(f.idle_cost, 1.0 * 0.15), "cost: energy x the price of its time; idle includes the host's idle share");
  expect(near(*f.prices_per_1m.prompt_read, 0.4 * 0.15) && near(*f.prices_per_1m.prompt_cached, 0.1 * 0.15 / 2) && near(*f.prices_per_1m.output, 1.0 * 0.15 / 0.5),
         "cost: electricity per 1M tokens = each phase's cost over its tokens");
  expect(f.method == CostMethod::energy && near(f.cost, f.energy_cost) && !f.token_cost, "cost: the energy method by default");
  expect(near(f.cache_saved_cost, 2.0 * (0.06 - 0.0075)) && near(f.cache_saved_kwh, 2'000'000 * (0.4 / 1'000'000) - 0.1), "cost: what the prefix cache saved");

  PowerTariff no_host = t;
  no_host.include_host = false;
  expect(near(figures_of(d, no_host).energy_kwh, 2.0), "cost: leaving the host out takes its energy out");

  PowerTariff list = t;
  list.method = CostMethod::tokens;
  list.token_prices = {.input = 1.0, .input_cached = std::nullopt, .output = 4.0};
  const DayFigures by_tokens = figures_of(d, list);
  expect(by_tokens.method == CostMethod::tokens && by_tokens.token_cost && near(by_tokens.cost, 1.0 + 2.0 + 2.0) && near(by_tokens.energy_cost, f.energy_cost),
         "cost: the operator's token prices (no cached price = input), electricity unchanged");
  list.token_prices.output.reset();
  expect(figures_of(d, list).method == CostMethod::energy, "cost: an incomplete price list keeps the energy method");

  const PowerTariff base = tariff_with(0.2);
  const PowerTariff changed = tariff_from_request(jobj({{"price_per_kwh", jnum(0.31)}, {"currency", jstr("EUR")}}), base);
  expect(near(changed.price_per_kwh, 0.31) && changed.currency == "EUR" && near(changed.host_estimate_w, base.host_estimate_w), "tariff: a PUT changes what it names");
  const auto refused = [&base](const json::Value &body) {
    try {
      (void)tariff_from_request(body, base);
    } catch (const ApiError &e) {
      return std::string(e.what());
    }
    return std::string();
  };
  expect(refused(jobj({{"currency", jstr("GBP")}})).find("currency") != std::string::npos, "tariff: a currency the app cannot show is refused by name");
  expect(refused(jobj({{"off_peak", jobj({{"from", jstr("25:00")}})}})).find("off_peak.from") != std::string::npos, "tariff: a clock time out of range is refused by name");
  expect(refused(jobj({{"price_per_kwh", jnum(-1)}})).find("price_per_kwh") != std::string::npos, "tariff: a negative price is refused");
  const PowerTariff stored = PowerTariff::from_json(jobj({{"currency", jstr("GBP")}, {"daily_budget", jnum(3)}}));
  expect(stored.currency == "USD" && stored.daily_budget && near(*stored.daily_budget, 3), "tariff: a bad stored field keeps its default, the rest is read");
  expect(!PowerTariff{}.daily_budget && !PowerTariff{}.off_peak.enabled && PowerTariff{}.method == CostMethod::energy, "tariff: opt-in (no budget, no off-peak, energy)");
}

void test_projection_and_budget() {
  const int64_t now = local_ms(2026, 11, 24, 12, 0);
  const LocalDay day = local_day_of(now);
  DayLedger d(day);
  // 12 hours at 100 W of boards (all idle), measured the whole morning.
  EnergyInterval iv{.start_ms = day.start_ms, .end_ms = now, .measured_s = 43'200, .board_j = {0, 0, 0, 100.0 * 43'200}, .host_j = {0, 0, 0, 0},
                    .host_source = HostSource::estimate, .card_j = {}, .price_per_kwh = 0.15, .clients = {}};
  d.add(iv);
  const PowerTariff t = tariff_with(0.15);
  const Projection flat = project_rest_of_day(d, WeekdayProfile{}, t, now);
  expect(near(flat.energy_cost, 100.0 * 43'200 / 3.6e6 * 0.15, 1e-3), "projection: without earlier weeks today's average goes on to midnight");
  expect(flat.quarters[48 + 1] && near(flat.quarters[49]->board_w[3], 100, 1e-3) && !flat.quarters[10], "projection: only the quarters still to come");

  WeekdayProfile profile;
  profile.days = 1;
  profile.quarters.assign(96, QuarterWatts{.board_w = {0, 0, 0, 50}, .host_w = 0});
  for (size_t q = 48; q < 96; ++q) profile.quarters[q].board_w[3] = 150;
  const Projection scaled = project_rest_of_day(d, profile, t, now);
  expect(near(scaled.quarters[60]->board_w[3], 300, 1e-3), "projection: the weekday profile scaled by today against it (twice as busy)");

  const json::Value today = today_json({.ledger = d, .tariff = t, .now_ms = now, .last_sample = nullptr, .projection = flat});
  expect(near(*number_at(today, "energy_cost_projected"), 2 * 1.2 * 0.15, 1e-4) && today.get_array("quarters")->arr.size() == 96,
         "today: projected cost to midnight and 96 quarters");
  expect(today.get("boards_w")->is_null() && string_at(today, "boards_reason"), "today: no reading yet: boards_w null with a reason");
  const json::Value early = today_json({.ledger = d, .tariff = t, .now_ms = local_ms(2026, 11, 24, 7, 0), .last_sample = nullptr, .projection = flat});
  expect(early.get("cost_projected")->is_null() && early.get("energy_cost_projected")->is_null(), "today: no projection before 08:00");
  const json::Value now_event = power_now_json(today, t);
  expect(number_at(now_event, "energy_today_kwh") && now_event.get("daily_budget")->is_null() && now_event.get_array("cards_w"), "power event: PowerNow's fields");

  PowerTariff budget = t;
  expect(!budget_alert(budget, 5.0, 1.0), "budget: no budget, no alert");
  budget.daily_budget = 0.3;
  const std::optional<ConsoleAlert> over = budget_alert(budget, 0.36, 0.18);
  expect(over && over->id == kBudgetAlertId && over->code == "budget_over" && over->title.find("0.36 USD") != std::string::npos, "budget: projected over the budget raises it");
  expect(!budget_alert(budget, 0.25, 0.18), "budget: within it, none");
  expect(budget_alert(budget, std::nullopt, 0.31).has_value(), "budget: before 08:00, what is already spent over it counts");

  CounterWatch watch;
  MeterSample ok = sample_of(1, {5});
  expect(watch.update(ok).raise.empty(), "counter watch: a moving counter is fine");
  MeterSample still = sample_of(1, {0});
  size_t raised = 0;
  for (int i = 0; i < 61; ++i) raised += watch.update(still).raise.size();
  expect(raised == 1, "counter watch: a counter still for a minute raises one alert");
  expect(watch.update(ok).clear.size() == 1, "counter watch: it clears when the counter moves again");
}

// Central European time as a POSIX rule (Europe/Berlin's: +1, +2 from the last Sunday of March 02:00 to the last
// Sunday of October 03:00). glibc reads the rule itself, so the test needs no time zone database: the image's build
// stage has none, and a zone name it cannot find reads as UTC, where no day changes length.
constexpr const char *kCentralEuropeTz = "CET-1CEST,M3.5.0,M10.5.0/3";

void test_local_days() {
  use_zone(kCentralEuropeTz);
  const std::optional<LocalDay> spring = local_day_named("2026-03-29");
  const std::optional<LocalDay> autumn = local_day_named("2026-10-25");
  const std::optional<LocalDay> plain = local_day_named("2026-11-24");
  expect(spring && spring->quarters() == 92 && autumn && autumn->quarters() == 100 && plain && plain->quarters() == 96,
         "local day: 92, 96 or 100 quarter hours when clocks change");
  use_zone("UTC");
  expect(!local_day_named("2026-02-30") && !local_day_named("2026-1-5") && add_days("2026-03-01", -1) == "2026-02-28", "local day: real dates only; days added");
  expect(minutes_of_clock("07:30") == 450 && !minutes_of_clock("24:00") && clock_of_minutes(450) == "07:30", "local day: HH:MM both ways");
}

void test_monitor(const fs::path &dir) {
  const FakeSysfs fake{.root = dir / "sys"};
  fake.add_card(0, 1'000 * kUjPerJ);
  EventHub hub;
  ConsoleStore store((dir / "console.json").string());
  ConsoleAlerts alerts(hub);
  LogBook log(hub, (dir / "logs").string());
  EngineClient engine([] { return std::string(); });
  PowerTariff t;
  t.daily_budget = 0.000001;  // any energy is over it
  store.put(t);
  const std::shared_ptr<Subscriber> sub = hub.subscribe();
  {
    PowerMonitor m({.store = store, .events = hub, .alerts = alerts, .engine = engine, .log = log, .engine_connected = {}},
                   {.roots = fake.roots(), .log_dir = (dir / "energy").string(), .period = std::chrono::milliseconds(1000)});
    const int64_t t0 = unix_now_ms();
    m.sample_once(t0, 1000.0);
    fake.set_card(0, 1'200 * kUjPerJ);
    m.sample_once(t0 + 1000, 1001.0);
    const json::Value today = m.today();
    const json::Value *cards = today.get_array("cards");
    expect(cards && cards->arr.size() == 1 && bool_at(cards->arr[0], "counter_ok") == true && number_at(today, "energy_kwh").value_or(0) > 0,
           "monitor: today's body from the fake card's counter");
    expect(string_at(today, "host_source") == "estimate" && string_at(today, "host_reason"), "monitor: no RAPL here: the host estimate, with the reason");
    const std::vector<ConsoleAlert> active = alerts.active();
    expect(std::ranges::any_of(active, [](const ConsoleAlert &a) { return a.id == kBudgetAlertId; }), "monitor: the budget alert raised");
    bool power_event = false;
    for (const std::string &f : sub->take(std::chrono::milliseconds(100))) power_event = power_event || f.starts_with("event: power");
    expect(power_event, "monitor: the power event published");
    expect(m.hour().get_array("points") && !m.hour().get_array("points")->arr.empty(), "monitor: the hour has points");
    const json::Value days = m.days(std::nullopt, std::nullopt);
    expect(days.get_array("days") && days.get_array("days")->arr.size() == 1 && string_at(days, "today") == string_at(days, "first_date"),
           "monitor: the calendar lists today");
    expect(!m.day("2001-01-01") && m.day(*string_at(days, "today")), "monitor: a day without figures is missing; today is a day");
    bool bad_date = false;
    try {
      (void)m.day("yesterday");
    } catch (const ApiError &e) {
      bad_date = e.http_status() == status::kBadRequest;
    }
    expect(bad_date, "monitor: a date not in YYYY-MM-DD form is refused");
    m.stop();
  }
  const EnergyLog energy((dir / "energy").string());
  expect(!energy.dates().empty() && energy.read_day(*local_day_named(energy.dates().back())), "monitor: stopping writes the open interval to the energy log");
}

// The monitor learns the server's cards from its status when the engine connects: a stub engine on card 0 of two.
void test_monitor_served_cards(const fs::path &dir) {
  const FakeSysfs fake{.root = dir / "sys"};
  fake.add_card_at(0, pci_of(0), 1'000 * kUjPerJ);
  fake.add_card_at(1, pci_of(1), 1'000 * kUjPerJ);
  const std::string status_body = R"({"schema":"xenithium.status/1","cards":[{"index":0,"name":"Intel Arc Pro B70","pci":")" + pci_of(0) + R"(","vram_gib":32}]})";
  HttpServer engine_stub([&status_body](const http::Request &q, const Peer &, Response &r) {
    if (q.path == "/xenithium/v1/status") r.send(status::kOk, "application/json", status_body);
    else if (q.path == "/xenithium/v1/requests") r.send(status::kOk, "application/json", R"({"schema":"xenithium.requests/1","requests":[]})");
    else r.send(status::kNotFound, "application/json", "{}");
  });
  engine_stub.start("127.0.0.1", 0);
  EventHub hub;
  ConsoleStore store((dir / "console.json").string());
  ConsoleAlerts alerts(hub);
  LogBook log(hub, (dir / "logs").string());
  EngineClient engine([] { return std::string(); });
  engine.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine_stub.port(), .pid = 1});
  {
    PowerMonitor m({.store = store, .events = hub, .alerts = alerts, .engine = engine, .log = log, .engine_connected = [] { return true; }},
                   {.roots = fake.roots(), .log_dir = (dir / "energy").string(), .period = std::chrono::milliseconds(1000)});
    const int64_t t0 = unix_now_ms();
    m.sample_once(t0, 1000.0);
    hub.publish_engine("tick", R"({"loop_s":{"prefill":0,"restore":0,"decode":0.5,"idle":0}})");
    // 3,600 J on the server's card and 1,800 J on the other: 0.001 and 0.0005 kWh, within the answer's digits.
    fake.set_card(0, (1'000 + 3'600) * kUjPerJ);
    fake.set_card(1, (1'000 + 1'800) * kUjPerJ);
    m.sample_once(t0 + 1000, 1001.0);
    const json::Value today = m.today();
    const json::Value *split = today.get_object("energy_split_kwh");
    expect(split && near(number_at(*split, "decode").value_or(0), 0.001) && near(number_at(*split, "idle").value_or(0), 0.0005) &&
               near(number_at(*split, "prefill").value_or(1), 0),
           "monitor: the decode share holds the server's card only; the other card's energy is idle");
    m.stop();
  }
  engine_stub.stop();
}

// ---- the routes through the console

int free_port() {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
  socklen_t n = sizeof a;
  getsockname(fd, reinterpret_cast<sockaddr *>(&a), &n);
  close(fd);
  return ntohs(a.sin_port);
}

struct Reply {
  int status = 0;
  json::Value body{};
};

Reply fetch(int port, std::string method, std::string target, std::string body = {}) {
  std::vector<std::pair<std::string, std::string>> headers;
  if (method != "GET") headers.emplace_back("X-Xenithium-Console", "1");
  UpstreamCall call;
  Reply r;
  if (!call.open("127.0.0.1", port, {.method = method, .target = target, .headers = headers, .body = body}, std::chrono::seconds(2))) return r;
  if (!call.read_head(std::chrono::seconds(10))) return r;
  r.status = call.status();
  std::string text;
  call.read_all(text, std::chrono::seconds(10));
  json::parse(text, r.body);
  return r;
}

void test_routes(const fs::path &dir) {
  ConsoleOptions o;
  o.paths = {.root = (dir / "root").string(),
             .models_dir = (dir / "models").string(),
             .model_envs_dir = (dir / "envs").string(),
             .state_dir = (dir / "root/build/launch").string(),
             .console_dir = (dir / "envs/console").string()};
  o.bind = Bind{.host = "127.0.0.1", .port = 0, .loopback = true};
  fs::create_directories(o.paths.state_dir);
  fs::create_directories(o.paths.models_dir);
  Console c(std::move(o));
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
  const int port = free_port();
  http.start("127.0.0.1", port);

  const Reply tariff = fetch(port, "GET", "/api/power/tariff");
  expect(tariff.status == 200 && string_at(tariff.body, "currency") == "USD" && tariff.body.get("daily_budget")->is_null(), "routes: GET tariff (opt-in defaults)");
  const Reply bad = fetch(port, "PUT", "/api/power/tariff", R"({"currency":"XYZ"})");
  expect(bad.status == 400, "routes: PUT tariff refuses a bad field with 400");
  const Reply put = fetch(port, "PUT", "/api/power/tariff", R"({"price_per_kwh":0.25,"daily_budget":3})");
  expect(put.status == 200 && near(*number_at(put.body, "price_per_kwh"), 0.25) && near(*number_at(fetch(port, "GET", "/api/power/tariff").body, "daily_budget"), 3),
         "routes: PUT tariff kept in console.json");
  const Reply today = fetch(port, "GET", "/api/power/today");
  expect(today.status == 200 && today.body.get_array("quarters") && today.body.get_array("clients") && string_at(today.body, "currency") == "USD",
         "routes: GET today");
  expect(fetch(port, "GET", "/api/power/hour").status == 200 && fetch(port, "GET", "/api/power/days").status == 200, "routes: GET hour and days");
  expect(fetch(port, "GET", "/api/power/days/2001-01-01").status == 404 && fetch(port, "GET", "/api/power/days/someday").status == 400,
         "routes: a day without figures 404, not a date 400");
  http.stop();
}

}  // namespace

int main() {
  use_zone("UTC");
  const fs::path dir = scratch_dir("");
  test_counter_advance();
  test_meter();
  test_split_and_quarters();
  test_served_cards();
  test_day_rollover_and_requests();
  test_log_round_trip();
  test_tariff_and_cost();
  test_projection_and_budget();
  test_local_days();
  test_monitor(dir / "monitor");
  test_monitor_served_cards(dir / "monitor-served");
  test_routes(dir / "routes");

  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
