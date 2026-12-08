// Xenithium · the daily energy log, models/console/energy/<date>.jsonl: append-only, one line per interval the console
// measured (never longer than a quarter hour, at most a few minutes: a crash loses that much), so the figures survive
// restarts and the calendar reads past days from it. A line holds the interval's board energy split by the engine's
// loop phases, the host's energy split the same way, each card's energy, the price of a kWh then (a new price never
// changes a past day) and the tokens each client's finished requests used:
//   {"start_ms", "end_ms", "measured_s", "board_j": [prefill, restore, decode, idle], "host_j": [...], "host_source":
//    "rapl" | "estimate", "cards_j": [J | null per card], "price_per_kwh", "clients": {"agent-runner": {"requests",
//    "prompt_read", "prompt_cached", "output", "last_request_ms"}}}
// A day's ledger is its lines summed by quarter hour; today's is the same plus the interval still open.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "local_day.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// The engine's loop phases (event-stream tick loop_s), in its order.
enum class Phase : uint8_t { prefill, restore, decode, idle };
inline constexpr size_t kPhases = 4;
inline constexpr std::array<std::string_view, kPhases> kPhaseNames = {"prefill", "restore", "decode", "idle"};
using PhaseArray = std::array<double, kPhases>;
[[nodiscard]] double sum_of(const PhaseArray &a);

inline constexpr double kJoulesPerKwh = 3.6e6;

enum class HostSource { rapl, estimate };
[[nodiscard]] std::string_view name_of(HostSource s);

// What one client's finished requests used (the requests log: prompt tokens computed, from the prefix cache, generated).
struct ClientTokens {
  int64_t requests = 0;
  int64_t prompt_read = 0;
  int64_t prompt_cached = 0;
  int64_t output = 0;
  int64_t last_request_ms = 0;
  void add(const ClientTokens &o);
};
using ClientMap = std::map<std::string, ClientTokens>;

struct EnergyInterval {
  int64_t start_ms = 0;
  int64_t end_ms = 0;
  double measured_s = 0;  // seconds the samples covered (less than end - start across a gap)
  PhaseArray board_j{};
  PhaseArray host_j{};
  HostSource host_source = HostSource::estimate;
  std::vector<std::optional<double>> card_j{};
  double price_per_kwh = 0;
  ClientMap clients{};

  [[nodiscard]] bool empty() const { return measured_s <= 0 && clients.empty(); }
  [[nodiscard]] json::Value to_json() const;
  // nullopt for a line that is not an interval (a torn last line after a crash).
  [[nodiscard]] static std::optional<EnergyInterval> from_json(const json::Value &v);
};

// Energy and its cost in one quarter hour (or a day), by phase. Cost is energy x the price of its own time.
struct EnergyTotals {
  PhaseArray board_j{};
  PhaseArray host_j{};
  PhaseArray board_cost{};
  PhaseArray host_cost{};
  double measured_s = 0;
  void add(const EnergyInterval &iv);
  void add(const EnergyTotals &o);
};

class DayLedger {
 public:
  explicit DayLedger(LocalDay day);
  void add(const EnergyInterval &iv);

  [[nodiscard]] const LocalDay &day() const { return day_; }
  [[nodiscard]] const std::vector<EnergyTotals> &quarters() const { return quarters_; }
  [[nodiscard]] const EnergyTotals &total() const { return total_; }
  [[nodiscard]] const std::vector<std::optional<double>> &card_j() const { return card_j_; }
  [[nodiscard]] const ClientMap &clients() const { return clients_; }
  [[nodiscard]] std::optional<HostSource> host_source() const { return host_source_; }  // of the newest interval
  [[nodiscard]] int64_t requests() const;
  [[nodiscard]] int64_t last_request_ms() const;

 private:
  LocalDay day_;
  std::vector<EnergyTotals> quarters_;
  EnergyTotals total_{};
  std::vector<std::optional<double>> card_j_{};
  ClientMap clients_{};
  std::optional<HostSource> host_source_{};
};

class EnergyLog {
 public:
  explicit EnergyLog(std::string dir);

  // Appends the interval to the file of the day it starts in. Throws std::runtime_error naming the file.
  void append(const EnergyInterval &iv) const;
  // A day's ledger; nullopt when the log has no file for it.
  [[nodiscard]] std::optional<DayLedger> read_day(const LocalDay &day) const;
  // The dates the log has, oldest first.
  [[nodiscard]] std::vector<std::string> dates() const;
  // The newest request of each named client in the days before `before_date` (newest file first, stopping once each
  // is found); a client never seen is left out.
  [[nodiscard]] std::map<std::string, int64_t> last_requests(const std::vector<std::string> &names, std::string_view before_date) const;
  [[nodiscard]] std::string path_of(std::string_view date) const;
  [[nodiscard]] const std::string &dir() const { return dir_; }

 private:
  std::string dir_;
};

}  // namespace xenithium::launch::web
