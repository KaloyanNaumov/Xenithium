// Xenithium · the power module's running account, without threads or files: meter samples, the engine's loop seconds
// and its finished requests go in; intervals for the energy log come out, and today's ledger is always at hand.
//   - Each sample's energy of the cards the server uses, and the host's, is split by the share of the engine's loop
//     seconds (event-stream tick loop_s) that arrived since the sample before; with no engine connected it is all
//     idle. Other cards' energy is idle always.
//   - An interval stays open until its quarter hour, day, price, host source or card count changes, or for
//     kCloseAfterMs at most; then it is closed (returned for the log, and added to today's ledger).
//   - A finished request counts once (by id), towards the interval open at the next sample, under its client's name.
#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "energy_log.hpp"
#include "energy_meter.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// A finished request as the requests log records it: the engine's `request` event and GET /xenithium/v1/requests.
struct FinishedRequest {
  std::string id{};
  std::string client{};  // the API key's name, the console's client name, else the address
  int64_t finished_at_ms = 0;
  int64_t prompt_tokens = 0;  // computed + from the prefix cache
  int64_t cached_tokens = 0;
  int64_t completion_tokens = 0;

  // nullopt for a record without its token counts.
  [[nodiscard]] static std::optional<FinishedRequest> from_json(const json::Value &v);
  [[nodiscard]] ClientTokens tokens() const;
};

// What a sample's energy is worth when it was used.
struct SamplePricing {
  double price_per_kwh = 0;
  double host_estimate_w = 0;  // the host's draw when RAPL cannot be read
};

// The engine's loop seconds of one event-stream tick; nullopt when it has none.
[[nodiscard]] std::optional<PhaseArray> loop_seconds_of(const json::Value &tick);

// The cards the running server works on, as its status lists them (GET /xenithium/v1/status cards[]). Only their
// energy follows the engine's loop phases: another card (a second server's, a spare) idles whatever this engine does.
struct ServedCards {
  std::vector<std::string> pci{};  // the cards it names by PCI address
  // The cards it lists without an address (the engine read none), by their index in its device order, taken as the
  // meter's card order: both follow the PCI order when no device selector reorders the cards.
  std::vector<size_t> positions{};

  // nullopt for a status without a cards list (an engine that does not say): every card then counts as its own.
  [[nodiscard]] static std::optional<ServedCards> from_status(const json::Value &status);
  // Whether the meter's card at `position` (MeterSample::cards order) is one of them.
  [[nodiscard]] bool serves(const CardSample &card, size_t position) const;
};

class EnergyAccount {
 public:
  // The longest an interval stays open: a crash loses at most this much of the log.
  static constexpr int64_t kCloseAfterMs = 5 * 60 * 1000;
  // A sample spanning more than this (a suspended machine, a stalled console) is not counted: it is not known when in
  // that time the energy was used, and the day then reads as not complete.
  static constexpr double kMaxSampleGapS = 30;
  // Request ids remembered to count each once (the engine's stream and a catch-up read can both bring one).
  static constexpr size_t kRememberedRequests = 4096;

  explicit EnergyAccount(DayLedger today);

  void add_loop_seconds(const PhaseArray &seconds);
  // The cards the running server uses from now on; nullopt (no server, or one that does not list them) = every card.
  void set_served_cards(std::optional<ServedCards> cards);
  // False when it was counted already or finished before today.
  bool add_request(const FinishedRequest &r);
  // A sample read at t; the intervals it closed, oldest first.
  [[nodiscard]] std::vector<EnergyInterval> add_sample(int64_t t_ms, const MeterSample &s, const SamplePricing &pricing);
  // Closes what is open (the console stopping); nullopt when nothing was.
  [[nodiscard]] std::optional<EnergyInterval> close(int64_t now_ms);

  // Today's ledger with what is still open.
  [[nodiscard]] DayLedger today() const;
  [[nodiscard]] const LocalDay &day() const { return today_.day(); }

 private:
  [[nodiscard]] PhaseArray take_shares();
  [[nodiscard]] bool fits_open(int64_t from_ms, const MeterSample &s, const SamplePricing &pricing, HostSource source) const;
  void open_interval(int64_t from_ms, const MeterSample &s, const SamplePricing &pricing, HostSource source);
  void add_to_open(int64_t t_ms, const MeterSample &s, const PhaseArray &shares, double host_j);
  [[nodiscard]] bool serves_card(const CardSample &card, size_t position) const;
  void close_into(std::vector<EnergyInterval> &closed);
  void take_waiting_clients();

  DayLedger today_;
  std::optional<EnergyInterval> open_{};
  ClientMap waiting_{};  // requests since the last sample
  PhaseArray loop_s_{};
  std::optional<ServedCards> served_{};
  std::deque<std::string> seen_order_{};
  std::unordered_set<std::string> seen_{};
};

}  // namespace xenithium::launch::web
