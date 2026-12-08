// Xenithium · the power module's running account (energy_account.hpp).
#include "energy_account.hpp"

#include <algorithm>
#include <cmath>

#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

// A record whose client the engine did not name (it names every one for an admin; the console reads as one).
constexpr std::string_view kUnnamedClient = "unknown";
constexpr size_t kIdle = static_cast<size_t>(Phase::idle);

}  // namespace

std::optional<FinishedRequest> FinishedRequest::from_json(const json::Value &v) {
  const std::optional<int64_t> prompt = int_at(v, "prompt_tokens");
  const std::optional<int64_t> output = int_at(v, "completion_tokens");
  if (!prompt || !output) return std::nullopt;
  return FinishedRequest{.id = string_at(v, "id").value_or(""),
                         .client = string_at(v, "client").value_or(std::string(kUnnamedClient)),
                         .finished_at_ms = int_at(v, "finished_at_ms").value_or(0),
                         .prompt_tokens = *prompt,
                         .cached_tokens = std::clamp<int64_t>(int_at(v, "cached_tokens").value_or(0), 0, *prompt),
                         .completion_tokens = *output};
}

ClientTokens FinishedRequest::tokens() const {
  return {.requests = 1,
          .prompt_read = prompt_tokens - cached_tokens,
          .prompt_cached = cached_tokens,
          .output = completion_tokens,
          .last_request_ms = finished_at_ms};
}

std::optional<PhaseArray> loop_seconds_of(const json::Value &tick) {
  const json::Value *loop = tick.is_object() ? tick.get_object("loop_s") : nullptr;
  if (!loop) return std::nullopt;
  PhaseArray s{};
  for (size_t p = 0; p < kPhases; ++p) s[p] = std::max(0.0, number_at(*loop, kPhaseNames[p]).value_or(0));
  return s;
}

std::optional<ServedCards> ServedCards::from_status(const json::Value &status) {
  const json::Value *cards = status.is_object() ? status.get_array("cards") : nullptr;
  if (!cards) return std::nullopt;
  ServedCards out;
  for (const json::Value &card : cards->arr) {
    if (const std::optional<std::string> pci = string_at(card, "pci")) out.pci.push_back(*pci);
    else if (const std::optional<int64_t> index = int_at(card, "index"); index && *index >= 0) out.positions.push_back(static_cast<size_t>(*index));
  }
  return out;
}

bool ServedCards::serves(const CardSample &card, size_t position) const {
  if (!card.pci.empty() && std::ranges::find(pci, card.pci) != pci.end()) return true;
  return std::ranges::find(positions, position) != positions.end();
}

EnergyAccount::EnergyAccount(DayLedger today) : today_(std::move(today)) {}

void EnergyAccount::add_loop_seconds(const PhaseArray &seconds) {
  for (size_t p = 0; p < kPhases; ++p) loop_s_[p] += seconds[p];
}

void EnergyAccount::set_served_cards(std::optional<ServedCards> cards) { served_ = std::move(cards); }

bool EnergyAccount::add_request(const FinishedRequest &r) {
  if (r.finished_at_ms < today_.day().start_ms) return false;
  if (!r.id.empty()) {
    if (!seen_.insert(r.id).second) return false;
    seen_order_.push_back(r.id);
    if (seen_order_.size() > kRememberedRequests) {
      seen_.erase(seen_order_.front());
      seen_order_.pop_front();
    }
  }
  waiting_[r.client].add(r.tokens());
  return true;
}

PhaseArray EnergyAccount::take_shares() {
  const double total = sum_of(loop_s_);
  PhaseArray shares{};
  if (total > 0)
    for (size_t p = 0; p < kPhases; ++p) shares[p] = loop_s_[p] / total;
  else
    shares[kIdle] = 1;  // no engine, or one that did not tick: the boards idle
  loop_s_ = {};
  return shares;
}

bool EnergyAccount::fits_open(int64_t from_ms, const MeterSample &s, const SamplePricing &pricing, HostSource source) const {
  const LocalDay &d = today_.day();
  return open_ && d.contains(from_ms) && d.quarter_of(open_->start_ms) == d.quarter_of(from_ms) && open_->price_per_kwh == pricing.price_per_kwh &&
         open_->host_source == source && open_->card_j.size() == s.cards.size() && from_ms - open_->start_ms < kCloseAfterMs;
}

void EnergyAccount::open_interval(int64_t from_ms, const MeterSample &s, const SamplePricing &pricing, HostSource source) {
  open_ = EnergyInterval{.start_ms = from_ms,
                         .end_ms = from_ms,
                         .measured_s = 0,
                         .board_j = {},
                         .host_j = {},
                         .host_source = source,
                         .card_j = std::vector<std::optional<double>>(s.cards.size()),
                         .price_per_kwh = pricing.price_per_kwh,
                         .clients = {}};
}

bool EnergyAccount::serves_card(const CardSample &card, size_t position) const { return !served_ || served_->serves(card, position); }

void EnergyAccount::add_to_open(int64_t t_ms, const MeterSample &s, const PhaseArray &shares, double host_j) {
  for (size_t i = 0; i < s.cards.size(); ++i) {
    const std::optional<double> joules = s.cards[i].joules;
    if (!joules) continue;
    open_->card_j[i] = open_->card_j[i].value_or(0) + *joules;
    if (!serves_card(s.cards[i], i)) {  // not the server's card: whatever it does, it is not this engine's work
      open_->board_j[kIdle] += *joules;
      continue;
    }
    for (size_t p = 0; p < kPhases; ++p) open_->board_j[p] += *joules * shares[p];
  }
  for (size_t p = 0; p < kPhases; ++p) open_->host_j[p] += host_j * shares[p];
  open_->measured_s += s.seconds;
  open_->end_ms = t_ms;
}

void EnergyAccount::take_waiting_clients() {
  for (const auto &[name, c] : waiting_) open_->clients[name].add(c);
  waiting_.clear();
}

void EnergyAccount::close_into(std::vector<EnergyInterval> &closed) {
  if (open_ && !open_->empty()) {
    if (today_.day().contains(open_->start_ms)) today_.add(*open_);
    closed.push_back(std::move(*open_));
  }
  open_.reset();
}

std::vector<EnergyInterval> EnergyAccount::add_sample(int64_t t_ms, const MeterSample &s, const SamplePricing &pricing) {
  std::vector<EnergyInterval> closed;
  const PhaseArray shares = take_shares();
  const int64_t from_ms = t_ms - std::llround(s.seconds * kMsPerSecond);
  if (from_ms >= today_.day().end_ms) {  // a new day: what was open belongs to the old one
    close_into(closed);
    today_ = DayLedger(local_day_of(from_ms));
  }
  const bool counted = s.seconds > 0 && s.seconds <= kMaxSampleGapS;
  const HostSource source = s.host_joules ? HostSource::rapl : HostSource::estimate;
  if (open_ && (!counted || !fits_open(from_ms, s, pricing, source))) close_into(closed);
  if (!counted) return closed;
  if (!open_) open_interval(from_ms, s, pricing, source);
  take_waiting_clients();
  add_to_open(t_ms, s, shares, s.host_joules.value_or(pricing.host_estimate_w * s.seconds));
  return closed;
}

std::optional<EnergyInterval> EnergyAccount::close(int64_t now_ms) {
  if (!waiting_.empty()) {  // requests after the last sample: an interval of their own, without energy
    if (!open_) {
      open_ = EnergyInterval{};
      open_->start_ms = open_->end_ms = now_ms;
    }
    take_waiting_clients();
  }
  std::vector<EnergyInterval> closed;
  close_into(closed);
  if (closed.empty()) return std::nullopt;
  return std::move(closed.front());
}

DayLedger EnergyAccount::today() const {
  DayLedger out = today_;
  EnergyInterval rest = open_.value_or(EnergyInterval{});
  for (const auto &[name, c] : waiting_) rest.clients[name].add(c);
  if (!rest.empty()) {
    if (!open_) rest.start_ms = rest.end_ms = std::max(today_.day().start_ms, today_.last_request_ms());
    if (today_.day().contains(rest.start_ms)) out.add(rest);
  }
  return out;
}

}  // namespace xenithium::launch::web
