// Xenithium · what the power screens show (power_report.hpp).
#include "power_report.hpp"

#include <algorithm>

#include "json_out.hpp"
#include "local_day.hpp"

namespace xenithium::launch::web {

namespace {

constexpr double kTokensPerPrice = 1e6;  // prices are per 1M tokens
constexpr double kQuarterS = static_cast<double>(kQuarterMs) / kMsPerSecond;
// Digits the answers keep: watts to 0.1 W; kWh, money and prices per 1M tokens to six decimals (a cached token
// costs well under a cent per million).
constexpr int kWattDigits = 1;
constexpr int kCelsiusDigits = 1;
constexpr int kFineDigits = 6;

constexpr size_t kPrefill = static_cast<size_t>(Phase::prefill);
constexpr size_t kRestore = static_cast<size_t>(Phase::restore);
constexpr size_t kDecode = static_cast<size_t>(Phase::decode);
constexpr size_t kIdle = static_cast<size_t>(Phase::idle);

json::Value watts(double w) { return jround(w, kWattDigits); }
json::Value fine(double v) { return jround(v, kFineDigits); }
json::Value fine_or_null(const std::optional<double> &v) { return v ? fine(*v) : jnull(); }

ClientTokens all_tokens(const DayLedger &day) {
  ClientTokens sum;
  for (const auto &[name, c] : day.clients()) sum.add(c);
  return sum;
}

std::optional<double> per_million(double money, int64_t tokens) {
  return tokens > 0 ? std::optional<double>(money / static_cast<double>(tokens) * kTokensPerPrice) : std::nullopt;
}

// Each phase's electricity cost, the host's share in it when the tariff counts the host.
PhaseArray phase_costs(const EnergyTotals &t, bool include_host) {
  PhaseArray c{};
  for (size_t p = 0; p < kPhases; ++p) c[p] = t.board_cost[p] + (include_host ? t.host_cost[p] : 0);
  return c;
}

double phase_kwh_with_host(const EnergyTotals &t, size_t p, bool include_host) { return (t.board_j[p] + (include_host ? t.host_j[p] : 0)) / kJoulesPerKwh; }

double total_j(const EnergyTotals &t, bool include_host) { return sum_of(t.board_j) + (include_host ? sum_of(t.host_j) : 0); }

QuarterWatts watts_of(const EnergyTotals &t, double seconds) {
  QuarterWatts w;
  if (seconds <= 0) return w;
  for (size_t p = 0; p < kPhases; ++p) w.board_w[p] = t.board_j[p] / seconds;
  w.host_w = sum_of(t.host_j) / seconds;
  return w;
}

QuarterWatts scaled(const QuarterWatts &w, double k) {
  QuarterWatts out;
  for (size_t p = 0; p < kPhases; ++p) out.board_w[p] = w.board_w[p] * k;
  out.host_w = w.host_w * k;
  return out;
}

double price_of_quarter(const EnergyTotals &t, const PowerTariff &tariff, int64_t start_ms) {
  const double j = sum_of(t.board_j) + sum_of(t.host_j);
  return j > 0 ? (sum_of(t.board_cost) + sum_of(t.host_cost)) / j * kJoulesPerKwh : tariff.price_at(start_ms);
}

json::Value quarter_json(const LocalDay &day, int q, bool projected, const QuarterWatts &w, double price, bool include_host) {
  return jobj({{"index", jint(q)},
               {"start_ms", jint(day.quarter_start_ms(q))},
               {"projected", jbool(projected)},
               {"prefill_w", watts(w.board_w[kPrefill])},
               {"restore_w", watts(w.board_w[kRestore])},
               {"decode_w", watts(w.board_w[kDecode])},
               {"idle_w", watts(w.board_w[kIdle])},
               {"host_w", watts(include_host ? w.host_w : 0)},
               {"price_per_kwh", jnum(price)}});
}

// A past day's quarters: each one's energy over its whole length.
json::Value measured_quarters_json(const DayLedger &day, const PowerTariff &tariff) {
  json::Value out = jarr();
  for (int q = 0; q < day.day().quarters(); ++q) {
    const EnergyTotals &t = day.quarters()[static_cast<size_t>(q)];
    out.push(quarter_json(day.day(), q, false, watts_of(t, kQuarterS), price_of_quarter(t, tariff, day.day().quarter_start_ms(q)), tariff.include_host));
  }
  return out;
}

// Today's: past quarters over their length, the current one over the part gone, the rest projected.
json::Value today_quarters_json(const DayLedger &day, const PowerTariff &tariff, int64_t now_ms, const Projection &projection) {
  const LocalDay &d = day.day();
  const int now_q = d.quarter_of(now_ms);
  json::Value out = jarr();
  for (int q = 0; q < d.quarters(); ++q) {
    const EnergyTotals &t = day.quarters()[static_cast<size_t>(q)];
    const int64_t start = d.quarter_start_ms(q);
    if (q < now_q) {
      out.push(quarter_json(d, q, false, watts_of(t, kQuarterS), price_of_quarter(t, tariff, start), tariff.include_host));
    } else if (q == now_q) {
      const double gone_s = std::max(1.0, static_cast<double>(now_ms - start) / kMsPerSecond);
      out.push(quarter_json(d, q, false, watts_of(t, gone_s), price_of_quarter(t, tariff, start), tariff.include_host));
    } else {
      const std::optional<QuarterWatts> &w = projection.quarters[static_cast<size_t>(q)];
      out.push(quarter_json(d, q, true, w.value_or(QuarterWatts{}), tariff.price_at(start), tariff.include_host));
    }
  }
  return out;
}

json::Value split_json(const DayFigures &f) {
  return jobj({{"prefill", fine(f.board_kwh[kPrefill])},
               {"restore", fine(f.board_kwh[kRestore])},
               {"decode", fine(f.board_kwh[kDecode])},
               {"idle", fine(f.board_kwh[kIdle])},
               {"host", fine(f.host_kwh)}});
}

json::Value tokens_json(const ClientTokens &t) {
  return jobj({{"prompt_read", jint(t.prompt_read)}, {"prompt_cached", jint(t.prompt_cached)}, {"output", jint(t.output)}});
}

json::Value prices_json(const TokenPrices &p) {
  return jobj({{"prompt_read", fine_or_null(p.prompt_read)}, {"prompt_cached", fine_or_null(p.prompt_cached)}, {"output", fine_or_null(p.output)}});
}

json::Value token_cost_json(const std::optional<TokenCost> &c) {
  if (!c) return jnull();
  return jobj({{"input", fine(c->input)}, {"input_cached", fine(c->input_cached)}, {"output", fine(c->output)}, {"total", fine(c->total)}});
}

json::Value clients_json(const DayLedger &day, const DayFigures &f, const PowerTariff &tariff) {
  std::vector<std::pair<std::string, ClientTokens>> sorted(day.clients().begin(), day.clients().end());
  std::ranges::sort(sorted, [](const auto &a, const auto &b) { return a.second.requests != b.second.requests ? a.second.requests > b.second.requests : a.first < b.first; });
  const std::optional<TokenPrices> list = f.method == CostMethod::tokens ? tariff.list_prices() : std::nullopt;
  json::Value out = jarr();
  for (const auto &[name, c] : sorted) {
    const double energy_cost = token_cost_of(c, f.prices_per_1m).total;
    out.push(jobj({{"client", jstr(name)},
                   {"requests", jint(c.requests)},
                   {"prompt_read", jint(c.prompt_read)},
                   {"prompt_cached", jint(c.prompt_cached)},
                   {"output", jint(c.output)},
                   {"cost", fine(list ? token_cost_of(c, *list).total : energy_cost)},
                   {"energy_cost", fine(energy_cost)}}));
  }
  return out;
}

// Today's tokens scaled by how much serving work the rest of the day is projected to hold.
ClientTokens projected_tokens(const ClientTokens &so_far, double serving_j_so_far, double serving_j_rest) {
  if (serving_j_so_far <= 0) return so_far;
  const double k = (serving_j_so_far + serving_j_rest) / serving_j_so_far;
  const auto scale = [k](int64_t n) { return static_cast<int64_t>(static_cast<double>(n) * k); };
  return {.requests = scale(so_far.requests),
          .prompt_read = scale(so_far.prompt_read),
          .prompt_cached = scale(so_far.prompt_cached),
          .output = scale(so_far.output),
          .last_request_ms = so_far.last_request_ms};
}

struct LiveHost {
  std::optional<double> watts{};
  HostSource source = HostSource::estimate;
  std::optional<std::string> reason{};
};

LiveHost live_host(const MeterSample *s, const PowerTariff &tariff) {
  const HostSource source = s && s->host_joules ? HostSource::rapl : HostSource::estimate;
  if (!tariff.include_host) return {.watts = std::nullopt, .source = source, .reason = "The tariff leaves the host out (include_host)."};
  if (s && s->host_joules && s->seconds > 0) return {.watts = *s->host_joules / s->seconds, .source = source, .reason = std::nullopt};
  return {.watts = tariff.host_estimate_w, .source = source, .reason = s ? s->host_reason : std::nullopt};
}

std::optional<std::string> boards_reason_of(const MeterSample *s) {
  if (!s) return "The console has not read the energy counters yet.";
  if (s->boards_w()) return std::nullopt;
  if (s->boards_reason) return s->boards_reason;
  return "The first reading of the energy counters is under way.";
}

json::Value cards_json(const DayLedger &day, const MeterSample *s) {
  json::Value out = jarr();
  if (!s) return out;
  for (size_t i = 0; i < s->cards.size(); ++i) {
    const CardSample &c = s->cards[i];
    const std::optional<double> j = i < day.card_j().size() ? day.card_j()[i] : std::nullopt;
    out.push(jobj({{"index", jint(static_cast<int64_t>(i))},
                   {"now_w", c.watts ? watts(*c.watts) : jnull()},
                   {"cap_w", c.cap_w ? watts(*c.cap_w) : jnull()},
                   {"today_kwh", j ? fine(*j / kJoulesPerKwh) : jnull()},
                   {"temp_c", c.temp_c ? jround(*c.temp_c, kCelsiusDigits) : jnull()},
                   {"counter_ok", jbool(c.counter_ok)}}));
  }
  return out;
}

}  // namespace

TokenCost token_cost_of(const ClientTokens &tokens, const TokenPrices &prices) {
  const auto at = [](int64_t n, const std::optional<double> &price) { return static_cast<double>(n) * price.value_or(0) / kTokensPerPrice; };
  TokenCost c{.input = at(tokens.prompt_read, prices.prompt_read),
              .input_cached = at(tokens.prompt_cached, prices.prompt_cached),
              .output = at(tokens.output, prices.output),
              .total = 0};
  c.total = c.input + c.input_cached + c.output;
  return c;
}

DayFigures figures_of(const DayLedger &day, const PowerTariff &tariff) {
  const EnergyTotals &t = day.total();
  const bool host = tariff.include_host;
  DayFigures f;
  for (size_t p = 0; p < kPhases; ++p) f.board_kwh[p] = t.board_j[p] / kJoulesPerKwh;
  f.host_kwh = host ? sum_of(t.host_j) / kJoulesPerKwh : 0;
  f.energy_kwh = sum_of(f.board_kwh) + f.host_kwh;
  const PhaseArray cost = phase_costs(t, host);
  f.energy_cost = sum_of(cost);
  f.idle_cost = cost[kIdle];
  f.tokens = all_tokens(day);
  f.prices_per_1m = {.prompt_read = per_million(cost[kPrefill], f.tokens.prompt_read),
                     .prompt_cached = per_million(cost[kRestore], f.tokens.prompt_cached),
                     .output = per_million(cost[kDecode], f.tokens.output)};
  f.method = tariff.method_in_use();
  if (f.method == CostMethod::tokens) f.token_cost = token_cost_of(f.tokens, *tariff.list_prices());
  f.cost = f.token_cost ? f.token_cost->total : f.energy_cost;
  // A cached prompt token cost the restore's price instead of the prefill's (energy: its share of prefill's).
  f.cache_saved_cost = static_cast<double>(f.tokens.prompt_cached) * (f.prices_per_1m.prompt_read.value_or(0) - f.prices_per_1m.prompt_cached.value_or(0)) / kTokensPerPrice;
  if (f.tokens.prompt_read > 0)
    f.cache_saved_kwh = static_cast<double>(f.tokens.prompt_cached) * (phase_kwh_with_host(t, kPrefill, host) / static_cast<double>(f.tokens.prompt_read)) -
                        phase_kwh_with_host(t, kRestore, host);
  f.requests = day.requests();
  return f;
}

bool measured_all(const DayLedger &day, int64_t until_ms) {
  const double span_s = static_cast<double>(std::min(until_ms, day.day().end_ms) - day.day().start_ms) / kMsPerSecond;
  return day.total().measured_s >= span_s - kCompleteSlackS;
}

WeekdayProfile weekday_profile(const std::vector<DayLedger> &same_weekdays) {
  WeekdayProfile out;
  for (const DayLedger &d : same_weekdays) {
    if (out.quarters.size() < d.quarters().size()) out.quarters.resize(d.quarters().size());
    for (size_t q = 0; q < d.quarters().size(); ++q) {
      const QuarterWatts w = watts_of(d.quarters()[q], kQuarterS);
      for (size_t p = 0; p < kPhases; ++p) out.quarters[q].board_w[p] += w.board_w[p];
      out.quarters[q].host_w += w.host_w;
    }
    ++out.days;
  }
  if (out.days > 0)
    for (QuarterWatts &w : out.quarters) w = scaled(w, 1.0 / out.days);
  return out;
}

Projection project_rest_of_day(const DayLedger &today, const WeekdayProfile &profile, const PowerTariff &tariff, int64_t now_ms) {
  const LocalDay &d = today.day();
  Projection out;
  out.quarters.resize(static_cast<size_t>(d.quarters()));
  if (!d.contains(now_ms)) return out;
  const int now_q = d.quarter_of(now_ms);
  const double done = static_cast<double>(now_ms - d.quarter_start_ms(now_q)) / kQuarterMs;  // of the current quarter
  const auto profile_at = [&profile](int q) { return static_cast<size_t>(q) < profile.quarters.size() ? profile.quarters[static_cast<size_t>(q)] : QuarterWatts{}; };
  const auto j_of = [&tariff](const QuarterWatts &w, double s) { return (sum_of(w.board_w) + (tariff.include_host ? w.host_w : 0)) * s; };

  // Scale the profile by how today has gone against it so far; without one, today's own average goes on.
  double today_j = 0;
  double profile_j = 0;
  for (int q = 0; q <= now_q; ++q) {
    const double part = q < now_q ? 1.0 : done;
    today_j += total_j(today.quarters()[static_cast<size_t>(q)], tariff.include_host);
    profile_j += j_of(profile_at(q), kQuarterS * part);
  }
  const bool use_profile = profile.days > 0 && profile_j > 0;
  const double k = use_profile ? today_j / profile_j : 1;
  const QuarterWatts flat = watts_of(today.total(), today.total().measured_s);

  for (int q = now_q; q < d.quarters(); ++q) {
    const QuarterWatts w = use_profile ? scaled(profile_at(q), k) : flat;
    const double seconds = q == now_q ? (1 - done) * kQuarterS : kQuarterS;
    const double price = tariff.price_at(q == now_q ? now_ms : d.quarter_start_ms(q));
    out.energy_cost += j_of(w, seconds) / kJoulesPerKwh * price;
    out.serving_j += (w.board_w[kPrefill] + w.board_w[kRestore] + w.board_w[kDecode]) * seconds;
    if (q > now_q) out.quarters[static_cast<size_t>(q)] = w;
  }
  return out;
}

json::Value day_entry_json(const DayLedger &day, const DayFigures &f, bool complete) {
  return jobj({{"date", jstr(day.day().date)},
               {"energy_kwh", fine(f.energy_kwh)},
               {"cost", fine(f.cost)},
               {"energy_cost", fine(f.energy_cost)},
               {"token_cost", f.token_cost ? fine(f.token_cost->total) : jnull()},
               {"requests", jint(f.requests)},
               {"complete", jbool(complete)}});
}

json::Value day_detail_json(const DayLedger &day, const PowerTariff &tariff, bool complete) {
  const DayFigures f = figures_of(day, tariff);
  json::Value out = day_entry_json(day, f, complete);
  out.set("day_start_ms", jint(day.day().start_ms));
  out.set("currency", jstr(tariff.currency));
  out.set("method", jstr(name_of(f.method)));
  out.set("energy_split_kwh", split_json(f));
  out.set("idle_cost", fine(f.idle_cost));
  out.set("tokens", tokens_json(f.tokens));
  out.set("quarters", measured_quarters_json(day, tariff));
  out.set("clients", clients_json(day, f, tariff));
  return out;
}

json::Value today_json(const TodayInputs &in) {
  const DayLedger &day = in.ledger;
  const PowerTariff &tariff = in.tariff;
  const DayFigures f = figures_of(day, tariff);
  const bool can_project = wall_minutes_of(in.now_ms) >= kProjectFromMinutes;
  std::optional<double> energy_projected;
  std::optional<double> cost_projected;
  if (can_project) {
    energy_projected = f.energy_cost + in.projection.energy_cost;
    cost_projected = energy_projected;
    if (f.method == CostMethod::tokens) {
      const EnergyTotals &t = day.total();
      const double serving_j = t.board_j[kPrefill] + t.board_j[kRestore] + t.board_j[kDecode];
      cost_projected = token_cost_of(projected_tokens(f.tokens, serving_j, in.projection.serving_j), *tariff.list_prices()).total;
    }
  }
  const LiveHost host = live_host(in.last_sample, tariff);
  const std::optional<double> boards = in.last_sample ? in.last_sample->boards_w() : std::nullopt;
  return jobj({{"day_start_ms", jint(day.day().start_ms)},
               {"now_ms", jint(in.now_ms)},
               {"currency", jstr(tariff.currency)},
               {"boards_w", boards ? watts(*boards) : jnull()},
               {"boards_reason", jstr_or_null(boards_reason_of(in.last_sample))},
               {"host_w", host.watts ? watts(*host.watts) : jnull()},
               {"host_source", jstr(name_of(host.source))},
               {"host_reason", jstr_or_null(host.reason)},
               {"energy_kwh", fine(f.energy_kwh)},
               {"method", jstr(name_of(f.method))},
               {"cost", fine(f.cost)},
               {"cost_projected", fine_or_null(cost_projected)},
               {"requests", jint(f.requests)},
               {"energy_cost", fine(f.energy_cost)},
               {"energy_cost_projected", fine_or_null(energy_projected)},
               {"token_cost", token_cost_json(f.token_cost)},
               {"energy_split_kwh", split_json(f)},
               {"idle_cost", fine(f.idle_cost)},
               {"prices_per_1m", prices_json(f.prices_per_1m)},
               {"tokens", tokens_json(f.tokens)},
               {"cache_saved", jobj({{"cost", fine(f.cache_saved_cost)}, {"energy_kwh", fine(f.cache_saved_kwh)}})},
               {"quarters", today_quarters_json(day, tariff, in.now_ms, in.projection)},
               {"cards", cards_json(day, in.last_sample)},
               {"clients", clients_json(day, f, tariff)}});
}

json::Value today_as_day_json(const json::Value &today, const DayLedger &ledger, bool complete) {
  const json::Value *token_cost = today.get("token_cost");
  const json::Value *total = token_cost && token_cost->is_object() ? token_cost->get("total") : nullptr;
  json::Value out = jobj({{"date", jstr(ledger.day().date)},
                          {"energy_kwh", *today.get("energy_kwh")},
                          {"cost", *today.get("cost")},
                          {"energy_cost", *today.get("energy_cost")},
                          {"token_cost", total ? *total : jnull()},
                          {"requests", *today.get("requests")},
                          {"complete", jbool(complete)}});
  for (const std::string_view key : {"day_start_ms", "currency", "method", "energy_split_kwh", "idle_cost", "tokens", "quarters", "clients"}) out.set(key, *today.get(key));
  return out;
}

json::Value power_now_json(const json::Value &today, const PowerTariff &tariff) {
  json::Value cards_w = jarr();
  if (const json::Value *cards = today.get_array("cards"))
    for (const json::Value &c : cards->arr) cards_w.push(*c.get("now_w"));
  return jobj({{"t_ms", *today.get("now_ms")},
               {"boards_w", *today.get("boards_w")},
               {"host_w", *today.get("host_w")},
               {"host_source", *today.get("host_source")},
               {"cards_w", cards_w},
               {"energy_today_kwh", *today.get("energy_kwh")},
               {"method", *today.get("method")},
               {"cost_today", *today.get("cost")},
               {"cost_projected", *today.get("cost_projected")},
               {"energy_cost_today", *today.get("energy_cost")},
               {"energy_cost_projected", *today.get("energy_cost_projected")},
               {"currency", *today.get("currency")},
               {"daily_budget", jnum_or_null(tariff.daily_budget)},
               {"requests_today", *today.get("requests")}});
}

}  // namespace xenithium::launch::web
