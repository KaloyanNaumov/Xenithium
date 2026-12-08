// Xenithium · the daily energy log (energy_log.hpp).
#include "energy_log.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <set>
#include <stdexcept>

#include "json_out.hpp"
#include "settings.hpp"

namespace xenithium::launch::web {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kLogSuffix = ".jsonl";
// Joules kept to the millijoule: finer than any counter step, and the lines stay short.
constexpr int kJouleDigits = 3;
// Readable by everyone on the machine: energy and token counts, no secret.
constexpr mode_t kLogFileMode = 0644;

json::Value phases_json(const PhaseArray &a) {
  json::Value out = jarr();
  for (const double v : a) out.push(jround(v, kJouleDigits));
  return out;
}

std::optional<PhaseArray> phases_at(const json::Value &o, std::string_view key) {
  const json::Value *a = o.get_array(key);
  if (!a || a->arr.size() != kPhases) return std::nullopt;
  PhaseArray out{};
  for (size_t i = 0; i < kPhases; ++i) {
    if (!a->arr[i].is_number()) return std::nullopt;
    out[i] = a->arr[i].num;
  }
  return out;
}

json::Value client_json(const ClientTokens &c) {
  return jobj({{"requests", jint(c.requests)},
               {"prompt_read", jint(c.prompt_read)},
               {"prompt_cached", jint(c.prompt_cached)},
               {"output", jint(c.output)},
               {"last_request_ms", jint(c.last_request_ms)}});
}

ClientTokens client_of(const json::Value &v) {
  return {.requests = int_at(v, "requests").value_or(0),
          .prompt_read = int_at(v, "prompt_read").value_or(0),
          .prompt_cached = int_at(v, "prompt_cached").value_or(0),
          .output = int_at(v, "output").value_or(0),
          .last_request_ms = int_at(v, "last_request_ms").value_or(0)};
}

// Each line of a log file that reads as an interval, in file order.
template <class Fn>
void for_each_interval(const std::string &path, Fn &&fn) {
  std::string text;
  if (!read_text(path, text)) return;
  for (size_t at = 0; at < text.size();) {
    const size_t end = std::min(text.find('\n', at), text.size());
    json::Value v;
    if (end > at && json::parse(std::string_view(text).substr(at, end - at), v))
      if (const std::optional<EnergyInterval> iv = EnergyInterval::from_json(v)) fn(*iv);
    at = end + 1;
  }
}

}  // namespace

double sum_of(const PhaseArray &a) { return std::accumulate(a.begin(), a.end(), 0.0); }

std::string_view name_of(HostSource s) { return s == HostSource::rapl ? "rapl" : "estimate"; }

void ClientTokens::add(const ClientTokens &o) {
  requests += o.requests;
  prompt_read += o.prompt_read;
  prompt_cached += o.prompt_cached;
  output += o.output;
  last_request_ms = std::max(last_request_ms, o.last_request_ms);
}

json::Value EnergyInterval::to_json() const {
  json::Value cards = jarr();
  for (const std::optional<double> &j : card_j) cards.push(j ? jround(*j, kJouleDigits) : jnull());
  json::Value by_client = json::Value::object();
  for (const auto &[name, c] : clients) by_client.set(name, client_json(c));
  return jobj({{"start_ms", jint(start_ms)},
               {"end_ms", jint(end_ms)},
               {"measured_s", jround(measured_s, kJouleDigits)},
               {"board_j", phases_json(board_j)},
               {"host_j", phases_json(host_j)},
               {"host_source", jstr(name_of(host_source))},
               {"cards_j", cards},
               {"price_per_kwh", jnum(price_per_kwh)},
               {"clients", by_client}});
}

std::optional<EnergyInterval> EnergyInterval::from_json(const json::Value &v) {
  const std::optional<int64_t> start = int_at(v, "start_ms");
  const std::optional<int64_t> end = int_at(v, "end_ms");
  const std::optional<PhaseArray> board = phases_at(v, "board_j");
  const std::optional<PhaseArray> host = phases_at(v, "host_j");
  if (!start || !end || !board || !host) return std::nullopt;
  EnergyInterval iv{.start_ms = *start,
                    .end_ms = *end,
                    .measured_s = number_at(v, "measured_s").value_or(0),
                    .board_j = *board,
                    .host_j = *host,
                    .host_source = string_at(v, "host_source") == "rapl" ? HostSource::rapl : HostSource::estimate,
                    .card_j = {},
                    .price_per_kwh = number_at(v, "price_per_kwh").value_or(0),
                    .clients = {}};
  if (const json::Value *cards = v.get_array("cards_j"))
    for (const json::Value &c : cards->arr) iv.card_j.push_back(c.is_number() ? std::optional<double>(c.num) : std::nullopt);
  if (const json::Value *clients = v.get_object("clients"))
    for (const json::Member &m : clients->obj) iv.clients[m.first] = client_of(m.second);
  return iv;
}

void EnergyTotals::add(const EnergyInterval &iv) {
  const double price_per_j = iv.price_per_kwh / kJoulesPerKwh;
  for (size_t p = 0; p < kPhases; ++p) {
    board_j[p] += iv.board_j[p];
    host_j[p] += iv.host_j[p];
    board_cost[p] += iv.board_j[p] * price_per_j;
    host_cost[p] += iv.host_j[p] * price_per_j;
  }
  measured_s += iv.measured_s;
}

void EnergyTotals::add(const EnergyTotals &o) {
  for (size_t p = 0; p < kPhases; ++p) {
    board_j[p] += o.board_j[p];
    host_j[p] += o.host_j[p];
    board_cost[p] += o.board_cost[p];
    host_cost[p] += o.host_cost[p];
  }
  measured_s += o.measured_s;
}

DayLedger::DayLedger(LocalDay day) : day_(std::move(day)), quarters_(static_cast<size_t>(day_.quarters())) {}

void DayLedger::add(const EnergyInterval &iv) {
  quarters_[static_cast<size_t>(day_.quarter_of(iv.start_ms))].add(iv);
  total_.add(iv);
  if (card_j_.size() < iv.card_j.size()) card_j_.resize(iv.card_j.size());
  for (size_t i = 0; i < iv.card_j.size(); ++i)
    if (iv.card_j[i]) card_j_[i] = card_j_[i].value_or(0) + *iv.card_j[i];
  for (const auto &[name, c] : iv.clients) clients_[name].add(c);
  if (iv.measured_s > 0) host_source_ = iv.host_source;
}

int64_t DayLedger::requests() const {
  int64_t n = 0;
  for (const auto &[name, c] : clients_) n += c.requests;
  return n;
}

int64_t DayLedger::last_request_ms() const {
  int64_t t = 0;
  for (const auto &[name, c] : clients_) t = std::max(t, c.last_request_ms);
  return t;
}

EnergyLog::EnergyLog(std::string dir) : dir_(std::move(dir)) {}

std::string EnergyLog::path_of(std::string_view date) const { return join_path(dir_, std::string(date) + std::string(kLogSuffix)); }

void EnergyLog::append(const EnergyInterval &iv) const {
  const std::string path = path_of(local_day_of(iv.start_ms).date);
  std::error_code ec;
  fs::create_directories(dir_, ec);
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, kLogFileMode);
  if (fd < 0) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno) + "; check the folder's permissions");
  // One write per line: an append of this size lands whole, so a reader never sees half a line but after a crash; a
  // line a crash cut short is ended first, so it costs only itself.
  std::string line = json::dump(iv.to_json()) + "\n";
  struct stat st {};
  char last = '\n';
  if (fstat(fd, &st) == 0 && st.st_size > 0 && pread(fd, &last, 1, st.st_size - 1) == 1 && last != '\n') line.insert(0, "\n");
  const bool ok = ::write(fd, line.data(), line.size()) == static_cast<ssize_t>(line.size());
  const int err = errno;
  ::close(fd);
  if (!ok) throw std::runtime_error("cannot write " + path + ": " + std::strerror(err) + "; check the disk");
}

std::optional<DayLedger> EnergyLog::read_day(const LocalDay &day) const {
  const std::string path = path_of(day.date);
  if (!is_file(path)) return std::nullopt;
  DayLedger ledger(day);
  for_each_interval(path, [&ledger](const EnergyInterval &iv) { ledger.add(iv); });
  return ledger;
}

std::vector<std::string> EnergyLog::dates() const {
  std::vector<std::string> out;
  std::error_code ec;
  for (const auto &e : fs::directory_iterator(dir_, ec)) {
    const std::string name = e.path().filename().string();
    if (!name.ends_with(kLogSuffix)) continue;
    const std::string date = name.substr(0, name.size() - kLogSuffix.size());
    if (local_day_named(date)) out.push_back(date);
  }
  std::ranges::sort(out);
  return out;
}

std::map<std::string, int64_t> EnergyLog::last_requests(const std::vector<std::string> &names, std::string_view before_date) const {
  std::map<std::string, int64_t> found;
  std::set<std::string> wanted(names.begin(), names.end());
  std::vector<std::string> days = dates();
  for (auto it = days.rbegin(); it != days.rend() && !wanted.empty(); ++it) {
    if (*it >= before_date) continue;
    std::map<std::string, int64_t> in_day;
    for_each_interval(path_of(*it), [&](const EnergyInterval &iv) {
      for (const auto &[name, c] : iv.clients)
        if (wanted.contains(name)) in_day[name] = std::max(in_day[name], c.last_request_ms);
    });
    for (const auto &[name, t] : in_day) {
      found[name] = t;
      wanted.erase(name);
    }
  }
  return found;
}

}  // namespace xenithium::launch::web
