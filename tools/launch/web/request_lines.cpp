// Xenithium · a log line per request the engine serves (request_lines.hpp).
#include "request_lines.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#include "format.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

constexpr double kMsPerSecond = 1000;

std::string tokens_text(int64_t n) { return bench::with_thousands(n); }

std::string fixed(double value, int digits) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.*f", digits, value);
  return buf;
}

// " (client alice)": the API key's name the engine saw; nothing for a request without one.
std::string client_text(const json::Value &v) {
  const std::optional<std::string> client = string_at(v, "client");
  return client && !client->empty() ? " (client " + *client + ")" : std::string();
}

}  // namespace

std::string started_line(const json::Value &slot) {
  const std::optional<std::string> id = string_at(slot, "request_id");
  if (!id || id->empty()) return {};
  std::string text = "request " + *id + " on slot " + std::to_string(int_at(slot, "slot").value_or(0)) + ": ";
  const std::optional<int64_t> prompt = int_at(slot, "prefill_total_tokens");
  if (string_at(slot, "state") == "prefill" && prompt) text += "reading a " + tokens_text(*prompt) + "-token prompt";
  else text += "generating, " + tokens_text(int_at(slot, "tokens").value_or(0)) + " tokens in context";
  return text + client_text(slot);
}

std::string finished_line(const json::Value &record) {
  const std::optional<std::string> id = string_at(record, "id");
  if (!id || id->empty()) return {};
  const int64_t prompt = int_at(record, "prompt_tokens").value_or(0);
  const int64_t cached = int_at(record, "cached_tokens").value_or(0);
  const int64_t generated = int_at(record, "completion_tokens").value_or(0);
  const double ttft_s = number_at(record, "ttft_ms").value_or(0) / kMsPerSecond;
  const double all_s = number_at(record, "e2e_ms").value_or(0) / kMsPerSecond;
  std::string text = "request " + *id + " done (" + string_at(record, "finish").value_or("unknown") + "): " + tokens_text(prompt) + " prompt tokens";
  if (cached > 0) text += " (" + tokens_text(cached) + " from cache)";
  text += " + " + tokens_text(generated) + " generated; first token " + fixed(ttft_s, 2) + " s";
  // The reply's own rate: its tokens over the time after the first one (the prompt's reading is in the first token).
  if (generated > 1 && all_s > ttft_s) text += ", " + fixed(static_cast<double>(generated - 1) / (all_s - ttft_s), 1) + " tok/s";
  if (const std::optional<double> per_step = number_at(record, "tokens_per_step"); per_step && *per_step > 0)
    text += ", " + fixed(*per_step, 1) + " tokens per step";
  return text + ", " + fixed(all_s, 1) + " s in all" + client_text(record);
}

RequestLines::RequestLines(EventHub &hub, LogBook &log)
    : log_(log), listening_(hub.on_engine_event([this](std::string_view name, std::string_view data) {
        if (name == "tick") on_tick(data);
        else if (name == "request") on_request(data);
      })) {}

void RequestLines::on_tick(std::string_view json_text) {
  json::Value tick;
  if (!json::parse(json_text, tick) || !tick.is_object()) return;
  const json::Value *slots = tick.get_array("slots");
  std::set<std::string> now;
  std::vector<std::string> started;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (slots)
      for (const json::Value &slot : slots->arr) {
        const std::optional<std::string> id = string_at(slot, "request_id");
        if (!id || id->empty()) continue;
        now.insert(*id);
        if (!running_.contains(*id)) started.push_back(started_line(slot));
      }
    running_ = std::move(now);  // the ids no tick shows any more are gone: the set never grows past the slots
  }
  for (const std::string &line : started) log_.add(LogLevel::info, LogSource::requests, line);  // outside: it publishes
}

void RequestLines::on_request(std::string_view json_text) {
  json::Value record;
  if (!json::parse(json_text, record) || !record.is_object()) return;
  const std::string line = finished_line(record);
  if (line.empty()) return;
  const std::optional<std::string> finish = string_at(record, "finish");
  const bool failed = finish == "error" || finish == "abort";  // the record's finishes: stop, length, abort, error
  log_.add(failed ? LogLevel::warn : LogLevel::ok, LogSource::requests, line);
}

}  // namespace xenithium::launch::web
