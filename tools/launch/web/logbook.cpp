// Xenithium · the console's log (logbook.hpp).
#include "logbook.hpp"

#include <algorithm>
#include <ctime>
#include <filesystem>
#include <fstream>

#include "clock.hpp"
#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

// The local date of a time, "2026-12-07": one log file per day.
std::string local_date(int64_t at_ms) {
  const std::time_t t = static_cast<std::time_t>(at_ms / 1000);
  std::tm tm{};
  localtime_r(&t, &tm);
  char buf[16];
  std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
  return buf;
}

std::string local_time(int64_t at_ms) {
  const std::time_t t = static_cast<std::time_t>(at_ms / 1000);
  std::tm tm{};
  localtime_r(&t, &tm);
  char buf[16];
  std::strftime(buf, sizeof buf, "%H:%M:%S", &tm);
  return buf;
}

}  // namespace

std::string_view name_of(LogLevel l) {
  switch (l) {
    case LogLevel::info: return "info";
    case LogLevel::ok: return "ok";
    case LogLevel::warn: return "warn";
    case LogLevel::error: return "error";
  }
  return "info";
}

std::string_view name_of(LogSource s) {
  switch (s) {
    case LogSource::server: return "server";
    case LogSource::console: return "console";
    case LogSource::bench: return "bench";
    case LogSource::requests: return "requests";
  }
  return "console";
}

LogLevel level_of_server_line(std::string_view text, LogLevel previous) {
  if (is_stack_frame_line(text)) return previous;
  switch (tone_of(text)) {
    case LogTone::error: return LogLevel::error;
    case LogTone::warning: return LogLevel::warn;
    case LogTone::ready: return LogLevel::ok;
    case LogTone::server:
    case LogTone::plain: return LogLevel::info;
  }
  return LogLevel::info;
}

json::Value LogLine::to_json() const {
  return jobj({{"id", jint(id)}, {"at_ms", jint(at_ms)}, {"level", jstr(name_of(level))}, {"source", jstr(name_of(source))}, {"text", jstr(text)}});
}

LogBook::LogBook(EventHub &hub, std::string logs_dir) : hub_(hub), logs_dir_(std::move(logs_dir)) {}

void LogBook::keep(LogLevel level, LogSource source, std::string text) {
  LogLine l{.id = 0, .at_ms = unix_now_ms(), .level = level, .source = source, .text = std::move(text)};
  {
    std::lock_guard<std::mutex> g(mu_);
    l.id = next_id_++;
    lines_.push_back(l);
    while (lines_.size() > kKeptLines) lines_.pop_front();
  }
  hub_.publish("log", l.to_json());
  if (source != LogSource::server) append_to_file(l);  // the server's lines are in its own log file already
}

void LogBook::append_to_file(const LogLine &l) const {
  if (logs_dir_.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(logs_dir_, ec);
  std::ofstream f(std::filesystem::path(logs_dir_) / (local_date(l.at_ms) + ".log"), std::ios::app);
  f << local_time(l.at_ms) << " " << name_of(l.source) << " " << name_of(l.level) << " " << l.text << "\n";
}

void LogBook::add(LogLevel level, LogSource source, std::string_view text) { keep(level, source, std::string(text)); }

void LogBook::follow_server_log(const std::string &path) {
  std::lock_guard<std::mutex> g(mu_);
  server_log_.reset(path);
  server_seen_ = server_log_.total;
  server_level_ = LogLevel::info;
}

std::vector<std::string> LogBook::poll_server_log() {
  std::vector<std::string> fresh;
  std::vector<LogLevel> levels;
  {
    std::lock_guard<std::mutex> g(mu_);
    server_log_.poll();
    const size_t added = std::min(server_log_.total - server_seen_, server_log_.lines.size());
    server_seen_ = server_log_.total;
    fresh.assign(server_log_.lines.end() - static_cast<std::ptrdiff_t>(added), server_log_.lines.end());
    for (const std::string &t : fresh) {
      server_level_ = level_of_server_line(t, server_level_);
      levels.push_back(server_level_);
    }
  }
  for (size_t i = 0; i < fresh.size(); ++i) keep(levels[i], LogSource::server, fresh[i]);
  return fresh;
}

std::vector<LogLine> LogBook::lines(size_t limit, std::optional<int64_t> before_id) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<LogLine> out;
  for (auto it = lines_.rbegin(); it != lines_.rend() && out.size() < limit; ++it)
    if (!before_id || it->id < *before_id) out.push_back(*it);
  std::reverse(out.begin(), out.end());
  return out;
}

std::vector<std::string> LogBook::server_tail(size_t n) const {
  std::lock_guard<std::mutex> g(mu_);
  const size_t k = std::min(n, server_log_.lines.size());
  return {server_log_.lines.end() - static_cast<std::ptrdiff_t>(k), server_log_.lines.end()};
}

}  // namespace xenithium::launch::web
