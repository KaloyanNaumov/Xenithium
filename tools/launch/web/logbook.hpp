// Xenithium · the console's log (GET /api/logs, the `log` event): the server's own output, followed from its log file,
// and the lines the console and benchmarks write, which also go to models/console/logs/<date>.log. Every line gets an
// id (newest highest), a time, a level and its source.
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "events.hpp"
#include "log_tail.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

enum class LogLevel { info, ok, warn, error };
enum class LogSource { server, console, bench, requests };

[[nodiscard]] std::string_view name_of(LogLevel l);
[[nodiscard]] std::string_view name_of(LogSource s);
// A server line's level from its words (the launcher's own reading: log_tail.hpp). A stack frame takes the level of the
// line before it (`previous`: the report it belongs to).
[[nodiscard]] LogLevel level_of_server_line(std::string_view text, LogLevel previous);

struct LogLine {
  int64_t id = 0;
  int64_t at_ms = 0;
  LogLevel level = LogLevel::info;
  LogSource source = LogSource::console;
  std::string text{};
  [[nodiscard]] json::Value to_json() const;
};

class LogBook {
 public:
  // Lines kept in memory for GET /api/logs; older ones stay in the files.
  static constexpr size_t kKeptLines = 5000;

  // logs_dir: where console and benchmark lines are written (models/console/logs); "" = nowhere (tests).
  LogBook(EventHub &hub, std::string logs_dir);

  // A console or benchmark line: kept, published as `log`, appended to logs/<date>.log.
  void add(LogLevel level, LogSource source, std::string_view text);
  // Follows a server log from its start (a new launch, or a server found at start-up).
  void follow_server_log(const std::string &path);
  // Reads what the server wrote since the last call: each line kept and published. Returns the new lines' text.
  std::vector<std::string> poll_server_log();
  // The newest lines, newest last: at most `limit`, all older than `before_id` when given.
  [[nodiscard]] std::vector<LogLine> lines(size_t limit, std::optional<int64_t> before_id) const;
  // The last `n` lines of the server's log as it wrote them (the reason a launch failed is among them).
  [[nodiscard]] std::vector<std::string> server_tail(size_t n) const;

 private:
  void keep(LogLevel level, LogSource source, std::string text);
  void append_to_file(const LogLine &l) const;

  EventHub &hub_;
  std::string logs_dir_;
  mutable std::mutex mu_;
  std::deque<LogLine> lines_;
  int64_t next_id_ = 1;
  LogTail server_log_;
  size_t server_seen_ = 0;                  // server_log_.total when last polled
  LogLevel server_level_ = LogLevel::info;  // the level of the server's last line (a stack frame after it takes it)
};

}  // namespace xenithium::launch::web
