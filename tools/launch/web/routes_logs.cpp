// Xenithium · the log and the activity: GET /api/logs?limit=&before_id= (newest last) and GET /api/activity?limit=
// (newest first); the module also writes a log line per request the engine serves (request_lines.hpp).
#include <algorithm>
#include <cstdlib>
#include <memory>

#include "console.hpp"
#include "json_out.hpp"
#include "modules.hpp"
#include "request_lines.hpp"

namespace xenithium::launch::web {

namespace {

constexpr int64_t kDefaultLogLines = 500;
constexpr int64_t kDefaultActivity = 50;

int64_t limit_of(const Call &call, int64_t fallback, int64_t most) {
  const std::optional<std::string> q = call.query("limit");
  const int64_t n = q ? std::atoll(q->c_str()) : fallback;
  if (n <= 0) throw ApiError(status::kBadRequest, "invalid", "limit must be a number from 1 to " + std::to_string(most) + ".");
  return std::min(n, most);
}

}  // namespace

void add_logs_routes(Router &router, Console &c) {
  // A line per request in the log once the console runs. Its holder lives in the worker list, which goes after stop()
  // has ended the relay: no engine event can reach it after it is gone.
  const auto request_lines = std::make_shared<std::unique_ptr<RequestLines>>();
  c.add_worker({.begin = [request_lines, &c] { *request_lines = std::make_unique<RequestLines>(c.events, c.log); }, .end = {}});
  router.add("GET", "/api/logs", [&c](Call &call) {
    const int64_t limit = limit_of(call, kDefaultLogLines, static_cast<int64_t>(LogBook::kKeptLines));
    std::optional<int64_t> before;
    if (const std::optional<std::string> b = call.query("before_id")) before = std::atoll(b->c_str());
    json::Value lines = jarr();
    for (const LogLine &l : c.log.lines(static_cast<size_t>(limit), before)) lines.push(l.to_json());
    reply_json(call.res, status::kOk, jobj({{"lines", lines}}));
  });

  router.add("GET", "/api/activity", [&c](Call &call) {
    const int64_t limit = limit_of(call, kDefaultActivity, static_cast<int64_t>(ActivityLog::kKeptEntries));
    json::Value entries = jarr();
    for (const Activity &a : c.activity.entries(static_cast<size_t>(limit))) entries.push(a.to_json());
    reply_json(call.res, status::kOk, jobj({{"entries", entries}}));
  });
}

}  // namespace xenithium::launch::web
