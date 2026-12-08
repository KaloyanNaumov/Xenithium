// Xenithium · a log line per request the engine serves (source `requests`): when it starts (the first tick whose slots
// show it) and when it ends (the engine's `request` event). The server's own status lines come every few seconds and
// only while it is busy; these say which request came, how long its prompt was and how it went.
#pragma once

#include <mutex>
#include <set>
#include <string>
#include <string_view>

#include "events.hpp"
#include "logbook.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// "request chatcmpl-1 on slot 2: reading a 12,288-token prompt (client alice)" from a tick's slot; "" when the slot
// names no request (a stream without the admin's view).
[[nodiscard]] std::string started_line(const json::Value &slot);
// "request chatcmpl-1 done (stop): 12,288 prompt tokens (8,192 from cache) + 512 generated; first token 0.42 s,
// 85.3 tok/s, 2.6 tokens per step, 6.4 s in all (client alice)" from a finished-request record.
[[nodiscard]] std::string finished_line(const json::Value &record);

class RequestLines {
 public:
  RequestLines(EventHub &hub, LogBook &log);
  RequestLines(const RequestLines &) = delete;
  RequestLines &operator=(const RequestLines &) = delete;

 private:
  void on_tick(std::string_view json_text);
  void on_request(std::string_view json_text);

  LogBook &log_;
  std::mutex mu_;
  std::set<std::string> running_{};  // the request ids the last tick showed: a new one is a start
  EventHub::Subscription listening_;  // last: it ends before the members its listener uses
};

}  // namespace xenithium::launch::web
