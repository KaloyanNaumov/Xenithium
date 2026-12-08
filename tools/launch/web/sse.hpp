// Xenithium · server-sent events for the console: the frame of one event, and a parser of a stream into (event name,
// data) pairs - the relay of the engine's own stream needs the names (tick, state, alert, request), which the
// benchmark's splitter drops.
#pragma once

#include <functional>
#include <string>
#include <string_view>

namespace xenithium::launch::web {

// "event: NAME\ndata: LINE\n...\n\n": every line of `data` on a data: line of its own.
[[nodiscard]] std::string sse_frame(std::string_view event, std::string_view data);
// A comment line (": hb\n\n"): keeps a quiet stream open through proxies; clients ignore it.
[[nodiscard]] std::string sse_comment(std::string_view text);

class SseParser {
 public:
  using OnEvent = std::function<void(std::string_view event, std::string_view data)>;
  // Feeds stream bytes; every event they complete goes to on_event ("message" when it named none). Comments and
  // events without data are skipped; "\n", "\r\n" and "\r" end lines.
  void feed(std::string_view bytes, const OnEvent &on_event);

 private:
  void line(std::string_view l, const OnEvent &on_event);

  std::string partial_;
  std::string event_;
  std::string data_;
  bool has_data_ = false;
  bool after_cr_ = false;  // the last byte was '\r': a '\n' right after it ends nothing more
};

}  // namespace xenithium::launch::web
