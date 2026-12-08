// Xenithium · server-sent events for the console (sse.hpp).
#include "sse.hpp"

namespace xenithium::launch::web {

std::string sse_frame(std::string_view event, std::string_view data) {
  std::string out = "event: " + std::string(event) + "\n";
  size_t at = 0;
  while (true) {
    const size_t nl = data.find('\n', at);
    out += "data: ";
    out += data.substr(at, nl == std::string_view::npos ? std::string_view::npos : nl - at);
    out += "\n";
    if (nl == std::string_view::npos) break;
    at = nl + 1;
  }
  out += "\n";
  return out;
}

std::string sse_comment(std::string_view text) { return ": " + std::string(text) + "\n\n"; }

void SseParser::feed(std::string_view bytes, const OnEvent &on_event) {
  for (const char c : bytes) {
    if (c == '\n' && after_cr_) {  // the "\n" of a "\r\n": the line ended at the '\r'
      after_cr_ = false;
      continue;
    }
    after_cr_ = c == '\r';
    if (c == '\n' || c == '\r') {
      line(partial_, on_event);
      partial_.clear();
    } else {
      partial_ += c;
    }
  }
}

void SseParser::line(std::string_view l, const OnEvent &on_event) {
  if (l.empty()) {  // the blank line ends an event
    if (has_data_) on_event(event_.empty() ? std::string_view("message") : std::string_view(event_), data_);
    event_.clear();
    data_.clear();
    has_data_ = false;
    return;
  }
  if (l.front() == ':') return;  // a comment
  const size_t colon = l.find(':');
  const std::string_view field = l.substr(0, colon);
  std::string_view value = colon == std::string_view::npos ? std::string_view() : l.substr(colon + 1);
  if (value.starts_with(' ')) value.remove_prefix(1);
  if (field == "event") {
    event_ = value;
  } else if (field == "data") {
    if (has_data_) data_ += '\n';
    data_ += value;
    has_data_ = true;
  }
}

}  // namespace xenithium::launch::web
