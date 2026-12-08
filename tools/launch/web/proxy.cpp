// Xenithium · what the engine proxy forwards (proxy.hpp).
#include "proxy.hpp"

#include <algorithm>
#include <cctype>

namespace xenithium::launch::web {

namespace {

std::string lower(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

constexpr std::string_view kNotForwarded[] = {
    // hop by hop (RFC 9110 section 7.6.1) and the framing the proxy sets itself
    "connection", "keep-alive", "proxy-connection", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
    "expect",
    // who the browser is: the console speaks for it
    "authorization", "cookie", "x-xenithium-client", "x-xenithium-console",
    // the body passes through as it is
    "accept-encoding"};

constexpr std::string_view kAnswerHeaders[] = {"retry-after", "x-xenithium-request-id", "cache-control"};

}  // namespace

std::vector<std::pair<std::string, std::string>> forwarded_headers(const std::vector<http::Header> &browser) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const http::Header &h : browser)
    if (std::ranges::find(kNotForwarded, lower(h.name)) == std::end(kNotForwarded)) out.emplace_back(h.name, h.value);
  return out;
}

HeaderList answer_headers(const std::vector<std::pair<std::string, std::string>> &engine) {
  HeaderList out;
  for (const auto &[name, value] : engine)
    if (std::ranges::find(kAnswerHeaders, lower(name)) != std::end(kAnswerHeaders)) out.emplace_back(name, value);
  return out;
}

}  // namespace xenithium::launch::web
