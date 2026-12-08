// Xenithium · what the engine proxy forwards: the method and path pairs of engine-endpoints.md the console calls
// (the request trace and the devices endpoint left out; the event stream is relayed, not forwarded), and which headers
// cross it in each direction. Kept apart from the route so the tests read the same lists.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "http_server.hpp"
#include "xenithium/server/http.hpp"

namespace xenithium::launch::web {

struct ProxiedEndpoint {
  std::string_view method;
  std::string_view path;  // a router pattern under /engine
};

inline constexpr ProxiedEndpoint kProxiedEndpoints[] = {
    {"POST", "/v1/chat/completions"},   // X1, with the generation trace's plain form
    {"POST", "/v1/completions"},        // X2
    {"POST", "/v1/responses"},          // X3
    {"GET", "/health"},                 // X4
    {"GET", "/ping"},                   // X4
    {"GET", "/version"},                // X4
    {"GET", "/v1/models"},              // X5
    {"GET", "/v1/models/{id}"},         // X5, arch and weights_id
    {"GET", "/metrics"},                // X6
    {"GET", "/xenithium/v1/status"},    // status endpoint
    {"GET", "/xenithium/v1/config"},    // config endpoint
    {"GET", "/xenithium/v1/stats"},     // stats endpoint
    {"GET", "/xenithium/v1/requests"},  // requests log
    {"POST", "/xenithium/v1/drain"},    // drain endpoint
};

// The browser's request headers the engine gets: all but the hop-by-hop ones, Host and Content-Length (the proxy sets
// its own), the browser's Authorization, Cookie and X-Xenithium-Client (the console adds the admin token and the
// client name itself), the console's own X-Xenithium-Console, and Accept-Encoding (the body passes through as it is).
[[nodiscard]] std::vector<std::pair<std::string, std::string>> forwarded_headers(const std::vector<http::Header> &browser);
// The engine's answer headers the browser gets: those the console reads (Retry-After, X-Xenithium-Request-Id,
// Cache-Control); the framing is the console's own.
[[nodiscard]] HeaderList answer_headers(const std::vector<std::pair<std::string, std::string>> &engine);

}  // namespace xenithium::launch::web
