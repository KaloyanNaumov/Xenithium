// Xenithium · the console's routes: method + path pattern -> handler. A pattern's segments are literals, `{name}` (one
// segment) or a last `{name...}` (the rest of the path, slashes included): "/api/settings/{model_id}",
// "/engine/{path...}". HEAD runs the GET handler (the server then sends the head only). A handler answers through the
// Call, or throws ApiError, which becomes {"error": {"code", "message", "details"}}.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "api_error.hpp"
#include "http_server.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// What a handler gets: the request, the peer, the answer to write, the pattern's values.
struct Call {
  const http::Request &req;
  const Peer &peer;
  Response &res;
  std::vector<std::pair<std::string, std::string>> params{};

  // A `{name}` of the pattern, percent-decoded ("" when the pattern has none of that name).
  [[nodiscard]] std::string param(std::string_view name) const;
  // A query parameter, percent-decoded; nullopt when absent.
  [[nodiscard]] std::optional<std::string> query(std::string_view name) const;
  // The body as a JSON object; ApiError 400 `invalid` when it is not one. An empty body reads as {}.
  [[nodiscard]] json::Value body() const;
};

using RouteHandler = std::function<void(Call &)>;

class Router {
 public:
  void add(std::string_view method, std::string_view pattern, RouteHandler handler);
  // Runs the route of the request's method and path. False when no pattern matches the path (the caller answers);
  // a path with routes for other methods gets 405 with Allow.
  bool dispatch(const http::Request &req, const Peer &peer, Response &res) const;

 private:
  struct Route {
    std::string method;
    std::vector<std::string> segments;  // "name" for {name}, "name..." for the rest
    RouteHandler handler;
  };
  static bool match(const Route &r, const std::vector<std::string_view> &path, std::vector<std::pair<std::string, std::string>> &params);
  std::vector<Route> routes_;
};

// Answers.
bool reply_json(Response &res, int http_status, const json::Value &body, const HeaderList &headers = {});
bool reply_error(Response &res, const ApiError &e);
bool reply_no_content(Response &res, const HeaderList &headers = {});

// %XX decoded; '+' as a space only in a query string (in a path it is itself).
[[nodiscard]] std::string percent_decode(std::string_view s, bool plus_is_space = false);
// The value of `name` in a query string "a=1&b=2" (decoded); nullopt when absent.
[[nodiscard]] std::optional<std::string> query_value(std::string_view query, std::string_view name);

}  // namespace xenithium::launch::web
