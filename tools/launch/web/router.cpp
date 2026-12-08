// Xenithium · the console's routes (router.hpp).
#include "router.hpp"

#include <cstdio>

#include "json_out.hpp"

namespace xenithium::launch::web {

namespace {

constexpr std::string_view kJson = "application/json";

std::vector<std::string_view> split_path(std::string_view path) {
  std::vector<std::string_view> out;
  size_t at = path.starts_with('/') ? 1 : 0;
  while (at <= path.size()) {
    const size_t slash = path.find('/', at);
    const size_t end = slash == std::string_view::npos ? path.size() : slash;
    out.push_back(path.substr(at, end - at));
    if (slash == std::string_view::npos) break;
    at = slash + 1;
  }
  return out;
}

int hex_value(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

}  // namespace

std::string percent_decode(std::string_view s, bool plus_is_space) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '+' && plus_is_space) {
      out += ' ';
    } else if (s[i] == '%' && i + 2 < s.size() && hex_value(s[i + 1]) >= 0 && hex_value(s[i + 2]) >= 0) {
      out += static_cast<char>(hex_value(s[i + 1]) * 16 + hex_value(s[i + 2]));
      i += 2;
    } else {
      out += s[i];
    }
  }
  return out;
}

std::optional<std::string> query_value(std::string_view query, std::string_view name) {
  while (!query.empty()) {
    const size_t amp = query.find('&');
    const std::string_view pair = query.substr(0, amp);
    const size_t eq = pair.find('=');
    if (percent_decode(pair.substr(0, eq), true) == name)
      return eq == std::string_view::npos ? std::string() : percent_decode(pair.substr(eq + 1), true);
    if (amp == std::string_view::npos) break;
    query.remove_prefix(amp + 1);
  }
  return std::nullopt;
}

std::string Call::param(std::string_view name) const {
  for (const auto &[k, v] : params)
    if (k == name) return v;
  return {};
}

std::optional<std::string> Call::query(std::string_view name) const { return query_value(req.query, name); }

json::Value Call::body() const {
  if (req.body.empty()) return json::Value::object();
  json::Value v;
  std::string err;
  if (!json::parse(req.body, v, &err) || !v.is_object())
    throw ApiError(status::kBadRequest, "invalid", "The request body is not a JSON object" + (err.empty() ? std::string() : " (" + err + ")") + ". Send one.");
  return v;
}

void Router::add(std::string_view method, std::string_view pattern, RouteHandler handler) {
  Route r{.method = std::string(method), .segments = {}, .handler = std::move(handler)};
  for (const std::string_view seg : split_path(pattern)) {
    if (seg.starts_with('{') && seg.ends_with('}')) r.segments.push_back(std::string(seg.substr(1, seg.size() - 2)));
    else r.segments.push_back("=" + std::string(seg));  // a literal: '=' cannot start a parameter's name
  }
  routes_.push_back(std::move(r));
}

bool Router::match(const Route &r, const std::vector<std::string_view> &path, std::vector<std::pair<std::string, std::string>> &params) {
  params.clear();
  for (size_t i = 0; i < r.segments.size(); ++i) {
    const std::string &seg = r.segments[i];
    if (seg.ends_with("...")) {  // the rest of the path, as it came (a proxied path keeps its own encoding)
      std::string rest;
      for (size_t j = i; j < path.size(); ++j) rest += (j == i ? "" : "/") + std::string(path[j]);
      params.emplace_back(seg.substr(0, seg.size() - 3), rest);
      return true;
    }
    if (i >= path.size()) return false;
    if (seg.starts_with('=')) {
      if (path[i] != std::string_view(seg).substr(1)) return false;
    } else {
      if (path[i].empty()) return false;
      params.emplace_back(seg, percent_decode(path[i]));
    }
  }
  return r.segments.size() == path.size();
}

bool Router::dispatch(const http::Request &req, const Peer &peer, Response &res) const {
  const std::vector<std::string_view> path = split_path(req.path);
  const std::string method = req.method == "HEAD" ? "GET" : req.method;
  std::string allowed;
  std::vector<std::pair<std::string, std::string>> params;
  for (const Route &r : routes_) {
    if (!match(r, path, params)) continue;
    if (r.method != method) {
      if (allowed.find(r.method) == std::string::npos) allowed += (allowed.empty() ? "" : ", ") + r.method;
      continue;
    }
    Call call{.req = req, .peer = peer, .res = res, .params = params};
    try {
      r.handler(call);
    } catch (const ApiError &e) {
      if (!res.started()) reply_error(res, e);
    } catch (const std::exception &e) {
      if (!res.started())
        reply_error(res, ApiError(status::kInternal, "internal", std::string("The console failed: ") + e.what() + ". Open the log for the cause."));
    }
    return true;
  }
  if (allowed.empty()) return false;
  if (allowed.find("GET") != std::string::npos) allowed += ", HEAD";
  const ApiError e(status::kMethodNotAllowed, "method_not_allowed", req.method + " is not allowed on " + req.path + ". Use " + allowed + ".");
  reply_json(res, e.http_status(), jobj({{"error", jobj({{"code", jstr(e.code())}, {"message", jstr(e.what())}, {"details", jnull()}})}}), {{"Allow", allowed}});
  return true;
}

bool reply_json(Response &res, int http_status, const json::Value &body, const HeaderList &headers) {
  HeaderList h = headers;
  h.emplace_back("Cache-Control", "no-store");
  return res.send(http_status, kJson, json::dump(body), h);
}

bool reply_error(Response &res, const ApiError &e) {
  const json::Value body =
      jobj({{"error", jobj({{"code", jstr(e.code())}, {"message", jstr(e.what())}, {"details", e.details() ? jstr(*e.details()) : jnull()}})}});
  HeaderList h;
  if (e.http_status() == status::kUnauthorized) h.emplace_back("WWW-Authenticate", "Cookie");
  return reply_json(res, e.http_status(), body, h);
}

bool reply_no_content(Response &res, const HeaderList &headers) { return res.send(status::kNoContent, "", "", headers); }

}  // namespace xenithium::launch::web
