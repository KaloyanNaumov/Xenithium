// Xenithium · who may use the console (access.hpp).
#include "access.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>

#include "api_error.hpp"
#include "clock.hpp"
#include "json_out.hpp"
#include "router.hpp"
#include "secrets.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::launch::web {

namespace {

constexpr size_t kMinTokenChars = 16;
constexpr size_t kMaxTokenChars = 256;
// Fewer distinct characters than this is a pattern, not a token (the app's own rule: lib/logic/access.ts badToken).
constexpr size_t kMinDistinctChars = 6;
constexpr size_t kSaltBytes = 16;
constexpr size_t kSessionBytes = 32;
constexpr int kMaxPort = 65535;

std::string random_hex(size_t bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (const unsigned char c : random_bytes(bytes)) out += {kHex[c >> 4], kHex[c & 15]};
  return out;
}

std::string hash_of(std::string_view salt, std::string_view token) { return util::sha256_hex(std::string(salt) + std::string(token)); }

std::string cookie_for(std::string_view session) {
  return std::string(AccessControl::kCookieName) + "=" + std::string(session) + "; Path=/; HttpOnly; SameSite=Strict";
}

// The host part of a Host header: "127.0.0.1:8800" -> "127.0.0.1", "[::1]:8800" -> "::1".
std::string host_part(std::string_view h) {
  if (h.starts_with('[')) {
    const size_t close = h.find(']');
    return std::string(h.substr(1, close == std::string_view::npos ? std::string_view::npos : close - 1));
  }
  const size_t colon = h.find(':');
  std::string out(h.substr(0, colon));
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::set<std::string> machine_addresses() {
  std::set<std::string> out;
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) != 0) return out;
  for (const ifaddrs *a = list; a; a = a->ifa_next) {
    if (!a->ifa_addr) continue;
    char buf[INET6_ADDRSTRLEN] = {};
    if (a->ifa_addr->sa_family == AF_INET) inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in *>(a->ifa_addr)->sin_addr, buf, sizeof buf);
    else if (a->ifa_addr->sa_family == AF_INET6) inet_ntop(AF_INET6, &reinterpret_cast<const sockaddr_in6 *>(a->ifa_addr)->sin6_addr, buf, sizeof buf);
    if (buf[0]) out.insert(buf);
  }
  freeifaddrs(list);
  return out;
}

bool is_wildcard(std::string_view host) { return host == "0.0.0.0" || host == "::" || host.empty(); }

std::string trimmed(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return std::string(s);
}

}  // namespace

std::string Bind::text() const { return (host.find(':') != std::string::npos ? "[" + host + "]" : host) + ":" + std::to_string(port); }

std::optional<Bind> parse_bind(std::string_view addr, std::string &error) {
  Bind b;
  std::string_view host = addr, port;
  if (addr.starts_with('[')) {
    const size_t close = addr.find(']');
    if (close == std::string_view::npos) {
      error = "--web " + std::string(addr) + ": an IPv6 address goes in brackets, [::1]:8800";
      return std::nullopt;
    }
    host = addr.substr(1, close - 1);
    if (close + 1 < addr.size() && addr[close + 1] == ':') port = addr.substr(close + 2);
  } else if (const size_t colon = addr.rfind(':'); colon != std::string_view::npos) {
    host = addr.substr(0, colon);
    port = addr.substr(colon + 1);
  }
  if (!host.empty()) b.host = host == "localhost" ? "127.0.0.1" : std::string(host);
  if (!port.empty()) {
    const int p = std::atoi(std::string(port).c_str());
    if (p <= 0 || p > kMaxPort || port.find_first_not_of("0123456789") != std::string_view::npos) {
      error = "--web " + std::string(addr) + ": the port must be a number from 1 to 65535 (127.0.0.1:8800)";
      return std::nullopt;
    }
    b.port = p;
  }
  b.loopback = is_loopback_address(b.host);
  return b;
}

AccessEnvironment AccessEnvironment::from_process() {
  AccessEnvironment e;
  if (const auto t = util::env_text("XEN_CONSOLE_TOKEN"); t && !t->empty()) e.token = std::string(*t);
  if (const auto a = util::env_text("XEN_CONSOLE_AUTH"); a && !a->empty()) e.auth = std::string(*a);
  const std::string hosts(util::env_text("XEN_CONSOLE_HOSTS").value_or(""));
  for (size_t at = 0; at <= hosts.size();) {
    const size_t comma = std::min(hosts.find(',', at), hosts.size());
    if (std::string h = trimmed(std::string_view(hosts).substr(at, comma - at)); !h.empty()) {
      std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      e.hosts.push_back(h);
    }
    at = comma + 1;
  }
  return e;
}

AccessRecord AccessRecord::from_json(const json::Value &v) {
  AccessRecord r;
  if (!v.is_object()) return r;
  r.auth = string_at(v, "auth");
  r.salt = string_at(v, "salt").value_or("");
  r.sha256 = string_at(v, "sha256").value_or("");
  r.changed_at_ms = int_at(v, "changed_at_ms");
  return r;
}

json::Value AccessRecord::to_json() const {
  return jobj({{"auth", jstr_or_null(auth)}, {"salt", jstr(salt)}, {"sha256", jstr(sha256)}, {"changed_at_ms", jint_or_null(changed_at_ms)}});
}

std::optional<std::string> token_problem(std::string_view token) {
  if (!token.empty() && (token.front() == ' ' || token.back() == ' ')) return "Remove the spaces at its start or end.";
  if (token.size() < kMinTokenChars) return "Use at least " + std::to_string(kMinTokenChars) + " characters.";
  if (token.size() > kMaxTokenChars) return "Use at most " + std::to_string(kMaxTokenChars) + " characters.";
  if (std::ranges::any_of(token, [](unsigned char c) { return c < 0x21 || c > 0x7e; })) return "Use letters, digits and symbols, without spaces.";
  if (std::set<char>(token.begin(), token.end()).size() < kMinDistinctChars) return "Use more different characters.";
  return std::nullopt;
}

AccessControl::AccessControl(Bind bind, AccessEnvironment env, ConsoleStore &store)
    : bind_(std::move(bind)), env_(std::move(env)), store_(store), env_salt_(random_hex(kSaltBytes)) {
  if (env_.token) env_hash_ = hash_of(env_salt_, *env_.token);
  if (is_wildcard(bind_.host)) local_addresses_ = machine_addresses();
}

AccessControl::Decision AccessControl::decision() const {
  if (env_.token) return {.auth = "token", .source = Source::environment};
  if (env_.auth == "off") return {.auth = "off", .source = Source::environment};
  const AccessRecord r = store_.get<AccessRecord>();
  if (r.auth == "off" || (r.auth == "token" && !r.sha256.empty())) return {.auth = r.auth, .source = Source::console};
  return {.auth = std::nullopt, .source = Source::none};
}

std::optional<std::string> AccessControl::refusal() const {
  if (env_.auth && *env_.auth != "off")
    return "XEN_CONSOLE_AUTH=" + *env_.auth + " is not a value the console takes: set XEN_CONSOLE_AUTH=off to run it without a token, or unset it.";
  if (env_.auth && env_.token) return "XEN_CONSOLE_AUTH=off and XEN_CONSOLE_TOKEN are both set: unset one of them.";
  if (env_.token)
    if (const std::optional<std::string> p = token_problem(*env_.token)) return "XEN_CONSOLE_TOKEN cannot be used: " + *p;
  if (!bind_.loopback && !decision().auth)
    return "xenithium-launch --web " + bind_.text() +
           " listens beyond this machine, and nobody has decided about a console token. Set XEN_CONSOLE_TOKEN (16 to 256 characters) in "
           "console.env (scripts/console.sh start makes the file with one) or the environment, or XEN_CONSOLE_AUTH=off to leave the console "
           "open; or start it once on " +
           std::string(kDefaultBind) + " and set a token under Keys.";
  return std::nullopt;
}

bool AccessControl::token_required() const { return decision().auth == "token"; }

bool AccessControl::token_matches(std::string_view token) const {
  if (env_.token) return util::equal_constant_time(hash_of(env_salt_, token), env_hash_);
  const AccessRecord r = store_.get<AccessRecord>();
  return !r.sha256.empty() && util::equal_constant_time(hash_of(r.salt, token), r.sha256);
}

bool AccessControl::host_allowed(std::string_view host) const {
  const std::string h = host_part(host);
  if (h.empty()) return false;
  if (h == "localhost" || is_loopback_address(h)) return true;
  if (h == bind_.host) return true;
  if (is_wildcard(bind_.host) && local_addresses_.contains(h)) return true;
  return std::ranges::find(env_.hosts, h) != env_.hosts.end();
}

void AccessControl::check_host(const http::Request &req) const {
  const std::string *host = req.header("host");
  if (!host || !host_allowed(*host))
    throw ApiError(status::kMisdirected, "misdirected",
                   "The console does not answer to " + (host ? "\"" + *host + "\"" : std::string("a request without a Host")) +
                       ". Open it by its address, or add the name to XEN_CONSOLE_HOSTS in console.env and restart the console.");
}

void AccessControl::check_write_header(const http::Request &req) const {
  if (req.method == "GET" || req.method == "HEAD") return;
  const std::string *mark = req.header("x-xenithium-console");
  if (!mark || *mark != "1") throw ApiError(status::kForbidden, "forbidden", "This request did not come from the console.");
}

std::optional<std::string> AccessControl::session_of(const http::Request &req) const {
  const std::string *cookies = req.header("cookie");
  if (!cookies) return std::nullopt;
  const std::string key = std::string(kCookieName) + "=";
  for (std::string_view rest = *cookies; !rest.empty();) {
    const size_t semi = rest.find(';');
    const std::string item = trimmed(rest.substr(0, semi));
    if (item.starts_with(key)) return item.substr(key.size());
    if (semi == std::string_view::npos) break;
    rest.remove_prefix(semi + 1);
  }
  return std::nullopt;
}

bool AccessControl::signed_in(const http::Request &req) const {
  const std::optional<std::string> s = session_of(req);
  if (!s) return false;
  std::lock_guard<std::mutex> g(mu_);
  return sessions_.contains(*s);
}

void AccessControl::check_session(const http::Request &req) const {
  if (token_required() && !signed_in(req)) throw ApiError(status::kUnauthorized, "unauthorized", "Sign in with the console token.");
}

std::string AccessControl::new_session_locked() {
  const std::string s = random_hex(kSessionBytes);
  sessions_.insert(s);
  return cookie_for(s);
}

std::string AccessControl::sign_in(std::string_view token, const Peer &peer) {
  const auto now = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> g(mu_);
    if (const auto it = failures_.find(peer.address); it != failures_.end() && it->second.count >= kFreeAttempts) {
      const auto wait = std::min<std::chrono::seconds>(kMaxBackoff, std::chrono::seconds(it->second.count - kFreeAttempts + 1));
      if (const auto left = it->second.last + wait - now; left > std::chrono::steady_clock::duration::zero()) {
        const auto left_s = std::chrono::duration_cast<std::chrono::seconds>(left).count() + 1;
        throw ApiError(status::kTooManyRequests, "too_many_attempts",
                       "Too many wrong tokens from this address. Wait " + std::to_string(left_s) + " s, then try again.");
      }
    }
  }
  const bool ok = !token_required() || token_matches(token);
  std::lock_guard<std::mutex> g(mu_);
  if (!ok) {
    Failures &f = failures_[peer.address];
    ++f.count;
    f.last = now;
    throw ApiError(status::kUnauthorized, "unauthorized", "That token is not the console token. Check it and try again.");
  }
  failures_.erase(peer.address);
  return new_session_locked();
}

std::string AccessControl::sign_out(const http::Request &req) {
  if (const std::optional<std::string> s = session_of(req)) {
    std::lock_guard<std::mutex> g(mu_);
    sessions_.erase(*s);
  }
  return std::string(kCookieName) + "=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict";
}

json::Value AccessControl::describe(const http::Request &req) const {
  const Decision d = decision();
  const AccessRecord r = store_.get<AccessRecord>();
  std::optional<std::string> reason;
  if (env_.token) reason = "XEN_CONSOLE_TOKEN comes from console.env (or the environment). Change it there and run scripts/console.sh restart.";
  else if (env_.auth) reason = "XEN_CONSOLE_AUTH=off comes from console.env (or the environment). Change it there and run scripts/console.sh restart.";
  const bool token = d.auth == "token";
  return jobj({{"bind", jstr(bind_.text())},
               {"loopback_only", jbool(bind_.loopback)},
               {"auth", jstr(token ? "token" : "off")},
               {"source", jstr(d.source == Source::environment ? "environment" : d.source == Source::console ? "console" : "default")},
               {"can_change", jbool(!reason)},
               {"cannot_change_reason", jstr_or_null(reason)},
               {"signed_in", jbool(token && signed_in(req))},
               {"changed_at_ms", d.source == Source::console ? jint_or_null(r.changed_at_ms) : jnull()}});
}

json::Value AccessControl::change(const json::Value &body, const http::Request &req, const Peer &peer, std::optional<std::string> &cookie) {
  if (env_.token || env_.auth) throw ApiError(status::kForbidden, "forbidden", string_at(describe(req), "cannot_change_reason").value_or(""));
  // With no token, only this machine may set one: nobody on the network can lock the operator out.
  if (!token_required() && !peer.loopback)
    throw ApiError(status::kForbidden, "forbidden", "Only this machine can change access while no token is set. Open the console on the machine itself.");
  const std::optional<std::string> auth = string_at(body, "auth");
  AccessRecord r;
  r.changed_at_ms = unix_now_ms();
  if (auth == "off") {
    if (!bind_.loopback && !bool_at(body, "confirm_open").value_or(false))
      throw ApiError(status::kConflict, "confirm_needed", "The console listens on the network. Confirm to open it.");
    r.auth = "off";
    store_.put(r);
    std::lock_guard<std::mutex> g(mu_);
    sessions_.clear();
  } else if (auth == "token") {
    const std::string token = string_at(body, "token").value_or("");
    if (const std::optional<std::string> p = token_problem(token)) throw ApiError(status::kBadRequest, "invalid", *p);
    r.auth = "token";
    r.salt = random_hex(kSaltBytes);
    r.sha256 = hash_of(r.salt, token);
    store_.put(r);
    std::lock_guard<std::mutex> g(mu_);
    sessions_.clear();  // a new token ends every other session and keeps the browser that set it
    cookie = new_session_locked();
  } else {
    throw ApiError(status::kBadRequest, "invalid", "auth must be \"token\" (with a token) or \"off\".");
  }
  http::Request with_session = req;
  if (cookie) with_session.headers.push_back({.name = "cookie", .value = cookie->substr(0, cookie->find(';'))});
  return describe(with_session);
}

}  // namespace xenithium::launch::web
