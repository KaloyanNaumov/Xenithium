// Xenithium · who may use the console. The console can launch and stop processes and its
// proxy adds the engine's admin token, so it guards itself:
//   - a console token, off by default on loopback; set under Keys (PUT /api/access, its salted SHA-256 kept in
//     console.json) or with XEN_CONSOLE_TOKEN; turned off everywhere with XEN_CONSOLE_AUTH=off or under Keys. The
//     environment wins and the Keys screen cannot change it. Listening beyond loopback with nothing decided, the
//     console refuses to start.
//   - a session cookie (HttpOnly, SameSite=Strict) after POST /api/session: EventSource cannot send headers.
//   - after 5 wrong tokens from one address, 1 s more for each next try, up to 30 s.
//   - every request but GET and HEAD carries X-Xenithium-Console: 1 (other origins cannot send it without CORS).
//   - a Host that is not a bound address, localhost or a name in XEN_CONSOLE_HOSTS gets 421 (DNS rebinding).
#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "http_server.hpp"
#include "store.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// Where the console listens: `--web ADDR` ("127.0.0.1:8800", "0.0.0.0:8800", "[::1]:8800", "localhost", ":9000").
struct Bind {
  std::string host = "127.0.0.1";
  int port = 8800;
  bool loopback = true;
  [[nodiscard]] std::string text() const;  // as the access body shows it: "127.0.0.1:8800"
};
inline constexpr std::string_view kDefaultBind = "127.0.0.1:8800";
// nullopt with `error` naming the value and the form it takes.
[[nodiscard]] std::optional<Bind> parse_bind(std::string_view addr, std::string &error);

// What the launcher's environment decides (read once, at start).
struct AccessEnvironment {
  std::optional<std::string> token{};  // XEN_CONSOLE_TOKEN
  std::optional<std::string> auth{};  // XEN_CONSOLE_AUTH: "off" is the only value it takes
  std::vector<std::string> hosts{};  // XEN_CONSOLE_HOSTS: names besides the bound address and localhost, comma separated
  [[nodiscard]] static AccessEnvironment from_process();
};

// The `access` section of console.json.
struct AccessRecord {
  static constexpr std::string_view kSection = "access";
  std::optional<std::string> auth{};  // "token" | "off"; nullopt = nobody decided
  std::string salt{};  // hex; the token is kept as sha256(salt + token)
  std::string sha256{};
  std::optional<int64_t> changed_at_ms{};
  [[nodiscard]] static AccessRecord from_json(const json::Value &v);
  [[nodiscard]] json::Value to_json() const;
};

// A token the console takes: 16 to 256 characters, no spaces. nullopt = fine; else what is wrong, in the app's words.
[[nodiscard]] std::optional<std::string> token_problem(std::string_view token);

class AccessControl {
 public:
  static constexpr std::string_view kCookieName = "xen_console_session";
  static constexpr int kFreeAttempts = 5;
  static constexpr std::chrono::seconds kMaxBackoff{30};

  AccessControl(Bind bind, AccessEnvironment env, ConsoleStore &store);

  // Why the console must not start with these settings; nullopt = it may.
  [[nodiscard]] std::optional<std::string> refusal() const;

  // The checks before any route. Throw ApiError: 421 (Host), 403 (a write without X-Xenithium-Console), 401 (no
  // session while a token is required; skipped when needs_session is false).
  void check_host(const http::Request &req) const;
  void check_write_header(const http::Request &req) const;
  void check_session(const http::Request &req) const;

  [[nodiscard]] bool token_required() const;
  [[nodiscard]] bool signed_in(const http::Request &req) const;

  // POST /api/session: the Set-Cookie value for a right token (or when no token is required). ApiError 401 for a
  // wrong one, 429 while the address must wait.
  [[nodiscard]] std::string sign_in(std::string_view token, const Peer &peer);
  // DELETE /api/session: the Set-Cookie value that removes the cookie.
  [[nodiscard]] std::string sign_out(const http::Request &req);
  // GET /api/access.
  [[nodiscard]] json::Value describe(const http::Request &req) const;
  // PUT /api/access: the new access; `cookie` gets a session for this browser when a token was set.
  [[nodiscard]] json::Value change(const json::Value &body, const http::Request &req, const Peer &peer, std::optional<std::string> &cookie);

 private:
  enum class Source { none, console, environment };
  struct Decision {
    std::optional<std::string> auth{};  // "token" | "off"; nullopt = nobody decided
    Source source = Source::none;
  };
  [[nodiscard]] Decision decision() const;
  [[nodiscard]] bool token_matches(std::string_view token) const;
  [[nodiscard]] std::optional<std::string> session_of(const http::Request &req) const;
  [[nodiscard]] std::string new_session_locked();
  [[nodiscard]] bool host_allowed(std::string_view host) const;

  Bind bind_;
  AccessEnvironment env_;
  ConsoleStore &store_;
  std::string env_salt_;  // the environment's token is compared through a hash too (constant time, one code path)
  std::string env_hash_;
  std::set<std::string> local_addresses_;  // this machine's addresses, for a wildcard bind

  struct Failures {
    int count = 0;
    std::chrono::steady_clock::time_point last{};
  };
  mutable std::mutex mu_;
  std::set<std::string> sessions_;
  std::map<std::string, Failures> failures_;  // by peer address
};

}  // namespace xenithium::launch::web
