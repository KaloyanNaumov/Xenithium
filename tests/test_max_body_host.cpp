// tests/test_max_body_host.cpp — --max-body-bytes / XEN_MAX_BODY_BYTES without a GPU.
//
// The server reads at most --max-body-bytes of a request body: a Content-Length above it is refused with 413 before the
// body is read, and the chunks of a chunked upload stop it there too (src/server/http.cpp). The flag is a byte count,
// -1 = no limit (a reverse proxy caps instead), and the default 64 MiB. The env names the same setting for a unit file
// or container; --max-body-bytes on the command line wins over it.
//
// This gate drives server_cli::parse (the server's own command line) and asserts the parsed Options, the env fallback
// and its precedence. The server-side 413 and the unlimited read are tests/test_server.cpp's integration gate.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "xenithium/serve/options.hpp"
#include "xenithium/util/env.hpp"

#include "../tools/server/options.hpp"

namespace {

int failures = 0;

void expect(bool ok, const std::string &what) {
  std::fprintf(stderr, "  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// Runs the parser over the given argv, returning its exit status and the parsed Options (fresh each call). --model is
// required (the tokenizer and chat format come from it, also with --stub); this gate parses only, so any existing
// directory is enough.
int parse_argv(std::vector<const char *> argv, xenithium::serve::Options &o) {
  argv.insert(argv.begin() + 1, {"/tmp"});
  argv.insert(argv.begin() + 1, {"--model"});
  argv.push_back(nullptr);
  return xenithium::server_cli::parse(static_cast<int>(argv.size() - 1), const_cast<char **>(argv.data()), o);
}

// parse() returns -1 to go on (the caller launches the server) and the exit code on refusal (0 after --help, 2 bad).
constexpr int GO_ON = -1;

// The env is read once per call through util::env_value: setting it here and restoring it keeps the gate hermetic.
struct EnvGuard {
  std::string name;
  bool had = false;
  std::string old;
  EnvGuard(std::string n, const char *v) : name(std::move(n)) {
    const char *o = std::getenv(name.c_str());
    had = o != nullptr;
    if (had) old = o;
    if (v) setenv(name.c_str(), v, 1);
    else unsetenv(name.c_str());
  }
  ~EnvGuard() {
    if (had) setenv(name.c_str(), old.c_str(), 1);
    else unsetenv(name.c_str());
  }
};

void test_default_is_64_mib() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", nullptr);
  expect(parse_argv({"xenithium-server"}, o) == GO_ON && o.max_body_bytes == 64ll * 1024 * 1024,
         "default: --max-body-bytes is 64 MiB");
}

void test_flag_sets_the_cap() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", nullptr);
  expect(parse_argv({"xenithium-server", "--max-body-bytes", "1048576"}, o) == GO_ON && o.max_body_bytes == 1048576,
         "flag: --max-body-bytes 1048576 -> 1 MiB");
}

void test_minus_one_is_no_limit() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", nullptr);
  expect(parse_argv({"xenithium-server", "--max-body-bytes", "-1"}, o) == GO_ON && o.max_body_bytes == -1,
         "flag: --max-body-bytes -1 -> no limit");
}

void test_env_names_the_cap() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", "1048576");
  expect(parse_argv({"xenithium-server"}, o) == GO_ON && o.max_body_bytes == 1048576,
         "env: XEN_MAX_BODY_BYTES 1048576 -> 1 MiB when the flag is absent");
}

void test_flag_wins_over_env() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", "1048576");
  expect(parse_argv({"xenithium-server", "--max-body-bytes", "2097152"}, o) == GO_ON && o.max_body_bytes == 2097152,
         "precedence: --max-body-bytes wins over XEN_MAX_BODY_BYTES");
}

void test_zero_and_below_minus_one_are_refused() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", nullptr);
  expect(parse_argv({"xenithium-server", "--max-body-bytes", "0"}, o) == 2, "refused: --max-body-bytes 0 (no cap is -1, not 0)");
  expect(parse_argv({"xenithium-server", "--max-body-bytes", "-2"}, o) == 2, "refused: --max-body-bytes -2");
}

void test_env_zero_is_refused() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", "0");
  expect(parse_argv({"xenithium-server"}, o) == 2, "refused: XEN_MAX_BODY_BYTES 0");
}

void test_env_negative_names_no_limit() {
  xenithium::serve::Options o;
  EnvGuard g("XEN_MAX_BODY_BYTES", "-1");
  expect(parse_argv({"xenithium-server"}, o) == GO_ON && o.max_body_bytes == -1,
         "env: XEN_MAX_BODY_BYTES -1 -> no limit");
}

}  // namespace

int main() {
  test_default_is_64_mib();
  test_flag_sets_the_cap();
  test_minus_one_is_no_limit();
  test_env_names_the_cap();
  test_flag_wins_over_env();
  test_zero_and_below_minus_one_are_refused();
  test_env_zero_is_refused();
  test_env_negative_names_no_limit();
  std::fprintf(stderr, "%s\n", failures == 0 ? "test_max_body_host: all pass" : "test_max_body_host: FAILURES");
  return failures == 0 ? 0 : 1;
}
