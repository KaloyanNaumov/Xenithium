// Processes the launcher runs or watches: the start script (dry run and launch), running servers,
// the port, Docker containers holding the cards, and the server's /metrics.
#pragma once

#include <sys/types.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::launch {

struct RunResult {
  int status = -1;  // exit code, or -1 when it could not run / timed out
  bool timed_out = false;
  std::string out, err;
};
// Runs argv[0] (PATH lookup) in `cwd` with extra environment variables; captures stdout and stderr.
RunResult run_capture(const std::vector<std::string> &argv, const std::vector<std::pair<std::string, std::string>> &env,
                      const std::string &cwd, int timeout_ms);

// scripts/start-server.sh detached (own session) with SERVE_ENV=env_file and extra_env set, output to log_file.
// The script execs the server, so the pid is the server's. Returns -1 and sets err on failure.
pid_t spawn_server(const std::string &root, const std::string &env_file, const std::string &log_file,
                   const std::vector<std::pair<std::string, std::string>> &extra_env, std::string &err);

struct ProcInfo {
  pid_t pid = 0;
  std::string cmdline;  // arguments joined by spaces
  int port = 0;  // --port from the command line (8000 when absent)
};
// Running xenithium-server processes: named by their argv[0] (named_server) and serving (serving_command).
std::vector<ProcInfo> find_servers();
// Whether argv's first word is the server program by name (a path's last component, `xenithium-server`). The name
// and not the comm: a server that re-started itself for the settings files' environment
// (tools/server/options.cpp, exec through /proc/self/exe) is named "exe" in comm, and an adoption that looked at
// the comm would lose it. The started command line survives that re-start, and it is also what a container or an
// absolute start carries. The name is exact: a `xenithium-server-x` or a `bash` running start-server.sh is not it.
[[nodiscard]] bool named_server(const std::vector<std::string> &args);
// Whether the process with this pid is the engine's server (named_server over its /proc/PID/cmdline, without the
// print-and-exit filter: a plan preview is still the server program). False for a dead or unreadable pid.
[[nodiscard]] bool proc_is_server(pid_t pid);
// Whether a xenithium-server command line (its argv words) serves. --plan / --check, --print-command, --explain and
// --help (xenithium-server's modes) print and exit: a launcher's plan preview runs one beside a server or while none
// runs, and a console that took it for a server would follow it, refuse launches while it lives and report its exit as
// a server that stopped.
[[nodiscard]] bool serving_command(const std::vector<std::string> &args);
bool pid_alive(pid_t pid);
// Whether the process runs as this process's effective user (/proc/PID belongs to that user). The console sends its
// admin token to the server it adopts: a server another local account started is never adopted.
[[nodiscard]] bool owned_by_this_user(pid_t pid);
// Whether the process holds a TCP socket listening on `port` (/proc/PID/net/tcp and tcp6, in its own network
// namespace, matched to /proc/PID/fd by inode). The console sends its admin token only to such a server: the port of a
// launch can be taken by another program while the server loads, before it listens.
[[nodiscard]] bool listens_on(pid_t pid, int port);
// Live processes whose /proc/PID/comm is exactly `comm` (the kernel cuts it to 15 chars: xenithium-probe, xenithium-serve).
std::vector<pid_t> pids_named(const std::string &comm);
// Seconds since the process started (/proc/PID/stat), -1 when unknown.
double proc_age(pid_t pid);
// Bytes the process has read through read / pread so far (/proc/PID/io rchar, page-cache hits included): while a
// server loads, the checkpoint bytes it has taken in. nullopt when unknown (gone, another user's).
std::optional<uint64_t> proc_read_bytes(pid_t pid);
bool port_in_use(int port);
// Names of the other containers that can reach a GPU: what <root>/scripts/containers.sh answers, so the launcher and the
// scripts follow one rule. docker_ok = false when docker could not be asked.
std::vector<std::string> docker_containers(const std::string &root, bool &docker_ok);
// The first non-loopback IPv4 address (for the LAN URL), "" when none.
std::string lan_ip();

// Why a server ended, as one line for the launcher's header and a "launcher:" line in its log. code = the exit status
// (128 + N for signal N; -1000 = unknown, the server was adopted from its pid file). A SIGKILL (137) or an unknown end
// is looked up in the kernel log (journalctl -k, else dmesg) since `since_epoch`: an OOM kill of this pid names the RSS
// it had; a server cannot log its own SIGKILL. killed_here = the launcher sent the SIGKILL (Stop -> Kill now).
std::string exit_reason(pid_t pid, int code, long long since_epoch, bool killed_here);
// The kernel log's OOM kill of `pid` (pure, for tests): "Killed process PID (...)" with its anon-rss; false when absent.
bool find_oom_kill(const std::string &kernel_log, pid_t pid, double *anon_rss_gib, std::string *when);
// The plain-words part of exit_reason for a status (no kernel log), e.g. "crashed: segmentation fault (SIGSEGV)".
std::string describe_exit(int code);

// Prometheus text: metric name -> value summed over its label sets.
std::map<std::string, double> parse_metrics(const std::string &text);

}  // namespace xenithium:launch
