// Xenithium · gate for scripts/containers.sh, its callers and the launcher: another container that can reach a GPU is
// seen and refused, one that cannot and this project's own are not counted, and a check that cannot ask Docker (a
// container without the host's socket) is never read as "no containers". Host only: a stub `docker` stands in for
// the CLI, stub `pgrep` / `ps` / `ctest` keep the host's real processes and gates out of the run, and
// the scripts run from a copy of scripts/ whose build/ holds stub binaries, so nothing touches a card.
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "proc.hpp"
#include "xenithium/settings/env_file.hpp"

using namespace xenithium::launch;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

bool has(const std::string &hay, const std::string &needle) { return hay.find(needle) != std::string::npos; }

void write_exe(const fs::path &path, const std::string &text) {
  std::ofstream(path) << text;
  chmod(path.c_str(), 0755);
}

// The stub docker answers `docker ps` as DOCKER_STUB says: "down" fails the way the CLI does without
// a reachable socket; otherwise it prints DOCKER_STUB_ROWS (label TAB name rows) and a notice on
// stderr, which a real CLI can print on success too. `docker inspect NAME` answers in the lines containers.sh asks
// for, chosen by the name's prefix (any other name has the DRM folder, so it reaches the GPU).
const char *kStubDocker = R"STUB(#!/usr/bin/env bash
if [[ $1 == inspect ]]; then
  no='privileged false\n'
  case ${@: -1} in
    plain-*) printf "${no}path /home/user\n" ;;
    fuse-*) printf "${no}path /dev/fuse\nrule c 189:* rmw\n" ;;
    privileged-*) printf 'privileged true\n' ;;
    node-*) printf "${no}path /dev/dri/renderD128\n" ;;
    alldev-*) printf "${no}path /dev\n" ;;
    drmrule-*) printf "${no}rule c 226:* rmw\n" ;;
    anyrule-*) printf "${no}rule a *:* rwm\n" ;;
    charrule-*) printf "${no}rule c *:* rmw\n" ;;
    request-*) printf "${no}request\n" ;;
    gone-*) exit 1 ;;
    *) printf "${no}path /dev/dri\n" ;;
  esac
  exit 0
fi
if [[ " $* " == *" publish="* ]]; then
  printf '%b' "${DOCKER_STUB_PUBLISHING:-}"
  exit 0
fi
if [[ ${DOCKER_STUB:-} == down ]]; then
  echo "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?" >&2
  exit 1
fi
echo "WARNING: stub notice" >&2
printf '%b' "${DOCKER_STUB_ROWS:-}"
)STUB";

// No running xenithium process and no gate run, whatever the host is doing.
const char *kStubQuiet = "#!/usr/bin/env bash\nexit 1\n";
const char *kStubPs = "#!/usr/bin/env bash\nexit 0\n";
const char *kStubCtest = "#!/usr/bin/env bash\necho \"STUB CTEST $*\"\n";
// What the scripts exec at the end: the run reaching it is the script deciding to go on.
// Asked for the command (start-server.sh reads the port from it), it names STUB_PORT, else a port nothing listens on.
const char *kStubServer = "#!/usr/bin/env bash\n"
                          "[[ \" $* \" == *\" --print-command \"* ]] && { echo \"xenithium-server --port ${STUB_PORT:-1}\"; exit 0; }\n"
                          "echo \"STUB SERVER\"\n";
const char *kStubProbe = "#!/usr/bin/env bash\necho \"STUB PROBE\"\n";

// The helper alone runs with only these on PATH, so "no docker installed" is really that.
const std::vector<std::string> kHelperTools = {"bash", "awk", "tr", "sed"};

struct Run {
  int status = -1;
  std::string out;  // stdout and stderr together, as the user reads them
};

struct Sandbox {
  fs::path root, stubs, bare, home, model;
};

bool link_tools(const fs::path &dir, std::string *err) {
  for (const std::string &tool : kHelperTools) {
    bool linked = false;
    for (const char *src_dir : {"/usr/bin/", "/bin/"}) {
      const std::string src = std::string(src_dir) + tool;
      if (access(src.c_str(), X_OK) == 0) {
        linked = symlink(src.c_str(), (dir / tool).c_str()) == 0;
        break;
      }
    }
    if (!linked) {
      *err = "no " + tool + " to link into the bare PATH";
      return false;
    }
  }
  return true;
}

bool prepare(const fs::path &source, const fs::path &t, Sandbox *s, std::string *err) {
  *s = {.root = t / "repo", .stubs = t / "stubs", .bare = t / "bare", .home = t / "home", .model = t / "model"};
  std::error_code ec;
  for (const fs::path &d : {s->root / "build", s->stubs, s->bare, s->home, s->model}) fs::create_directories(d, ec);
  fs::copy(source / "scripts", s->root / "scripts", fs::copy_options::recursive, ec);
  if (ec) {
    *err = "copy scripts/: " + ec.message();
    return false;
  }
  std::ofstream(s->root / "server.env") << "";
  std::ofstream(s->model / "config.json") << "{ \"model_type\": \"qwen4_exp\" }\n";
  write_exe(s->stubs / "docker", kStubDocker);
  write_exe(s->stubs / "pgrep", kStubQuiet);
  write_exe(s->stubs / "ps", kStubPs);
  write_exe(s->stubs / "ctest", kStubCtest);
  write_exe(s->root / "build" / "xenithium-server", kStubServer);
  write_exe(s->root / "build" / "xenithium-bench", kStubServer);
  write_exe(s->root / "build" / "xenithium-probe", kStubProbe);
  std::ofstream(s->root / "build" / "CTestTestfile.cmake") << "";
  return link_tools(s->bare, err);
}

// One script of the copy, the stub folder first on PATH. `docker` is the stub's mode: "down", or
// the rows `docker ps` prints. The child inherits this process's environment: BUILD_DIR is emptied (test.sh then takes
// the copy's build/), since scripts/test.sh exports it when it runs this test against another build tree.
Run script(const Sandbox &s, const std::vector<std::string> &args, const std::string &docker,
           const std::vector<std::pair<std::string, std::string>> &extra_env = {}) {
  const std::string host_path = std::getenv("PATH") ? std::getenv("PATH") : "/usr/bin:/bin";
  std::vector<std::pair<std::string, std::string>> env = {
      {"PATH", s.stubs.string() + ":" + host_path}, {"HOME", s.home.string()}, {"XEN_STUB", "0"}, {"BUILD_DIR", ""},
      {"DOCKER_STUB", docker == "down" ? "down" : "up"}, {"DOCKER_STUB_ROWS", docker}};
  env.insert(env.end(), extra_env.begin(), extra_env.end());
  std::vector<std::string> argv = {"bash"};
  argv.insert(argv.end(), args.begin(), args.end());
  const RunResult r = run_capture(argv, env, s.root.string(), 20000);
  return {r.status, r.out + r.err};
}

// The helper alone: `bare` = a PATH without any docker.
Run helper(const Sandbox &s, const std::string &docker, bool bare) {
  const std::string path = bare ? s.bare.string() : s.stubs.string() + ":" + s.bare.string();
  std::vector<std::pair<std::string, std::string>> env = {
      {"PATH", path}, {"DOCKER_STUB", docker == "down" ? "down" : "up"}, {"DOCKER_STUB_ROWS", docker}};
  const RunResult r = run_capture({"bash", "-c", "source scripts/containers.sh; foreign_containers"}, env,
                                  s.root.string(), 20000);
  return {r.status, r.out};
}

// A socket that listens on a free loopback port while it lives: the port check's "in use".
struct Listener {
  int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  int port = 0;  // 0 = could not listen
  Listener() {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof addr;
    if (bind(fd, reinterpret_cast<sockaddr *>(&addr), len) == 0 && listen(fd, 4) == 0 &&
        getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0)
      port = ntohs(addr.sin_port);
  }
  Listener(const Listener &) = delete;
  Listener &operator=(const Listener &) = delete;
  ~Listener() { close(fd); }
};

}  // namespace

int main() {
  std::string tmpl = "/tmp/xenithium-containers-XXXXXX";
  if (!mkdtemp(&tmpl[0])) {
    expect(false, "mkdtemp");
    return 1;
  }
  const fs::path t = tmpl;
  Sandbox s;
  std::string err;
  if (!prepare(XEN_SOURCE_DIR, t, &s, &err)) {
    expect(false, "sandbox ready: " + err);
    std::printf("FAIL: 1 failure(s)\n");
    return 1;
  }
  const std::string down = "down";
  const std::string own_only = "1\\txenithium-launch-1\\n";
  const std::string foreign = "1\\txenithium-tools-1\\n\\tengine-a\\n\\tengine-b\\n";

  // The helper: no Docker installed is no containers; ours are not counted; the CLI's notices are not
  // names; a daemon it cannot reach is a failure with the reason, never an empty list.
  Run r = helper(s, "", true);
  expect(r.status == 0 && r.out.empty(), "containers: without a docker CLI there are no containers (got '" + r.out + "')");
  r = helper(s, foreign, false);
  expect(r.status == 0 && r.out == "engine-a engine-b",
         "containers: other containers are named, this project's and the CLI's notices are not (got '" + r.out + "')");
  r = helper(s, down, false);
  expect(r.status == 1 && has(r.out, "cannot see other containers") && has(r.out, "Cannot connect to the Docker daemon"),
         "containers: an unreachable daemon is reported with its reason (got '" + r.out + "')");

  // What counts as a way to the GPU: a container given none is not named (a terminal or database container must not
  // stop a start), each way of giving one is, and so is a container that cannot be inspected.
  r = helper(s, "\\tplain-terminal\\n\\tfuse-mount\\n", false);
  expect(r.status == 0 && r.out.empty(), "containers: one without a way to the GPU is not counted (got '" + r.out + "')");
  for (const std::string name : {"privileged-a", "node-a", "alldev-a", "drmrule-a", "anyrule-a", "charrule-a", "request-a", "gone-a"}) {
    r = helper(s, "\\tplain-terminal\\n\\t" + name + "\\n", false);
    expect(r.status == 0 && r.out == name, "containers: " + name + " is counted (got '" + r.out + "')");
  }
  r = script(s, {"scripts/start-server.sh"}, "\\tplain-terminal\\n");
  expect(r.status == 0 && has(r.out, "STUB SERVER"), "start-server: a container that cannot reach the GPU does not stop it");

  // The launcher asks the same script (its docker comes from this process's PATH).
  const std::string host_path = std::getenv("PATH") ? std::getenv("PATH") : "/usr/bin:/bin";
  setenv("PATH", (s.stubs.string() + ":" + host_path).c_str(), 1);
  setenv("DOCKER_STUB_ROWS", "\\tplain-terminal\\n\\tengine-a\\n1\\txenithium-launch-1\\n\\tengine-b\\n", 1);
  bool docker_ok = false;
  std::vector<std::string> held = docker_containers(s.root.string(), docker_ok);
  expect(docker_ok && held == std::vector<std::string>{"engine-a", "engine-b"}, "launcher: names the containers that can reach the GPU");
  setenv("DOCKER_STUB", "down", 1);
  held = docker_containers(s.root.string(), docker_ok);
  expect(!docker_ok && held.empty(), "launcher: an unreachable daemon is not read as no containers");
  unsetenv("DOCKER_STUB");
  unsetenv("DOCKER_STUB_ROWS");
  setenv("PATH", host_path.c_str(), 1);

  // start-server.sh: refuses other containers; unseen it says so and starts (the compose server
  // service has no socket); this project's own containers do not stop it.
  r = script(s, {"scripts/start-server.sh"}, foreign);
  expect(r.status == 1 && has(r.out, "containers hold the cards (engine-a engine-b)") && !has(r.out, "STUB SERVER"),
         "start-server: other containers refuse the start");
  r = script(s, {"scripts/start-server.sh"}, down);
  expect(r.status == 0 && has(r.out, "cannot see other containers") && has(r.out, "STUB SERVER"),
         "start-server: unseen containers are named as unseen and the server starts (got: " + r.out.substr(0, 200) + ")");
  r = script(s, {"scripts/start-server.sh"}, own_only);
  expect(r.status == 0 && !has(r.out, "cannot see") && has(r.out, "STUB SERVER"),
         "start-server: this project's own containers do not hold the cards");

  // A taken port refuses the start, says how to move, and names the container that publishes it.
  const Listener taken;
  expect(taken.port != 0, "a loopback port to listen on");
  const std::string port = std::to_string(taken.port);
  r = script(s, {"scripts/start-server.sh"}, "", {{"STUB_PORT", port}, {"DOCKER_STUB_PUBLISHING", "open-terminal\\n"}});
  expect(r.status == 1 && has(r.out, "port " + port + " is in use by container open-terminal; set another with XEN_PORT") &&
             !has(r.out, "STUB SERVER"),
         "start-server: a taken port names the container that publishes it (got: " + r.out.substr(0, 200) + ")");
  r = script(s, {"scripts/start-server.sh"}, "", {{"STUB_PORT", port}});
  expect(r.status == 1 && has(r.out, "port " + port + " is in use; set another with XEN_PORT"),
         "start-server: a taken port without a container still says how to move (got: " + r.out.substr(0, 200) + ")");

  // make-hot-rank.sh: the same policy; unseen used to end the script silently (set -e on the failed
  // docker pipeline).
  r = script(s, {"scripts/make-hot-rank.sh", "--model", s.model.string()}, down);
  expect(r.status == 0 && has(r.out, "cannot see other containers") && has(r.out, "STUB PROBE"),
         "make-hot-rank: unseen containers are named as unseen and the ranking runs (got: " + r.out.substr(0, 200) + ")");
  r = script(s, {"scripts/make-hot-rank.sh", "--model", s.model.string()}, foreign);
  expect(r.status == 1 && has(r.out, "containers hold the cards (engine-a engine-b)") && !has(r.out, "STUB PROBE"),
         "make-hot-rank: other containers refuse the run");

  // bench.sh needs the cards free: unseen is busy (exit 3), before any server starts.
  r = script(s, {"scripts/bench.sh"}, down);
  expect(r.status == 3 && has(r.out, "cannot see other containers") && !has(r.out, "STUB SERVER"),
         "bench: unseen containers count as busy (got status " + std::to_string(r.status) + ")");
  r = script(s, {"scripts/bench.sh"}, foreign);
  expect(r.status == 3 && has(r.out, "containers hold the cards: engine-a engine-b"), "bench: other containers refuse the run");

  // test.sh: unseen skips the GPU gates with the reason; the container it runs in (one of ours) does not.
  r = script(s, {"scripts/test.sh"}, down);
  expect(has(r.out, "GPU gates skipped: cannot see other containers") && !has(r.out, "-L gpu"),
         "test: unseen containers skip the GPU gates with the reason");
  r = script(s, {"scripts/test.sh"}, own_only);
  expect(has(r.out, "STUB CTEST") && has(r.out, "-L gpu"), "test: this project's own container does not skip the GPU gates");
  r = script(s, {"scripts/test.sh"}, foreign);
  expect(has(r.out, "GPU gates skipped: containers can reach the GPU (engine-a engine-b)") && !has(r.out, "-L gpu"),
         "test: other containers skip the GPU gates");

  // Settings files are read, never run (scripts/env-file.sh): make-hot-rank.sh takes XEN_MODEL from the settings file
  // and docker.sh the checkpoint folders to mount; a command substitution in a value stays text.
  const fs::path ran = t / "ran";
  const std::string settings_name = "sneaky-settings.env";
  std::ofstream(s.root / settings_name) << "XEN_MODEL='" << s.model.string() << "'\nXEN_SNEAK=$(touch " << ran.string() << ")\n";
  r = script(s, {"scripts/make-hot-rank.sh"}, down, {{"SERVE_ENV", settings_name}});
  expect(r.status == 0 && has(r.out, "STUB PROBE") && !fs::exists(ran),
         "make-hot-rank: XEN_MODEL read from the settings file, nothing in it run (got: " + r.out.substr(0, 200) + ")");
  r = script(s, {"scripts/docker.sh", "ps"}, "", {{"XEN_SETTINGS", settings_name}});
  std::ifstream mounts_file(s.root / ".cache" / "compose.mounts.yaml");
  const std::string mounts((std::istreambuf_iterator<char>(mounts_file)), std::istreambuf_iterator<char>());
  expect(r.status == 0 && !fs::exists(ran) && has(mounts, "\"" + t.string() + ":" + t.string() + ":ro\"") && has(mounts, "\"" + t.string() + ":" + t.string() + "\""),
         "docker.sh: the checkpoint folder read from the settings file is mounted (read only for the server), nothing in it run (got: " +
             r.out.substr(0, 200) + ")");
  // XEN_CHECKPOINTS narrows the server's home mount: a model elsewhere in the home folder gets a mount of its own for
  // the server alone, read only (the other services see it through the home folder).
  fs::create_directories(s.home / "checkpoints");
  fs::create_directories(s.home / "elsewhere" / "m2");
  std::ofstream(s.root / settings_name) << "XEN_MODEL=" << (s.home / "elsewhere" / "m2").string() << "\n";
  r = script(s, {"scripts/docker.sh", "ps"}, "", {{"XEN_SETTINGS", settings_name}, {"XEN_CHECKPOINTS", (s.home / "checkpoints").string()}});
  std::ifstream narrowed_file(s.root / ".cache" / "compose.mounts.yaml");
  const std::string narrowed((std::istreambuf_iterator<char>(narrowed_file)), std::istreambuf_iterator<char>());
  const std::string elsewhere = (s.home / "elsewhere").string();
  expect(r.status == 0 && has(narrowed, "  server:\n    volumes:\n      - \"" + elsewhere + ":" + elsewhere + ":ro\"") && !has(narrowed, "console:"),
         "docker.sh: a model outside XEN_CHECKPOINTS is mounted read only for the server alone (got: " + narrowed + ")");

  // env_file_value unquotes as the server's own reader does (EnvFile): quotes, `export`, comments, ~ and $HOME (both
  // with this process's HOME).
  const fs::path tricky = t / "tricky.env";
  std::ofstream(tricky) << "A=plain\nB='single $HOME kept'\nC=\"double ~/x $HOME/y\"\nD=~/bare # a note\nexport E='it'\\''s'\n"
                           "F=${HOME}/z\n G = spaced\nH=\"quoted # kept\"\nA=later\n";
  const auto values = xenithium::settings::EnvFile::read(tricky.string()).values();
  std::string differs;
  for (const std::string key : {"A", "B", "C", "D", "E", "F", "G", "H"}) {
    const RunResult got = run_capture({"bash", "-c", "source scripts/env-file.sh; env_file_value \"$1\" \"$2\"", "_", key, tricky.string()},
                                      {{"HOME", std::getenv("HOME") ? std::getenv("HOME") : ""}, {"PATH", "/usr/bin:/bin"}}, s.root.string(), 20000);
    const auto it = values.find(key);
    const std::string want = it == values.end() ? "" : it->second;
    if (got.out != want) differs += key + ": '" + got.out + "' vs '" + want + "'; ";
  }
  expect(differs.empty(), "env-file.sh: values unquoted as the server reads them (" + differs + ")");

  std::error_code ec;
  fs::remove_all(t, ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
