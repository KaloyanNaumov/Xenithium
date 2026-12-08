// Xenithium · this machine as the console shows it (machine.hpp).
#include "machine.hpp"

#include <unistd.h>

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>

#include "admin_token.hpp"
#include "console.hpp"
#include "gpu.hpp"
#include "json_out.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/machine.hpp"

namespace xenithium::launch::web {

namespace fs = std::filesystem;

namespace {

// "Arc Pro B70" -> "Intel Arc Pro B70" (how the app names a card), and its short name "B70".
constexpr std::string_view kVendorPrefix = "Intel ";
constexpr size_t kHostNameBytes = 256;

std::optional<uint32_t> pci_device_id(const std::string &drm_root, int card) {
  std::ifstream f(drm_root + "/card" + std::to_string(card) + "/device/device");
  std::string s;
  if (!(f >> s)) return std::nullopt;
  return static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 16));
}

std::string upper(std::string_view s) {
  std::string out(s);
  for (char &c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return out;
}

json::Value card_json(int index, const GpuInfo &g, const util::CardSpec *spec, uint32_t pci_id) {
  char unknown[48];
  std::snprintf(unknown, sizeof unknown, "Intel GPU 0x%04x", pci_id);
  return jobj({{"index", jint(index)},
               {"name", jstr(spec ? std::string(kVendorPrefix) + spec->name : std::string(unknown))},
               {"short", jstr(spec ? upper(spec->key) : std::string())},
               {"pci", jstr(g.bdf)},
               {"vram_gib", spec ? jround(spec->vram_gb, 1) : jnum(0)},
               {"usable_gib", spec ? jround(spec->free_gib, 1) : jnum(0)},
               {"read_gb_s", spec ? jround(spec->floor_gbs, 0) : jnum(0)},
               {"power_cap_w", g.cap_w > 0 ? jround(g.cap_w, 0) : jnull()}});
}

std::string host_name() {
  char buf[kHostNameBytes] = {};
  return gethostname(buf, sizeof buf - 1) == 0 ? std::string(buf) : std::string();
}

// Bytes under a path (a file's size, a folder's files summed); nullopt when it does not exist.
std::optional<uint64_t> bytes_under(const fs::path &p) {
  std::error_code ec;
  if (!fs::exists(p, ec)) return std::nullopt;
  if (fs::is_regular_file(p, ec)) return fs::file_size(p, ec);
  uint64_t total = 0;
  for (const auto &e : fs::recursive_directory_iterator(p, fs::directory_options::skip_permission_denied, ec))
    if (e.is_regular_file(ec)) total += e.file_size(ec);
  return total;
}

// The *.env files of a folder (not its subfolders), summed; nullopt when it has none.
std::optional<uint64_t> env_files_in(const fs::path &dir) {
  std::error_code ec;
  std::optional<uint64_t> total;
  for (const auto &e : fs::directory_iterator(dir, ec))
    if (e.is_regular_file(ec) && e.path().extension() == ".env") total = total.value_or(0) + e.file_size(ec);
  return total;
}

std::string shown_path(const std::string &root, const fs::path &p) {
  const std::string s = p.generic_string();
  return s.starts_with(root + "/") ? s.substr(root.size() + 1) : tilde(s);
}

}  // namespace

EngineVersion engine_version_of(std::string_view d) {
  std::string_view base = d;
  if (base.ends_with("-dirty")) base.remove_suffix(6);
  const size_t g = base.rfind("-g");
  const bool tagged = d.starts_with('v') && d.size() > 1 && std::isdigit(static_cast<unsigned char>(d[1]));
  if (!tagged) return {.version = std::string(d), .commit = std::string(base)};
  const size_t tag_end = base.find('-');
  const std::string version(d.substr(1, (tag_end == std::string_view::npos ? base.size() : tag_end) - 1));
  return {.version = version, .commit = g == std::string_view::npos ? std::string(base) : std::string(base.substr(g + 2))};
}

json::Value machine_info(std::string_view build_describe, const std::string &drm_root) {
  json::Value cards = jarr();
  int index = 0;
  for (const GpuInfo &g : read_gpus(drm_root)) {
    const uint32_t id = pci_device_id(drm_root, g.card).value_or(0);
    cards.push(card_json(index++, g, util::card_by_pci(id), id));
  }
  const EngineVersion v = engine_version_of(build_describe);
  return jobj({{"hostname", jstr(host_name())},
               {"cards", cards},
               {"ram_gib", jint(util::this_machine().memory_gib)},
               {"engine", jobj({{"version", jstr(v.version)}, {"commit", jstr(v.commit)}})}});
}

json::Value storage_items(const ConsolePaths &paths) {
  const fs::path console = paths.console_dir;
  const fs::path envs = paths.model_envs_dir;
  const auto item = [](std::string_view id, std::string_view what, const std::string &path, std::string_view written_by, std::optional<uint64_t> bytes) {
    return jobj({{"id", jstr(id)},
                 {"what", jstr(what)},
                 {"path", jstr(path)},
                 {"written_by", jstr(written_by)},
                 {"exists", jbool(bytes.has_value())},
                 {"bytes", bytes ? jint(static_cast<int64_t>(*bytes)) : jnull()}});
  };
  const std::string &root = paths.root;
  const bool env_set = util::env_set("XEN_CONSOLE_TOKEN") || util::env_set("XEN_CONSOLE_AUTH") || admin_token_from_environment();
  json::Value items = jarr();
  items.push(item("settings", "Server settings, one file per model", shown_path(root, envs / "<model>.env"), "console", env_files_in(envs)));
  items.push(item("versions", "Earlier versions of them, for Undo", shown_path(root, console / "versions/<model>/"), "console", bytes_under(console / "versions")));
  items.push(item("builtin", "Built-in presets", shown_path(root, envs / "presets/<model>.env"), "engine", env_files_in(envs / "presets")));
  items.push(item("presets", "Your presets and imported ones", shown_path(root, envs / "user-presets/<model>/*.json"), "console", bytes_under(envs / "user-presets")));
  items.push(item("console", "The console's admin token for the server, access and tariff", shown_path(root, console / "console.json"), "console",
                  bytes_under(console / "console.json")));
  items.push(item("keys", "API keys of the server, as hashes", shown_path(root, console / "keys.json"), "console", bytes_under(console / "keys.json")));
  items.push(item("energy", "Energy log, one file per day", shown_path(root, console / "energy/<date>.jsonl"), "console", bytes_under(console / "energy")));
  items.push(item("runs", "Benchmark runs", shown_path(root, console / "bench/runs/<id>/"), "console", bytes_under(console / "bench/runs")));
  items.push(item("bench-presets", "Your benchmark presets", shown_path(root, console / "bench/presets/*.json"), "console", bytes_under(console / "bench/presets")));
  items.push(item("lab", "Lab experiments", shown_path(root, console / "lab/<id>.json"), "console", bytes_under(console / "lab")));
  items.push(item("logs", "Logs of the console and benchmarks", shown_path(root, console / "logs/<date>.log"), "console", bytes_under(console / "logs")));
  items.push(item("launch", "The last launch's settings and the server's log", shown_path(root, fs::path(paths.state_dir) / ""), "console", bytes_under(paths.state_dir)));
  if (!paths.console_env_file.empty())
    items.push(item("console-env", "The console's address and sign-in token", shown_path(root, paths.console_env_file), "operator",
                    bytes_under(paths.console_env_file)));
  items.push(jobj({{"id", jstr("env")},
                   {"what", jstr("Environment of the launcher")},
                   {"path", jstr("XEN_CONSOLE_TOKEN, XEN_CONSOLE_AUTH, XEN_CONSOLE_HOSTS, XEN_ADMIN_TOKEN")},
                   {"written_by", jstr("operator")},
                   {"exists", jbool(env_set)},
                   {"bytes", jnull()}}));  // values are never shown, nor their sizes
  return items;
}

}  // namespace xenithium::launch::web
