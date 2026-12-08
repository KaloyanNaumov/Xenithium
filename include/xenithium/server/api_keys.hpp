// Xenithium · the API keys the server accepts (XEN_API_KEYS_FILE): the console's keys.json, format xenithium.keys/1:
//   {"format": "xenithium.keys/1", "require": bool,
//    "keys": [{"id", "name", "sha256": hex of the key, "hint", "enabled": bool, "created_at_ms"}]}
// A key written by hand may give "key" (the key itself, 16+ characters) instead of "sha256"; it is hashed on reading.
// The server stores no key, only its SHA-256, and compares hashes in constant time. It re-reads the file when its
// modification time or size changes, checked at most once a second, and keeps the last good set when a new version
// does not parse. Loop thread only: no locking.
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::server {

// What the OpenAI endpoints do with keys: none configured, a key names its client, or a key is needed (HTTP 401).
enum class KeysMode : uint8_t { off, optional, required };
[[nodiscard]] std::string_view keys_mode_name(KeysMode m);  // "off", "optional", "required"

struct ApiKey {
  std::string name;
  std::string sha256_hex;  // 64 lower-case hex digits
  bool enabled = true;
};

struct KeySet {
  bool require = false;
  std::vector<ApiKey> keys;
};

// keys.json's text -> the set; nullopt with `err` naming the field that is wrong.
[[nodiscard]] std::optional<KeySet> parse_keys(std::string_view text, std::string &err);

class ApiKeys {
 public:
  using clock = std::chrono::steady_clock;
  // How often the file's modification time is looked at (the console writes it when a key changes).
  static constexpr std::chrono::seconds kCheckEvery{1};

  // `path` empty: keys are off. Otherwise reads it now: false with `err` when it cannot be read or parsed.
  [[nodiscard]] bool open(std::string path, std::string &err);
  [[nodiscard]] KeysMode mode(clock::time_point now = clock::now());
  // The name of the enabled key whose SHA-256 the presented key has; nullopt when none matches.
  [[nodiscard]] std::optional<std::string> name_of(std::string_view presented, clock::time_point now = clock::now());

 private:
  struct Stamp {
    int64_t mtime_ns = 0;
    int64_t size = -1;
    bool operator==(const Stamp &) const = default;
  };
  [[nodiscard]] std::optional<Stamp> stamp() const;
  [[nodiscard]] bool load(std::string &err);
  void refresh(clock::time_point now);

  std::string path_;
  KeySet set_;
  Stamp loaded_{};
  clock::time_point checked_{};
  bool failing_ = false;  // the file on disk does not parse: said once, the last good set stays
};

}  // namespace xenithium::server
