// Xenithium · models/console/keys.json, the server's API keys as the console keeps them (format xenithium.keys/1, the
// file the server reads through XEN_API_KEYS_FILE: include/xenithium/server/api_keys.hpp parses it):
//   {"format": "xenithium.keys/1", "require": false,
//    "keys": [{"id": "key:1", "name": "agent-runner", "sha256": "<hex of the key>", "hint": "xen-7Qf2…", "enabled": true,
//              "created_at_ms": 0}]}
// No key is kept, only its SHA-256 and a hint to tell keys apart. Written atomically with mode 0600; the server picks
// a change up within a second (it watches the file's modification time).
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct StoredKey {
  std::string id{};  // "key:<n>"
  std::string name{};  // the client's name in the requests log and on Power and cost
  std::string sha256{};  // of the key, lower-case hex
  std::string hint{};  // its first characters: "xen-7Qf2…"
  bool enabled = true;
  int64_t created_at_ms = 0;
};

struct KeysFile {
  bool require = false;  // requests without a key that is on get 401
  std::vector<StoredKey> keys{};

  [[nodiscard]] json::Value to_json() const;
  // nullopt with `error` naming what is wrong.
  [[nodiscard]] static std::optional<KeysFile> from_json(const json::Value &v, std::string &error);
  [[nodiscard]] bool any_enabled() const;
  [[nodiscard]] StoredKey *find(std::string_view id);
};

// Why a key cannot be called that (the app's badKeyName, same words), or nullopt. The name is judged trimmed.
[[nodiscard]] std::optional<std::string> key_name_problem(std::string_view name, const std::vector<StoredKey> &taken);
// The name as it is kept: without the spaces around it.
[[nodiscard]] std::string clean_key_name(std::string_view name);
// How a key is recognised in a list without giving it away: its first 8 characters and an ellipsis (the app's keyHint).
[[nodiscard]] std::string key_hint(std::string_view key);
// A new key: "xen-" and 32 random bytes as URL-safe base64, the form the app's generator gives.
[[nodiscard]] std::string new_api_key();
// "key:<n>" one past the highest number in use (an id is never given twice while its key exists).
[[nodiscard]] std::string next_key_id(const std::vector<StoredKey> &keys);

class KeysStore {
 public:
  explicit KeysStore(std::string path);

  struct Read {
    KeysFile file{};
    std::optional<std::string> error{};  // the file exists and does not read: changes are refused until it is fixed
  };
  // A missing file reads as no keys.
  [[nodiscard]] Read read() const;
  // Read, change, write, under one lock. `change` throws ApiError to refuse; the file is then left as it was. An
  // unreadable file is refused (ApiError 409 `broken_file`) rather than overwritten.
  template <class Fn>
  KeysFile update(Fn &&change) {
    std::lock_guard<std::mutex> g(mu_);
    Read r = read();
    refuse_broken(r);
    change(r.file);
    write(r.file);
    return r.file;
  }
  [[nodiscard]] const std::string &path() const { return path_; }

 private:
  void refuse_broken(const Read &r) const;
  void write(const KeysFile &f) const;

  std::string path_;
  std::mutex mu_;
};

// Writes an empty keys file (no keys, none required) when `path` has none, so a server launched before the first key
// is added already watches the file and takes that key within a second instead of at its next start.
void ensure_keys_file(const std::string &path);

}  // namespace xenithium::launch::web
