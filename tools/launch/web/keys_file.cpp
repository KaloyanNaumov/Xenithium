// Xenithium · models/console/keys.json (keys_file.hpp).
#include "keys_file.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>

#include "api_error.hpp"
#include "json_out.hpp"
#include "secrets.hpp"
#include "settings.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::launch::web {

namespace {

constexpr std::string_view kKeysFormat = "xenithium.keys/1";
constexpr std::string_view kIdPrefix = "key:";
constexpr std::string_view kKeyPrefix = "xen-";
// 32 random bytes: 256 bits, as the app's makeToken.
constexpr size_t kKeyRandomBytes = 32;
// The app's keyHint: the key's first 8 characters, then an ellipsis.
constexpr size_t kHintChars = 8;
constexpr std::string_view kEllipsis = "\u2026";
// The app's badKeyName: at most 40 characters, and the names the console gives its own requests.
constexpr size_t kMaxNameChars = 40;
constexpr std::array<std::string_view, 3> kConsoleOwnNames = {"bench", "lab", "chat"};

std::string lower(std::string_view s) {
  std::string out(s);
  std::ranges::transform(out, out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::string_view trimmed(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

bool name_char(unsigned char c) { return std::isalnum(c) || c == '_' || c == '.' || c == '-'; }

}  // namespace

json::Value KeysFile::to_json() const {
  json::Value list = jarr();
  for (const StoredKey &k : keys)
    list.push(jobj({{"id", jstr(k.id)},
                    {"name", jstr(k.name)},
                    {"sha256", jstr(k.sha256)},
                    {"hint", jstr(k.hint)},
                    {"enabled", jbool(k.enabled)},
                    {"created_at_ms", jint(k.created_at_ms)}}));
  return jobj({{"format", jstr(kKeysFormat)}, {"require", jbool(require)}, {"keys", list}});
}

std::optional<KeysFile> KeysFile::from_json(const json::Value &v, std::string &error) {
  if (string_at(v, "format") != kKeysFormat) {
    error = "its \"format\" is not \"" + std::string(kKeysFormat) + "\"";
    return std::nullopt;
  }
  const json::Value *list = v.get_array("keys");
  if (!list) {
    error = "it has no \"keys\" list";
    return std::nullopt;
  }
  KeysFile f{.require = bool_at(v, "require").value_or(false), .keys = {}};
  for (const json::Value &k : list->arr) {
    StoredKey key{.id = string_at(k, "id").value_or(""),
                  .name = string_at(k, "name").value_or(""),
                  .sha256 = string_at(k, "sha256").value_or(""),
                  .hint = string_at(k, "hint").value_or(""),
                  .enabled = bool_at(k, "enabled").value_or(true),
                  .created_at_ms = int_at(k, "created_at_ms").value_or(0)};
    // A key written into the file by hand: kept from here on as the console keeps its own (hash and hint), so the
    // next change made in the app writes the file without it.
    if (const std::optional<std::string> plain = string_at(k, "key"); plain && key.sha256.empty()) {
      key.sha256 = util::sha256_hex(*plain);
      key.hint = key_hint(*plain);
    }
    if (key.name.empty() || key.sha256.empty()) {
      error = "a key has no name, or neither \"key\" nor \"sha256\"";
      return std::nullopt;
    }
    f.keys.push_back(std::move(key));
  }
  // Ids after the whole list is read, so a hand-written entry never takes an id a later entry already has.
  for (StoredKey &k : f.keys)
    if (k.id.empty()) k.id = next_key_id(f.keys);
  return f;
}

bool KeysFile::any_enabled() const {
  return std::ranges::any_of(keys, &StoredKey::enabled);
}

StoredKey *KeysFile::find(std::string_view id) {
  const auto it = std::ranges::find(keys, id, &StoredKey::id);
  return it == keys.end() ? nullptr : &*it;
}

std::optional<std::string> key_name_problem(std::string_view raw, const std::vector<StoredKey> &taken) {
  const std::string_view name = trimmed(raw);
  if (name.empty()) return "Give it the name of the client that will use it.";
  if (name.size() > kMaxNameChars) return "Use at most " + std::to_string(kMaxNameChars) + " characters.";
  if (!std::ranges::all_of(name, [](char c) { return name_char(static_cast<unsigned char>(c)); })) return "Use letters, digits, dots, dashes and underscores.";
  if (std::ranges::find(kConsoleOwnNames, std::string_view(lower(name))) != kConsoleOwnNames.end())
    return "\"" + std::string(name) + "\" is the console's own name for its requests.";
  if (std::ranges::any_of(taken, [&name](const StoredKey &k) { return lower(k.name) == lower(name); })) return "Another key has this name.";
  return std::nullopt;
}

std::string clean_key_name(std::string_view name) { return std::string(trimmed(name)); }

std::string key_hint(std::string_view key) { return std::string(key.substr(0, kHintChars)) + std::string(kEllipsis); }

std::string new_api_key() { return std::string(kKeyPrefix) + base64url(random_bytes(kKeyRandomBytes)); }

std::string next_key_id(const std::vector<StoredKey> &keys) {
  long highest = 0;
  for (const StoredKey &k : keys)
    if (k.id.starts_with(kIdPrefix)) highest = std::max(highest, std::strtol(k.id.c_str() + kIdPrefix.size(), nullptr, 10));
  return std::string(kIdPrefix) + std::to_string(highest + 1);
}

KeysStore::KeysStore(std::string path) : path_(std::move(path)) {}

KeysStore::Read KeysStore::read() const {
  std::string text;
  if (!is_file(path_)) return {};
  json::Value v;
  std::string why;
  if (!read_text(path_, text)) why = "it cannot be read";
  else if (!json::parse(text, v) || !v.is_object()) why = "it is not a JSON object";
  std::optional<KeysFile> f = why.empty() ? KeysFile::from_json(v, why) : std::nullopt;
  if (!f) return {.file = {}, .error = path_ + " does not read (" + why + "). Fix it or move it away; the server keeps the keys it read before."};
  return {.file = std::move(*f), .error = std::nullopt};
}

void KeysStore::refuse_broken(const Read &r) const {
  if (r.error) throw ApiError(status::kConflict, "broken_file", *r.error);
}

void KeysStore::write(const KeysFile &f) const { write_private_file(path_, json::dump(f.to_json()) + "\n"); }

void ensure_keys_file(const std::string &path) {
  if (std::filesystem::exists(path)) return;
  KeysStore store(path);
  (void)store.update([](KeysFile &) {});  // writes the empty file: no keys, none required
}

}  // namespace xenithium::launch::web
