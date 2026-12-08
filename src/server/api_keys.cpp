// Xenithium · the API keys file (api_keys.hpp).
#include "xenithium/server/api_keys.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <fstream>
#include <sstream>

#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::server {

namespace {

constexpr std::string_view kKeysFormat = "xenithium.keys/1";
constexpr size_t kSha256HexDigits = 64;
// A key written into the file by hand ("key"): the shortest accepted, so a placeholder or a guessable word is refused.
constexpr size_t kMinWrittenKeyChars = 16;

bool is_lower_hex(std::string_view s) {
  return s.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

// The SHA-256 a key entry stands for: its "sha256" (what the console writes), or the hash of a "key" written by hand.
std::optional<std::string> key_hash_of(const json::Value &k, const std::string &where, std::string &err) {
  const std::string *hash = k.get_string("sha256");
  const std::string *plain = k.get_string("key");
  if (hash && plain) {
    err = where + " has both \"key\" and \"sha256\": keep one";
    return std::nullopt;
  }
  if (plain) {
    if (plain->size() < kMinWrittenKeyChars) {
      err = where + ".key must be at least " + std::to_string(kMinWrittenKeyChars) + " characters";
      return std::nullopt;
    }
    return util::sha256_hex(*plain);
  }
  if (!hash || hash->size() != kSha256HexDigits || !is_lower_hex(*hash)) {
    err = where + " needs \"key\" (the key itself) or \"sha256\" (its SHA-256 as 64 lower-case hex digits)";
    return std::nullopt;
  }
  return *hash;
}

}  // namespace

std::string_view keys_mode_name(KeysMode m) {
  switch (m) {
    case KeysMode::off: return "off";
    case KeysMode::optional: return "optional";
    case KeysMode::required: return "required";
  }
  return "off";
}

std::optional<KeySet> parse_keys(std::string_view text, std::string &err) {
  json::Value v;
  std::string perr;
  if (!json::parse(text, v, &perr) || !v.is_object()) {
    err = "not a JSON object" + (perr.empty() ? std::string() : ": " + perr);
    return std::nullopt;
  }
  const std::string *format = v.get_string("format");
  if (!format || *format != kKeysFormat) {
    err = "\"format\" must be \"" + std::string(kKeysFormat) + "\"" + (format ? ", not \"" + *format + "\"" : "");
    return std::nullopt;
  }
  KeySet set;
  if (const json::Value *r = v.get("require"); r && !r->is_null()) {
    if (!r->is_bool()) {
      err = "\"require\" must be true or false";
      return std::nullopt;
    }
    set.require = r->b;
  }
  const json::Value *keys = v.get_array("keys");
  if (!keys) {
    err = "\"keys\" must be a list";
    return std::nullopt;
  }
  for (size_t i = 0; i < keys->arr.size(); ++i) {
    const json::Value &k = keys->arr[i];
    const std::string where = "keys[" + std::to_string(i) + "]";
    const std::string *name = k.is_object() ? k.get_string("name") : nullptr;
    if (!name || name->empty()) {
      err = where + ".name must be a non-empty string";
      return std::nullopt;
    }
    const std::optional<std::string> hash = key_hash_of(k, where, err);
    if (!hash) return std::nullopt;
    ApiKey key{.name = *name, .sha256_hex = *hash};
    if (const json::Value *e = k.get("enabled"); e && !e->is_null()) {
      if (!e->is_bool()) {
        err = where + ".enabled must be true or false";
        return std::nullopt;
      }
      key.enabled = e->b;
    }
    set.keys.push_back(std::move(key));
  }
  return set;
}

bool ApiKeys::open(std::string path, std::string &err) {
  path_ = std::move(path);
  if (path_.empty()) return true;
  checked_ = clock::now();
  return load(err);
}

std::optional<ApiKeys::Stamp> ApiKeys::stamp() const {
  struct stat st{};
  if (::stat(path_.c_str(), &st) != 0) return std::nullopt;
  return Stamp{.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1'000'000'000 + st.st_mtim.tv_nsec, .size = static_cast<int64_t>(st.st_size)};
}

bool ApiKeys::load(std::string &err) {
  const std::optional<Stamp> s = stamp();
  std::ifstream f(path_, std::ios::binary);
  if (!s || !f) {
    err = "API keys file " + path_ + ": cannot be read; fix the path (XEN_API_KEYS_FILE) or its permissions";
    return false;
  }
  std::stringstream text;
  text << f.rdbuf();
  std::string why;
  std::optional<KeySet> set = parse_keys(text.str(), why);
  if (!set) {
    err = "API keys file " + path_ + ": " + why;
    return false;
  }
  set_ = std::move(*set);
  loaded_ = *s;
  return true;
}

void ApiKeys::refresh(clock::time_point now) {
  if (path_.empty() || now - checked_ < kCheckEvery) return;
  checked_ = now;
  const std::optional<Stamp> s = stamp();
  if (s && *s == loaded_) return;
  std::string err;
  if (load(err)) {
    if (failing_) std::fprintf(stderr, "server: API keys file %s reads again (%zu keys)\n", path_.c_str(), set_.keys.size());
    failing_ = false;
  } else if (!failing_) {
    std::fprintf(stderr, "server: %s; the keys read before stay in use\n", err.c_str());
    failing_ = true;
  }
}

KeysMode ApiKeys::mode(clock::time_point now) {
  if (path_.empty()) return KeysMode::off;
  refresh(now);
  return set_.require ? KeysMode::required : KeysMode::optional;
}

std::optional<std::string> ApiKeys::name_of(std::string_view presented, clock::time_point now) {
  if (path_.empty() || presented.empty()) return std::nullopt;
  refresh(now);
  const std::string hash = util::sha256_hex(presented);
  std::optional<std::string> found;
  for (const ApiKey &k : set_.keys)  // every key compared, so the time says nothing about which one matched
    if (util::equal_constant_time(hash, k.sha256_hex) && k.enabled && !found) found = k.name;
  return found;
}

}  // namespace xenithium::server
