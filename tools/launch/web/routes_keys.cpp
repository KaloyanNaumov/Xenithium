// Xenithium · the keys module: the server's API keys (models/console/keys.json, read by the server through
// XEN_API_KEYS_FILE) and its admin token (GET /api/keys, POST /api/keys, PATCH/DELETE /api/keys/{id}, PUT
// /api/keys/require, PUT/DELETE /api/keys/admin). Every call answers with the keys as they now are; no key or token
// is ever sent back, except a key the console generated, once, in the answer that created it.
#include <algorithm>
#include <chrono>
#include <memory>

#include "admin_token.hpp"
#include "clock.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "keys_file.hpp"
#include "launching.hpp"
#include "modules.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::launch::web {

namespace {

// Asking the running server whether it checks keys must not hold up the Keys screen.
constexpr std::chrono::milliseconds kStatusTimeout{2000};

struct ChangeRight {
  bool allowed = true;
  std::optional<std::string> reason{};
};

// As for PUT /api/access: with a console token any signed-in browser; with none, this machine only.
ChangeRight change_right(const Console &c, const Peer &peer) {
  if (c.access.token_required() || peer.loopback) return {};
  return {.allowed = false, .reason = "Only this machine can change keys while no console token is set. Open the console on the machine itself, or set a console token."};
}

void refuse_unless_allowed(const Console &c, const Peer &peer) {
  if (const ChangeRight r = change_right(c, peer); !r.allowed) throw ApiError(status::kForbidden, "forbidden", *r.reason);
}

// Whether the server on this machine checks keys: a running server says so in the status endpoint (`api_keys`); one
// built before keys does not. With none running, the server this console launches is of its own build, which does.
std::optional<std::string> unsupported_reason(Console &c) {
  if (c.server.state() != ServerState::serving) return std::nullopt;
  const EngineReply r = c.engine.get("/xenithium/v1/status", client::kConsole, kStatusTimeout);
  const json::Value status = r.json();
  if (!r.reachable || r.status != status::kOk || !status.is_object() || status.get("api_keys")) return std::nullopt;
  return "The running server was built before API keys, so it does not check them. Update it to use them.";
}

json::Value admin_json(Console &c, const ChangeRight &right) {
  const bool env = admin_token_from_environment();
  const AdminTokenRecord rec = c.store.get<AdminTokenRecord>();
  const json::Value server = c.server.info();
  const std::optional<int64_t> started = int_at(server, "started_at_ms");
  const bool running = c.server.state() != ServerState::stopped;
  const bool restart_needed = !env && running && rec.changed_at_ms && started && *started < *rec.changed_at_ms;
  std::optional<std::string> reason = right.reason;
  if (env) reason = "XEN_ADMIN_TOKEN comes from console.env (or the environment). Change it there and run scripts/console.sh restart.";
  return jobj({{"set", jbool(env || !rec.token.empty())},
               {"source", jstr(env ? "environment" : rec.token.empty() ? "none" : "console")},
               {"can_change", jbool(!reason)},
               {"cannot_change_reason", jstr_or_null(reason)},
               {"changed_at_ms", env ? jnull() : jint_or_null(rec.changed_at_ms)},
               {"restart_needed", jbool(restart_needed)}});
}

json::Value key_json(const StoredKey &k, const ClientUsage &u) {
  return jobj({{"id", jstr(k.id)},
               {"name", jstr(k.name)},
               {"hint", jstr(k.hint)},
               {"enabled", jbool(k.enabled)},
               {"created_at_ms", jint(k.created_at_ms)},
               {"last_used_at_ms", jint_or_null(u.last_request_ms)},
               {"requests_today", jint(u.requests_today)},
               {"cost_today", jnum_or_null(u.cost_today)}});
}

// The GET /api/keys body (ServerKeys).
json::Value keys_json(Console &c, const KeysStore &store, const Peer &peer) {
  const KeysStore::Read r = store.read();
  const std::optional<std::string> unsupported = unsupported_reason(c);
  ChangeRight right = change_right(c, peer);
  if (r.error) right = {.allowed = false, .reason = r.error};
  std::vector<std::string> names;
  for (const StoredKey &k : r.file.keys) names.push_back(k.name);
  const std::map<std::string, ClientUsage> usage = c.client_usage(names);
  json::Value list = jarr();
  for (const StoredKey &k : r.file.keys) list.push(key_json(k, usage.at(k.name)));
  return jobj({{"supported", jbool(!unsupported)},
               {"unsupported_reason", jstr_or_null(unsupported)},
               {"can_change", jbool(right.allowed && !unsupported)},
               {"cannot_change_reason", jstr_or_null(unsupported ? unsupported : right.reason)},
               {"require", jbool(r.file.require)},
               {"keys", list},
               {"admin", admin_json(c, change_right(c, peer))}});
}

// POST /api/keys: the operator's own key, or one generated here (returned once, as `key`) when the body has none.
json::Value add_key(Console &c, KeysStore &store, Call &call) {
  refuse_unless_allowed(c, call.peer);
  const json::Value body = call.body();
  const std::string name(string_at(body, "name").value_or(""));
  const std::optional<std::string> given = string_at(body, "key");
  const std::string key = given && !given->empty() ? *given : new_api_key();
  if (const std::optional<std::string> p = token_problem(key)) throw ApiError(status::kBadRequest, "invalid", "The key cannot be used: " + *p);
  const std::string hash = util::sha256_hex(key);
  std::string clean;
  store.update([&](KeysFile &f) {
    if (const std::optional<std::string> p = key_name_problem(name, f.keys)) throw ApiError(status::kBadRequest, "invalid", *p);
    if (std::ranges::any_of(f.keys, [&hash](const StoredKey &k) { return util::equal_constant_time(k.sha256, hash); }))
      throw ApiError(status::kBadRequest, "invalid", "Another key is the same. Generate a new one.");
    clean = clean_key_name(name);
    f.keys.push_back({.id = next_key_id(f.keys), .name = clean, .sha256 = hash, .hint = key_hint(key), .enabled = true, .created_at_ms = unix_now_ms()});
  });
  c.activity.note(ActivityLevel::info, "API key added: " + clean);
  json::Value out = keys_json(c, store, call.peer);
  if (!given || given->empty()) out.set("key", jstr(key));
  return out;
}

// Every client needs a key and this is the last one on: turning it off or deleting it would lock every client out.
void refuse_last_key(const KeysFile &f, const StoredKey &k) {
  const bool another_on = std::ranges::any_of(f.keys, [&k](const StoredKey &x) { return x.enabled && x.id != k.id; });
  if (f.require && !another_on)
    throw ApiError(status::kConflict, "last_key", "It is the last key that is on, and every client needs one. Add another, or stop asking for keys first.");
}

json::Value set_enabled(Console &c, KeysStore &store, Call &call) {
  refuse_unless_allowed(c, call.peer);
  const std::optional<bool> enabled = bool_at(call.body(), "enabled");
  if (!enabled) throw ApiError(status::kBadRequest, "invalid", "Send {\"enabled\": true} or {\"enabled\": false}.");
  std::string name;
  store.update([&](KeysFile &f) {
    StoredKey *k = f.find(call.param("id"));
    if (!k) throw ApiError(status::kNotFound, "not_found", "That key is gone. Reload the list.");
    if (!*enabled) refuse_last_key(f, *k);
    k->enabled = *enabled;
    name = k->name;
  });
  c.activity.note(ActivityLevel::info, "API key " + std::string(*enabled ? "turned on: " : "turned off: ") + name);
  return keys_json(c, store, call.peer);
}

json::Value delete_key(Console &c, KeysStore &store, Call &call) {
  refuse_unless_allowed(c, call.peer);
  std::string name;
  store.update([&](KeysFile &f) {
    const StoredKey *k = f.find(call.param("id"));
    if (!k) throw ApiError(status::kNotFound, "not_found", "That key is gone. Reload the list.");
    refuse_last_key(f, *k);
    name = k->name;
    std::erase_if(f.keys, [&](const StoredKey &x) { return x.id == call.param("id"); });
  });
  c.activity.note(ActivityLevel::info, "API key deleted: " + name);  // past requests keep the name
  return keys_json(c, store, call.peer);
}

json::Value set_require(Console &c, KeysStore &store, Call &call) {
  refuse_unless_allowed(c, call.peer);
  const std::optional<bool> require = bool_at(call.body(), "require");
  if (!require) throw ApiError(status::kBadRequest, "invalid", "Send {\"require\": true} or {\"require\": false}.");
  store.update([&](KeysFile &f) {
    if (*require && !f.any_enabled()) throw ApiError(status::kConflict, "no_keys", "Add a key first, or no client could use the server.");
    f.require = *require;
  });
  c.activity.note(ActivityLevel::info, *require ? "API keys required" : "API keys optional");
  return keys_json(c, store, call.peer);
}

// PUT / DELETE /api/keys/admin: the token the server gets at its next start (XEN_ADMIN_TOKEN).
json::Value set_admin(Console &c, KeysStore &store, Call &call, std::optional<std::string> token) {
  if (admin_token_from_environment())
    throw ApiError(status::kForbidden, "forbidden", "XEN_ADMIN_TOKEN comes from console.env (or the environment). Change it there and run scripts/console.sh restart.");
  refuse_unless_allowed(c, call.peer);
  if (token)
    if (const std::optional<std::string> p = token_problem(*token)) throw ApiError(status::kBadRequest, "invalid", *p);
  c.store.put(AdminTokenRecord{.token = token.value_or(""), .changed_at_ms = unix_now_ms()});
  c.activity.note(ActivityLevel::info, token ? "Server admin token set" : "Server admin token removed");
  return keys_json(c, store, call.peer);
}

}  // namespace

void add_keys_routes(Router &router, Console &c) {
  const auto store = std::make_shared<KeysStore>(join_path(c.paths.console_dir, std::string(kConsoleKeysFileName)));
  router.add("GET", "/api/keys", [&c, store](Call &call) { reply_json(call.res, status::kOk, keys_json(c, *store, call.peer)); });
  router.add("POST", "/api/keys", [&c, store](Call &call) { reply_json(call.res, status::kOk, add_key(c, *store, call)); });
  router.add("PUT", "/api/keys/require", [&c, store](Call &call) { reply_json(call.res, status::kOk, set_require(c, *store, call)); });
  router.add("PUT", "/api/keys/admin", [&c, store](Call &call) {
    reply_json(call.res, status::kOk, set_admin(c, *store, call, string_at(call.body(), "token").value_or("")));
  });
  router.add("DELETE", "/api/keys/admin", [&c, store](Call &call) { reply_json(call.res, status::kOk, set_admin(c, *store, call, std::nullopt)); });
  router.add("PATCH", "/api/keys/{id}", [&c, store](Call &call) { reply_json(call.res, status::kOk, set_enabled(c, *store, call)); });
  router.add("DELETE", "/api/keys/{id}", [&c, store](Call &call) { reply_json(call.res, status::kOk, delete_key(c, *store, call)); });
}

}  // namespace xenithium::launch::web
