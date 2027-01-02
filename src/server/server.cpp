#include "xenithium/server/server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <memory>
#include <future>
#include <mutex>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "xenithium/memory/kv_sizing.hpp"
#include "xenithium/server/alerts.hpp"
#include "xenithium/server/api_keys.hpp"
#include "xenithium/server/control.hpp"
#include "xenithium/server/engine_api.hpp"
#include "xenithium/server/expert_exchange_metrics.hpp"
#include "xenithium/server/graph_cache_metrics.hpp"
#include "xenithium/server/expert_store_metrics.hpp"
#include "xenithium/server/expert_plan_view.hpp"
#include "xenithium/server/kv_offload_metrics.hpp"
#include "xenithium/server/vllm_parity_metrics.hpp"
#include "xenithium/server/spec_metrics.hpp"
#include "xenithium/server/grammar_checker.hpp"
#include "xenithium/server/lane_workers.hpp"
#include "xenithium/server/local_caller.hpp"
#include "xenithium/server/messages.hpp"
#include "xenithium/server/otel.hpp"
#include "xenithium/server/placeholder_literals.hpp"
#include "xenithium/server/otel.hpp"
#include "xenithium/server/request_log.hpp"
#include "xenithium/server/request_timings.hpp"
#include "xenithium/server/responses.hpp"
#include "xenithium/server/vllm_compat.hpp"
#include "xenithium/text/han_gate.hpp"
#include "xenithium/util/debug_parts.hpp"
#include "xenithium/server/spec_cache.hpp"
#include "xenithium/text/han_mask.hpp"
#include "xenithium/text/framed_constraint.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/xgrammar_constraint.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/failure_backoff.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/random_hex.hpp"
#include "xenithium/util/sha256.hpp"
#include "xenithium/util/wav.hpp"

namespace xenithium::server {

using json::Value;

namespace detail {
// The request's output constraint told to the model (XEN_CONSTRAINT_IN_PROMPT, or the request's constraint_in_prompt):
// one line at the end of the last user message naming the schema / pattern / grammar / choices, as OpenAI's structured outputs show the model the
// schema. Without it the model writes blind and the grammar corrects it token by token (field order, types, formats the
// prompt never named). Empty: nothing to tell (no constraint, a structural tag).
std::string constraint_note(const json::Value& schema, bool constrained, bool raw_choice, bool xg_on, int xg_kind, const std::string& xg_source) {
  using Value = json::Value;
  if (xg_on) {
    switch (static_cast<text::XgrammarKind>(xg_kind)) {
      case text::XgrammarKind::regex:
        return "Answer with text that matches this regular expression exactly, and nothing else:\n" + xg_source;
      case text::XgrammarKind::grammar:
        return "Answer with text that follows this grammar exactly, and nothing else:\n" + xg_source;
      case text::XgrammarKind::json_schema:
        return "Answer with JSON that matches this JSON schema:\n" + xg_source;
      case text::XgrammarKind::structural_tag:
        return {};
    }
    return {};
  }
  if (!constrained) return {};
  if (raw_choice) {
    const Value* e = schema.get("enum");
    if (!e || !e->is_array()) return {};
    std::string s = "Answer with exactly one of these, and nothing else:";
    for (const Value& v : e->arr) s += "\n" + (v.is_string() ? v.str : json::dump(v));
    return s;
  }
  if (schema.obj.size() == 1 && schema.get_string("type") && *schema.get_string("type") == "object") return "Answer with a JSON object.";
  return "Answer with JSON that matches this JSON schema:\n" + json::dump(schema);
}

// `messages` with the note added to the last user message (a string or text parts): everything before that message
// renders as without the note, so a conversation's cached prefix survives a constrained turn (the note in the system
// block changed the prompt from its first token). No user message: the system message, or a new one first.
json::Value with_constraint_note(const json::Value& messages, const std::string& note) {
  using Value = json::Value;
  Value out = messages;
  if (!out.is_array()) return out;
  auto add = [&](Value& m) {
    Value* c = m.get("content");
    if (c && c->is_string()) {
      c->str += (c->str.empty() ? "" : "\n\n") + note;
      return true;
    }
    if (c && c->is_array()) {
      Value part = Value::object();
      part.set("type", Value::string("text"));
      part.set("text", Value::string("\n\n" + note));
      c->push(std::move(part));
      return true;
    }
    return false;
  };
  for (size_t i = out.arr.size(); i-- > 0;)
    if (out.arr[i].is_object())
      if (const std::string* role = out.arr[i].get_string("role"); role && *role == "user") {
        if (add(out.arr[i])) return out;
        break;
      }
  if (!out.arr.empty() && out.arr[0].is_object())
    if (const std::string* role = out.arr[0].get_string("role"); role && (*role == "system" || *role == "developer") && add(out.arr[0])) return out;
  Value sys = Value::object();
  sys.set("role", Value::string("system"));
  sys.set("content", Value::string(note));
  out.arr.insert(out.arr.begin(), std::move(sys));
  return out;
}

}  // namespace detail

namespace {

constexpr size_t kMaxChoices = 128;  // OpenAI's `n` bound
constexpr size_t kMaxGrammarBytes = 256 * 1024;  // a client's regex, grammar, structural tag or schema for xgrammar

// The console's endpoints (docs/engine-endpoints.md): the events stream's tick interval (asked values are clamped),
// its heartbeat, how many streams one server feeds; drain's deadline; a client name's length.
constexpr int kTickMinMs = 250, kTickMaxMs = 5000, kTickDefaultMs = 500;
constexpr auto kHeartbeat = std::chrono::seconds(15);
constexpr size_t kMaxEventsClients = 32;
// Of those, the streams only admins may open, so idle streams of anyone cannot take the console's live view.
constexpr size_t kAdminEventsClients = 4;
constexpr int kDrainDefaultS = 120, kDrainMinS = 1, kDrainMaxS = 3600;
constexpr size_t kClientNameMax = 64;
constexpr auto kAlertLookEvery = std::chrono::seconds(1);
constexpr int kLoopWaitMs = 1000;  // the loop's longest sleep (idle sweeps, timers)
// Descriptors the connection cap leaves to the rest of the server: the model's files while it loads, epoll and the
// eventfd, a video's memory file and the ffmpeg pipes.
constexpr rlim_t kReservedDescriptors = 64;
// How long accept rests after the process ran out of descriptors (EMFILE and friends) before it tries again: the
// listening socket stays readable meanwhile, and a level-triggered loop would spin on it.
constexpr auto kAcceptRetry = std::chrono::milliseconds(100);
// How long a connection closed after an answer keeps reading what its client still sends, so the client gets to read
// the answer before the socket goes (linger_close).
constexpr auto kLinger = std::chrono::seconds(2);
// A request body's limit on a server without media input. The default 64 MiB is for inline images and video; text
// alone fills a 262144-token context in about 1 MiB (2.4 MiB as JSON \u escapes of CJK), so 16 MiB leaves room for
// long tool lists and token-id prompts.
constexpr size_t kTextOnlyBodyBytes = size_t{16} << 20;
constexpr std::string_view kBearer = "Bearer ";
constexpr std::string_view kConsolePrefix = "/xenithium/v1/";

// A connection's peer: its address as text and whether it is this machine (127.0.0.0/8, ::1, ::ffff:127.x.x.x).
struct Peer {
  std::string address;
  bool loopback = false;
};

// Connections the server keeps at once: the configured cap, else what the descriptor limit leaves after
// kReservedDescriptors (half of a limit too small for that).
size_t connection_cap_of(int configured) {
  if (configured > 0) return static_cast<size_t>(configured);
  rlimit lim{};
  ::getrlimit(RLIMIT_NOFILE, &lim);
  constexpr rlim_t kUnlimited = rlim_t{1} << 20;  // RLIM_INFINITY: a cap the kernel's file table bounds anyway
  const rlim_t n = lim.rlim_cur == RLIM_INFINITY ? kUnlimited : lim.rlim_cur;
  return static_cast<size_t>(n > 2 * kReservedDescriptors ? n - kReservedDescriptors : n / 2);
}

Peer peer_of(const sockaddr_storage &ss) {
  char text[INET6_ADDRSTRLEN] = {};
  if (ss.ss_family == AF_INET) {
    const auto &a = reinterpret_cast<const sockaddr_in &>(ss);
    inet_ntop(AF_INET, &a.sin_addr, text, sizeof text);
    return {text, (ntohl(a.sin_addr.s_addr) >> 24) == 127};
  }
  if (ss.ss_family == AF_INET6) {
    const auto &a = reinterpret_cast<const sockaddr_in6 &>(ss);
    inet_ntop(AF_INET6, &a.sin6_addr, text, sizeof text);
    const bool mapped_loopback = IN6_IS_ADDR_V4MAPPED(&a.sin6_addr) && a.sin6_addr.s6_addr[12] == 127;
    return {text, IN6_IS_ADDR_LOOPBACK(&a.sin6_addr) || mapped_loopback};
  }
  return {};
}

// The Anthropic Messages routes (their answers use the API's error envelope).
bool messages_route(std::string_view path) { return path == "/v1/messages" || path == "/v1/messages/count_tokens"; }

// The token of `Authorization: Bearer TOKEN` (or the Anthropic clients' `x-api-key: TOKEN`); empty without one.
std::string_view bearer_of(const http::Request &req) {
  const std::string *h = req.header("authorization");
  if (!h) return req.header("x-api-key") ? std::string_view(*req.header("x-api-key")) : std::string_view{};
  if (!std::string_view(*h).starts_with(kBearer)) return {};
  return std::string_view(*h).substr(kBearer.size());
}

// A name a client may give itself (X-Xenithium-Client): letters, digits and . _ @ : -, at most kClientNameMax.
bool valid_client_name(std::string_view s) {
  if (s.empty() || s.size() > kClientNameMax) return false;
  return std::all_of(s.begin(), s.end(), [](char ch) {
    return std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' || ch == '_' || ch == '@' || ch == ':' || ch == '-';
  });
}

// The integer `key` of a query string ("since_ms=5&limit=10"): nullopt when absent; `bad` when it is not an integer.
std::optional<long long> query_int(std::string_view query, std::string_view key, bool &bad) {
  while (!query.empty()) {
    const size_t amp = query.find('&');
    const std::string_view pair = query.substr(0, amp);
    query = amp == std::string_view::npos ? std::string_view() : query.substr(amp + 1);
    const size_t eq = pair.find('=');
    if (pair.substr(0, eq) != key) continue;
    const std::string value(eq == std::string_view::npos ? std::string_view() : pair.substr(eq + 1));
    char *end = nullptr;
    errno = 0;
    const long long v = std::strtoll(value.c_str(), &end, 10);
    if (value.empty() || *end != '\0' || errno != 0) {
      bad = true;
      return std::nullopt;
    }
    return v;
  }
  return std::nullopt;
}

using util::random_hex;

void append_int(std::string& out, long long v) {
  char b[24];
  const int n = std::snprintf(b, sizeof(b), "%lld", v);
  out.append(b, static_cast<size_t>(n));
}

// A request error in OpenAI's shape.
struct ApiError {
  int status;
  std::string message;
  std::string type;
  std::string param;
  std::optional<long long> retry_after_s{};  // sent as Retry-After (a 429 or 503 that says when to come back)
  bool anthropic = false;  // the answer to a /v1/messages request: the API's own error envelope
  ApiError(int s = 400, std::string m = {}, std::string t = "BadRequestError", std::string p = {})
      : status(s), message(std::move(m)), type(std::move(t)), param(std::move(p)) {}
};

std::string error_body(const ApiError& e) {
  if (e.anthropic) return messages::error_body(e.status, e.message);
  std::string s = "{\"error\":{\"message\":";
  json::write_string(e.message, s);
  s += ",\"type\":";
  json::write_string(e.type, s);
  s += ",\"param\":";
  if (e.param.empty()) s += "null";
  else json::write_string(e.param, s);
  s += ",\"code\":";
  append_int(s, e.status);
  s += "}}";
  return s;
}

// ---- typed field readers: absent/null leaves `out` unchanged.

bool read_number(const Value& req, const char* key, double& out, ApiError& err) {
  const Value* v = req.get(key);
  if (!v || v->is_null()) return true;
  if (!v->is_number()) {
    err = {400, std::string(key) + " must be a number", "BadRequestError", key};
    return false;
  }
  out = v->num;
  return true;
}

bool read_int(const Value& req, const char* key, long long& out, bool& present, ApiError& err) {
  present = false;
  const Value* v = req.get(key);
  if (!v || v->is_null()) return true;
  if (!v->is_number() || v->num != std::floor(v->num) || std::fabs(v->num) > 9.0e15) {
    err = {400, std::string(key) + " must be an integer", "BadRequestError", key};
    return false;
  }
  out = static_cast<long long>(v->num);
  present = true;
  return true;
}

bool read_bool(const Value& req, const char* key, bool& out, ApiError& err) {
  const Value* v = req.get(key);
  if (!v || v->is_null()) return true;
  if (!v->is_bool()) {
    err = {400, std::string(key) + " must be a boolean", "BadRequestError", key};
    return false;
  }
  out = v->b;
  return true;
}

// OpenAI `logit_bias`: {"<token id>": bias}, bias in [-100, 100].
bool read_logit_bias(const Value& r, int32_t vocab, std::unordered_map<int32_t, float>& out, ApiError& err) {
  const Value* v = r.get("logit_bias");
  if (!v || v->is_null()) return true;
  if (!v->is_object()) {
    err = {400, "logit_bias must be an object of token id to bias", "BadRequestError", "logit_bias"};
    return false;
  }
  for (const json::Member& m : v->obj) {
    char* end = nullptr;
    errno = 0;
    const long id = std::strtol(m.first.c_str(), &end, 10);
    if (m.first.empty() || *end != '\0' || errno != 0 || id < 0 || id >= static_cast<long>(vocab)) {
      err = {400,
             "logit_bias keys must be token ids in [0, " + std::to_string(vocab) + "): \"" + m.first + "\"",
             "BadRequestError",
             "logit_bias"};
      return false;
    }
    if (!m.second.is_number()) {
      err = {400, "logit_bias values must be numbers", "BadRequestError", "logit_bias"};
      return false;
    }
    if (m.second.num < -100.0 || m.second.num > 100.0) {
      err = {400, "logit_bias values must be in [-100, 100]", "BadRequestError", "logit_bias"};
      return false;
    }
    out[static_cast<int32_t>(id)] = static_cast<float>(m.second.num);
  }
  return true;
}

// A structured output request xgrammar serves (xgrammar_constraint.hpp): its kind, its source text and the request
// field it came from (for a 400).
struct XgRequest {
  bool on = false;
  text::XgrammarKind kind = text::XgrammarKind::regex;
  std::string source, param;
  bool server_chosen = false;  // the server's own grammar (tool calls): one it cannot compile runs unconstrained
  bool client_text = true;     // the source holds text a client wrote (SpecCache::Lane::single)
};

// A request's structured output as prepare() read it, for attach_constraint to compile.
struct ConstraintRequest {
  Value schema;  // the JSON schema; with raw_choice, an object whose "enum" holds the choices
  bool raw_choice = false;
  XgRequest xg;
  std::string calls_only;       // tool_choice required in the chat format's own calls (the JSON when that has no grammar in time)
  std::string calls_or_answer;  // the client's format is the answer's; the reply may call tools instead (the grammar of that)
};

// Where prepare() left a request: ready to commit, refused (Prepared::err), or waiting for the worker of a grammar lane
// (Prepared::grammar_lane), which compiles its grammar and finishes it.
enum class PrepareStep : uint8_t { ready, refused, deferred };

// `response_format` (OpenAI) and the guided_json / guided_choice extensions become a JSON schema
// the decoded text must follow; guided_regex / guided_grammar, structured_outputs regex / grammar / structural_tag
// and response_format structural_tag become an xgrammar request (`xg`).
bool parse_response_format(const Value& r, Value& schema, bool& have, bool& raw, XgRequest& xg, ApiError& err) {
  have = false;
  raw = false;
  xg = {};
  // A schema or a choice list wins over every other field, as it did when it was the only kind served; two of the
  // other kinds without one are refused, since one of them would be dropped silently.
  const Value* so_kinds = r.get_object("structured_outputs");
  const auto given = [](const Value* o, const char* k) {
    const Value* v = o ? o->get(k) : nullptr;
    return v && !v->is_null() && !(v->is_bool() && !v->b);
  };
  if (!given(&r, "guided_json") && !r.get_array("guided_choice") && !given(so_kinds, "json") && !given(so_kinds, "choice")) {
    std::vector<std::string> kinds;
    for (const char* k : {"guided_regex", "guided_grammar"})
      if (given(&r, k)) kinds.push_back(k);
    for (const char* k : {"regex", "grammar", "structural_tag", "json_object"})
      if (given(so_kinds, k)) kinds.push_back(std::string("structured_outputs.") + k);
    if (kinds.size() > 1) {
      std::string list;
      for (const auto& k : kinds) list += (list.empty() ? "" : ", ") + k;
      err = {400, "only one kind of structured output per request (given: " + list + ")", "BadRequestError", kinds[1]};
      return false;
    }
  }
  auto take = [&](text::XgrammarKind kind, const Value& v, const char* param) {
    if (v.is_string())
      xg.source = v.str;
    else if (kind == text::XgrammarKind::structural_tag && v.is_object())
      xg.source = json::dump(v);
    else {
      err = {400, std::string(param) + (kind == text::XgrammarKind::structural_tag ? " must be an object or its JSON text" : " must be a string"),
             "BadRequestError", param};
      return false;
    }
    if (xg.source.empty()) {
      err = {400, std::string(param) + " is empty", "BadRequestError", param};
      return false;
    }
    xg.on = true;
    xg.kind = kind;
    xg.param = param;
    have = true;
    return true;
  };
  if (const Value* g = r.get("guided_json"); g && !g->is_null()) {
    if (g->is_object()) {
      schema = *g;
      have = true;
      return true;
    }
    if (g->is_string()) {
      Value parsed;
      std::string perr;
      if (!json::parse(g->str, parsed, &perr) || !parsed.is_object()) {
        err = {400, "guided_json must be a JSON schema object or its text: " + perr, "BadRequestError", "guided_json"};
        return false;
      }
      schema = parsed;
      have = true;
      return true;
    }
    err = {400, "guided_json must be a JSON schema object or its text", "BadRequestError", "guided_json"};
    return false;
  }
  if (const Value* g = r.get_array("guided_choice"); g) {
    for (const Value& c : g->arr)
      if (!c.is_string()) {
        err = {400, "guided_choice must be a list of strings", "BadRequestError", "guided_choice"};
        return false;
      }
    Value s = Value::object();
    s.set("type", Value::string("string"));
    s.set("enum", *g);
    schema = s;
    have = true;
    raw = true;  // guided_choice emits the choice text itself
    return true;
  }
  if (const Value* so = so_kinds; so && (given(so, "json") || given(so, "choice") || (!given(&r, "guided_regex") && !given(&r, "guided_grammar")))) {
    if (const Value* j = so->get("json"); j && !j->is_null()) {
      Value pick = Value::object();
      pick.set("guided_json", *j);
      return parse_response_format(pick, schema, have, raw, xg, err);
    }
    if (const Value* ch = so->get("choice"); ch && !ch->is_null()) {
      Value pick = Value::object();
      pick.set("guided_choice", *ch);
      return parse_response_format(pick, schema, have, raw, xg, err);
    }
    if (const Value* x = so->get("regex"); x && !x->is_null()) return take(text::XgrammarKind::regex, *x, "structured_outputs.regex");
    if (const Value* x = so->get("grammar"); x && !x->is_null()) return take(text::XgrammarKind::grammar, *x, "structured_outputs.grammar");
    if (const Value* x = so->get("structural_tag"); x && !x->is_null())
      return take(text::XgrammarKind::structural_tag, *x, "structured_outputs.structural_tag");
    if (const Value* x = so->get("json_object"); x && x->is_bool() && x->b) {
      Value s = Value::object();
      s.set("type", Value::string("object"));
      schema = s;
      have = true;
      return true;
    }
    err = {400, "structured_outputs supports json, regex, choice, grammar, json_object and structural_tag", "BadRequestError", "structured_outputs"};
    return false;
  }
  if (const Value* g = r.get("guided_regex"); g && !g->is_null()) return take(text::XgrammarKind::regex, *g, "guided_regex");
  if (const Value* g = r.get("guided_grammar"); g && !g->is_null()) return take(text::XgrammarKind::grammar, *g, "guided_grammar");
  const Value* rf = r.get("response_format");
  if (!rf || rf->is_null()) return true;
  if (!rf->is_object()) {
    err = {400, "response_format must be an object", "BadRequestError", "response_format"};
    return false;
  }
  const std::string* t = rf->get_string("type");
  if (!t) {
    err = {400, "response_format.type is required", "BadRequestError", "response_format"};
    return false;
  }
  if (*t == "text") return true;
  if (*t == "json_object") {
    Value s = Value::object();
    s.set("type", Value::string("object"));
    schema = s;
    have = true;
    return true;
  }
  if (*t == "json_schema") {
    const Value* js = rf->get_object("json_schema");
    if (!js) {
      err = {400, "response_format.json_schema is required when type is json_schema", "BadRequestError",
             "response_format"};
      return false;
    }
    const Value* s = js->get_object("schema");
    if (!s) {
      err = {400, "response_format.json_schema.schema is required", "BadRequestError", "response_format"};
      return false;
    }
    schema = *s;
    have = true;
    return true;
  }
  if (*t == "structural_tag") return take(text::XgrammarKind::structural_tag, *rf, "response_format");
  err = {400, "response_format.type must be text, json_object, json_schema or structural_tag", "BadRequestError", "response_format"};
  return false;
}

// tool_choice: "none" | "auto" | "required" | {"type":"function","function":{"name"...}}.
bool parse_tool_choice(const Value& r, std::string& mode, std::string& name, ApiError& err) {
  mode = "auto";
  name.clear();
  const Value* v = r.get("tool_choice");
  if (!v || v->is_null()) return true;
  if (v->is_string()) {
    if (v->str == "none" || v->str == "auto" || v->str == "required") {
      mode = v->str;
      return true;
    }
    err = {400, "tool_choice must be \"none\", \"auto\", \"required\" or a function object", "BadRequestError",
           "tool_choice"};
    return false;
  }
  if (v->is_object()) {
    const Value* f = v->get_object("function");
    const std::string* n = f ? f->get_string("name") : nullptr;
    if (!n || n->empty()) {
      err = {400, "tool_choice.function.name is required", "BadRequestError", "tool_choice"};
      return false;
    }
    mode = "function";
    name = *n;
    return true;
  }
  err = {400, "tool_choice must be \"none\", \"auto\", \"required\" or a function object", "BadRequestError",
         "tool_choice"};
  return false;
}

// "xenithium": {"trace": true} (a chat stream's chunks say how their tokens were made). Unknown fields inside are ignored.
bool read_trace(const Value& r, bool& trace, ApiError& err) {
  const Value* x = r.get("xenithium");
  if (!x || x->is_null()) return true;
  if (!x->is_object()) return err = {400, "xenithium must be an object: {\"trace\": true}", "BadRequestError", "xenithium"}, false;
  const Value* t = x->get("trace");
  if (!t || t->is_null()) return true;
  if (!t->is_bool())
    return err = {400, "xenithium.trace must be true or false (this server has no trace levels)", "BadRequestError", "xenithium"}, false;
  trace = t->b;
  return true;
}

}  // namespace

// =====================================================================================

struct Server::Impl final : core::EventSink {
  struct Gen;
  struct SpeechJob;
  struct EventsClient;
  struct Prepared;
  using clock = std::chrono::steady_clock;

  struct Conn {
    int fd = -1;
    std::string in;
    std::string out;
    size_t out_off = 0;
    http::RequestParser parser;
    bool continue_sent = false;
    bool head_checked = false;  // the request now arriving passed refused_from_head (reset per request)
    bool bearer_judged = false;  // its bearer went through bearer_backoff (reset per request)
    // A closing answer was flushed: the write side is shut and what the client still sends is dropped until it closes
    // or this time passes (linger_close).
    std::optional<std::chrono::steady_clock::time_point> linger_until;
    bool epollout = false;
    bool close_after_flush = false;
    bool closed = false;
    bool dirty = false;
    bool preparing = false;  // a request is on a prepare thread: input waits, the Conn outlives a close
    Prepared* prep = nullptr;  // that request's job while preparing (it outlives the Conn's close: prepared())
    Gen* gen = nullptr;  // the request this connection is waiting on
    SpeechJob* speech = nullptr;  // or the utterance it is waiting on (POST /v1/audio/speech)
    EventsClient* events = nullptr;  // the connection carries an events stream (GET /xenithium/v1/events) until it closes
    Peer peer;
    std::chrono::steady_clock::time_point last_activity = std::chrono::steady_clock::now();
    // Since when the request now arriving has been arriving (its first byte, or the end of the response before it);
    // nullopt while no request bytes wait. sweep_slow_requests holds it to Config::request_receive_s.
    std::optional<std::chrono::steady_clock::time_point> request_since;
    explicit Conn(http::Limits lim) : parser(lim) {}
  };

  // An events stream (GET /xenithium/v1/events): its interval, what it may see, and the counters of its last tick (each
  // tick reports what moved since).
  struct EventsClient {
    Conn* conn = nullptr;
    int interval_ms = kTickDefaultMs;
    bool admin = false;  // sees request ids, clients and the `request` events
    clock::time_point next_tick{}, last_write{}, last_tick{};
    core::Stats last;
  };

  struct ToolCall {
    std::string id, name, arguments;
  };

  // One choice (`n` of them per request): its own engine request and output state.
  struct Choice {
    uint64_t engine_id = 0;
    bool done = false;
    bool echo_sent = false;
    int32_t completion_tokens = 0;
    int32_t cached_tokens = -1;  // prompt tokens the engine continued from its prefix cache (-1: not known yet)
    // For the requests log, the events stream and the answer's timings: engine steps that gave it tokens, when the
    // first and the latest came, the seconds it waited for a slot (negative: not known yet), and the draft tokens its
    // speculative steps checked and accepted.
    int32_t steps = 0;
    std::optional<std::chrono::steady_clock::time_point> t_first, t_last;
    float queue_s = -1.0f;
    // For the request's span (OTLP): the speculative steps that gave it tokens, and their drafts proposed / accepted.
    int32_t spec_steps = 0;
    int64_t drafted = 0, accepted = 0;
    int32_t draft_depth_max = 0;                      // the most drafts one of its steps carried
    std::shared_ptr<const core::RequestFacts> facts;  // what the engine counted for it alone (its last event; null until then)
    bool engine_cancelled = false;                    // the server ended it (a stop string) and cancelled the engine request: its last event comes later
    bool engine_ended = false;                        // ... and came while other choices of the request still ran
    int64_t drafted_tokens = 0, accepted_tokens = 0;
    const char* finish = "stop";
    text::Detokenizer detok;
    text::StopMatcher stop;
    std::unique_ptr<text::OutputParser> parser;
    // Accumulators.
    std::string text, reasoning, content;
    std::string raw;  // the generated text as fed to the parser (only under XEN_TOOL_PARSE_LOG)
    std::vector<ToolCall> calls;
    std::vector<std::string> stream_call_ids;
    // echo + logprobs.
    std::string echo_text;
    std::vector<int32_t> prompt_ids;
    size_t text_chars = 0;  // code points of the completion text so far (text_offset)
    bool token_ids = false;  // return_tokens_as_token_ids: logprob tokens as "token_id:N"
    std::string lp_tokens, lp_values, lp_top, lp_offsets;  // completions, comma-joined JSON items
    std::string lp_content;  // chat: comma-joined content entries
    explicit Choice(const text::Tokenizer& tok) : detok(tok, true) {}
  };

  struct Gen {
    uint64_t id = 0;
    Conn* conn = nullptr;  // nullptr once the client is gone
    bool chat = false;
    bool stream = false;
    bool include_usage = false;
    bool keep_alive = true;
    bool echo = false;  // completions echo
    int32_t prompt_tokens = 0;
    int top_n = -1;
    std::string rid;
    long long created = 0;
    std::string chunk_head;  // `data: {"id"...,"choices":[{"index":` up to the index
    std::vector<std::unique_ptr<Choice>> choices;
    Value tools;  // chat: the request's tools (the parsers read their schemas)
    bool tool_parse_log = false;  // XEN_TOOL_PARSE_LOG=1 and the request has tools the parser returns
    size_t remaining = 0;
    bool expired = false;  // a choice waited past the queue deadline: the answer is a 503
    int err_status = 0;    // a choice the engine failed as the request's own fault (Event::error_status, 400): its status and message
    std::string err_msg;
    std::string error;     // the first choice's engine error (a non-streamed answer's 500)
    // prompt_logprobs (an extension parameter): top alternatives per prompt
    // token (-1 = not asked), and its JSON list once the engine sent it (first choice's first event)
    int prompt_lp = -1;
    std::string prompt_lp_json;
    // tool_choice named (1) / required (2): the output JSON becomes the tool calls
    int forced = 0;
    std::string forced_name;
    bool parallel_calls = true;  // parallel_tool_calls: false keeps only the first call
    std::vector<int32_t> prompt_ids;
    std::vector<std::shared_ptr<void>> media;  // the prompt's images, held while the request lives
    // A /v1/responses request (served as chat, written back as Responses items / events)
    bool responses = false;
    responses::Meta meta;
    responses::Stream rstream;
    // A /v1/messages request (served as chat, written back as Anthropic content blocks / events)
    bool anthropic = false;
    messages::Stream mstream;
    bool mstarted = false;  // message_start sent: on the first event, which brings the prompt's cache share
    std::string pending_lp; // streaming: logprob entries not yet attached to an output_text delta
    // The console's views: who sent it (requests log), when (submit), the most context it may use, and whether its
    // streamed chunks say how each token was made ("xenithium": {"trace": true}).
    std::string client;
    std::chrono::steady_clock::time_point t_submit{};
    int64_t context_limit_tokens = 0;
    // For the request's span, set only with --otlp-traces-endpoint: its traceparent when it sent a valid one, and the
    // sampling it ran with.
    std::optional<otel::TraceContext> trace_parent;
    double temperature = 0, top_p = 0;
    int64_t max_tokens = 0;
    bool trace = false;
    // The last time a chunk went to the client (a stream's head, a delta): a long silence gets an SSE comment.
    std::chrono::steady_clock::time_point last_write = std::chrono::steady_clock::now();
  };

  // One utterance (POST /v1/audio/speech): its engine request, whose frames go to the speech hook, and the samples
  // the hook gives back. wav holds them until the last run (the file's sizes come first); pcm sends each run as an
  // HTTP chunk.
  struct SpeechJob {
    uint64_t engine_id = 0;
    Conn* conn = nullptr;
    AudioFormat format = AudioFormat::wav;
    bool keep_alive = true;
    bool head_sent = false;     // pcm: the chunked head is out, so a failure can only close the connection
    bool engine_done = false;   // the engine ended the request; the hook was told to finish
    std::vector<float> samples;  // wav: every run so far
  };

  // A generation request between the loop and a prepare thread: the body in,
  // the parsed request (or the error to answer) out.
  struct Prepared {
    Conn* conn = nullptr;
    bool chat = false, ka = true;
    std::string body;
    bool ok = false;
    ApiError err;
    double prep_s = 0;
    int n = 1;
    bool stream = false, include_usage = false;
    std::vector<int32_t> prompt;
    std::string prompt_text;
    bool thinking = false, tools_on = false, no_tool_parse = false, parallel_calls = true;
    int forced = 0;
    std::string forced_name;
    Value tools_val;
    core::SamplingParams sp;
    std::vector<std::string> stops;
    bool echo = false, token_ids = false;
    int explicit_prompt_lp = -1;
    std::vector<std::shared_ptr<void>> media;  // image leases (MediaHook), moved into the Gen
    bool responses = false;  // POST /v1/responses
    Value resp_request;  // its original request (echoed in the response object)
    responses::ToolNames resp_tool_names;  // what the prompt's tool names stand for (namespaced, custom)
    bool anthropic = false;   // POST /v1/messages (or /v1/messages/count_tokens)
    bool count_only = false;  // /v1/messages/count_tokens: the prompt's token count, no generation
    std::string client;  // who sent it (Impl::client_of)
    std::optional<otel::TraceContext> trace_parent;  // its traceparent, read only with --otlp-traces-endpoint
    bool trace = false;  // "xenithium": {"trace": true}
    // The body names an image or video part (mentions_media): the job takes a media lane (prepare_loop).
    bool media_lane = false;
    // The client left while the job waited or ran (close_conn): prepare stops before its next image or video, so a
    // gone client's media work frees its lane at the part it is on.
    std::atomic<bool> abandoned{false};
    std::chrono::steady_clock::time_point prep_started{};  // prep_s counts from here, a grammar lane's wait included
    std::optional<ConstraintRequest> constraint_request;   // the structured output asked for (attach_constraint)
    // POST /v1/audio/speech: prepare_speech() fills `prompt`, `sp` and the response's format instead.
    bool speech = false;
    AudioFormat audio_format = AudioFormat::wav;
    std::optional<SpecCache::Lane> grammar_lane;           // PrepareStep::deferred: the lane whose worker finishes it

    // `e` is the answer instead of a generation.
    PrepareStep refuse(ApiError e) {
      err = std::move(e);
      err.anthropic = anthropic;
      return PrepareStep::refused;
    }
    [[nodiscard]] double seconds_preparing() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - prep_started).count(); }
  };

  Config cfg;
  core::Engine& engine;
  // the request defaults defaults.set changes: read where a request is parsed (prepare threads), under defaults_mu; base_* = the start values
  std::mutex defaults_mu;
  core::SamplingParams live_sampling, base_sampling;
  text::han::Mode live_cjk = text::han::Mode::automatic, base_cjk = text::han::Mode::automatic;
  const text::Tokenizer& tok;
  const text::ChatFormat* chat_fmt;
  // Muse's Jinja template can leave `content` empty while the final answer is the tail of the
  // reasoning trace. Clients that only render `content` then look silent; lift the answer out.
  bool muse_answer_fallback = false;
  std::shared_ptr<const text::MessageFrame> frame;  // the chat format's message headers (a thinking chat's constraint follows them)
  std::vector<int32_t> frame_prompt;                // the generation prompt they follow
  int32_t frame_answer_marker = -1;                 // the token that ends the answer's header
  int listen_fd = -1;
  int epfd = -1;
  int wake_fd = -1;
  int bound_port = 0;
  std::atomic<bool> stopping{false};
  std::atomic<size_t> live{0};

  // Engine -> server handoff.
  std::mutex ev_mu;
  std::vector<core::Event> ev_pending;
  bool ev_signaled = false;

  std::chrono::steady_clock::time_point last_ka_sweep = std::chrono::steady_clock::now();
  std::unordered_set<Conn*> conns;
  // The connection cap (listen: Config::max_connections, or the descriptor limit less kReservedDescriptors), the
  // connections of each address other than loopback (at most half the cap each), and whether the listening socket is
  // watched: at the cap it is not until a connection closes; out of descriptors, not until accept_retry_at.
  size_t connection_cap = 0;
  std::unordered_map<std::string, size_t> conns_by_address;
  bool accepting = true;
  std::optional<clock::time_point> accept_retry_at;
  std::vector<Conn*> dirty;
  std::vector<Conn*> graveyard;
  std::unordered_map<uint64_t, std::unique_ptr<Gen>> gens;  // by group id
  std::unordered_map<uint64_t, std::pair<Gen*, size_t>> slots;  // engine id -> group, choice
  std::unordered_map<uint64_t, std::unique_ptr<SpeechJob>> speech_jobs;  // by engine id
  std::vector<SpeechHook::Audio> audio_pending;  // the speech hook's runs, under ev_mu like the engine's events
  uint64_t next_id = 0;
  std::atomic<uint64_t> rejected{0};  // 429s: the queue was full

  // Request spans (Config::otlp_traces_endpoint; null = off): the exporter owns a thread and a bounded queue.
  std::unique_ptr<otel::Exporter> exporter;
  std::atomic<uint64_t> otel_unsampled{0};  // spans of requests whose traceparent said "not sampled"
  // A choice the server ended on a stop string is cancelled in the engine, whose last event for it (with its facts) comes a loop
  // later, when the request is finished here: its span waits for that event (late_spans, by group id; late_by_engine, engine id ->
  // group id). Bounded: a full table exports the span without the facts.
  struct LateSpan {
    otel::RequestTrace t;
    int waiting = 0;  // choices whose last event has not come
  };
  static constexpr size_t kLateSpansMax = 1024;
  std::unordered_map<uint64_t, LateSpan> late_spans;
  std::unordered_map<uint64_t, uint64_t> late_by_engine;

  // The Han mask's decisions (Config::cjk_mask): requests masked, and unmasked by the rule that said so.
  static constexpr const char* kCjkRules[] = {"explicit", "default-off", "auto-latest-user-han", "auto-asked-chinese", "auto-prompt-han",
                                               "auto-latest-user-kana", "auto-asked-japanese", "auto-format-han"};
  std::atomic<uint64_t> cjk_on{0}, cjk_off[std::size(kCjkRules)] = {};
  std::mutex cjk_log_mu;  // the rate limit of the log line: 5 per 10 s window, the excess counted
  std::chrono::steady_clock::time_point cjk_window = {};
  int cjk_logged = 0;
  uint64_t cjk_suppressed = 0;

  std::string fingerprint;

  // Prepare threads: jobs in under prep_mu, results back under ev_mu with the engine's wake-up. Jobs with media (a
  // download, an image decode, a video through ffmpeg: seconds to minutes) run on at most media_lanes threads at
  // once, all but one, so a text request always finds a thread while slow media requests hold the others.
  std::vector<std::thread> prep_threads;
  std::mutex prep_mu;
  std::condition_variable prep_cv;
  std::deque<std::unique_ptr<Prepared>> prep_jobs;
  bool prep_stop = false;
  int media_lanes = 1;  // max(1, prepare_threads - 1)
  int media_running = 0;  // under prep_mu
  std::vector<std::unique_ptr<Prepared>> prep_done;  // under ev_mu
  // A client grammar that is not compiled yet leaves its prepare thread for the worker of its lane (SpecCache::Lane),
  // which compiles it and hands the request back as a prepare thread does: a slow grammar, or one waiting behind it,
  // never holds a prepare thread. One still queued after SpecCache::max_wait is answered busy then. Made in run().
  std::optional<LaneWorkers<std::unique_ptr<Prepared>>> grammar_workers;
  // Sentinels for epoll_event.data.ptr.
  char listen_tag = 0, wake_tag = 0;

  // The console's endpoints (loop thread only): API keys, the finished-requests log, the events streams and their
  // alerts, the drain, and the xenithium object of the traced chunk being written (empty: none).
  ApiKeys keys;
  util::FailureBackoff bearer_failures;  // wrong admin tokens and API keys by backoff_client (bearer_backoff)
  RequestLog request_log;
  std::vector<std::unique_ptr<EventsClient>> events_clients;
  Alerts alerts;
  clock::time_point alerts_looked{};
  api::ServerState state = api::ServerState::serving;
  int64_t drain_deadline_ms = 0;
  bool drain_idle = false;
  int64_t started_at_ms = api::unix_ms();
  std::string trace_json;

  Impl(Config c, core::Engine& e, const text::Tokenizer& t, const text::ChatFormat* f)
      : cfg(std::move(c)), engine(e), tok(t), chat_fmt(f) {
    if (cfg.arch == "muse_glimmer") {
      // The native parser needs the boundaries even when each delimiter is a special token.
      // Never infer an answer from prose in a framed self message.
      for (const char* m : {"<|start|>", "<|message|>", "<|eom|>", "<|eot|>"})
        if (const int32_t id = tok.token_id(m); id >= 0 && tok.is_special(id)) parser_markup.push_back(id);
      muse_answer_fallback = tok.token_id("<|message|>") < 0 && util::env_unless_zero("XEN_MUSE_ANSWER_FALLBACK");
    }
    if (const auto h = chat_fmt ? chat_fmt->message_headers() : std::nullopt) set_message_frame(*h);
    if (!cfg.media) cfg.limits.max_body_bytes = std::min(cfg.limits.max_body_bytes, kTextOnlyBodyBytes);
    live_sampling = base_sampling = engine.model().default_sampling;
    if (cfg.cjk_mask)
      live_cjk = base_cjk = *cfg.cjk_mask == Config::CjkMask::on ? text::han::Mode::on : *cfg.cjk_mask == Config::CjkMask::off ? text::han::Mode::off : text::han::Mode::automatic;
    fingerprint = "fp_" + random_hex(16);
    think_end = tok.token_id("</think>");
    think_begin = tok.token_id("<think>");
    if (think_begin < 0) think_begin = tok.token_id("[THINK]");
    if (think_end < 0) think_end = tok.token_id("[/THINK]");
    // special in Qwen4's vocabulary; Mistral v15's
    for (const char* m : {"<think>", "</think>", "<tool_call>", "</tool_call>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"})
      if (const int32_t id = tok.token_id(m); id >= 0 && tok.is_special(id)) parser_markup.push_back(id);
    im_start = tok.token_id("<|im_start|>");
    if (im_start < 0) im_start = tok.token_id("<|assistant|>");  // role-marker templates (flint): the generation prompt's header
    if (im_start < 0) im_start = tok.token_id("<|start|>");      // Muse's native message header (the generation prompt starts one)
    if (cfg.speech) cfg.speech->set_deliver([this](SpeechHook::Audio a) { on_audio(std::move(a)); });
    if (!cfg.otlp_traces_endpoint.empty()) start_tracing();
  }

  void start_tracing() {
    otel::ExporterOptions eo;
    eo.url = cfg.otlp_traces_endpoint;
    eo.protocol = cfg.otlp_protocol;
    eo.resource.service_name = cfg.otel_service_name;
    eo.resource.service_version = cfg.build;
    eo.resource.pid = static_cast<int64_t>(::getpid());
    eo.delay = std::chrono::milliseconds(std::max(1, cfg.otel_flush_ms));
    if (cfg.otel_sender) eo.sender = cfg.otel_sender;
    exporter = std::make_unique<otel::Exporter>(std::move(eo));
  }

  // The speech hook's thread: a run of samples joins the engine's events and wakes the loop.
  void on_audio(SpeechHook::Audio a) {
    bool signal = false;
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      audio_pending.push_back(std::move(a));
      if (!ev_signaled) signal = ev_signaled = true;
    }
    if (signal) wake();
  }

  // The chat format's message headers as tokens. Only when its end and answer markers are special tokens of this
  // tokenizer: as text they would also match a body's prose.
  void set_message_frame(const text::ChatFormat::MessageHeaders& h) {
    const auto special = [&](const std::string& t) {
      const int32_t id = tok.token_id(t);
      return id >= 0 && tok.is_special(id) ? id : -1;
    };
    const auto ids = [&](const std::string& text) { return text::encode_segment(tok, {.text = text, .special = true}); };
    const int32_t end = special(h.end), marker = special(h.answer_marker);
    if (end < 0 || marker < 0) return;
    auto f = std::make_shared<const text::MessageFrame>(text::MessageFrame{.think = ids(h.think), .answer = ids(h.answer), .end = end, .next = ids(h.next),
                                                                           .vocab = cfg.vocab > 0 ? cfg.vocab : tok.vocab_size()});
    if (!f->valid()) return;
    frame = std::move(f);
    frame_prompt = ids(h.prompt_tail);
    frame_answer_marker = marker;
  }

  // Structured output: the vocabulary trie is built on first use; compiled grammars are
  // shared by schema text (and the token they start after), up to 64, and so are refusals (a schema that
  // costs the compile budget once is not compiled again on every retry).
  std::shared_ptr<const text::ConstraintVocab> cvocab;
  SpecCache specs;  // the compiled constraints by kind, start and source
  std::unique_ptr<GrammarChecker> checker;  // made with xvocab; null: cfg.grammar_check is empty
  std::unique_ptr<GrammarChecker> limits_checker;  // for SpecCache::Lane::limits: a check waits for the one before it
  int32_t think_end = -1, think_begin = -1;
  std::vector<int32_t> parser_markup;  // special tokens a chat output parser reads as text (Detokenizer::keep_special)
  int32_t im_start = -1;  // a chat prompt's last message header (<|im_start|>, flint: <|assistant|>) = the prefix cache's mark
  core::Histogram prepare_hist;  // loop thread only

  std::mutex left_out_mu;  // left_out_seen: the prepare threads share it
  std::unordered_set<std::string> left_out_seen;  // the tool types log_left_out_tools has named
  std::mutex spec_mu;  // cvocab and xvocab: the prepare threads share them
  std::shared_ptr<const text::XgrammarVocab> xvocab;  // xgrammar's view of the vocabulary, built on first use
  std::string xvocab_err;  // why it could not be (built without xgrammar, ...): every such request answers it
  // An xgrammar constraint (regex, grammar, structural tag, or a JSON schema the native grammar refuses), shared as
  // the native ones by its source text. lane: single for a source a client wrote.
  SpecCache::Result constraint_xg(text::XgrammarKind kind, const std::string& source, int32_t start_after, SpecCache::Lane lane,
                                  SpecCache::Wait wait, text::StartWith start_with = {}) {
    if (lane != SpecCache::Lane::open && source.size() > kMaxGrammarBytes)
      return {.spec = nullptr, .err = "longer than " + std::to_string(kMaxGrammarBytes) + " bytes (" + std::to_string(source.size()) + ")"};
    std::shared_ptr<const text::XgrammarVocab> xv;
    {
      std::lock_guard<std::mutex> lk(spec_mu);
      if (!xvocab && xvocab_err.empty()) {
        const int64_t v = cfg.vocab > 0 ? cfg.vocab : tok.vocab_size();
        xvocab = text::XgrammarVocab::build(tok, v, cfg.eos_ids, parser_markup, xvocab_err);
        if (!xvocab && xvocab_err.empty()) xvocab_err = "xgrammar could not be set up";
        if (xvocab && !cfg.grammar_check.empty())
          for (auto* c : {&checker, &limits_checker})  // the process starts with its first check
            *c = std::make_unique<GrammarChecker>(checker_command(v), GrammarChecker::Limits{.mask = cfg.grammar_match});
      }
      if (!xvocab) return {.spec = nullptr, .err = xvocab_err};
      xv = xvocab;
    }
    return specs.get(std::string("x") + text::xgrammar_kind_name(kind) + std::to_string(start_after) + "," + std::to_string(start_with.token) + ":" + source,
                     lane, [&](std::string& e) -> SpecCache::Spec {
                       if (lane != SpecCache::Lane::open && checker) {
                         const GrammarChecker::Verdict v = (lane == SpecCache::Lane::limits ? limits_checker : checker)->check(text::xgrammar_kind_name(kind), source);
                         if (v.outcome == GrammarChecker::Outcome::unavailable) throw SpecCache::Retry(v.err);
                         if (v.outcome == GrammarChecker::Outcome::refused) return e = v.err, nullptr;
                       }
                       return text::compile_xgrammar_constraint(*xv, kind, source, start_after, e, start_with);
                     }, wait);
  }

  // cfg.grammar_check with the vocabulary xvocab was built with
  std::vector<std::string> checker_command(int64_t vocab) const {
    auto list = [](const std::vector<int32_t>& ids) {
      std::string s;
      for (const int32_t id : ids) s += (s.empty() ? "" : ",") + std::to_string(id);
      return s;
    };
    std::vector<std::string> c = cfg.grammar_check;
    for (std::string a : {std::string("--vocab"), std::to_string(vocab), std::string("--eos"), list(cfg.eos_ids), std::string("--markup"), list(parser_markup)})
      c.push_back(std::move(a));
    return c;
  }

  SpecCache::Result constraint_for(const Value& schema, bool raw, int32_t start_after) {
    std::shared_ptr<const text::ConstraintVocab> cv;
    {
      std::lock_guard<std::mutex> lk(spec_mu);
      if (!cvocab) {
        const int64_t v = cfg.vocab > 0 ? cfg.vocab : tok.vocab_size();
        cvocab = text::ConstraintVocab::build(tok, v, cfg.eos_ids);
      }
      cv = cvocab;
    }
    return specs.get((raw ? "c" : "s") + std::to_string(start_after) + ":" + json::dump(schema), SpecCache::Lane::open,
                     [&](std::string& e) { return text::compile_json_constraint(schema, raw, cv, start_after, e); });
  }

  ~Impl() override {
    if (cfg.speech) cfg.speech->set_deliver({});  // no run reaches this server once it returns
    stop_prepare();
    if (exporter) {
      for (auto& [key, late] : late_spans) exporter->submit(otel::build_span(late.t));  // the engine's last events will not come
      exporter->stop();                                                                  // sends what is queued (one pass), then the thread ends
    }
    for (Conn* c : conns) {
      if (c->fd >= 0) ::close(c->fd);
      delete c;
    }
    for (Conn* c : graveyard) delete c;
    if (listen_fd >= 0) ::close(listen_fd);
    if (wake_fd >= 0) ::close(wake_fd);
    if (epfd >= 0) ::close(epfd);
  }

  // ------------------------------------------------------------------ setup

  bool listen(std::string& err) {
    if (!keys.open(cfg.api_keys_file, err)) return false;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(cfg.port);
    if (int rc = getaddrinfo(cfg.host.empty() ? nullptr : cfg.host.c_str(), port.c_str(), &hints, &res); rc != 0) {
      err = std::string("getaddrinfo: ") + gai_strerror(rc);
      return false;
    }
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
      const int fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol);
      if (fd < 0) continue;
      const int one = 1;
      setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, cfg.backlog) == 0) {
        listen_fd = fd;
        break;
      }
      err = std::string("bind/listen: ") + std::strerror(errno);
      ::close(fd);
    }
    freeaddrinfo(res);
    if (listen_fd < 0) {
      if (err.empty()) err = "no usable address";
      return false;
    }
    sockaddr_storage ss{};
    socklen_t len = sizeof(ss);
    getsockname(listen_fd, reinterpret_cast<sockaddr*>(&ss), &len);
    bound_port = ss.ss_family == AF_INET6 ? ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port)
                                          : ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);

    epfd = epoll_create1(EPOLL_CLOEXEC);
    wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (epfd < 0 || wake_fd < 0) {
      err = std::string("epoll/eventfd: ") + std::strerror(errno);
      return false;
    }
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.ptr = &listen_tag;
    epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &ev);
    ev.data.ptr = &wake_tag;
    epoll_ctl(epfd, EPOLL_CTL_ADD, wake_fd, &ev);
    connection_cap = connection_cap_of(cfg.max_connections);
    if (cfg.max_queue == kMaxQueueAuto) {
      cfg.max_queue = queue_limit_of(cfg.max_queue, engine.stats().slots);
      std::fprintf(stderr, "server: at most %d requests wait for a slot (--max-queue auto: %d per slot, at least %d)\n", cfg.max_queue, kQueuedPerSlot,
                   kMinQueueAuto);
    }
    return true;
  }

  void wake() {
    const uint64_t one = 1;
    [[maybe_unused]] ssize_t r = ::write(wake_fd, &one, sizeof(one));
  }

  // Engine thread.
  void on_events(const core::Event* evs, size_t n) override {
    bool signal = false;
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      ev_pending.insert(ev_pending.end(), evs, evs + n);
      if (!ev_signaled) {
        ev_signaled = true;
        signal = true;
      }
    }
    if (signal) wake();
  }

  // ------------------------------------------------------------------ loop

  void run() {
    media_lanes = std::max(1, cfg.prepare_threads - 1);
    grammar_workers.emplace(SpecCache::kLanes, specs.max_wait(),
                            [this](std::unique_ptr<Prepared> p, bool expired) { finish_constraint(std::move(p), expired); });
    for (int i = 0; i < cfg.prepare_threads; ++i) prep_threads.emplace_back([this] { prepare_loop(); });
    std::vector<epoll_event> events(256);
    std::vector<core::Event> batch;
    while (!stopping.load(std::memory_order_relaxed)) {
      const int n = epoll_wait(epfd, events.data(), static_cast<int>(events.size()), loop_wait_ms());
      if (n < 0) {
        if (errno == EINTR) continue;
        std::perror("epoll_wait");
        break;
      }
      for (int i = 0; i < n; ++i) {
        void* tag = events[i].data.ptr;
        const uint32_t e = events[i].events;
        if (tag == &listen_tag) {
          accept_all();
        } else if (tag == &wake_tag) {
          uint64_t v;
          [[maybe_unused]] ssize_t r = ::read(wake_fd, &v, sizeof(v));  // clear before taking the batch
          std::vector<std::unique_ptr<Prepared>> ready;
          std::vector<SpeechHook::Audio> audio;
          {
            std::lock_guard<std::mutex> lk(ev_mu);
            batch.swap(ev_pending);
            ready.swap(prep_done);
            audio.swap(audio_pending);
            ev_signaled = false;
          }
          for (const core::Event& ev : batch) on_engine_event(ev);
          batch.clear();
          for (SpeechHook::Audio& a : audio) on_speech_audio(a);
          for (auto& p : ready) prepared(*p);
        } else {
          Conn* c = static_cast<Conn*>(tag);
          if (c->closed) continue;
          if (e & EPOLLIN) on_readable(c);
          if (!c->closed && (e & (EPOLLHUP | EPOLLERR))) close_conn(c);
          if (!c->closed && (e & EPOLLOUT)) mark_dirty(c);
        }
      }
      if (!events_clients.empty()) serve_events_streams(clock::now());
      if (state == api::ServerState::draining && !drain_idle) note_drain_idle();
      for (Conn* c : dirty) {
        c->dirty = false;
        if (!c->closed) flush(c);
      }
      dirty.clear();
      if (cfg.idle_timeout_s > 0) sweep_idle();
      if (cfg.request_receive_s > 0) sweep_slow_requests();
      sweep_lingering();
      if (cfg.sse_keepalive_ms > 0) sweep_keepalive();
      resume_accepting(clock::now());
      for (Conn* c : graveyard) delete c;
      graveyard.clear();
      live.store(gens.size() + speech_jobs.size(), std::memory_order_relaxed);
    }
    for (Conn* c : std::vector<Conn*>(conns.begin(), conns.end())) close_conn(c);
    stop_prepare();
    for (Conn* c : graveyard) delete c;
    graveyard.clear();
  }

  // Joins the prepare threads, then the grammar workers (no prepare thread posts to them any more); connections still
  // waiting on either are closed by now and deleted here.
  void stop_prepare() {
    {
      std::lock_guard<std::mutex> lk(prep_mu);
      prep_stop = true;
    }
    prep_cv.notify_all();
    for (auto& t : prep_threads) t.join();
    prep_threads.clear();
    std::vector<std::unique_ptr<Prepared>> left;
    if (grammar_workers) left = grammar_workers->stop();
    for (auto& p : prep_jobs) left.push_back(std::move(p));
    prep_jobs.clear();
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      for (auto& p : prep_done) left.push_back(std::move(p));
      prep_done.clear();
    }
    for (auto& p : left)
      if (p->conn && p->conn->closed) delete p->conn;
  }

  // Prepare thread.
  void prepare_loop() {
    while (true) {
      std::unique_ptr<Prepared> p;
      {
        std::unique_lock<std::mutex> lk(prep_mu);
        auto job = prep_jobs.end();
        prep_cv.wait(lk, [&] { return prep_stop || (job = next_runnable_job()) != prep_jobs.end(); });
        if (prep_stop) return;
        p = std::move(*job);
        prep_jobs.erase(job);
        if (p->media_lane) ++media_running;
      }
      const bool media_lane = p->media_lane;
      const PrepareStep step = guarded(*p, [&] { return prepare(*p); });
      if (media_lane) {
        {
          std::lock_guard<std::mutex> lk(prep_mu);
          --media_running;
        }
        prep_cv.notify_all();  // a media job may have waited for this lane
      }
      pass_on(std::move(p), step);
    }
  }

  // A step of a request's preparation off the loop thread: an exception (out of memory on a large picture) is that
  // request's answer, not the end of the server.
  template <class Step>
  static PrepareStep guarded(Prepared& p, Step&& step) {
    std::string what;
    try {
      return step();
    } catch (const std::exception& e) {
      what = e.what();
    }
    std::fprintf(stderr, "server: a request could not be prepared: %s\n", what.c_str());
    return p.refuse({500, "the request could not be prepared: " + what, "InternalServerError"});
  }

  // Off the loop thread: a deferred request goes to its grammar lane's worker, any other back to the loop.
  void pass_on(std::unique_ptr<Prepared> p, PrepareStep step) {
    if (step == PrepareStep::deferred) {
      const auto lane = static_cast<size_t>(p->grammar_lane.value());
      grammar_workers->post(lane, std::move(p));
      return;
    }
    p->ok = step == PrepareStep::ready;
    bool signal = false;
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      prep_done.push_back(std::move(p));
      if (!ev_signaled) signal = ev_signaled = true;
    }
    if (signal) wake();
  }

  // Grammar worker: compiles the deferred request's grammar here, or answers it busy when it waited for its lane past
  // SpecCache::max_wait, as a bounded wait does. A client that left meanwhile is not compiled for.
  void finish_constraint(std::unique_ptr<Prepared> p, bool expired) {
    const PrepareStep step = p->abandoned ? p->refuse({400, "not prepared, the client closed its connection"})
                                          : guarded(*p, [&] { return attach_constraint(*p, expired ? SpecCache::Wait::expired : SpecCache::Wait::bounded); });
    if (step == PrepareStep::ready) p->prep_s = p->seconds_preparing();
    pass_on(std::move(p), step);
  }

  // Under prep_mu: the oldest job a thread may take now: any text job, a media job only while a media lane is free.
  std::deque<std::unique_ptr<Prepared>>::iterator next_runnable_job() {
    return std::ranges::find_if(prep_jobs, [&](const std::unique_ptr<Prepared>& j) { return !j->media_lane || media_running < media_lanes; });
  }

  // Whether a request body names an image or video part. Read on the loop thread before the body is parsed, so it
  // looks for the keys as written; prepare() refuses media whose keys were hidden behind JSON escapes.
  static bool mentions_media(std::string_view body) {
    return body.find("image_url") != std::string_view::npos || body.find("video_url") != std::string_view::npos;
  }

  void start_generation(Conn* c, http::Request& req, bool chat, bool responses = false, bool anthropic = false, bool count_only = false) {
    auto p = std::make_unique<Prepared>();
    p->conn = c;
    p->chat = chat;
    p->responses = responses;
    p->anthropic = anthropic;
    p->count_only = count_only;
    p->ka = req.keep_alive;
    p->client = client_of(*c, req);
    if (exporter) {  // a valid traceparent parents the span; an absent or malformed one starts a trace of its own
      otel::TraceContext tc;
      if (otel::trace_context_of(req.header("traceparent"), req.header("tracestate"), tc) == otel::ParentKind::parent) p->trace_parent = std::move(tc);
    }
    // Anthropic image blocks carry no image_url key: the block's own "image" type names them
    p->media_lane = mentions_media(req.body) || (anthropic && req.body.find("\"image\"") != std::string::npos);
    p->body = std::move(req.body);
    enqueue_prepare(c, std::move(p));
  }

  // POST /v1/audio/speech: prepared like a generation (prepare_speech on a prepare thread), committed by commit_speech.
  void start_speech(Conn* c, http::Request& req) {
    auto p = std::make_unique<Prepared>();
    p->conn = c;
    p->speech = true;
    p->ka = req.keep_alive;
    p->client = client_of(*c, req);
    p->body = std::move(req.body);
    enqueue_prepare(c, std::move(p));
  }

  // A request's preparation: on a prepare thread, or inline on the loop thread when there are none.
  void enqueue_prepare(Conn* c, std::unique_ptr<Prepared> p) {
    if (prep_threads.empty()) {  // prepare_threads 0 (or before run): inline on the loop thread, but for a grammar it defers
      if (const PrepareStep step = prepare(*p); step != PrepareStep::deferred) {
        p->ok = step == PrepareStep::ready;
        if (p->ok) commit(c, *p);
        else send_error(c, p->err, p->ka);
        return;
      }
      c->preparing = true;
      c->prep = p.get();
      pass_on(std::move(p), PrepareStep::deferred);
      return;
    }
    c->preparing = true;
    c->prep = p.get();
    {
      std::lock_guard<std::mutex> lk(prep_mu);
      prep_jobs.push_back(std::move(p));
    }
    prep_cv.notify_one();
  }

  // Loop thread: a prepare thread finished a request.
  void prepared(Prepared& p) {
    Conn* c = p.conn;
    c->preparing = false;
    c->prep = nullptr;
    if (c->closed) {  // the client left meanwhile; close_conn left the Conn to us
      delete c;
      return;
    }
    if (p.ok) commit(c, p);
    else send_error(c, p.err, p.ka);
    if (!p.ka && !responding(c)) c->close_after_flush = true;
    restart_request_clock(c);
    mark_dirty(c);
    process_input(c);  // a pipelined request may be waiting
  }

  void accept_all() {
    while (true) {
      if (conns.size() >= connection_cap) return stop_accepting(std::nullopt);  // resumed when one closes
      sockaddr_storage addr{};
      socklen_t addr_len = sizeof addr;
      const int fd = ::accept4(listen_fd, reinterpret_cast<sockaddr*>(&addr), &addr_len, SOCK_NONBLOCK | SOCK_CLOEXEC);
      if (fd < 0) {
        if (errno == EINTR) continue;
        if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) stop_accepting(clock::now() + kAcceptRetry);
        return;  // EAGAIN: nothing more to accept
      }
      Peer peer = peer_of(addr);
      const auto held = conns_by_address.find(peer.address);
      if (!peer.loopback && held != conns_by_address.end() && held->second >= std::max<size_t>(1, connection_cap / 2)) {
        ::close(fd);  // this address holds its share of the cap
        continue;
      }
      const int one = 1;
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      Conn* c = new Conn(cfg.limits);
      c->fd = fd;
      c->peer = std::move(peer);
      epoll_event ev{};
      ev.events = EPOLLIN | EPOLLRDHUP;
      ev.data.ptr = c;
      if (epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev) != 0) {
        ::close(fd);
        delete c;
        continue;
      }
      conns.insert(c);
      if (!c->peer.loopback) ++conns_by_address[c->peer.address];
    }
  }

  // Stops watching the listening socket (new clients wait in the kernel's accept queue): until `retry_at`, or with none
  // (the cap is reached) until a connection closes.
  void stop_accepting(std::optional<clock::time_point> retry_at) {
    accept_retry_at = retry_at;
    if (!accepting) return;
    epoll_ctl(epfd, EPOLL_CTL_DEL, listen_fd, nullptr);
    accepting = false;
  }

  // Loop thread, every turn: watches the listening socket again once there is room and the retry time has come.
  void resume_accepting(clock::time_point now) {
    if (accepting || conns.size() >= connection_cap || (accept_retry_at && now < *accept_retry_at)) return;
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.ptr = &listen_tag;
    epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &ev);
    accepting = true;
  }

  // The loop's longest sleep: kLoopWaitMs, or the keep-alive interval when that is shorter.
  int longest_loop_sleep_ms() const {
    return cfg.sse_keepalive_ms > 0 ? std::min(kLoopWaitMs, cfg.sse_keepalive_ms) : kLoopWaitMs;
  }

  // A streaming response that has sent nothing for `sse_keepalive_ms` (the prompt is still being
  // prefilled, or the request waits in the queue) gets an SSE comment line, so a client with a read
  // timeout keeps waiting instead of cancelling and resending. Every chunk is written whole into the
  // connection's buffer, so a comment always lands between two events, never inside one; a connection
  // that still has unsent output is skipped (the client is not waiting on us).
  void sweep_keepalive() {
    const auto now = std::chrono::steady_clock::now();
    const auto every = std::chrono::milliseconds(longest_loop_sleep_ms());
    if (now - last_ka_sweep < every) return;
    last_ka_sweep = now;
    const auto quiet = std::chrono::milliseconds(cfg.sse_keepalive_ms);
    for (auto& kv : gens) {
      Gen& g = *kv.second;
      Conn* c = g.conn;
      if (!g.stream || !c || c->closed || c->gen != &g) continue;
      if (c->out_off < c->out.size()) continue;
      if (now - g.last_write < quiet) continue;
      http::write_chunk(c->out, ": keep-alive\n\n");
      g.last_write = now;
      mark_dirty(c);
    }
  }

  // Close keep-alive connections that have been silent for `idle_timeout_s.
  void sweep_idle() {
    const auto now = std::chrono::steady_clock::now();
    std::vector<Conn*> dead;
    for (Conn* c : conns) {
      if (responding(c) || c->preparing || c->events || !c->out.empty()) continue;  // a running, preparing, streaming or unflushed response keeps it
      const auto idle = std::chrono::duration_cast<std::chrono::seconds>(now - c->last_activity).count();
      if (idle >= cfg.idle_timeout_s) dead.push_back(c);
    }
    for (Conn* c : dead) close_conn(c);
  }

  // The connection's next request starts arriving now when bytes of it already wait, else with its first byte.
  void restart_request_clock(Conn* c) {
    c->request_since = c->in.empty() ? std::nullopt : std::optional<clock::time_point>(clock::now());
  }

  // Answers 408 and closes a connection whose request has been arriving for longer than request_receive_s plus a
  // second per min_receive_bytes_per_s of it: a head or body trickled in byte by byte would hold it forever.
  void sweep_slow_requests() {
    const auto now = clock::now();
    std::vector<Conn*> slow;
    for (Conn* c : conns) {
      if (!c->request_since || responding(c) || c->preparing || c->events || c->close_after_flush) continue;
      const double per_byte_s = cfg.min_receive_bytes_per_s ? 1.0 / static_cast<double>(cfg.min_receive_bytes_per_s) : 0.0;
      const double allowed_s = cfg.request_receive_s + static_cast<double>(c->in.size()) * per_byte_s;
      if (std::chrono::duration<double>(now - *c->request_since).count() > allowed_s) slow.push_back(c);
    }
    for (Conn* c : slow) {
      send_error(c,
                 {408, "The request took too long to arrive: " + std::to_string(cfg.request_receive_s) + " s, and a second for each " +
                           std::to_string(cfg.min_receive_bytes_per_s) + " bytes of it.",
                  "RequestTimeoutError"},
                 false);
      c->close_after_flush = true;
      c->request_since.reset();
    }
  }

  // A lingering connection's input: read and dropped (budgeted per wake-up as on_readable is); closed at its end.
  void drop_input(Conn* c) {
    char scratch[64 * 1024];
    for (size_t budget = 4u << 20; budget > 0;) {
      const ssize_t r = ::recv(c->fd, scratch, sizeof scratch, 0);
      if (r > 0) {
        budget -= std::min(budget, static_cast<size_t>(r));
        continue;
      }
      if (r < 0 && errno == EINTR) continue;
      if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
      return close_conn(c);  // end of stream or an error: the client has read the answer and left
    }
  }

  void on_readable(Conn* c) {
    c->last_activity = std::chrono::steady_clock::now();
    if (c->linger_until) return drop_input(c);
    bool eof = false;
    size_t budget = 4u << 20;  // per wake-up, so one uploader cannot starve the rest
    while (budget > 0) {
      const size_t old = c->in.size();
      constexpr size_t kChunk = 64 * 1024;
      c->in.resize(old + kChunk);
      const ssize_t r = ::recv(c->fd, c->in.data() + old, kChunk, 0);
      if (r > 0) {
        c->in.resize(old + static_cast<size_t>(r));
        budget -= std::min(budget, static_cast<size_t>(r));
        if (static_cast<size_t>(r) < kChunk) break;
        continue;
      }
      c->in.resize(old);
      if (r == 0) eof = true;
      else if (errno == EINTR) continue;
      else if (errno != EAGAIN && errno != EWOULDBLOCK) eof = true;
      break;
    }
    // Input queued behind a running request is bounded too.
    if (c->in.size() > cfg.limits.max_body_bytes + cfg.limits.max_header_bytes) {
      close_conn(c);
      return;
    }
    if (!c->in.empty() && !c->request_since) c->request_since = c->last_activity;
    if (eof) {
      // A peer that closes (or half-closes) is treated as gone: its request is
      // cancelled so its KV is freed now.
      close_conn(c);
      return;
    }
    process_input(c);
  }

  void process_input(Conn* c) {
    while (!c->closed && !responding(c) && !c->preparing && !c->events && !c->close_after_flush && !c->in.empty()) {
      const auto st = c->parser.feed(c->in);
      if (st == http::RequestParser::Status::need_more) {
        if (c->parser.head_done() && !c->head_checked) {
          c->head_checked = true;
          if (std::optional<ApiError> refusal = refused_from_head(*c, c->parser.request())) {
            refusal->anthropic = messages_route(c->parser.request().path);
            send_error(c, *refusal, false);  // the body is never read: the connection closes after the answer
            c->close_after_flush = true;
            return;
          }
        }
        if (c->parser.wants_continue() && !c->continue_sent) {
          c->out += "HTTP/1.1 100 Continue\r\n\r\n";
          c->continue_sent = true;
          mark_dirty(c);
        }
        return;
      }
      if (st == http::RequestParser::Status::error) {
        ApiError e{c->parser.error_status(), c->parser.error_message()};
        e.anthropic = c->parser.head_done() && messages_route(c->parser.request().path);
        send_json(c, e.status, error_body(e), false);
        c->close_after_flush = true;
        return;
      }
      http::Request req = std::move(c->parser.request());
      c->in.erase(0, c->parser.consumed());
      c->parser.reset();
      c->continue_sent = false;
      c->head_checked = false;
      const bool ka = req.keep_alive;
      handle(c, req);
      c->bearer_judged = false;
      restart_request_clock(c);
      // an answer written right away (no generation running) to a Connection: close request
      // closes once it is flushed; a generation closes in response_done, an events stream when its client leaves
      if (!ka && !responding(c) && !c->preparing && !c->events) c->close_after_flush = true;
    }
  }

  void mark_dirty(Conn* c) {
    if (!c->dirty) {
      c->dirty = true;
      dirty.push_back(c);
    }
  }

  void set_epollout(Conn* c, bool on) {
    if (c->epollout == on) return;
    epoll_event ev{};
    ev.events = EPOLLIN | EPOLLRDHUP | (on ? EPOLLOUT : 0u);
    ev.data.ptr = c;
    epoll_ctl(epfd, EPOLL_CTL_MOD, c->fd, &ev);
    c->epollout = on;
  }

  void flush(Conn* c) {
    while (c->out_off < c->out.size()) {
      const ssize_t w = ::send(c->fd, c->out.data() + c->out_off, c->out.size() - c->out_off, MSG_NOSIGNAL);
      if (w > 0) {
        c->out_off += static_cast<size_t>(w);
        continue;
      }
      if (w < 0 && errno == EINTR) continue;
      if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        if (c->out.size() - c->out_off > cfg.max_output_buffer) {
          close_conn(c);
          return;
        }
        set_epollout(c, true);
        return;
      }
      close_conn(c);
      return;
    }
    c->out.clear();
    c->out_off = 0;
    set_epollout(c, false);
    if (c->close_after_flush && !responding(c) && !c->preparing && !c->linger_until) linger_close(c);
  }

  // After a closing answer is flushed: ends the write side (the client reads the answer, then end of stream) and drops
  // what the client still sends for up to kLinger. Closing at once with unread input sends a reset, which can destroy
  // the answer (a 401 or 413 sent from the head, a 408) before the client reads it.
  void linger_close(Conn* c) {
    ::shutdown(c->fd, SHUT_WR);
    c->in.clear();
    c->in.shrink_to_fit();
    c->linger_until = clock::now() + kLinger;
  }

  // Loop thread, every turn: closes the lingering connections whose time is up.
  void sweep_lingering() {
    const auto now = clock::now();
    std::vector<Conn*> done;
    for (Conn* c : conns)
      if (c->linger_until && now >= *c->linger_until) done.push_back(c);
    for (Conn* c : done) close_conn(c);
  }

  void close_conn(Conn* c) {
    if (c->closed) return;
    c->closed = true;
    if (Gen* g = c->gen) {
      g->conn = nullptr;
      for (auto& ch : g->choices)
        if (!ch->done) engine.cancel(ch->engine_id);
      c->gen = nullptr;
    }
    if (c->speech) drop_speech(*c->speech);
    if (c->events) {
      std::erase_if(events_clients, [c](const std::unique_ptr<EventsClient>& e) { return e->conn == c; });
      c->events = nullptr;
    }
    if (c->prep) c->prep->abandoned = true;
    epoll_ctl(epfd, EPOLL_CTL_DEL, c->fd, nullptr);
    ::close(c->fd);
    c->fd = -1;
    conns.erase(c);
    if (!c->peer.loopback) {
      const auto it = conns_by_address.find(c->peer.address);
      if (it != conns_by_address.end() && --it->second == 0) conns_by_address.erase(it);
    }
    if (!c->preparing) graveyard.push_back(c);  // else deleted when its prepare thread is done
  }

  // A response is being produced for the connection: a generation or an utterance (its next request waits).
  [[nodiscard]] static bool responding(const Conn* c) { return c->gen || c->speech; }

  // Called when the connection's current response is complete.
  void response_done(Conn* c, bool keep_alive) {
    c->gen = nullptr;
    c->speech = nullptr;
    c->last_activity = std::chrono::steady_clock::now();
    if (!keep_alive) c->close_after_flush = true;
    restart_request_clock(c);
    mark_dirty(c);
    process_input(c);  // a pipelined request may be waiting
  }

  std::string cors() const {
    if (cfg.cors_origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + cfg.cors_origin + "\r\n";
  }

  std::string cors_preflight() const {
    if (cfg.cors_origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + cfg.cors_origin +
           "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Authorization, Content-Type, OpenAI-Beta, x-api-key, anthropic-version\r\n"
           "Access-Control-Max-Age: 86400\r\n";
  }

  void send_json(Conn* c, int status, const std::string& body, bool keep_alive, bool head_only = false) {
    http::write_head(c->out, status, "application/json", body.size(), keep_alive, cors());
    if (!head_only) c->out += body;
    mark_dirty(c);
  }

  void send_error(Conn* c, const ApiError& e, bool keep_alive) {
    if (!e.retry_after_s) return send_json(c, e.status, error_body(e), keep_alive);
    const std::string body = error_body(e);
    http::write_head(c->out, e.status, "application/json", body.size(), keep_alive, cors() + "Retry-After: " + std::to_string(*e.retry_after_s) + "\r\n");
    c->out += body;
    mark_dirty(c);
  }

  // ------------------------------------------------------------------ routes

  void handle(Conn* c, http::Request& req) {
    const bool ka = req.keep_alive;
    const std::string& p = req.path;
    const bool get = req.method == "GET";
    const bool head = req.method == "HEAD";
    const bool post = req.method == "POST";
    if (req.method == "OPTIONS") {  // CORS preflight: 204, no body
      http::write_head(c->out, 204, "", 0, ka, cors_preflight());
      mark_dirty(c);
      return;
    }
    const bool anthropic = messages_route(p);  // the Messages routes answer in the API's own error envelope
    if (!c->bearer_judged)
      if (std::optional<ApiError> refused = bearer_backoff(*c, req)) {
        refused->anthropic = anthropic;
        return send_error(c, *refused, ka);
      }
    if (!keys_admit(*c, req)) {
      ApiError e = key_refusal();
      e.anthropic = anthropic;
      return send_error(c, e, ka);
    }
    if (p.starts_with(kConsolePrefix)) return handle_console(c, req);
    if (p == "/v1/audio/speech") {
      if (!cfg.speech) return send_error(c, {404, "Model `" + engine.model().name + "` does not speak: POST /v1/audio/speech is served for a speech model", "NotFoundError"}, ka);
      if (!post) return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      if (refused_while_draining(c, ka)) return;
      return start_speech(c, req);
    }
    if (cfg.speech && (p == "/v1/chat/completions" || p == "/v1/completions" || p == "/v1/responses" || anthropic)) {
      ApiError e{400, "Model `" + engine.model().name + "` speaks and does not write text: POST /v1/audio/speech"};
      e.anthropic = anthropic;
      return send_error(c, e, ka);
    }
    if (p == "/v1/chat/completions" || p == "/v1/completions") {
      if (!post) return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      if (refused_while_draining(c, ka)) return;
      return start_generation(c, req, p == "/v1/chat/completions");
    }
    if (anthropic) {  // the Anthropic Messages API over the chat path
      const bool count = p != "/v1/messages";
      if (!post) {
        ApiError e{405, "Method Not Allowed", "MethodNotAllowed"};
        e.anthropic = true;
        return send_error(c, e, ka);
      }
      if (!count && refused_while_draining(c, ka, true)) return;
      return start_generation(c, req, true, false, true, count);
    }
    if (p == "/v1/responses") {  // stateless Responses API over the chat path
      if (!post) return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      if (refused_while_draining(c, ka)) return;
      return start_generation(c, req, true, true);
    }
    if (p.rfind("/v1/responses/", 0) == 0) {  // retrieve / cancel / delete: nothing is stored
      const std::string id = p.substr(std::strlen("/v1/responses/"));
      return send_error(c, {404, "Response with id '" + id.substr(0, id.find('/')) + "' not found.", "NotFoundError", "response_id"}, ka);
    }
    if (cfg.enable_runtime_control && (p == "/runtime_control" || p.rfind("/runtime_control/", 0) == 0)) return handle_runtime_control(c, req, p);
    if (!get && !head) {
      if (p == "/health" || p == "/ping" || p == "/v1/models" || p == "/metrics" || p == "/version" ||
          p.rfind("/v1/models/", 0) == 0)
        return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      return send_error(c, {404, "Not Found", "NotFoundError"}, ka);
    }
    if (p == "/health" || p == "/ping") {
      if (!engine.ready()) {
        static const std::string body503 = "{\"status\":\"loading\",\"detail\":\"pinning prefix cache buffers\"}";
        http::write_head(c->out, 503, "application/json", body503.size(), ka, cors() + "Retry-After: 1\r\n");
        if (!head) c->out += body503;
        mark_dirty(c);
        return;
      }
      http::write_head(c->out, 200, "", 0, ka, cors());
      mark_dirty(c);
      return;
    }
    if (p == "/version") return send_json(c, 200, version_body(), ka, head);
    if (p == "/v1/models") return send_json(c, 200, models_body(), ka, head);
    if (p.rfind("/v1/models/", 0) == 0) {  // retrieve one model
      const std::string id = p.substr(std::strlen("/v1/models/"));
      if (!model_ok(id))
        return send_error(c, {404, "The model `" + id + "` does not exist.", "NotFoundError", "model"}, ka);
      return send_json(c, 200, model_body(id), ka, head);
    }
    if (p == "/metrics") {
      const std::string body = metrics_body();
      http::write_head(c->out, 200, "text/plain; version=0.0.4; charset=utf-8", body.size(), ka, cors());
      if (!head) c->out += body;
      mark_dirty(c);
      return;
    }
    send_error(c, {404, "Not Found", "NotFoundError"}, ka);
  }

  // ------------------------------------------------------------------ access

  // A request carrying the admin token (XEN_ADMIN_TOKEN) as its bearer.
  bool admin_token_ok(const http::Request& req) const {
    return !cfg.admin_token.empty() && util::equal_constant_time(bearer_of(req), cfg.admin_token);
  }
  // Admins (the requests log, drain, request ids in the events stream): the admin token, or a program of this machine
  // calling directly while loopback trust is on (local_caller.hpp: no proxy relayed it, no web page sent it).
  bool is_admin(const Conn& c, const http::Request& req) const {
    return admin_token_ok(req) || (cfg.loopback_admin && c.peer.loopback && !loopback_doubt(req));
  }
  // The 401 of an admin endpoint, saying why this caller is not an admin and how to become one.
  ApiError not_admin(const Conn& c, const http::Request& req) const {
    std::string text = "This endpoint is for admins: send Authorization: Bearer <the server's admin token (XEN_ADMIN_TOKEN)>";
    if (!cfg.loopback_admin) text += ". Programs on this machine need it too (XEN_LOOPBACK_ADMIN=0).";
    else if (!c.peer.loopback) text += ", or call it from a program on this machine.";
    else if (const std::optional<std::string> doubt = loopback_doubt(req)) text += ". This request came over loopback, but " + *doubt + ".";
    return {401, text, "AuthenticationError"};
  }

  // The OpenAI endpoints with keys required (XEN_API_KEYS_FILE, "require": true): an enabled key or the admin token.
  bool key_admits(const http::Request& req) {
    if (keys.mode() != KeysMode::required) return true;
    return admin_token_ok(req) || keys.name_of(bearer_of(req)).has_value();
  }
  // With keys required: the OpenAI endpoints take an enabled key or the admin token; /metrics and the status
  // endpoints (they show every setting, the model's folder and each slot's work) also take an admin, which a program
  // on this machine is. /health, /ping and /version stay open for probes.
  bool keys_admit(const Conn& c, const http::Request& req) {
    if (keys.mode() != KeysMode::required) return true;
    if (req.path.starts_with("/v1/")) return key_admits(req);
    if (is_status_path(req.path)) return key_admits(req) || is_admin(c, req);
    return true;
  }
  static bool is_status_path(std::string_view p) {
    if (p == "/metrics") return true;
    if (!p.starts_with(kConsolePrefix)) return false;
    const std::string_view route = p.substr(kConsolePrefix.size());
    return route == "status" || route == "config" || route == "stats" || route == "events";
  }
  static ApiError key_refusal() {
    return {401, "This server needs an API key: send Authorization: Bearer KEY with a key that is on in its keys file.", "AuthenticationError"};
  }

  // The answer to a request that its head alone refuses, before its body is read; nullopt = read on. A keyless
  // request while keys are required: its body could be 64 MiB the server has no use for. A wrong token, or an address
  // waiting out its wrong tokens: the same.
  std::optional<ApiError> refused_from_head(Conn& c, const http::Request& req) {
    c.bearer_judged = true;
    if (std::optional<ApiError> refused = bearer_backoff(c, req)) return refused;
    if (!keys_admit(c, req)) return key_refusal();
    return std::nullopt;
  }

  // Wrong bearer tokens where a bearer decides what a request may do: past the backoff's free tries, an address's
  // next tries wait (429 with Retry-After) and are not judged, so the admin token and the API keys cannot be guessed
  // at line rate (util/failure_backoff.hpp). A right token starts the address over; a wrong one that counts is
  // refused (401). Once per request, from its head.
  std::optional<ApiError> bearer_backoff(const Conn& c, const http::Request& req) {
    const std::string_view bearer = bearer_of(req);
    if (bearer.empty() || !bearer_decides(req)) return std::nullopt;
    const auto now = clock::now();
    if (bearer_failures.clients() > 0) bearer_failures.expire(now);
    const std::string client = backoff_client(c.peer.address, c.peer.loopback, req);
    if (const std::optional<clock::duration> left = bearer_failures.wait_left(client, now)) {
      const long long wait_s = util::wait_seconds(*left);
      ApiError e{429, "Too many wrong tokens from this address. Wait " + std::to_string(wait_s) + " s, then try again.", "TooManyRequestsError"};
      e.retry_after_s = wait_s;
      return e;
    }
    if (admin_token_ok(req) || keys.name_of(bearer).has_value()) bearer_failures.forget(client);
    else if (wrong_bearer_counts(c, req)) {
      bearer_failures.note_failure(client, now);
      return wrong_bearer_refusal();
    }
    return std::nullopt;
  }
  // A wrong bearer that counted is refused wherever it was sent. The events stream would otherwise serve it as a
  // caller without a token, and a client holding a stale token (a console that adopted a server started with another
  // one) would never learn it and keep adding wrong tokens against its address.
  static ApiError wrong_bearer_refusal() {
    return {401, "The bearer token is neither this server's admin token (XEN_ADMIN_TOKEN) nor an API key that is on. Send the right one, or no Authorization header where none is needed.",
            "AuthenticationError"};
  }
  // Whether a wrong bearer cost the request something: a key path with keys required refuses it (loopback callers
  // too); elsewhere only a caller that is not an admin without it. A program of this machine that sends a stale token
  // to the requests log still gets it, and its address must not start waiting for that.
  bool wrong_bearer_counts(const Conn& c, const http::Request& req) {
    if (keys.mode() == KeysMode::required && req.path.starts_with("/v1/")) return true;
    return !is_admin(c, req);
  }
  // Where a request's bearer decides: with keys required, every path keys_admit guards; always, the routes whose
  // answer depends on being an admin (requests, drain, events, control).
  bool bearer_decides(const http::Request& req) {
    if (keys.mode() == KeysMode::required && (req.path.starts_with("/v1/") || is_status_path(req.path))) return true;
    return is_admin_route(req.path);
  }
  bool is_admin_route(std::string_view p) const {
    if (p == "/runtime_control" || p.starts_with("/runtime_control/")) return true;
    if (!p.starts_with(kConsolePrefix)) return false;
    const std::string_view route = p.substr(kConsolePrefix.size());
    return route == "requests" || route == "drain" || route == "events" || (route == "control" && cfg.runtime_control);
  }

  // Who sent a request (the requests log, the events stream): its API key's name; the name the admin gives it
  // (X-Xenithium-Client with the admin token: a loopback peer alone could take another program's name); its address.
  std::string client_of(const Conn& c, const http::Request& req) {
    if (std::optional<std::string> key = keys.name_of(bearer_of(req))) return *key;
    if (const std::string* named = req.header("x-xenithium-client"); named && admin_token_ok(req) && valid_client_name(*named)) return *named;
    return c.peer.address;
  }

  // ------------------------------------------------------------------ runtime control (--enable-runtime-control)

  // The pool as the control routes report it: blocks (64 tokens), held by requests, parked, free, the physical KV memory per card.
  Value kv_state_json(const core::Stats &st, const std::vector<core::CtlParam> &ps) {
    const int64_t bt = 64;
    Value kv = Value::object();
    kv.set("blocks", Value::integer(st.kv_pool_tokens / bt));
    kv.set("block_tokens", Value::integer(bt));
    kv.set("blocks_used", Value::integer(std::max<int64_t>(0, st.kv_used_tokens - st.kv_cached_free_tokens) / bt));
    kv.set("blocks_cached_free", Value::integer(st.kv_cached_free_tokens / bt));
    kv.set("blocks_free", Value::integer(std::max<int64_t>(0, st.kv_pool_tokens - st.kv_used_tokens) / bt));
    kv.set("usage", Value::real(memory::kv_usage_fraction(st.kv_pool_tokens, st.kv_used_tokens, st.kv_cached_free_tokens)));
    kv.set("committed_bytes_per_card", Value::integer(st.kv_committed_bytes));
    kv.set("running", Value::integer(st.running));
    kv.set("waiting", Value::integer(st.waiting));
    kv.set("preemptions", Value::integer(static_cast<int64_t>(st.preemptions)));
    kv.set("resizes_grown", Value::integer(static_cast<int64_t>(st.kv_resize_grows)));
    kv.set("resizes_shrunk", Value::integer(static_cast<int64_t>(st.kv_resize_shrinks)));
    kv.set("resizes_refused", Value::integer(static_cast<int64_t>(st.kv_resize_refusals)));
    if (ctl_has_part(ps, "kv")) kv.set("settings", ctl_part_values(ps, "kv"));
    return kv;
  }

  // GET /runtime_control[?only=kv,spec,sched,defaults,eplb,debug]: every part the engine has (a part it has none of is left out).
  Value runtime_control_body(const core::Stats &st, const std::string &only = {}) {
    const std::vector<core::CtlParam> ps = engine.runtime_params();
    auto wanted = [&](const char *part) {
      if (only.empty()) return true;
      const size_t at = only.find("only=");
      if (at == std::string::npos) return true;
      const std::string list = "," + only.substr(at + 5, only.find('&', at) == std::string::npos ? std::string::npos : only.find('&', at) - at - 5) + ",";
      return list.find(std::string(",") + part + ",") != std::string::npos;
    };
    Value body = Value::object();
    body.set("schema", Value::string("xenithium.runtime_control/1"));
    if (wanted("kv")) body.set("kv", kv_state_json(st, ps));
    if (wanted("spec")) body.set("spec", spec_state_json(st));
    if (wanted("sched") && ctl_has_part(ps, "sched")) body.set("sched", ctl_part_values(ps, "sched"));
    if (wanted("defaults")) body.set("defaults", defaults_state_json());
    if (wanted("eplb") && ctl_has_part(ps, "eplb")) body.set("eplb", eplb_state_json(st, ps));
    if (wanted("debug") && ctl_has_part(ps, "debug")) body.set("debug", debug_state_json());
    if (wanted("tower")) body.set("tower", tower_state_json(st));
    return body;
  }

  // The vision tower as the control routes report it (vLLM's `tower` part): `dynamic` false when the engine has none that moves (the
  // tower is on the cards for good, or image input is off); else its policy, place and the moves so far.
  static Value tower_state_json(const core::Stats& st) {
    Value v = Value::object();
    const core::TowerView& t = st.tower;
    v.set("dynamic", Value::boolean(t.present));
    if (!t.present) return v;
    v.set("policy", Value::string(t.policy));
    v.set("place", Value::string(t.place));
    v.set("phase", Value::string(t.phase));
    v.set("encode", Value::string(t.encode));
    v.set("host_threads", Value::integer(t.host_threads));
    v.set("host_weight_bytes", Value::integer(static_cast<int64_t>(t.host_weight_bytes)));
    v.set("demote_idle_s", Value::real(t.demote_idle_s));
    v.set("card_reserve_mib", Value::integer(t.card_reserve_mib));
    v.set("bytes_per_card", Value::integer(static_cast<int64_t>(t.bytes_per_card)));
    v.set("host_bytes", Value::integer(static_cast<int64_t>(t.host_bytes)));
    v.set("promotions", Value::integer(static_cast<int64_t>(t.promotions)));
    v.set("demotions", Value::integer(static_cast<int64_t>(t.demotions)));
    v.set("failed_promotions", Value::integer(static_cast<int64_t>(t.failed_promotions)));
    v.set("last_room_ms", Value::real(t.last_room_ms));
    v.set("last_upload_ms", Value::real(t.last_upload_ms));
    v.set("last_release_ms", Value::real(t.last_release_ms));
    v.set("idle_s", Value::real(t.idle_s));
    v.set("last_error", t.last_error.empty() ? Value() : Value::string(t.last_error));
    return v;
  }

  // POST /runtime_control/tower.set {"policy": "dynamic"|"card"|"host", "demote_idle_s": S, "card_reserve_mib": N, "host_threads": N}, /tower.promote,
  // /tower.demote (vLLM's names). The engine thread does the move between steps (the KV pool gives the room, the weights go up); 400: a malformed
  // body, nothing changed; 409 with the reason: refused (no movable tower in this engine: `restart_required`; policy host without a CPU engine in the
  // process; a tower already where it was asked to go; the KV pool could not give the room).
  void handle_tower_op(Conn* c, const http::Request& req, const std::string& op) {
    const bool ka = req.keep_alive;
    Value body = Value::object();
    if (!req.body.empty() && (!json::parse(req.body, body) || !body.is_object()))
      return send_error(c, {400, "the body must be a JSON object", "BadRequestError"}, ka);
    core::Engine::TowerAsk ask;
    if (op == "tower.set") {
      ask.op = core::Engine::TowerAsk::Op::set;
      for (const auto& kv : body.obj)
        if (kv.first != "policy" && kv.first != "demote_idle_s" && kv.first != "card_reserve_mib" && kv.first != "host_threads")
          return send_error(c, {400, "unknown tower settings [" + kv.first + "]; known: [card_reserve_mib, demote_idle_s, host_threads, policy]", "BadRequestError", kv.first}, ka);
      if (const Value* p = body.get("policy"); p && !p->is_null()) {
        if (!p->is_string()) return send_error(c, {400, "policy must be a string: dynamic, card or host", "BadRequestError", "policy"}, ka);
        ask.policy = p->str;
      }
      ApiError err;
      double idle = 0;
      if (const Value* d = body.get("demote_idle_s"); d && !d->is_null()) {
        if (!read_number(body, "demote_idle_s", idle, err)) return send_error(c, err, ka);
        if (!(idle >= 0)) return send_error(c, {400, "demote_idle_s must be a number >= 0", "BadRequestError", "demote_idle_s"}, ka);
        ask.demote_idle_s = idle;
      }
      long long mib = 0;
      bool present = false;
      if (!read_int(body, "card_reserve_mib", mib, present, err)) return send_error(c, err, ka);
      if (present) {
        if (mib < 0 || mib > 65536) return send_error(c, {400, "card_reserve_mib must be an integer >= 0", "BadRequestError", "card_reserve_mib"}, ka);
        ask.card_reserve_mib = static_cast<int>(mib);
      }
      long long threads = 0;
      bool threads_present = false;
      if (!read_int(body, "host_threads", threads, threads_present, err)) return send_error(c, err, ka);
      if (threads_present) {
        if (threads < 1 || threads > 4096) return send_error(c, {400, "host_threads must be an integer from 1 to 4096", "BadRequestError", "host_threads"}, ka);
        ask.host_threads = static_cast<int>(threads);
      }
    } else {
      if (!body.obj.empty()) return send_error(c, {400, op + " takes no settings; unknown: " + body.obj.begin()->first, "BadRequestError", body.obj.begin()->first}, ka);
      ask.op = op == "tower.promote" ? core::Engine::TowerAsk::Op::promote : core::Engine::TowerAsk::Op::demote;
    }
    const core::Engine::TowerResult r = engine.tower_op(ask);
    std::fprintf(stderr, "server: runtime control %s: %s%s%s\n", op.c_str(), r.ok ? "applied" : "refused", r.reason.empty() ? "" : ": ", r.reason.c_str());
    Value v = Value::object();
    v.set("schema", Value::string("xenithium.tower_op/1"));
    v.set("ok", Value::boolean(r.ok));
    if (!r.ok) {
      v.set("reason", Value::string(r.reason));
      if (r.restart_required) v.set("restart_required", Value::boolean(true));
      return send_json(c, 409, json::dump(v), ka);
    }
    v.set("op", Value::string(op));
    Value changes = Value::object();
    for (const auto& [name, ba] : r.changes) {
      Value pair = Value::array();
      pair.push(Value::string(ba.first));
      pair.push(Value::string(ba.second));
      changes.set(name, std::move(pair));
    }
    v.set("changes", std::move(changes));
    v.set("tower", tower_state_json(engine.stats()));
    send_json(c, 200, json::dump(v), ka);
  }

  // The drafter as the control routes report it (vLLM's `spec` part): `drafter` false when the engine started without one; else
  // the draft tokens per step now (0 = off) and the start number, and the acceptance counted since the last `reset_stats`
  // (or since start; the monotonic counters in /metrics and /xenithium/v1/stats are not reset).
  static Value spec_state_json(const core::Stats &st) {
    Value v = Value::object();
    if (st.spec_depth_max <= 0) {
      v.set("drafter", Value::boolean(false));
      return v;
    }
    const auto since = [](uint64_t now, uint64_t mark) { return now - std::min(now, mark); };
    const uint64_t drafts = since(st.spec_drafts, st.spec_mark.drafts), drafted = since(st.spec_draft_tokens, st.spec_mark.draft_tokens),
                   accepted = since(st.spec_accepted_tokens, st.spec_mark.accepted_tokens);
    v.set("drafter", Value::boolean(true));
    v.set("enabled", Value::boolean(st.spec_tokens_now > 0));
    v.set("num_speculative_tokens", Value::integer(st.spec_tokens_now));
    v.set("num_speculative_tokens_max", Value::integer(st.spec_depth_max));
    if (drafts == 0) {
      v.set("acceptance", Value());
      return v;
    }
    Value a = Value::object();
    a.set("drafts", Value::integer(static_cast<int64_t>(drafts)));
    a.set("draft_tokens", Value::integer(static_cast<int64_t>(drafted)));
    a.set("accepted_tokens", Value::integer(static_cast<int64_t>(accepted)));
    a.set("acceptance_rate", drafted ? Value::real(static_cast<double>(accepted) / static_cast<double>(drafted)) : Value());
    a.set("mean_acceptance_length", Value::real(1.0 + static_cast<double>(accepted) / static_cast<double>(drafts)));
    Value pos = Value::array();
    const int n = std::clamp(st.spec_depth_max, 0, core::Stats::kSpecPositions);
    for (int i = 0; i < n; ++i) {
      const uint64_t d = since(st.spec_drafted_at[i], st.spec_mark.drafted_at[i]), ac = since(st.spec_accepted_at[i], st.spec_mark.accepted_at[i]);
      pos.push(d ? Value::real(static_cast<double>(ac) / static_cast<double>(d)) : Value());
    }
    a.set("per_position", std::move(pos));
    v.set("acceptance", std::move(a));
    return v;
  }

  // ------------------------------------------------------------------ the engine's other runtime verbs (core/runtime_control.hpp)

  // A request body as typed arguments: a JSON number with no fraction is an integer, a fraction a real; objects and arrays are no setting.
  static bool ctl_args_of(const Value &body, core::CtlArgs &out, ApiError &err) {
    for (const auto &kv : body.obj) {
      const Value &v = kv.second;
      if (v.is_null()) out.emplace_back(kv.first, core::CtlValue::none());
      else if (v.is_bool()) out.emplace_back(kv.first, core::CtlValue::boolean(v.b));
      else if (v.is_number()) out.emplace_back(kv.first, v.num == std::floor(v.num) && std::fabs(v.num) < 9.0e15 ? core::CtlValue::integer(static_cast<int64_t>(v.num)) : core::CtlValue::real(v.num));
      else if (v.is_string()) out.emplace_back(kv.first, core::CtlValue::text(v.str));
      else return err = {400, "`" + kv.first + "` must be a boolean, a number or a string", "BadRequestError", kv.first}, false;
    }
    return true;
  }

  static Value ctl_json(const core::CtlValue &v) {
    switch (v.kind) {
      case core::CtlValue::Kind::boolean: return Value::boolean(v.b);
      case core::CtlValue::Kind::integer: return Value::integer(v.i);
      case core::CtlValue::Kind::real: return Value::real(v.d);
      case core::CtlValue::Kind::text: return Value::string(v.s);
      case core::CtlValue::Kind::null: break;
    }
    return Value();
  }

  // The settings of one part as {key: value now}.
  static Value ctl_part_values(const std::vector<core::CtlParam> &ps, const std::string &part) {
    Value o = Value::object();
    for (const core::CtlParam &p : ps)
      if (p.part() == part) o.set(p.key(), ctl_json(p.value));
    return o;
  }

  static bool ctl_has_part(const std::vector<core::CtlParam> &ps, const std::string &part) {
    for (const core::CtlParam &p : ps)
      if (p.part() == part) return true;
    return false;
  }

  static Value ctl_schema_param(const core::CtlParam &p) {
    Value v = Value::object();
    v.set("name", Value::string(p.name));
    v.set("type", Value::string(p.type));
    v.set("description", Value::string(p.description));
    v.set("verb", Value::string(p.verb));
    v.set("key", Value::string(p.key()));
    if (!p.unit.empty()) v.set("unit", Value::string(p.unit));
    if (p.lo) v.set("min", Value::real(*p.lo));
    if (p.hi) v.set("max", Value::real(*p.hi));
    v.set("nullable", Value::boolean(p.nullable));
    if (!p.restart_reason.empty()) v.set("restart_reason", Value::string(p.restart_reason));
    if (!p.unavailable.empty()) v.set("unavailable", Value::string(p.unavailable));
    if (!p.no_effect.empty()) v.set("no_effect", Value::string(p.no_effect));
    v.set("live", Value::boolean(p.live && p.restart_reason.empty() && p.unavailable.empty()));
    v.set("value", ctl_json(p.value));
    if (!p.start.is_null()) v.set("start", ctl_json(p.start));
    return v;
  }

  // ---- defaults.set: the request defaults every request without its own value reads (the model's generation config, the Han mask's
  // default, the engine's thinking budget). `null` puts the start value back.
  static constexpr const char* kSamplingKeys[] = {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty"};

  static bool is_sampling_key(const std::string &k) {
    for (const char *s : kSamplingKeys)
      if (k == s) return true;
    return false;
  }

  static core::CtlValue sampling_value(const core::SamplingParams &sp, const std::string &k) {
    if (k == "temperature") return core::CtlValue::real(sp.temperature);
    if (k == "top_p") return core::CtlValue::real(sp.top_p);
    if (k == "top_k") return core::CtlValue::integer(sp.top_k);
    if (k == "min_p") return core::CtlValue::real(sp.min_p);
    if (k == "repetition_penalty") return core::CtlValue::real(sp.repetition_penalty);
    if (k == "presence_penalty") return core::CtlValue::real(sp.presence_penalty);
    return core::CtlValue::real(sp.frequency_penalty);
  }

  static void set_sampling(core::SamplingParams &sp, const std::string &k, const core::CtlValue &v) {
    const float f = static_cast<float>(v.num());
    if (k == "temperature") sp.temperature = f;
    else if (k == "top_p") sp.top_p = f;
    else if (k == "top_k") sp.top_k = static_cast<int32_t>(std::max<int64_t>(0, v.i));  // 0 and -1: off
    else if (k == "min_p") sp.min_p = f;
    else if (k == "repetition_penalty") sp.repetition_penalty = f;
    else if (k == "presence_penalty") sp.presence_penalty = f;
    else sp.frequency_penalty = f;
  }

  // The reason a value is not a valid default for `k`, or empty.
  static std::string sampling_check(const std::string &k, const core::CtlValue &v) {
    if (k == "top_k") {
      if (!v.is_integer() || v.i < -1) return "top_k must be an integer >= -1 (0 or -1: off) or null";
      return {};
    }
    if (!v.is_number() || !std::isfinite(v.num())) return k + " must be a number or null";
    const double x = v.num();
    if (k == "temperature" && !(x >= 0 && x <= 1000)) return "temperature must be a number in [0, 1000] or null";
    if (k == "top_p" && !(x > 0 && x <= 1)) return "top_p must be a number in (0, 1] or null";
    if (k == "min_p" && !(x >= 0 && x <= 1)) return "min_p must be a number in [0, 1] or null";
    if (k == "repetition_penalty" && !(x > 0 && x <= 100)) return "repetition_penalty must be a number in (0, 100] or null";
    if ((k == "presence_penalty" || k == "frequency_penalty") && !(x >= -2 && x <= 2)) return k + " must be a number in [-2, 2] or null";
    return {};
  }

  core::SamplingParams sampling_defaults() {
    std::lock_guard<std::mutex> lk(defaults_mu);
    return live_sampling;
  }
  text::han::Mode cjk_default() {
    std::lock_guard<std::mutex> lk(defaults_mu);
    return live_cjk;
  }

  // The defaults as parameters (the schema's and the state's source): sampling and the Han mask are this server's, the thinking budget the
  // engine's (it comes from engine.runtime_params()).
  std::vector<core::CtlParam> defaults_params() {
    using core::ctl_param;
    using core::CtlValue;
    std::vector<core::CtlParam> out;
    std::lock_guard<std::mutex> lk(defaults_mu);
    auto add = [&](const char *k, const char *type, const char *desc, const char *unit, double lo, double hi) {
      core::CtlParam p = ctl_param((std::string("defaults.") + k).c_str(), type, "defaults.set", desc, sampling_value(live_sampling, k), unit, lo, hi);
      p.start = sampling_value(base_sampling, k);
      p.nullable = true;
      out.push_back(std::move(p));
    };
    add("temperature", "float", "Sampling temperature of a request that sends none. 0 = greedy.", "", 0, 1000);
    add("top_p", "float", "Nucleus sampling of a request that sends none.", "", 0, 1);
    add("top_k", "int", "Top-k of a request that sends none (0 or -1: off).", "", -1, 1 << 20);
    add("min_p", "float", "Min-p of a request that sends none.", "", 0, 1);
    add("repetition_penalty", "float", "Repetition penalty of a request that sends none.", "", 0, 100);
    add("presence_penalty", "float", "Presence penalty of a request that sends none.", "", -2, 2);
    add("frequency_penalty", "float", "Frequency penalty of a request that sends none.", "", -2, 2);
    core::CtlParam han = ctl_param("defaults.cjk_mask_default", "str", "defaults.set", "The Han mask of a request that names none: auto (the user's latest turn decides), on or off.",
                                   CtlValue::text(std::string(text::han::mode_name(live_cjk))));
    han.start = CtlValue::text(std::string(text::han::mode_name(base_cjk)));
    han.nullable = true;
    if (!cfg.cjk_mask) {
      han.live = false;
      han.restart_reason = "the Han mask is not in this server: its vocabulary mask is built at start (--cjk-mask 1)";
    }
    out.push_back(std::move(han));
    return out;
  }

  Value defaults_state_json() {
    std::vector<core::CtlParam> ps = defaults_params();
    for (core::CtlParam &p : engine.runtime_params())
      if (p.part() == "defaults") ps.push_back(std::move(p));
    Value now = Value::object(), start = Value::object();
    for (const core::CtlParam &p : ps) {
      now.set(p.key(), ctl_json(p.value));
      start.set(p.key(), ctl_json(p.start));
    }
    Value v = Value::object();
    v.set("now", std::move(now));
    v.set("start", std::move(start));
    return v;
  }

  void handle_defaults(Conn *c, const http::Request &req, bool set) {
    const bool ka = req.keep_alive;
    if (!set) return send_json(c, 200, json::dump([&] {
                                 Value v = Value::object();
                                 v.set("schema", Value::string("xenithium.defaults/1"));
                                 v.set("op", Value::string("defaults.state"));
                                 v.set("defaults", defaults_state_json());
                                 return v;
                               }()),
                               ka);
    Value body = Value::object();
    if (!req.body.empty() && (!json::parse(req.body, body) || !body.is_object())) return send_error(c, {400, "the body must be a JSON object", "BadRequestError"}, ka);
    core::CtlArgs args;
    ApiError err;
    if (!ctl_args_of(body, args, err)) return send_error(c, err, ka);
    if (args.empty()) return send_error(c, {400, "name at least one default to change", "BadRequestError"}, ka);
    std::string known;
    for (const char *k : kSamplingKeys) known += std::string(known.empty() ? "" : ", ") + k;
    known += ", thinking_token_budget, cjk_mask_default";
    for (const auto &kv : args)
      if (!is_sampling_key(kv.first) && kv.first != "thinking_token_budget" && kv.first != "cjk_mask_default")
        return send_error(c, {400, "unknown default `" + kv.first + "`; known: " + known, "BadRequestError", kv.first}, ka);
    // check everything before anything changes
    core::SamplingParams next;
    text::han::Mode next_cjk;
    {
      std::lock_guard<std::mutex> lk(defaults_mu);
      next = live_sampling;
      next_cjk = live_cjk;
    }
    std::vector<std::pair<std::string, std::pair<core::CtlValue, core::CtlValue>>> changes;  // name -> before, after
    std::optional<core::CtlValue> thinking;
    for (const auto &kv : args) {
      const std::string &k = kv.first;
      const core::CtlValue &v = kv.second;
      if (is_sampling_key(k)) {
        const core::CtlValue now = sampling_value(next, k);
        const core::CtlValue target = v.is_null() ? sampling_value(base_sampling, k) : v;
        if (!v.is_null())
          if (const std::string why = sampling_check(k, v); !why.empty()) return send_error(c, {400, why, "BadRequestError", k}, ka);
        set_sampling(next, k, target);
        const core::CtlValue after = sampling_value(next, k);
        if (now != after) changes.push_back({k, {now, after}});
      } else if (k == "cjk_mask_default") {
        bool ok = true;
        text::han::Mode m = base_cjk;
        if (!v.is_null()) {
          if (v.kind != core::CtlValue::Kind::text) return send_error(c, {400, "cjk_mask_default must be auto, on, off or null", "BadRequestError", k}, ka);
          m = text::han::parse_mode(v.s, ok);
        }
        if (!ok) return send_error(c, {400, "cjk_mask_default must be auto, on, off or null, got `" + v.s + "`", "BadRequestError", k}, ka);
        if (!cfg.cjk_mask) {
          Value r = Value::object();
          r.set("schema", Value::string("xenithium.runtime_verb/1"));
          r.set("ok", Value::boolean(false));
          r.set("reason", Value::string("the Han mask is not in this server: its vocabulary mask is built at start (--cjk-mask 1)"));
          r.set("restart_required", Value::boolean(true));
          return send_json(c, 409, json::dump(r), ka);
        }
        if (m != next_cjk) changes.push_back({k, {core::CtlValue::text(std::string(text::han::mode_name(next_cjk))), core::CtlValue::text(std::string(text::han::mode_name(m)))}});
        next_cjk = m;
      } else {  // thinking_token_budget: the engine's; null = its start value
        if (!v.is_null() && !v.is_integer()) return send_error(c, {400, "thinking_token_budget must be an integer >= 0 or null", "BadRequestError", k}, ka);
        thinking = v;
        if (v.is_null())
          for (const core::CtlParam &p : engine.runtime_params())
            if (p.name == "defaults.thinking_token_budget") thinking = p.start;
      }
    }
    core::CtlResult er;
    er.ok = true;
    if (thinking && !thinking->is_null()) {
      core::CtlArgs ea;
      ea.emplace_back("thinking_token_budget", *thinking);
      er = engine.runtime_set("defaults.set", ea);
      if (!er.ok) return send_ctl_refusal(c, ka, "defaults.set", er);
    } else if (thinking) {
      return send_error(c, {400, "this engine keeps no start value for thinking_token_budget: name a number", "BadRequestError", "thinking_token_budget"}, ka);
    }
    {
      std::lock_guard<std::mutex> lk(defaults_mu);
      live_sampling = next;
      live_cjk = next_cjk;
    }
    for (const auto &ch : changes) std::fprintf(stderr, "server: runtime control defaults.set: %s -> %s\n", ch.first.c_str(), json::dump(ctl_json(ch.second.second)).c_str());
    Value ch = Value::object();
    for (const auto &x : changes) {
      Value pair = Value::array();
      pair.push(ctl_json(x.second.first));
      pair.push(ctl_json(x.second.second));
      ch.set(x.first, std::move(pair));
    }
    for (const core::CtlChange &x : er.changes) {
      Value pair = Value::array();
      pair.push(ctl_json(x.before));
      pair.push(ctl_json(x.after));
      ch.set(x.name, std::move(pair));
    }
    Value v = Value::object();
    v.set("schema", Value::string("xenithium.runtime_verb/1"));
    v.set("ok", Value::boolean(true));
    v.set("op", Value::string("defaults.set"));
    v.set("changes", std::move(ch));
    v.set("defaults", defaults_state_json());
    send_json(c, 200, json::dump(v), ka);
  }

  // A refused verb: 409 with the reason (and restart_required); an ask that is itself wrong is 400.
  void send_ctl_refusal(Conn *c, bool ka, const std::string &verb, const core::CtlResult &r) {
    if (r.invalid) return send_error(c, {400, r.reason, "BadRequestError"}, ka);
    Value v = Value::object();
    v.set("schema", Value::string("xenithium.runtime_verb/1"));
    v.set("ok", Value::boolean(false));
    v.set("op", Value::string(verb));
    v.set("reason", Value::string(r.reason));
    if (r.restart_required) v.set("restart_required", Value::boolean(true));
    send_json(c, 409, json::dump(v), ka);
  }

  // ---- the parts of GET /runtime_control the verbs above read
  Value eplb_state_json(const core::Stats &st, const std::vector<core::CtlParam> &ps) {
    Value v = Value::object();
    const core::ExpertExchangeInfo &x = st.expert_exchange;
    v.set("enabled", Value::boolean(x.on));
    if (!x.on) {
      std::string why = "the expert exchange is off (--expert-exchange off, or this model has no cold experts to exchange)";
      for (const core::CtlParam &p : ps)
        if (p.part() == "eplb" && !p.unavailable.empty()) {
          why = p.unavailable;
          break;
        }
      v.set("reason", Value::string(why));
      return v;
    }
    v.set("paused", Value::boolean(x.paused));
    v.set("settings", ctl_part_values(ps, "eplb"));
    Value pl = Value::object();
    pl.set("rounds", Value::integer(static_cast<int64_t>(x.rounds)));
    pl.set("swaps", Value::integer(static_cast<int64_t>(x.swaps)));
    pl.set("deferred", Value::integer(static_cast<int64_t>(x.deferred)));
    pl.set("bytes_in", Value::integer(static_cast<int64_t>(x.bytes_in)));
    pl.set("bytes_out", Value::integer(static_cast<int64_t>(x.bytes_out)));
    pl.set("host_seconds", Value::real(x.host_s));
    pl.set("hot_experts", Value::integer(static_cast<int64_t>(x.hot_experts)));
    pl.set("experts", Value::integer(static_cast<int64_t>(x.experts)));
    if (const core::ExpertPlanInfo *p = x.plan.get()) {
      pl.set("hit_ratio", Value::real(p->hit_ratio));
      pl.set("hit_ratio_best", Value::real(p->hit_ratio_best));
      pl.set("window_steps", Value::real(p->window_steps));
      pl.set("last_round_moves", Value::integer(static_cast<int64_t>(p->round_moves)));
      pl.set("last_round_bytes_per_card", Value::integer(static_cast<int64_t>(p->round_bytes)));
      Value s = Value::object();
      s.set("path", Value::string(p->state_path));
      s.set("loaded_at_start", Value::boolean(p->state_loaded));
      s.set("saves", Value::integer(static_cast<int64_t>(p->state_saves)));
      s.set("age_s", p->state_age_s >= 0 ? Value::real(p->state_age_s) : Value());
      v.set("ranking", std::move(s));
    } else {
      pl.set("hit_ratio", Value());
    }
    v.set("planner", std::move(pl));
    return v;
  }

  static Value debug_state_json() {
    Value parts = Value::object();
    for (const util::dbg::PartState &p : util::dbg::state()) {
      Value o = Value::object();
      o.set("help", Value::string(p.help));
      o.set("on", Value::boolean(p.on));
      o.set("from_environment", Value::boolean(p.env));
      if (p.on && !p.env) {
        o.set("seconds_left", Value::real(p.seconds_left));
        o.set("lines_left", Value::integer(p.lines_left));
        o.set("emitted", Value::integer(p.emitted));
      }
      if (std::string(p.name) == "pf_profile") o.set("mode", Value::integer(p.mode));
      parts.set(p.name, std::move(o));
    }
    Value v = Value::object();
    v.set("parts", std::move(parts));
    return v;
  }

  Value ctl_part_json(const std::string &part, const core::Stats &st, const std::vector<core::CtlParam> &ps) {
    if (part == "sched") return ctl_part_values(ps, "sched");
    if (part == "kv") return kv_state_json(st, ps);
    if (part == "eplb") return eplb_state_json(st, ps);
    if (part == "debug") return debug_state_json();
    if (part == "defaults") return defaults_state_json();
    return Value();
  }

  // POST /runtime_control/<sched.set|kv.set|debug.set|eplb.*>: the typed body goes to the engine, which applies it between two steps.
  void handle_ctl_verb(Conn *c, const http::Request &req, const std::string &verb) {
    const bool ka = req.keep_alive;
    Value body = Value::object();
    if (!req.body.empty() && (!json::parse(req.body, body) || !body.is_object())) return send_error(c, {400, "the body must be a JSON object", "BadRequestError"}, ka);
    core::CtlArgs args;
    ApiError err;
    if (!ctl_args_of(body, args, err)) return send_error(c, err, ka);
    const core::CtlResult r = engine.runtime_set(verb, args);
    if (!r.ok) return send_ctl_refusal(c, ka, verb, r);
    Value v = Value::object();
    v.set("schema", Value::string("xenithium.runtime_verb/1"));
    v.set("ok", Value::boolean(true));
    v.set("op", Value::string(verb));
    Value ch = Value::object();
    for (const core::CtlChange &x : r.changes) {
      Value pair = Value::array();
      pair.push(ctl_json(x.before));
      pair.push(ctl_json(x.after));
      ch.set(x.name, std::move(pair));
    }
    v.set("changes", std::move(ch));
    for (const auto &e : r.extra) v.set(e.first, ctl_json(e.second));
    const std::string part = verb.substr(0, verb.find('.'));
    const core::Stats st = engine.stats();
    v.set(part, ctl_part_json(part, st, engine.runtime_params()));
    send_json(c, 200, json::dump(v), ka);
  }

  // GET /runtime_control/schema: every verb with its parameters, as vLLM's schema route lists them (`verbs`, `params`: name,
  // type, description, verb, key, unit, min, max, nullable, restart_reason, live, value now), plus `request_fields`: the request
  // fields that act per request (Xenithium's own, not vLLM's).
  static Value schema_param(const char* name, const char* type, const char* desc, const char* verb, const char* key, Value value, const char* unit = nullptr,
                            std::optional<double> lo = std::nullopt, std::optional<double> hi = std::nullopt, const char* restart = nullptr) {
    Value p = Value::object();
    p.set("name", Value::string(name));
    p.set("type", Value::string(type));
    p.set("description", Value::string(desc));
    p.set("verb", Value::string(verb));
    p.set("key", Value::string(key));
    if (unit) p.set("unit", Value::string(unit));
    if (lo) p.set("min", Value::real(*lo));
    if (hi) p.set("max", Value::real(*hi));
    p.set("nullable", Value::boolean(false));
    if (restart) p.set("restart_reason", Value::string(restart));
    p.set("live", Value::boolean(true));
    p.set("value", std::move(value));
    return p;
  }

  static Value schema_verb(const char* name, const char* desc, std::initializer_list<const char*> params, const char* kind) {
    Value v = Value::object();
    v.set("name", Value::string(name));
    v.set("description", Value::string(desc));
    Value ps = Value::array();
    for (const char* p : params) ps.push(Value::string(p));
    v.set("params", std::move(ps));
    v.set("args", Value::object());
    v.set("side", Value::string("engine"));
    v.set("kind", Value::string(kind));
    return v;
  }

  Value runtime_schema_body(const core::Stats &st) {
    Value verbs = Value::array();
    verbs.push(schema_verb("kv.resize", "Grow or shrink the KV pool to a block count (64 tokens a block); a shrink gives back only free blocks.", {"kv.partial", "kv.evict_parked"}, "action"));
    verbs.push(schema_verb("kv.fit", "Grow the KV pool to everything the cards hold now.", {"kv.partial"}, "action"));
    verbs.push(schema_verb("spec.set", "The drafter's draft tokens per step (up to the start number), on or off, an acceptance-readout reset. A change lands at the next step.",
                           {"spec.num_speculative_tokens", "spec.enabled", "spec.reset_stats"}, "set"));
    verbs.push(schema_verb("tower.set", "The vision tower's placement policy (dynamic: host memory until an image needs it; card: on the cards for good; host: the CPU encodes) and its thresholds.",
                           {"tower.policy", "tower.demote_idle_s", "tower.card_reserve_mib", "tower.host_threads"}, "set"));
    verbs.push(schema_verb("tower.promote", "Bring the dynamic vision tower to the cards now (the KV pool gives the room).", {}, "action"));
    verbs.push(schema_verb("tower.demote", "Send it back to host memory now (the KV pool grows into the room).", {}, "action"));
    Value params = Value::array();
    const bool drafter = st.spec_depth_max > 0;
    const char* none = "no drafter in this engine: it is loaded, and its buffers and graphs are sized, at start (--drafter)";
    Value tokens = schema_param("spec.num_speculative_tokens", "int", "Draft tokens per step; 0 is off. At most the start number.", "spec.set", "num_speculative_tokens",
                                drafter ? Value::integer(st.spec_tokens_now) : Value(), "tokens", 0, drafter ? std::optional<double>(st.spec_depth_max) : std::nullopt,
                                "above the start number the drafter's buffers and graphs are too small: restart with a deeper drafter setting");
    Value enabled = schema_param("spec.enabled", "bool", "Drafting on or off. Off: no drafts, the drafter stays loaded, on again is instant.", "spec.set", "enabled",
                                 drafter ? Value::boolean(st.spec_tokens_now > 0) : Value());
    Value reset = schema_param("spec.reset_stats", "bool", "Zero the acceptance readout of GET /runtime_control (the /metrics counters stay monotonic).", "spec.set",
                               "reset_stats", Value());
    if (!drafter)
      for (Value* p : {&tokens, &enabled, &reset}) p->set("live", Value::boolean(false)), p->set("unavailable", Value::string(none));
    params.push(std::move(tokens));
    params.push(std::move(enabled));
    params.push(std::move(reset));
    params.push(schema_param("kv.partial", "bool", "A shrink goes as far as the held blocks allow instead of refusing.", "kv.resize", "partial", Value()));
    params.push(schema_param("kv.evict_parked", "bool", "A shrink first drops the parked prefix-cache sequences that hold blocks above the target.", "kv.resize", "evict_parked", Value()));
    // the engine's other verbs and the defaults (a verb is listed when its part is there)
    std::vector<core::CtlParam> eps = engine.runtime_params();
    std::vector<core::CtlParam> dps = defaults_params();
    for (core::CtlParam &p : eps)
      if (p.part() == "defaults") dps.push_back(p);
    auto verb_params = [&](const char *verb) {
      Value a = Value::array();
      for (const core::CtlParam &p : eps)
        if (p.verb == verb && p.part() != "defaults") a.push(Value::string(p.name));
      return a;
    };
    auto ctl_verb = [&](const char *name, const char *desc, Value params, const char *kind, const char *args = nullptr) {
      Value v = Value::object();
      v.set("name", Value::string(name));
      v.set("description", Value::string(desc));
      v.set("params", std::move(params));
      Value a = Value::object();
      if (args) a.set("body", Value::string(args));
      v.set("args", std::move(a));
      v.set("side", Value::string("engine"));
      v.set("kind", Value::string(kind));
      return v;
    };
    if (ctl_has_part(eps, "sched"))
      verbs.push(ctl_verb("sched.set", "How many requests run at once, how many tokens a loop schedules, the long-prompt threshold, and the prefill / decode balance (stall, part and decode-gap budgets, partial prefills, merge). A change lands between two steps.",
                          verb_params("sched.set"), "set"));
    if (ctl_has_part(eps, "kv"))
      verbs.push(ctl_verb("kv.set", "What a KV grow keeps free per card, and the KV lending policy (park time, pressure, grace). The release chunk and the lend keep are not live: the reply says why.",
                          verb_params("kv.set"), "set"));
    {
      Value ps = Value::array();
      for (const core::CtlParam &p : dps) ps.push(Value::string(p.name));
      verbs.push(ctl_verb("defaults.set", "The defaults of a request that sends none: sampling, the thinking budget, the Han mask. null puts the start value back.", std::move(ps), "set"));
      verbs.push(ctl_verb("defaults.state", "The request defaults now and at start.", Value::array(), "read"));
    }
    if (ctl_has_part(eps, "debug")) {
      verbs.push(ctl_verb("debug.set", "Bounded debug lines of one part (pf_log, req_log, spill_log, eplb) or a prefill profile mode: off by itself after duration_s seconds or count lines (calls).",
                          verb_params("debug.set"), "set", "{\"part\": P, \"on\": bool, \"duration_s\": S, \"count\": N, \"mode\": 1|2|3 (pf_profile)}"));
      verbs.push(ctl_verb("debug.state", "Which debug parts are on, with their time and lines left.", Value::array(), "read"));
    }
    if (ctl_has_part(eps, "eplb")) {
      verbs.push(ctl_verb("eplb.set", "The expert planner's round interval, load window, moves per round, hit-ratio gain, hysteresis, byte cap, round log.", verb_params("eplb.set"), "set"));
      verbs.push(ctl_verb("eplb.pause", "Hold the planner's rounds (the load keeps being measured).", verb_params("eplb.pause"), "action"));
      verbs.push(ctl_verb("eplb.resume", "Release held rounds.", Value::array(), "action"));
      verbs.push(ctl_verb("eplb.rearrange", "One round at the next step boundary, whatever the interval.", Value::array(), "action"));
      verbs.push(ctl_verb("eplb.save", "Write the ranking file now.", Value::array(), "action"));
      verbs.push(ctl_verb("eplb.load", "Restart the measured load from a ranking file (default: the recorded one; a file of its folder).", Value::array(), "action", "{\"path\": FILE, \"rearrange\": bool}"));
      verbs.push(ctl_verb("eplb.state", "The planner's settings, counters, hit ratio and ranking file.", Value::array(), "read"));
    }
    for (const core::CtlParam &p : eps)
      if (p.part() != "defaults") params.push(ctl_schema_param(p));
    for (const core::CtlParam &p : dps) params.push(ctl_schema_param(p));
    {
      const core::TowerView& t = st.tower;
      const char* none = "no movable vision tower in this engine: its placement is chosen at start (--vision 1 --vision-tower dynamic or host)";
      Value policy = schema_param("tower.policy", "enum", "Placement: dynamic (by image prompts and idle time), card (always), host (the CPU encodes; the cards hold nothing of the tower).",
                                  "tower.set", "policy", t.present ? Value::string(t.policy) : Value());
      Value choices = Value::array();
      choices.push(Value::string("dynamic"));
      choices.push(Value::string("card"));
      choices.push(Value::string("host"));
      policy.set("choices", std::move(choices));
      Value idle = schema_param("tower.demote_idle_s", "float", "Idle time on the cards before the tower goes back to host memory.", "tower.set", "demote_idle_s",
                                t.present ? Value::real(t.demote_idle_s) : Value(), "s", 0);
      Value reserve = schema_param("tower.card_reserve_mib", "int", "Activation room asked of the KV pool on top of the tower's weights.", "tower.set", "card_reserve_mib",
                                   t.present ? Value::integer(t.card_reserve_mib) : Value(), "MiB", 0);
      Value threads = schema_param("tower.host_threads", "int", "Threads of the CPU encode (policy host); applies to the next image.", "tower.set", "host_threads",
                                   t.present ? Value::integer(t.host_threads) : Value(), "threads", 1, 4096);
      if (!t.present)
        for (Value* p : {&policy, &idle, &reserve, &threads}) p->set("live", Value::boolean(false)), p->set("unavailable", Value::string(none));
      params.push(std::move(policy));
      params.push(std::move(idle));
      params.push(std::move(reserve));
      params.push(std::move(threads));
    }
    Value fields = Value::array();
    Value f = Value::object();
    f.set("name", Value::string("xen_speculative"));
    f.set("type", Value::string("bool"));
    f.set("description", Value::string("Per request, on /v1/chat/completions, /v1/completions and /v1/responses (also inside vllm_xargs): false = this request is not drafted for "
                                       "(one row a step, in a batch where the others draft); true or absent = follows the drafter's state above. Not a vLLM field."));
    f.set("default", Value::boolean(true));
    fields.push(std::move(f));
    Value body = Value::object();
    body.set("schema", Value::string("xenithium.runtime_control_schema/1"));
    body.set("verbs", std::move(verbs));
    body.set("params", std::move(params));
    body.set("request_fields", std::move(fields));
    body.set("profile_sections", Value::array());
    return body;
  }

  static Value resize_result_json(const memory::KvResizeResult &r) {
    Value v = Value::object();
    v.set("schema", Value::string("xenithium.kv_resize/1"));
    v.set("ok", Value::boolean(r.ok));
    v.set("verdict", Value::string(r.verdict));
    if (!r.reason.empty()) v.set("reason", Value::string(r.reason));
    v.set("partial", Value::boolean(r.partial));
    v.set("clamped", Value::boolean(r.clamped));
    v.set("block_tokens", Value::integer(r.block_tokens));
    v.set("blocks_before", Value::integer(r.blocks_before));
    v.set("blocks_after", Value::integer(r.blocks_after));
    v.set("blocks_asked", Value::integer(r.blocks_asked));
    v.set("released_bytes_per_card", Value::integer(r.released_bytes));
    v.set("committed_bytes_per_card", Value::integer(r.committed_bytes));
    v.set("parked_dropped", Value::integer(r.evicted_parked));
    v.set("ms", Value::real(r.ms));
    return v;
  }

  // POST /runtime_control/spec.set {"num_speculative_tokens": N, "enabled": bool, "reset_stats": bool} (vLLM's names): the drafter's
  // tokens per step up to the start number, on / off, a reset of the acceptance readout; the engine applies it at the next step. 400: a
  // malformed body or a value out of range, nothing changed; 409 with the reason: refused (no drafter in this engine, a number above
  // the start number: `restart_required`).
  void handle_spec_set(Conn* c, const http::Request& req) {
    const bool ka = req.keep_alive;
    Value body = Value::object();
    if (!req.body.empty() && (!json::parse(req.body, body) || !body.is_object()))
      return send_error(c, {400, "the body must be a JSON object", "BadRequestError"}, ka);
    for (const auto& kv : body.obj)
      if (kv.first != "num_speculative_tokens" && kv.first != "enabled" && kv.first != "reset_stats")
        return send_error(c, {400, "unknown drafter setting `" + kv.first + "`; known: enabled, num_speculative_tokens, reset_stats", "BadRequestError", kv.first}, ka);
    core::Engine::SpecAsk ask;
    ApiError err;
    long long tokens = 0;
    bool present = false, enabled = false;
    if (!read_int(body, "num_speculative_tokens", tokens, present, err)) return send_error(c, err, ka);
    if (present) {
      if (tokens < 0 || tokens > 1024) return send_error(c, {400, "num_speculative_tokens must be an integer >= 0", "BadRequestError", "num_speculative_tokens"}, ka);
      ask.tokens = static_cast<int>(tokens);
    }
    if (!read_bool(body, "enabled", enabled, err) || !read_bool(body, "reset_stats", ask.reset_stats, err)) return send_error(c, err, ka);
    if (const Value* e = body.get("enabled"); e && !e->is_null()) ask.enabled = enabled;
    const core::Engine::SpecResult r = engine.spec_set(ask);
    std::fprintf(stderr, "server: runtime control spec.set: %s%s%s\n", r.ok ? "applied" : "refused", r.reason.empty() ? "" : ": ", r.reason.c_str());
    Value v = Value::object();
    v.set("schema", Value::string("xenithium.spec_set/1"));
    v.set("ok", Value::boolean(r.ok));
    if (!r.ok) {
      v.set("reason", Value::string(r.reason));
      if (r.restart_required) v.set("restart_required", Value::boolean(true));
      return send_json(c, 409, json::dump(v), ka);
    }
    v.set("op", Value::string("spec.set"));
    Value changes = Value::object();
    if (r.tokens_before != r.tokens_after) {
      Value pair = Value::array();
      pair.push(Value::integer(r.tokens_before));
      pair.push(Value::integer(r.tokens_after));
      changes.set("num_speculative_tokens", std::move(pair));
    }
    if (r.stats_reset) {
      Value pair = Value::array();
      pair.push(Value::string("counted"));
      pair.push(Value::string("reset"));
      changes.set("acceptance", std::move(pair));
    }
    v.set("changes", std::move(changes));
    v.set("spec", spec_state_json(engine.stats()));
    send_json(c, 200, json::dump(v), ka);
  }

  // GET /runtime_control, GET /runtime_control/schema, POST /runtime_control/kv.resize {"blocks": N, "partial": bool, "evict_parked": bool},
  // POST /runtime_control/kv.fit {"partial": bool} (admins; vLLM's runtime control, names after l35's). The engine thread does the
  // resize between steps (core::Engine::kv_resize); the answer says what happened, a refusal is 409 with the reason.
  void handle_runtime_control(Conn* c, const http::Request& req, const std::string& p) {
    const bool ka = req.keep_alive, head = req.method == "HEAD", get = head || req.method == "GET", post = req.method == "POST";
    const ApiError wrong_method{405, "Method Not Allowed", "MethodNotAllowed"};
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    if (p == "/runtime_control") {
      if (!get) return send_error(c, wrong_method, ka);
      return send_json(c, 200, json::dump(runtime_control_body(engine.stats(), req.query)), ka, head);
    }
    {  // the engine's other verbs (core/runtime_control.hpp)
      const std::string verb = p.substr(std::string("/runtime_control/").size());
      static const std::unordered_set<std::string> kSet = {"sched.set", "kv.set", "debug.set", "eplb.set"};
      static const std::unordered_set<std::string> kAct = {"eplb.pause", "eplb.resume", "eplb.rearrange", "eplb.save", "eplb.load"};
      if (verb == "defaults.set" || verb == "defaults.state") {
        if (verb == "defaults.set" ? !post : !(get || post)) return send_error(c, wrong_method, ka);
        return handle_defaults(c, req, verb == "defaults.set");
      }
      if (verb == "debug.state" || verb == "eplb.state") {
        if (!(get || post)) return send_error(c, wrong_method, ka);
        const std::string part = verb.substr(0, verb.find('.'));
        const std::vector<core::CtlParam> ps = engine.runtime_params();
        if (!ctl_has_part(ps, part)) return send_error(c, {404, "Not Found", "NotFoundError"}, ka);
        Value v = Value::object();
        v.set("schema", Value::string("xenithium.runtime_verb/1"));
        v.set("op", Value::string(verb));
        v.set(part, ctl_part_json(part, engine.stats(), ps));
        return send_json(c, 200, json::dump(v), ka, head);
      }
      if (kSet.count(verb) || kAct.count(verb)) {
        if (!post) return send_error(c, wrong_method, ka);
        return handle_ctl_verb(c, req, verb);
      }
    }
    if (p == "/runtime_control/schema") {
      if (!get) return send_error(c, wrong_method, ka);
      return send_json(c, 200, json::dump(runtime_schema_body(engine.stats())), ka, head);
    }
    if (p == "/runtime_control/spec.set") {
      if (!post) return send_error(c, wrong_method, ka);
      return handle_spec_set(c, req);
    }
    if (p == "/runtime_control/tower.set" || p == "/runtime_control/tower.promote" || p == "/runtime_control/tower.demote") {
      if (!post) return send_error(c, wrong_method, ka);
      return handle_tower_op(c, req, p.substr(std::string("/runtime_control/").size()));
    }
    const bool fit = p == "/runtime_control/kv.fit";
    if (!fit && p != "/runtime_control/kv.resize") return send_error(c, {404, "Not Found", "NotFoundError"}, ka);
    if (!post) return send_error(c, wrong_method, ka);
    Value body = Value::object();
    if (!req.body.empty() && (!json::parse(req.body, body) || !body.is_object()))
      return send_error(c, {400, "the body must be a JSON object", "BadRequestError"}, ka);
    memory::KvResizeAsk ask;
    ask.kind = fit ? memory::KvResizeAsk::Kind::fit : memory::KvResizeAsk::Kind::blocks;
    ApiError err;
    long long blocks = 0;
    bool present = false;
    if (!read_int(body, "blocks", blocks, present, err) || !read_bool(body, "partial", ask.partial, err) ||
        !read_bool(body, "evict_parked", ask.evict_parked, err))
      return send_error(c, err, ka);
    if (!fit) {
      if (!present || blocks < 1) return send_error(c, {400, "kv.resize needs {\"blocks\": N} with N >= 1 (blocks of 64 tokens)", "BadRequestError", "blocks"}, ka);
      ask.blocks = blocks;
    }
    const memory::KvResizeResult r = engine.kv_resize(ask);
    std::fprintf(stderr, "server: runtime control %s: %s (%lld -> %lld blocks)%s%s\n", fit ? "kv.fit" : "kv.resize", r.ok ? r.verdict.c_str() : "refused",
                 static_cast<long long>(r.blocks_before), static_cast<long long>(r.blocks_after), r.reason.empty() ? "" : ": ", r.reason.c_str());
    send_json(c, r.ok ? 200 : 409, json::dump(resize_result_json(r)), ka);
  }

  // ------------------------------------------------------------------ the console's endpoints

  api::ServerView view() { return {.cfg = cfg, .model = engine.model(), .state = state, .started_at_ms = started_at_ms, .keys = keys.mode()}; }

  // GET /xenithium/v1/{status,config,stats,experts,events,requests}, POST /xenithium/v1/drain, GET and POST /xenithium/v1/control.
  void handle_console(Conn* c, const http::Request& req) {
    const bool ka = req.keep_alive, head = req.method == "HEAD", get = head || req.method == "GET";
    const std::string_view route = std::string_view(req.path).substr(kConsolePrefix.size());
    const ApiError wrong_method{405, "Method Not Allowed", "MethodNotAllowed"};
    if (route == "drain") return req.method == "POST" ? drain(c, req) : send_error(c, wrong_method, ka);
    if (route == "control" && cfg.runtime_control) return get || req.method == "POST" ? controls(c, req, head) : send_error(c, wrong_method, ka);
    if (route != "status" && route != "config" && route != "stats" && route != "experts" && route != "events" && route != "requests")
      return send_error(c, {404, "Not Found", "NotFoundError"}, ka);
    if (!get) return send_error(c, wrong_method, ka);
    if (route == "status") return send_json(c, 200, json::dump(api::status_body(view(), engine.stats(), api::unix_ms())), ka, head);
    if (route == "config") return send_json(c, 200, json::dump(api::config_body(view())), ka, head);
    if (route == "stats") return send_json(c, 200, json::dump(api::stats_body(view(), engine.stats(), api::unix_ms())), ka, head);
    if (route == "requests") return requests(c, req, head);
    // GET /xenithium/v1/experts[?detail=1]: the expert planner's view (read only): the measured load, the hot set, the budget
    if (route == "experts") return send_json(c, 200, json::dump(expert_plan_json(engine.stats(), req.query.find("detail=1") != std::string::npos)), ka, head);
    open_events_stream(c, req, head);
  }

  // GET /xenithium/v1/requests?since_ms=&limit= (admin): the finished requests after since_ms, oldest first.
  void requests(Conn* c, const http::Request& req, bool head) {
    const bool ka = req.keep_alive;
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    bool bad = false;
    const std::optional<long long> since = query_int(req.query, "since_ms", bad);
    const std::optional<long long> limit = query_int(req.query, "limit", bad);
    if (bad || (limit && (*limit < 1 || *limit > static_cast<long long>(RequestLog::kCapacity))))
      return send_error(c, {400, "limit must be an integer in [1, " + std::to_string(RequestLog::kCapacity) + "] and since_ms a Unix time in ms", "BadRequestError", "limit"}, ka);
    Value list = Value::array();
    for (const RequestRecord* r : request_log.since(since.value_or(std::numeric_limits<long long>::min()), limit ? static_cast<size_t>(*limit) : RequestLog::kDefaultLimit))
      list.push(to_json(*r));
    Value body = Value::object();
    body.set("schema", Value::string("xenithium.requests/1"));
    body.set("requests", std::move(list));
    send_json(c, 200, json::dump(body), ka, head);
  }

  // POST /xenithium/v1/drain {"timeout_s": N} (admin): from now on new generation requests get 503 with Retry-After;
  // the running and waiting ones finish, and the events stream says when the server is idle. A second call answers
  // the same and keeps the first deadline. The server keeps answering everything else (the launcher restarts it).
  void drain(Conn* c, const http::Request& req) {
    const bool ka = req.keep_alive;
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    long long timeout_s = kDrainDefaultS;
    if (!req.body.empty()) {
      Value body;
      if (!json::parse(req.body, body) || !body.is_object())
        return send_error(c, {400, "the drain body must be a JSON object: {\"timeout_s\": N}", "BadRequestError"}, ka);
      bool present = false;
      ApiError err;
      if (!read_int(body, "timeout_s", timeout_s, present, err)) return send_error(c, err, ka);
      if (timeout_s < kDrainMinS || timeout_s > kDrainMaxS)
        return send_error(c, {400, "timeout_s must be in [" + std::to_string(kDrainMinS) + ", " + std::to_string(kDrainMaxS) + "] seconds, not " + std::to_string(timeout_s),
                              "BadRequestError", "timeout_s"},
                          ka);
    }
    if (state != api::ServerState::draining) {
      state = api::ServerState::draining;
      drain_deadline_ms = api::unix_ms() + timeout_s * 1000;
      std::fprintf(stderr, "server: draining: new requests get 503 (deadline in %lld s)\n", timeout_s);
      broadcast("state", api::state_body(state, false, api::unix_ms()), false);
    }
    send_json(c, 202, json::dump(api::drain_body(state, engine.stats(), drain_deadline_ms)), ka);
  }

  // GET /xenithium/v1/control (admin): what can be changed while serving, its values and its limits. POST (admin): a change,
  // all of it or none. Judged here against limits that do not move, so this loop never waits for a step: 202 with the
  // change's revision, and GET's applied_revision says when the engine took it.
  void controls(Conn* c, const http::Request& req, bool head) {
    const bool ka = req.keep_alive;
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    const std::optional<core::Controls> now = engine.controls();
    if (!now) return send_error(c, {409, "This engine has nothing that can be changed while it serves.", "ConflictError"}, ka);
    if (req.method != "POST") return send_json(c, 200, json::dump(control::state_body(*now)), ka, head);
    Value body;
    if (!json::parse(req.body, body)) return send_error(c, {400, "the control body is not valid JSON", "BadRequestError"}, ka);
    const auto read = control::read_change(body, *now);
    if (const auto* no = std::get_if<control::Refusal>(&read))
      return send_error(c, {no->status, no->message, no->status == 409 ? "ConflictError" : "BadRequestError", no->param}, ka);
    const uint64_t revision = engine.control(std::get<core::ControlValues>(read));
    std::fprintf(stderr, "server: control %llu by %s: %s\n", static_cast<unsigned long long>(revision), client_of(*c, req).c_str(), json::dump(body).c_str());
    send_json(c, 202, json::dump(control::state_body(engine.controls().value_or(*now))), ka);
  }

  // A generation request while draining: 503 with Retry-After (the seconds left of the drain, at least 1).
  bool refused_while_draining(Conn* c, bool ka, bool anthropic = false) {
    if (state != api::ServerState::draining) return false;
    const long long left_s = std::max<long long>(1, (drain_deadline_ms - api::unix_ms() + 999) / 1000);
    ApiError e{503, "The server is draining for a restart and takes no new requests; retry after it is back.", "ServiceUnavailableError"};
    e.anthropic = anthropic;
    const std::string body = error_body(e);
    http::write_head(c->out, 503, "application/json", body.size(), ka, cors() + "Retry-After: " + std::to_string(left_s) + "\r\n");
    c->out += body;
    mark_dirty(c);
    return true;
  }

  // A draining server is idle once no request is left anywhere: none preparing, none in the server, none in the engine.
  void note_drain_idle() {
    if (!gens.empty() || !speech_jobs.empty() || std::any_of(conns.begin(), conns.end(), [](const Conn* c) { return c->preparing; })) return;
    const core::Stats st = engine.stats();
    if (st.running + st.waiting > 0) return;
    drain_idle = true;
    std::fprintf(stderr, "server: drained: no request left\n");
    broadcast("state", api::state_body(state, true, api::unix_ms()), false);
  }

  // GET /xenithium/v1/events?interval_ms=N: an SSE stream on this connection until the client leaves (state and the
  // active alerts first, then a tick per interval, alerts and finished requests as they happen, a comment line as a
  // heartbeat). Request ids, clients and `request` events only for admins.
  void open_events_stream(Conn* c, const http::Request& req, bool head) {
    const bool ka = req.keep_alive;
    const std::string headers = cors() + "Cache-Control: no-cache\r\n";
    if (head) {
      http::write_head(c->out, 200, "text/event-stream", 0, ka, headers);
      mark_dirty(c);
      return;
    }
    bool bad = false;
    const std::optional<long long> asked = query_int(req.query, "interval_ms", bad);
    if (bad) return send_error(c, {400, "interval_ms must be an integer (ms, " + std::to_string(kTickMinMs) + " to " + std::to_string(kTickMaxMs) + ")", "BadRequestError", "interval_ms"}, ka);
    const bool admin = is_admin(*c, req);
    if (const size_t places = admin ? kMaxEventsClients : kMaxEventsClients - kAdminEventsClients; events_clients.size() >= places)
      return send_error(c,
                        {503,
                         "This server feeds at most " + std::to_string(places) + " event streams" +
                             (admin ? "" : " to callers that are not admins (" + std::to_string(kAdminEventsClients) + " more are kept for admins)") +
                             "; close one and retry.",
                         "ServiceUnavailableError"},
                        ka);
    const auto now = clock::now();
    auto e = std::make_unique<EventsClient>();
    e->conn = c;
    e->interval_ms = static_cast<int>(std::clamp<long long>(asked.value_or(kTickDefaultMs), kTickMinMs, kTickMaxMs));
    e->admin = admin;
    e->last = engine.stats();
    e->last_tick = e->last_write = now;
    e->next_tick = now + std::chrono::milliseconds(e->interval_ms);
    c->events = e.get();
    http::write_chunked_head(c->out, 200, "text/event-stream", ka, headers);
    look_at_alerts(now);
    send_event(*e, "state", api::state_body(state, drain_idle, api::unix_ms()));
    for (const Alert& a : alerts.active()) send_event(*e, "alert", alert_body(a));
    events_clients.push_back(std::move(e));
  }

  void send_event(EventsClient& e, std::string_view name, const Value& data) {
    std::string s = "event: ";
    s += name;
    s += "\ndata: ";
    json::write(data, s);
    s += "\n\n";
    http::write_chunk(e.conn->out, s);
    mark_dirty(e.conn);
    e.last_write = clock::now();
  }

  void broadcast(std::string_view name, const Value& data, bool admins_only) {
    for (auto& e : events_clients)
      if (!admins_only || e->admin) send_event(*e, name, data);
  }

  // The loop's wait: the longest sleep, or until the next events-stream tick is due.
  int loop_wait_ms() const {
    const int longest = !accepting && accept_retry_at
                            ? std::min(longest_loop_sleep_ms(), static_cast<int>(kAcceptRetry.count()))  // the accept retry
                            : longest_loop_sleep_ms();
    if (events_clients.empty()) return longest;
    const auto now = clock::now();
    auto next = now + std::chrono::milliseconds(longest);
    for (const auto& e : events_clients) next = std::min(next, e->next_tick);
    if (next <= now) return 0;
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(next - now).count()) + 1;  // + 1: never wake before it
  }

  // Ticks and heartbeats that are due, and the alerts once per kAlertLookEvery.
  void serve_events_streams(clock::time_point now) {
    if (now - alerts_looked >= kAlertLookEvery) look_at_alerts(now);
    for (auto& e : events_clients) {
      if (now >= e->next_tick) send_tick(*e, now);
      if (now - e->last_write >= kHeartbeat) {
        http::write_chunk(e->conn->out, ": hb\n\n");
        mark_dirty(e->conn);
        e->last_write = now;
      }
    }
  }

  void look_at_alerts(clock::time_point now) {
    alerts_looked = now;
    const core::Stats st = engine.stats();
    const util::HostMem hm = util::host_mem();
    const AlertInputs in{.preemptions = st.preemptions,
                         .rejected = rejected.load(std::memory_order_relaxed),
                         .expired = st.finished_by[static_cast<int>(core::Finish::expired)],
                         .host_ram_low = hm.ok && util::host_mem_low(hm)};
    for (const Alert& a : alerts.update(in, now, api::unix_ms())) broadcast("alert", alert_body(a), false);
  }

  void send_tick(EventsClient& e, clock::time_point now) {
    const core::Stats st = engine.stats();
    const api::TickView t{.before = e.last,
                          .now = st,
                          .interval_s = std::chrono::duration<double>(now - e.last_tick).count(),
                          .interval_ms = e.interval_ms,
                          .t_ms = api::unix_ms(),
                          .max_queue = cfg.max_queue,
                          .decode_floor_ms = cfg.decode_floor ? std::optional<double>(cfg.decode_floor->ms) : std::nullopt,
                          .slots = slot_views(e.admin, now)};
    send_event(e, "tick", api::tick_body(t));
    e.last = st;
    e.last_tick = now;
    const auto interval = std::chrono::milliseconds(e.interval_ms);
    e.next_tick += interval;
    if (e.next_tick <= now) e.next_tick = now + interval;  // a late tick is not made up
  }

  // The engine's occupied slots with what the server knows of their requests (ids and clients for admins only).
  std::vector<api::SlotView> slot_views(bool admin, clock::time_point now) const {
    using ms = std::chrono::duration<double, std::milli>;
    std::vector<api::SlotView> out;
    for (const core::SlotInfo& s : engine.slots()) {
      api::SlotView v;
      v.info = s;
      if (const auto it = slots.find(s.request_id); it != slots.end()) {
        const Gen& g = *it->second.first;
        const Choice& ch = *g.choices[it->second.second];
        if (admin) {
          v.request_id = g.rid;
          v.client = g.client;
        }
        v.context_limit_tokens = g.context_limit_tokens;
        if (ch.t_first) {
          v.ttft_ms = ms(*ch.t_first - g.t_submit).count();
          const double decoding_s = std::chrono::duration<double>(now - *ch.t_first).count();
          if (ch.completion_tokens > 1 && decoding_s > 0) v.tok_s = (ch.completion_tokens - 1) / decoding_s;  // tokens after the first
        }
        if (ch.steps > 0) v.tokens_per_step = static_cast<double>(ch.completion_tokens) / ch.steps;
      }
      out.push_back(std::move(v));
    }
    return out;
  }

  // A finished request into the requests log and to the admins' events streams.
  void record_finished(const Gen& g) {
    using ms = std::chrono::duration<double, std::milli>;
    const auto now = clock::now();
    const RequestClock rc = request_clock(g);
    RequestRecord r;
    r.id = g.rid;
    r.finished_at_ms = api::unix_ms();
    r.client = g.client;
    r.prompt_tokens = rc.prompt_tokens;
    r.cached_tokens = rc.cached_tokens;
    r.completion_tokens = rc.completion_tokens;
    r.steps = rc.steps;
    if (rc.queue_s) r.queue_ms = std::llround(*rc.queue_s * 1000.0);
    if (const std::optional<RequestTimings> t = timings_of(rc)) r.ttft_ms = std::llround(t->ttft_ms);
    r.e2e_ms = std::llround(ms(now - g.t_submit).count());
    // the first choice's reason in the log's four words (tool calls end like a stop)
    const Choice& ch0 = *g.choices.front();
    const std::string_view f = ch0.finish;
    r.finish = f == "length" || f == "abort" || f == "error" ? std::string(f) : std::string("stop");
    if (g.expired) r.finish = "error";
    if (!events_clients.empty()) broadcast("request", to_json(r), true);
    if (exporter) export_span(g, rc, r.finish);
    request_log.add(std::move(r));
  }

  // The request's span onto the exporter's queue (loop thread; it never waits: a full queue drops the span and counts it).
  // A parent that says "not sampled" is honoured, as OpenTelemetry's default parent-based sampler does.
  void export_span(const Gen& g, const RequestClock& rc, const std::string& finish) {
    if (g.trace_parent && !g.trace_parent->sampled()) {
      otel_unsampled.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    otel::RequestTrace t;
    t.request_id = g.rid;
    t.model = engine.model().name;
    t.clock = rc;
    t.finished = clock::now();
    t.end_unix_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    t.temperature = g.temperature;
    t.top_p = g.top_p;
    t.max_tokens = g.max_tokens;
    t.n = static_cast<int>(g.choices.size());
    t.finish = finish;
    t.parent = g.trace_parent;
    for (const auto& ch : g.choices) {
      t.spec_steps += ch->spec_steps;
      t.spec_depth_max = std::max<int64_t>(t.spec_depth_max, ch->draft_depth_max);
      if (ch->facts) {  // the choices' facts add up
        if (!t.facts) t.facts.emplace();
        t.facts->merge(*ch->facts);
      }
    }
    int waiting = 0;
    for (const auto& ch : g.choices) waiting += ch->engine_cancelled && !ch->engine_ended;
    if (waiting > 0 && late_spans.size() < kLateSpansMax) {  // its engine facts are still on their way
      LateSpan& late = late_spans[g.id];
      late.t = std::move(t);
      late.waiting = waiting;
      for (const auto& ch : g.choices)
        if (ch->engine_cancelled && !ch->engine_ended) late_by_engine[ch->engine_id] = g.id;
      return;
    }
    exporter->submit(otel::build_span(t));
  }

  // The last event of an engine request the server had cancelled (see late_spans): its facts complete the request's span.
  void late_facts(const core::Event& ev) {
    if (ev.finish == core::Finish::none) return;
    const auto it = late_by_engine.find(ev.id);
    if (it == late_by_engine.end()) return;
    const uint64_t key = it->second;
    late_by_engine.erase(it);
    const auto sp = late_spans.find(key);
    if (sp == late_spans.end()) return;
    LateSpan& late = sp->second;
    if (ev.facts) {
      if (!late.t.facts) late.t.facts.emplace();
      late.t.facts->merge(*ev.facts);
    }
    if (--late.waiting > 0) return;
    if (exporter) exporter->submit(otel::build_span(late.t));
    late_spans.erase(sp);
  }

  // GET /version: the build's `git describe` (a release build: its tag, "v0.2.0"; between releases
  // "v0.2.0-5-gabc1234"), the one version source, so it always matches the "build" of /v1/models.
  std::string version_body() const {
    std::string s = "{\"version\":";
    json::write_string(cfg.build.empty() ? std::string("unknown") : cfg.build, s);
    return s + "}";
  }

  // Whether a name is the served model's: its own or one of the aliases.
  bool model_ok(const std::string& name) const {
    return name == engine.model().name || std::find(cfg.model_aliases.begin(), cfg.model_aliases.end(), name) != cfg.model_aliases.end();
  }

  // The model's entry under `id`: its name or an alias (the root stays the served name).
  std::string model_body(const std::string& id) const {
    const auto& m = engine.model();
    std::string s = "{\"id\":";
    json::write_string(id, s);
    s += ",\"object\":\"model\",\"created\":";
    append_int(s, static_cast<long long>(std::time(nullptr)));
    s += ",\"owned_by\":\"xenithium\",\"root\":";
    json::write_string(m.name, s);
    s += ",\"parent\":null,\"max_model_len\":";
    append_int(s, m.max_model_len);  // the longest ONE request (prompt + output): the context per slot
    if (!cfg.arch.empty()) {  // which model this is: its arch, and the id of its files (null when not computed)
      s += ",\"arch\":";
      json::write_string(cfg.arch, s);
      s += ",\"weights_id\":";
      if (cfg.weights_id) json::write_string(*cfg.weights_id, s);
      else s += "null";
    }
    // The KV the requests running at once share, read live (qwen35's auto pool is re-sized after the warm-up). A shared
    // pool: its tokens (a request takes pages as it grows; slots x max_model_len may exceed it). Fixed per slot: every
    // slot owns max_model_len tokens. slots 0 (a stub without a limit): no slot or pool fields.
    const core::Stats st = engine.stats();
    if (st.slots > 0) {
      const bool pool = st.kv_pool_tokens > 0;
      s += ",\"slots\":";
      append_int(s, st.slots);
      s += ",\"kv_layout\":";
      s += pool ? "\"pool\"" : "\"per_slot\"";
      s += ",\"kv_pool_tokens\":";
      append_int(s, pool ? static_cast<long long>(st.kv_pool_tokens) : static_cast<long long>(st.slots) * m.max_model_len);
    }
    // What the model runs on (benchmarks record it): the tensor-parallel width and the cards in rank order.
    if (cfg.tensor_parallel > 0) {
      s += ",\"tensor_parallel\":";
      append_int(s, cfg.tensor_parallel);
    }
    if (!cfg.devices.empty()) {
      s += ",\"devices\":[";
      for (size_t d = 0; d < cfg.devices.size(); ++d) {
        s += d ? ",{\"name\":" : "{\"name\":";
        json::write_string(cfg.devices[d].name, s);
        s += ",\"memory_bytes\":";
        append_int(s, static_cast<long long>(cfg.devices[d].memory_bytes));
        if (cfg.devices[d].memory_gb > 0) {
          s += ",\"memory_gb\":";
          append_int(s, cfg.devices[d].memory_gb);
        }
        if (!cfg.devices[d].pci.empty()) {
          s += ",\"pci\":";
          json::write_string(cfg.devices[d].pci, s);
        }
        if (!cfg.devices[d].driver.empty()) {
          s += ",\"driver\":";
          json::write_string(cfg.devices[d].driver, s);
        }
        s += "}";
      }
      s += "]";
    }
    // What it runs and how it was started (benchmarks show it, so others can run the same).
    for (const auto &[key, value] : {std::pair{",\"build\":", &cfg.build}, {",\"oneapi\":", &cfg.oneapi}, {",\"drafter\":", &cfg.drafter}})
      if (!value->empty()) {
        s += key;
        json::write_string(*value, s);
      }
    if (!cfg.machine.kernel.empty()) {
      const util::Machine &mc = cfg.machine;
      s += ",\"machine\":{\"os\":";
      json::write_string(mc.os, s);
      s += ",\"kernel\":";
      json::write_string(mc.kernel, s);
      s += ",\"cpu\":";
      json::write_string(mc.cpu, s);
      s += ",\"cpu_threads\":";
      append_int(s, mc.cpu_threads);
      s += ",\"memory_gib\":";
      append_int(s, mc.memory_gib);
      s += "}";
    }
    if (!cfg.launch_args.empty() || !cfg.launch_env.empty()) {
      s += ",\"launch\":{\"args\":[";
      for (size_t a = 0; a < cfg.launch_args.size(); ++a) {
        if (a) s += ",";
        json::write_string(cfg.launch_args[a], s);
      }
      s += "],\"env\":{";
      for (size_t e = 0; e < cfg.launch_env.size(); ++e) {
        if (e) s += ",";
        json::write_string(cfg.launch_env[e].first, s);
        s += ":";
        json::write_string(cfg.launch_env[e].second, s);
      }
      s += "}}";
    }
    s += "}";
    return s;
  }

  std::string models_body() const {
    std::string s = "{\"object\":\"list\",\"data\":[";
    s += model_body(engine.model().name);
    for (const std::string& a : cfg.model_aliases) {
      if (a == engine.model().name) continue;
      s += ",";
      s += model_body(a);
    }
    s += "]}";
    return s;
  }

  // The xenithium:vision_* series (image input on): images added, cache hits, encodes, evictions, the encoder's time
  // and the host time before it by part. metric / labelled: metrics_body's writers.
  template <class Metric, class Labelled>
  static void vision_metrics(const MediaHook::Stats& v, Metric& metric, Labelled& labelled) {
    metric("xenithium:vision_images_total", "counter", "Images and video frames requests sent (repeats of one held already included).",
           static_cast<double>(v.images));
    metric("xenithium:vision_cache_hits_total", "counter", "Images found held already (same content): not encoded again.", static_cast<double>(v.hits));
    metric("xenithium:vision_encoded_total", "counter", "Images and video frames run through the vision encoder.", static_cast<double>(v.encoded));
    metric("xenithium:vision_evicted_total", "counter", "Encoded images dropped to make room for new ones.", static_cast<double>(v.evicted));
    metric("xenithium:vision_encode_seconds_total", "counter",
           "Vision encoder wall time. It runs inside prompt processing: no other request steps meanwhile.", v.encode_ms * 1e-3);
    metric("xenithium:vision_build_seconds_total", "counter", "Of the encoder's time: building its kernels for image sizes not seen before.",
           v.build_ms * 1e-3);
    // the same, split by where the tower ran each image (the cards, or the host CPU: --vision-tower host). The tower's own time per image, summed:
    // images that ran at once overlap; the CPU's build time is oneDNN's primitives for new image sizes and, once, the fp32 weights.
    static constexpr const char* kPlace[2] = {"card", "host"};
    labelled("xenithium:vision_encoded_by_placement_total", "Images and video frames the vision tower encoded, by placement.", "placement",
             {{kPlace[0], static_cast<double>(v.placed[0].encoded)}, {kPlace[1], static_cast<double>(v.placed[1].encoded)}});
    labelled("xenithium:vision_encode_seconds_by_placement_total", "The vision tower's time per image, summed, by placement (the cards, or the host CPU).", "placement",
             {{kPlace[0], v.placed[0].encode_ms * 1e-3}, {kPlace[1], v.placed[1].encode_ms * 1e-3}});
    labelled("xenithium:vision_build_seconds_by_placement_total", "Of it: building kernels (card) or oneDNN CPU primitives and the fp32 weights (host), by placement.", "placement",
             {{kPlace[0], v.placed[0].build_ms * 1e-3}, {kPlace[1], v.placed[1].build_ms * 1e-3}});
    const util::ImageHostMs& h = v.host;
    labelled("xenithium:vision_host_seconds_total", "Host time of the images before the encoder, by part (it lengthens their own request's time to first token).", "part",
             {{"fetch", h.fetch_ms * 1e-3}, {"decode", h.decode_ms * 1e-3}, {"resize", h.resize_ms * 1e-3}, {"patchify", h.patchify_ms * 1e-3},
              {"hash", h.hash_ms * 1e-3}});
  }

  std::string metrics_body() const {
    const core::Stats st = engine.stats();
    std::string label = "{model_name=";
    json::write_string(engine.model().name, label);
    label += "}";
    std::string s;
    auto metric = [&](const char* name, const char* type, const char* help, double v) {
      s += "# HELP ";
      s += name;
      s += " ";
      s += help;
      s += "\n# TYPE ";
      s += name;
      s += " ";
      s += type;
      s += "\n";
      s += name;
      s += label;
      char b[48];
      std::snprintf(b, sizeof(b), " %.17g\n", v);
      s += b;
    };
    metric("vllm:num_requests_running", "gauge", "Requests in decode.", st.running);
    metric("vllm:num_requests_waiting", "gauge", "Requests waiting to be scheduled.", st.waiting);
    if (st.kv_pool_tokens > 0) {  // the shared KV pool
      // vLLM's usage: the pages running requests hold; pages of parked prefix-cache sequences are cached-free
      metric("vllm:kv_cache_usage_perc", "gauge", "KV pool usage (1 = full); pages of parked prefix-cache sequences count as free.",
             memory::kv_usage_fraction(st.kv_pool_tokens, st.kv_used_tokens, st.kv_cached_free_tokens));
      metric("xenithium:kv_cache_parked_perc", "gauge", "Share of the KV pool that parked prefix-cache sequences hold (free for a request that needs pages).",
             memory::kv_parked_fraction(st.kv_pool_tokens, st.kv_used_tokens, st.kv_cached_free_tokens));
      metric("vllm:num_preemptions_total", "counter", "Requests preempted to free KV pages.", static_cast<double>(st.preemptions));
      metric("vllm:num_gpu_blocks", "gauge", "KV blocks (64 tokens) in the shared pool now; it changes with a runtime resize.", static_cast<double>(st.kv_pool_tokens / 64));
      metric("xenithium:kv_pool_tokens", "gauge", "Tokens of KV in the shared pool.", static_cast<double>(st.kv_pool_tokens));
      if (st.kv_committed_bytes > 0)
        metric("xenithium:kv_pool_committed_bytes", "gauge", "Physical device memory the KV pool holds per card (the tightest card).", static_cast<double>(st.kv_committed_bytes));
      metric("xenithium:kv_pool_grows_total", "counter", "Runtime resizes that grew the KV pool.", static_cast<double>(st.kv_resize_grows));
      metric("xenithium:kv_pool_shrinks_total", "counter", "Runtime resizes that shrank the KV pool.", static_cast<double>(st.kv_resize_shrinks));
      metric("xenithium:kv_resize_refusals_total", "counter", "Runtime resizes of the KV pool that were refused (held blocks, the cards' memory).", static_cast<double>(st.kv_resize_refusals));
      if (st.tower.present) {  // --vision-tower dynamic
        metric("xenithium:vision_tower_resident", "gauge", "1 while the vision tower is on the cards, 0 while it waits in host memory.", st.tower.place == "card" ? 1.0 : 0.0);
        metric("xenithium:vision_tower_host_encode", "gauge", "1 while images are encoded on the host CPU (policy host), 0 on the cards.", st.tower.encode == "host" ? 1.0 : 0.0);
        metric("xenithium:vision_tower_host_threads", "gauge", "Threads of the CPU encode.", static_cast<double>(st.tower.host_threads));
        metric("xenithium:vision_tower_host_weight_bytes", "gauge", "Host RAM the CPU encode's fp32 weights take now (0 until the first CPU encode, and after the policy leaves host).",
               static_cast<double>(st.tower.host_weight_bytes));
        metric("xenithium:vision_tower_bytes_per_card", "gauge", "What the vision tower takes on each card while it is there (weights and scratch).", static_cast<double>(st.tower.bytes_per_card));
        metric("xenithium:vision_tower_promotions_total", "counter", "Times the vision tower came up to the cards.", static_cast<double>(st.tower.promotions));
        metric("xenithium:vision_tower_demotions_total", "counter", "Times the vision tower went back to host memory.", static_cast<double>(st.tower.demotions));
        metric("xenithium:vision_tower_failed_promotions_total", "counter", "Promotions that found no room or failed to upload (the prompt waited and tried again).",
               static_cast<double>(st.tower.failed_promotions));
        metric("xenithium:vision_tower_upload_seconds", "gauge", "The last promotion's upload time (the KV shrink is in vision_tower_room_seconds).", st.tower.last_upload_ms / 1e3);
        metric("xenithium:vision_tower_room_seconds", "gauge", "The last promotion's time to get the room from the KV pool.", st.tower.last_room_ms / 1e3);
      }
      metric("xenithium:kv_used_tokens", "gauge", "Pool tokens in use: held by running requests and by parked prefix-cache sequences.", static_cast<double>(st.kv_used_tokens));
      metric("xenithium:kv_cached_free_tokens", "gauge", "Pool tokens that parked prefix-cache sequences hold (dropped first when a request needs pages).",
             static_cast<double>(st.kv_cached_free_tokens));
      {  // vllm:cache_config_info: an info gauge of the cache configuration (labels as vLLM's CacheConfig.metrics_info())
        const core::ModelInfo &mi = engine.model();
        memory::CacheConfigInfo ci;
        ci.block_size = 64;
        ci.gpu_memory_utilization = mi.gpu_memory_utilization;
        ci.cache_dtype = mi.cache_dtype;
        ci.num_gpu_blocks_override = mi.num_gpu_blocks_override >= 0 ? (mi.num_gpu_blocks_override + 63) / 64 : -1;
        ci.enable_prefix_caching = mi.enable_prefix_caching;
        ci.num_gpu_blocks = st.kv_pool_tokens / 64;
        ci.kv_cache_size_tokens = st.kv_pool_tokens;
        ci.kv_cache_max_concurrency = mi.max_model_len > 0 ? static_cast<double>(st.kv_pool_tokens) / mi.max_model_len : 0.0;
        s += memory::cache_config_info_metric(ci);
      }
    }
    if (!st.wire_timeouts.empty()) {
      const char* name = "xenithium:wire_timeouts_total";
      s += "# HELP ";
      s += name;
      s += " Waits between the cards that expired, by wire: the rows of that call were thrown away.\n# TYPE ";
      s += name;
      s += " counter\n";
      for (const core::WireTimeouts& w : st.wire_timeouts) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",wire=\"";
        s += w.wire;
        s += "\"} " + std::to_string(w.n) + "\n";
      }
      metric("xenithium:wire_recomputed_requests_total", "counter", "Requests computed again because a wait between the cards expired in a call of theirs.",
             static_cast<double>(st.wire_recomputed));
    }
    if (st.kv_host_tokens > 0) {  // conversations in host memory
      metric("xenithium:kv_host_tokens", "gauge", "Tokens of KV the host memory for conversations holds.", static_cast<double>(st.kv_host_tokens));
      metric("xenithium:kv_host_used_tokens", "gauge", "Tokens of conversations in host memory.", static_cast<double>(st.kv_host_used_tokens));
      metric("xenithium:kv_host_moves_out_total", "counter", "Conversations moved to host memory.", static_cast<double>(st.kv_host_moves_out));
      metric("xenithium:kv_host_moves_in_total", "counter", "Requests continued from a conversation in host memory.", static_cast<double>(st.kv_host_moves_in));
      metric("xenithium:kv_host_drops_total", "counter", "Conversations dropped from host memory for newer ones.", static_cast<double>(st.kv_host_drops));
      metric("xenithium:preemptions_paused_total", "counter", "Preempted requests whose KV waited in host memory instead of being recomputed.",
             static_cast<double>(st.preemptions_paused));
    }
    // the prefix cache (tokens: the prompts looked up, the prompt tokens continued from cached states)
    metric("vllm:prefix_cache_queries_total", "counter", "Prompt tokens of the requests looked up in the prefix cache.", static_cast<double>(st.prefix_queries));
    metric("vllm:prefix_cache_hits_total", "counter", "Prompt tokens continued from the prefix cache instead of prefilled.", static_cast<double>(st.prefix_hits));
    metric("xenithium:prefix_cache_snapshots", "gauge", "Sequence-state snapshots the prefix cache holds.", static_cast<double>(st.prefix_snapshots));
    metric("xenithium:prefix_cache_live_total", "counter", "Requests continued from a parked slot's live state.", static_cast<double>(st.prefix_live));
    metric("xenithium:prefix_cache_restores_total", "counter", "Requests continued from a snapshot on its own slot.", static_cast<double>(st.prefix_restores));
    metric("xenithium:prefix_cache_forks_total", "counter", "Requests continued from a snapshot with the KV copied to another slot.", static_cast<double>(st.prefix_forks));
    metric("xenithium:prefix_cache_disk_restores_total", "counter", "Requests continued from a disk checkpoint.", static_cast<double>(st.prefix_disk_restores));
    metric("xenithium:prefix_cache_holds_total", "counter", "Requests that waited for a running request to prefill their common prefix.", static_cast<double>(st.prefix_holds));
    metric("xenithium:kv_lend_park_drops_total", "counter", "Parked sequences dropped by the KV-lending park timeout (their pages lent to experts again).",
           static_cast<double>(st.lend_park_drops));
    metric("xenithium:kv_lend_pressure_drops_total", "counter", "Parked sequences dropped so a reservation keeps the lent experts.",
           static_cast<double>(st.lend_pressure_drops));
    metric("xenithium:kv_state_retries_total", "counter", "Requests whose slot state was out of step (a prefill call past the slot's KV for a prompt that fits): run again from token 0.",
           static_cast<double>(st.kv_state_retries));
    metric("xenithium:kv_capacity_errors_total", "counter", "Requests a prefill call refused because their position + rows passed the slot's KV (failed alone with a 400).",
           static_cast<double>(st.kv_capacity_errors));
    append_vllm_parity_metrics(s, st, label);  // vllm:prompt_tokens_by_source_total, vllm:num_requests_waiting_by_reason, the request histograms, vllm:request_success_total, inter-token latency, iteration tokens
    append_kv_offload_metrics(s, st, label);  // vllm:external_prefix_cache_*, and with the tier on vllm:kv_offload_* / vllm:kv_offload_tiering_*
    append_expert_exchange_metrics(s, st, label);  // xenithium:expert_exchange_*, xenithium:experts_* with the exchange on
    append_graph_cache_metrics(s, st, label);  // xenithium:graph_{recorded,evicted,rerecorded}_total{kind}, xenithium:graphs_resident{kind}: always, zeros included
    append_expert_store_metrics(s, st, label);  // xenithium:expert_store_*{dir}: glm53, deepseek41 (the cold experts' drives)
    append_expert_plan_metrics(s, st, label);  // xenithium:expert_* (the measured load and the hot set's hit ratio) whenever the load is measured
    if (st.ple_cache.on) {
      metric("xenithium:ple_cache_hits_total", "counter", "N-gram table rows the row cache held when a step asked for them.", static_cast<double>(st.ple_cache.hits));
      metric("xenithium:ple_cache_misses_total", "counter", "N-gram table rows the row cache did not hold (read from the drive).", static_cast<double>(st.ple_cache.misses));
      metric("xenithium:ple_cache_evictions_total", "counter", "N-gram table rows pushed out of the row cache for others.", static_cast<double>(st.ple_cache.evictions));
      metric("xenithium:ple_cache_bytes", "gauge", "Host RAM the row cache's rows hold now.", static_cast<double>(st.ple_cache.bytes));
      metric("xenithium:ple_cache_capacity_bytes", "gauge", "The row cache's cap (--ple-cache-gib).", static_cast<double>(st.ple_cache.capacity_bytes));
    }
    metric("xenithium:thinking_cuts_total", "counter", "Reasoning blocks closed early by the thinking budget.", static_cast<double>(st.thinking_cuts));
    if (exporter) {  // --otlp-traces-endpoint: the span exporter's counters
      const otel::ExporterStats os = exporter->stats();
      metric("xenithium:otel_spans_exported_total", "counter", "Request spans a collector accepted.", static_cast<double>(os.exported));
      metric("xenithium:otel_spans_dropped_total", "counter", "Request spans dropped because the exporter's queue was full.", static_cast<double>(os.dropped));
      metric("xenithium:otel_spans_failed_total", "counter", "Request spans lost with an export the collector refused or never answered.", static_cast<double>(os.failed));
      metric("xenithium:otel_spans_unsampled_total", "counter", "Request spans not exported because the request's traceparent said not sampled.",
             static_cast<double>(otel_unsampled.load(std::memory_order_relaxed)));
    }
    metric("vllm:prompt_tokens_total", "counter", "Prefill tokens processed.", static_cast<double>(st.prompt_tokens));
    metric("vllm:generation_tokens_total", "counter", "Tokens generated.", static_cast<double>(st.generation_tokens));
    metric("vllm:spec_decode_num_drafts_total", "counter", "Speculative steps, one per request.",
           static_cast<double>(st.spec_drafts));
    metric("vllm:spec_decode_num_accepted_tokens_total", "counter", "Accepted draft tokens.",
           static_cast<double>(st.spec_accepted_tokens));
    metric("vllm:spec_decode_num_draft_tokens_total", "counter", "Proposed draft tokens.",
           static_cast<double>(st.spec_draft_tokens));
    metric("xenithium:lookup_steps_total", "counter", "Speculative steps drafted by lookup (XEN_LOOKUP), one per request.",
           static_cast<double>(st.lookup_steps));
    metric("xenithium:lookup_accepted_tokens_total", "counter", "Accepted lookup draft tokens.",
           static_cast<double>(st.lookup_accepted_tokens));
    metric("xenithium:lookup_image_stops_total", "counter", "Lookup proposals that stopped before a prompt's image.",
           static_cast<double>(st.lookup_image_stops));
    metric("xenithium:drafts_out_of_vocab_total", "counter", "Drafts outside the vocabulary dropped before a step (a drafter's bug; logged).",
           static_cast<double>(st.drafts_out_of_vocab));
    metric("xenithium:jump_forward_steps_total", "counter", "Steps whose drafts were a grammar's forced tokens.", static_cast<double>(st.jf_steps));
    metric("xenithium:jump_forward_accepted_tokens_total", "counter", "Accepted forced (jump-forward) draft tokens.",
           static_cast<double>(st.jf_accepted_tokens));
    metric("xenithium:grammar_rejected_draft_steps_total", "counter", "Steps with a draft the request's grammar rules out.",
           static_cast<double>(st.grammar_rejected_steps));
    metric("xenithium:grammar_rejected_drafts_total", "counter", "Drafts a grammar rules out: from the first to the end of its chain (a tree: the nodes dropped).",
           static_cast<double>(st.grammar_rejected_drafts));
    metric("xenithium:grammar_picked_drafts_total", "counter", "Ruled-out drafts replaced by the drafter's best candidate the grammar allows.",
           static_cast<double>(st.grammar_picked_drafts));
    metric("xenithium:grammar_trimmed_drafts_total", "counter", "Draft rows not verified because the grammar rules them out.",
           static_cast<double>(st.grammar_trimmed_drafts));
    {  // per draft position, every one up to the configured depth (zeros where no draft reached it); [i] / drafted[i] is position i's acceptance
      const char* name = "vllm:spec_decode_num_accepted_tokens_per_pos_total";
      s += "# HELP ";
      s += name;
      s += " Accepted draft tokens by draft position.\n# TYPE ";
      s += name;
      s += " counter\n";
      append_spec_position_samples(s, name, label, st, st.spec_accepted_at);
      const char* drafted = "xenithium:spec_decode_num_drafted_tokens_per_pos_total";
      s += "# HELP ";
      s += drafted;
      s += " Draft tokens proposed by draft position (the steps whose draft reached it): a position's acceptance is accepted / drafted.\n# TYPE ";
      s += drafted;
      s += " counter\n";
      append_spec_position_samples(s, drafted, label, st, st.spec_drafted_at);
    }
    metric("xenithium:engine_steps_total", "counter", "Engine steps.", static_cast<double>(st.steps));
    {  // host RAM as /metrics: the engine's status line and the watchdog's warning already print it; a steady climb ends in the kernel's OOM kill (exit 137)
      const util::HostMem hm = util::host_mem();
      metric("process_resident_memory_bytes", "gauge", "Resident memory of the server process (host RAM; driver-pinned buffers are not in it).",
             static_cast<double>(util::self_rss()));
      if (hm.ok) {
        metric("xenithium:host_memory_available_bytes", "gauge", "Host RAM available (MemAvailable).", static_cast<double>(hm.available));
        metric("xenithium:host_memory_total_bytes", "gauge", "Host RAM (MemTotal).", static_cast<double>(hm.total));
      }
    }
    metric("xenithium:requests_finished_total", "counter", "Requests finished.",
           static_cast<double>(st.requests_finished));
    metric("xenithium:server_live_requests", "gauge", "Requests the server is tracking.",
           static_cast<double>(gens.size()));
    metric("xenithium:request_slots", "gauge", "Requests the engine runs at once (0 = unlimited).", st.slots);
    metric("xenithium:requests_rejected_total", "counter", "Requests refused with 429 because the queue was full.",
           static_cast<double>(rejected.load(std::memory_order_relaxed)));
    {  // every request's last event by reason (queue cancels and queue-deadline expiries included)
      const char* name = "xenithium:requests_ended_total";
      s += "# HELP ";
      s += name;
      s += " Requests that ended, by finish reason.\n# TYPE ";
      s += name;
      s += " counter\n";
      for (int i = 1; i < core::Stats::kFinishKinds; ++i) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",finished_reason=\"";
        s += core::finish_name(static_cast<core::Finish>(i));
        s += "\"}";
        char b[48];
        std::snprintf(b, sizeof(b), " %.17g\n", static_cast<double>(st.finished_by[i]));
        s += b;
      }
    }
    auto histogram = [&](const char* name, const char* help, const auto& h) {
      s += "# HELP ";
      s += name;
      s += " ";
      s += help;
      s += "\n# TYPE ";
      s += name;
      s += " histogram\n";
      uint64_t cum = 0;
      char b[96];
      for (int i = 0; i <= h.kBounds; ++i) {
        cum += h.bucket[i];
        s += name;
        s += "_bucket";
        s += label.substr(0, label.size() - 1);
        if (i < h.kBounds) std::snprintf(b, sizeof(b), ",le=\"%g\"} %llu\n", h.bounds[i],
                                         static_cast<unsigned long long>(cum));
        else std::snprintf(b, sizeof(b), ",le=\"+Inf\"} %llu\n", static_cast<unsigned long long>(cum));
        s += b;
      }
      s += name;
      s += "_sum";
      s += label;
      std::snprintf(b, sizeof(b), " %.17g\n", h.sum);
      s += b;
      s += name;
      s += "_count";
      s += label;
      std::snprintf(b, sizeof(b), " %llu\n", static_cast<unsigned long long>(h.count));
      s += b;
    };
    histogram("vllm:request_queue_time_seconds", "Time a request waited for a slot.", st.queue_time);
    histogram("vllm:request_prefill_time_seconds", "Time from admission to the first token.", st.prefill_time);
    histogram("vllm:time_to_first_token_seconds", "Time from submission to the first token.", st.ttft);
    histogram("vllm:e2e_request_latency_seconds", "Time from submission to the last event.", st.e2e);
    histogram("xenithium:request_prepare_seconds", "Time per request to prepare it: JSON parse, checks, chat template, tokenizer, grammar (on a prepare thread since round 25).", prepare_hist);
    // a counter split by one label: one line per (label value, value) pair
    auto labelled = [&](const char* name, const char* help, const char* key, std::initializer_list<std::pair<const char*, double>> values) {
      s += "# HELP ";
      s += name;
      s += " ";
      s += help;
      s += "\n# TYPE ";
      s += name;
      s += " counter\n";
      for (const auto& [value_name, v] : values) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",";
        s += key;
        s += "=\"";
        s += value_name;
        s += "\"}";
        char b[48];
        std::snprintf(b, sizeof(b), " %.17g\n", v);
        s += b;
      }
    };
    {  // the step thread's wall time by phase (they add up to its running time)
      const core::LoopSeconds& l = st.loop_s;
      labelled("xenithium:loop_seconds_total",
               "Step-thread wall time by phase: prefill calls, prefix-cache snapshots copied back (restore), decode steps and the loop's own work, "
               "waiting for requests (idle).",
               "phase", {{"prefill", l.prefill_s}, {"restore", l.restore_s}, {"decode", l.decode_s}, {"idle", l.idle_s}});
    }
    histogram("xenithium:step_seconds", "Wall time of each decode step (a speculative verify with its accept, or a plain step).", st.decode_step);
    histogram("xenithium:drafter_step_seconds", "Wall time of one drafter step (the drafted pass), per engine step that drafted.", st.drafter_step);
    if (cfg.cjk_mask) {  // the Han mask: requests masked, requests it was off for by the rule that said so, the ids it denies
      metric("xenithium:cjk_mask_requests_total", "counter", "Requests whose target picks are Han-masked (XEN_CJK_MASK).", static_cast<double>(cjk_on.load()));
      const char* name = "xenithium:cjk_mask_off_total";
      s += "# HELP ";
      s += name;
      s += " Requests the Han mask was off for, by the rule that said so (explicit, default-off, auto-latest-user-han, auto-asked-chinese, auto-prompt-han, auto-latest-user-kana, auto-asked-japanese, auto-format-han).\n# TYPE ";
      s += name;
      s += " counter\n";
      for (size_t k = 0; k < std::size(kCjkRules); ++k) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",rule=\"";
        s += kCjkRules[k];
        s += "\"}";
        char b[48];
        std::snprintf(b, sizeof(b), " %llu\n", static_cast<unsigned long long>(cjk_off[k].load()));
        s += b;
      }
      if (cfg.cjk_mask_denied_ids > 0) metric("xenithium:cjk_mask_denied_ids", "gauge", "Vocabulary ids the Han mask denies.", static_cast<double>(cfg.cjk_mask_denied_ids));
    }
    metric("xenithium:prompt_tokens_computed_total", "counter", "Prompt tokens the model prefilled (prefix-cache hits not; a recompute after a preemption again).",
           static_cast<double>(st.prompt_tokens_computed));
    if (const auto vs = cfg.media ? cfg.media->stats() : std::nullopt) vision_metrics(*vs, metric, labelled);
    if (cfg.decode_floor)  // a gauge only when known: a scraper reads an absent series as no floor, never as 0 s
      metric("xenithium:decode_floor_seconds", "gauge", "The lightest decode step's reads on one card over the card's read bandwidth: no decode step is faster.",
             std::chrono::duration<double>(std::chrono::duration<double, std::milli>(cfg.decode_floor->ms)).count());
    return s;
  }

  // ------------------------------------------------------------------ generation

  // Activation steering (a server with --steering): on unless the request says `"steering": false`; a string names one of
  // the bundle's profiles. The prompt's own end says whether the reply starts inside a thinking block.
  bool read_steering(const Value& r, const std::vector<int32_t>& prompt, bool chat, core::SteerParams& out, ApiError& err) const {
    const auto& model = engine.model();
    const Value* v = r.get("steering");
    if (v && v->is_null()) v = nullptr;
    if (v && !v->is_bool() && !v->is_string()) return err = {400, "steering must be a boolean or a profile's name", "BadRequestError", "steering"}, false;
    if (!model.steering) {
      if (v && (v->is_string() || v->b)) return err = {400, "this server has no steering bundle (--steering)", "BadRequestError", "steering"}, false;
      return true;
    }
    out.on = !v || v->is_string() || v->b;
    if (v && v->is_string()) {
      // the bundle's profile names are lower case (model/ocast reads them so): a request's name matches in any case
      const auto same_name = [&](const std::string& n) {
        const auto folded = [](char c) { return std::tolower(static_cast<unsigned char>(c)); };
        return std::ranges::equal(n, v->str, {}, folded, folded);
      };
      const auto& names = *model.steering;
      if (std::ranges::none_of(names, same_name)) {
        std::string have;
        for (const auto& n : names) have += (have.empty() ? "" : ", ") + n;
        return err = {400, "no steering profile \"" + v->str + "\" (the bundle's: " + have + ")", "BadRequestError", "steering"}, false;
      }
      out.profile = v->str;
    }
    const Value* kw = r.get_object("chat_template_kwargs");
    const Value* effort = r.get("reasoning_effort");
    if ((!effort || !effort->is_string()) && kw) effort = kw->get("reasoning_effort");
    if (effort && effort->is_string() && effort->str != "auto") out.effort = effort->str;
    const auto known = [](int32_t token) { return token >= 0 ? std::optional<int32_t>(token) : std::nullopt; };
    out.think_open = known(think_begin);
    out.think_close = known(think_end);
    for (size_t i = prompt.size(); i-- > 0;) {
      if (prompt[i] == think_end || (chat && prompt[i] == im_start)) break;
      if (prompt[i] == think_begin) {
        out.in_think = true;
        break;
      }
    }
    return true;
  }

  bool parse_sampling(const Value& r, bool chat, size_t prompt_len, core::SamplingParams& sp,
                      std::vector<std::string>& stops, ApiError& err) {
    const auto& model = engine.model();
    sp = sampling_defaults();
    double d;
    d = sp.temperature;
    if (!read_number(r, "temperature", d, err)) return false;
    if (d < 0) return err = {400, "temperature must be non-negative", "BadRequestError", "temperature"}, false;
    sp.temperature = static_cast<float>(d);
    d = sp.top_p;
    if (!read_number(r, "top_p", d, err)) return false;
    if (!(d > 0 && d <= 1)) return err = {400, "top_p must be in (0, 1]", "BadRequestError", "top_p"}, false;
    sp.top_p = static_cast<float>(d);
    d = sp.min_p;
    if (!read_number(r, "min_p", d, err)) return false;
    if (d < 0 || d > 1) return err = {400, "min_p must be in [0, 1]", "BadRequestError", "min_p"}, false;
    sp.min_p = static_cast<float>(d);
    d = sp.repetition_penalty;
    if (!read_number(r, "repetition_penalty", d, err)) return false;
    if (d <= 0) return err = {400, "repetition_penalty must be positive", "BadRequestError", "repetition_penalty"}, false;
    sp.repetition_penalty = static_cast<float>(d);
    d = sp.presence_penalty;
    if (!read_number(r, "presence_penalty", d, err)) return false;
    sp.presence_penalty = static_cast<float>(d);
    d = sp.frequency_penalty;
    if (!read_number(r, "frequency_penalty", d, err)) return false;
    sp.frequency_penalty = static_cast<float>(d);

    long long iv = 0;
    bool present = false;
    if (!read_int(r, "top_k", iv, present, err)) return false;
    if (present) {
      if (iv < -1) return err = {400, "top_k must be -1 (off) or positive", "BadRequestError", "top_k"}, false;
      sp.top_k = iv <= 0 ? 0 : static_cast<int32_t>(std::min<long long>(iv, 1 << 30));
    }
    if (!read_int(r, "seed", iv, present, err)) return false;
    if (present) {
      sp.has_seed = true;
      sp.seed = static_cast<uint64_t>(iv);
    }
    if (!read_bool(r, "ignore_eos", sp.ignore_eos, err)) return false;
    if (!read_logit_bias(r, tok.vocab_size(), sp.logit_bias, err)) return false;

    // max_tokens: chat may say max_completion_tokens; unset in chat = the rest of the context.
    const long long room = static_cast<long long>(model.max_model_len) - static_cast<long long>(prompt_len);
    long long mt = chat ? room : 16;
    bool have = false;
    if (chat) {
      if (!read_int(r, "max_completion_tokens", iv, present, err)) return false;
      if (present) mt = iv, have = true;
    }
    if (!have) {
      if (!read_int(r, "max_tokens", iv, present, err)) return false;
      if (present) mt = iv, have = true;
    }
    // Only a cap the client sent can be "< 1": an unset one defaults to the room left, which is < 1 exactly when the
    // prompt does not fit, and that is the context error below, not a max_tokens one.
    if (have && mt < 1) return err = {400, "max_tokens must be at least 1", "BadRequestError", "max_tokens"}, false;
    if (static_cast<long long>(prompt_len) >= model.max_model_len || mt > room) {
      mt = std::max(mt, 0LL);  // an unset cap defaults to a negative room here; do not report a negative request
      err = {400,
             "This model's maximum context length is " + std::to_string(model.max_model_len) +
                 " tokens. However, you requested " + std::to_string(mt) + " output tokens and your prompt contains " +
                 std::to_string(prompt_len) + " input tokens, for a total of " +
                 std::to_string(mt + static_cast<long long>(prompt_len)) + " tokens.",
             "BadRequestError", "max_tokens"};
      return false;
    }
    sp.max_tokens = static_cast<int32_t>(mt);

    if (const Value* st = r.get("stop"); st && !st->is_null()) {
      if (st->is_string()) {
        stops.push_back(st->str);
      } else if (st->is_array()) {
        for (const Value& s : st->arr) {
          if (!s.is_string()) return err = {400, "stop must be a string or a list of strings", "BadRequestError", "stop"}, false;
          stops.push_back(s.str);
        }
      } else {
        return err = {400, "stop must be a string or a list of strings", "BadRequestError", "stop"}, false;
      }
    }
    if (const Value* st = r.get("stop_token_ids"); st && !st->is_null()) {
      if (!st->is_array()) return err = {400, "stop_token_ids must be a list of integers", "BadRequestError", "stop_token_ids"}, false;
      for (const Value& t : st->arr) {
        if (!t.is_int()) return err = {400, "stop_token_ids must be a list of integers", "BadRequestError", "stop_token_ids"}, false;
        sp.stop_token_ids.push_back(static_cast<int32_t>(t.num));
      }
    }
    // logprobs: completions take a count of top alternatives, chat a bool + top_logprobs.
    if (chat) {
      bool lp = false;
      if (!read_bool(r, "logprobs", lp, err)) return false;
      long long tl = 0;
      bool have_tl = false;
      if (!read_int(r, "top_logprobs", tl, have_tl, err)) return false;
      if (have_tl && (tl < 0 || tl > 20))
        return err = {400, "top_logprobs must be in [0, 20]", "BadRequestError", "top_logprobs"}, false;
      if (have_tl && tl > 0 && !lp)
        return err = {400, "top_logprobs needs logprobs: true", "BadRequestError", "top_logprobs"}, false;
      if (lp) sp.logprobs = have_tl ? static_cast<int32_t>(tl) : 0;
    } else if (const Value* v = r.get("logprobs"); v && !v->is_null()) {
      if (!v->is_int() || v->num < 0 || v->num > 20)
        return err = {400, "logprobs must be an integer in [0, 20]", "BadRequestError", "logprobs"}, false;
      sp.logprobs = static_cast<int32_t>(v->num);
    }
    if (!read_int(r, "prompt_logprobs", iv, present, err)) return false;
    if (present) {
      if (iv < 0 || iv > 20) return err = {400, "prompt_logprobs must be in [0, 20]", "BadRequestError", "prompt_logprobs"}, false;
      sp.prompt_logprobs = static_cast<int32_t>(iv);
    }
    return true;
  }

  // Field checks shared by both endpoints (and the features that are deliberately not
  // implemented, rejected instead of silently ignored).
  bool check_request(const Value& r, bool chat, int& n, ApiError& err) {
    long long lv = 1;
    bool present;
    if (!read_int(r, "n", lv, present, err)) return false;
    if (lv < 1 || static_cast<size_t>(lv) > kMaxChoices)
      return err = {400, "n must be in [1, " + std::to_string(kMaxChoices) + "]", "BadRequestError", "n"}, false;
    n = static_cast<int>(lv);
    if (const Value* v = r.get("best_of"); v && !v->is_null()) {
      long long bo = 1;
      if (!read_int(r, "best_of", bo, present, err)) return false;
      if (present && bo != lv) return err = {400, "best_of must equal n (no beam search)", "BadRequestError", "best_of"}, false;
    }
    if (const Value* v = r.get("echo"); chat && v && v->is_bool() && v->b)
      return err = {400, "echo is a /v1/completions option", "BadRequestError", "echo"}, false;
    if (chat) {
      if (const Value* v = r.get("continue_final_message"); v && v->is_bool() && v->b)
        return err = {400, "continue_final_message is not supported", "BadRequestError", "continue_final_message"}, false;
    }
    return true;
  }

  // The launch's thinking default (Config::thinking) as the enable_thinking of a chat request that chose neither
  // enable_thinking nor reasoning_effort (each absent or null); nullptr = the request's own choice stands. Applied only
  // then, so it never meets an effort it would conflict with (Qwen4 refuses enable_thinking false with effort high).
  const Value* thinking_default(const Value* enable_thinking, const Value* reasoning_effort) const {
    static const Value kOn = Value::boolean(true), kOff = Value::boolean(false);
    const auto unset = [](const Value* v) { return !v || v->is_null(); };
    if (!cfg.thinking || !unset(enable_thinking) || !unset(reasoning_effort)) return nullptr;
    return *cfg.thinking ? &kOn : &kOff;
  }

  // One line per tool type a Responses request had left out of its prompt, the first time the type is seen: a client
  // sends the same tools with every request. The types are the client's text: escaped, cut, and only so many kept.
  void log_left_out_tools(const std::vector<std::string>& types) {
    constexpr size_t kMaxTypes = 32, kMaxTypeBytes = 64;
    std::lock_guard<std::mutex> lk(left_out_mu);
    for (const std::string& type : types) {
      if (left_out_seen.size() >= kMaxTypes) return;
      const std::string cut = type.substr(0, kMaxTypeBytes);
      if (!left_out_seen.insert(cut).second) continue;
      std::fprintf(stderr, "server: /v1/responses: tools of type %s are left out of the prompt, only function, custom and namespace tools are offered (logged once per type)\n",
                   json::dump(Value::string(cut)).c_str());
    }
  }

  // The request's own `xen_speculative` (top level, or inside vllm_xargs; a boolean, else 400 with param xen_speculative): false =
  // the request is not drafted for, whatever the drafter's runtime state. Xenithium's field: vLLM has no per-request speculative
  // setting. Checked on every generation request; an engine without a drafter ignores it.
  bool spec_resolve(const Value& r, core::SamplingParams& sp, ApiError& err) {
    const Value* v = compat::field_at(r, "xen_speculative");
    if (!v) v = compat::field_at(r, "vllm_xargs.xen_speculative");
    if (!v) return true;
    if (!v->is_bool()) return err = {400, "xen_speculative must be a boolean (true/false)", "BadRequestError", "xen_speculative"}, false;
    sp.speculative = v->b;
    return true;
  }

  // The request's Han mask (Config::cjk_mask): its own `cjk_mask` (top level, or in vllm_xargs as the vLLM line takes it; a bool,
  // 0 / 1 or a word: else 400 with param cjk_mask) wins; else the launch default; else, in auto, the user's latest turn (a chat)
  // or the prompt's text (no turns). formats: what the answer is constrained to (one that holds Han could not be written under the mask).
  // With the mask off at the launch the field is checked and nothing more.
  bool cjk_resolve(const Value& r, bool chat, const std::string& prompt_text, std::initializer_list<std::string_view> formats, core::SamplingParams& sp, ApiError& err) {
    const Value* v = nullptr;
    if (const Value* xa = r.get_object("vllm_xargs"))
      if (const Value* x = xa->get("cjk_mask"); x && !x->is_null()) v = x;
    if (!v)
      if (const Value* x = r.get("cjk_mask"); x && !x->is_null()) v = x;
    std::optional<bool> flag;
    if (v) {
      bool b = false;
      if (!text::han::parse_flag(*v, b))
        return err = {400, "cjk_mask must be a boolean (true/false, 1/0, on/off)", "BadRequestError", "cjk_mask"}, false;
      flag = b;
    }
    if (!cfg.cjk_mask) return true;
    text::han::Decision d = chat ? text::han::decide_chat(cjk_default(), flag, r.get("messages"))
                                 : text::han::decide_prompt(cjk_default(), flag, text::has_han(prompt_text));
    if (d.mask && (std::ranges::any_of(formats, text::has_han) || text::han::format_has_han(r))) {
      if (flag) return err = {400, "cjk_mask: true, but the output format or a tool holds Chinese characters", "BadRequestError", "cjk_mask"}, false;
      d = {false, "auto-format-han"};
    }
    sp.deny_tokens = d.mask;
    if (d.mask) {
      cjk_on.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    size_t k = 0;
    while (k + 1 < std::size(kCjkRules) && std::string_view(kCjkRules[k]) != d.rule) ++k;
    cjk_off[k].fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(cjk_log_mu);  // never the text: the rule and the kind of request
    const auto now = std::chrono::steady_clock::now();
    if (now - cjk_window >= std::chrono::seconds(10)) {
      if (cjk_suppressed) std::fprintf(stderr, "server: CJK-MASK off, not listed in the last window: %llu\n", static_cast<unsigned long long>(cjk_suppressed));
      cjk_window = now, cjk_logged = 0, cjk_suppressed = 0;
    }
    if (cjk_logged < 5) {
      ++cjk_logged;
      std::fprintf(stderr, "server: CJK-MASK off for a %s request: rule=%s\n", chat ? "chat" : "completion", d.rule);
    } else {
      ++cjk_suppressed;
    }
    return true;
  }

  // Everything about a request that needs neither the connection nor the loop's state: JSON parse,
  // checks, chat template, tokenizer, grammar. Runs on a prepare thread, or
  // inline with prepare_threads 0. A client grammar not compiled yet is deferred to its lane's worker.
  PrepareStep prepare(Prepared& p) {
    if (p.speech) return prepare_speech(p);
    p.prep_started = std::chrono::steady_clock::now();
    const bool chat = p.chat;
    auto send_error = [&p](const ApiError& e) { return p.refuse(e); };
    Value r;
    std::string perr;
    if (!json::parse(p.body, r, &perr) || !r.is_object())
      return send_error({400, perr.empty() ? "request body must be a JSON object" : "Invalid JSON: " + perr});
    p.body.clear();
    p.body.shrink_to_fit();
    if (p.responses) {  // the chat request the Responses request means
      Value chat_req;
      std::string rerr, rparam;
      std::vector<std::string> left_out;
      if (!responses::to_chat(r, chat_req, rerr, rparam, &left_out, &p.resp_tool_names)) return send_error({400, rerr, "BadRequestError", rparam});
      log_left_out_tools(left_out);
      p.resp_request = std::move(r);
      r = std::move(chat_req);
    }
    const char* anthropic_effort = nullptr;  // output_config.effort as a reasoning level
    if (p.anthropic) {  // the chat request the Messages request means
      anthropic_effort = messages::effort_level(r);
      Value chat_req;
      std::string rerr, rparam;
      if (!messages::to_chat(r, chat_req, rerr, rparam, chat_fmt && chat_fmt->system_turns_anywhere())) return send_error({400, rerr, "BadRequestError", rparam});
      r = std::move(chat_req);
    }

    const auto& model = engine.model();
    if (const std::string* m = r.get_string("model"); m && !m->empty() && !model_ok(*m))
      return send_error({404, "The model `" + *m + "` does not exist.", "NotFoundError", "model"});

    ApiError err;
    int& n = p.n;
    if (!check_request(r, chat, n, err)) return send_error(err);
    // vLLM names: one field in both of its spellings is refused (not a silent precedence)
    if (const auto dup = compat::duplicate_spelling(r))
      return send_error({400, std::string(dup->native) + " and " + std::string(dup->vllm) + " are the same request field: send one",
                         "BadRequestError", std::string(dup->native)});

    bool& stream = p.stream;
    bool& include_usage = p.include_usage;
    if (!read_bool(r, "stream", stream, err)) return send_error(err);
    if (const Value* so = r.get_object("stream_options")) {
      if (!read_bool(*so, "include_usage", include_usage, err)) return send_error(err);
    }
    if (!read_trace(r, p.trace, err)) return send_error(err);

    // Structured output: the grammar is compiled once per schema and shared between
    // requests; each choice gets its own walk through it.
    Value constraint_schema;
    bool constrained = false, raw_choice = false;
    XgRequest xg;
    std::string calls_only;       // tool_choice required in the chat format's own calls (the JSON when that has no grammar in time)
    std::string calls_or_answer;  // the client's format is the answer's; the reply may call tools instead (the grammar of that)
    if (!parse_response_format(r, constraint_schema, constrained, raw_choice, xg, err)) return send_error(err);

    auto& prompt = p.prompt;
    auto& prompt_text = p.prompt_text;
    bool& thinking = p.thinking;
    bool& tools_on = p.tools_on;
    bool& no_tool_parse = p.no_tool_parse;
    bool& parallel_calls = p.parallel_calls;
    int& forced = p.forced;  // tool_choice 1 = a named function, 2 = required: the answer is the call(s) as JSON
    std::string& forced_name = p.forced_name;
    Value& tools_val = p.tools_val;  // the parser keeps a pointer to the schemas: moved into the Gen
    if (chat) {
      if (!chat_fmt) return send_error({400, "this model has no chat format; use /v1/completions"});
      const Value* messages = r.get("messages");
      if (!messages) return send_error({400, "messages is required", "BadRequestError", "messages"});
      // request-level fields override chat_template_kwargs unless null / "auto"; a top-level
      // reasoning_effort also sets enable_thinking = (effort not "none", nor "off" on a format with that level) when the user did not
      // pass enable_thinking. The output parser sees the same merged kwargs.
      text::ChatOptions opt;
      const Value* kw = r.get_object("chat_template_kwargs");
      const Value* et = kw ? kw->get("enable_thinking") : nullptr;
      opt.reasoning_effort = kw ? kw->get("reasoning_effort") : nullptr;
      static const Value kTrue = Value::boolean(true), kFalse = Value::boolean(false);
      // Clients that do not know about chat_template_kwargs send the same switch at the top level
      // (enable_thinking) or as Anthropic-style thinking.type. Honour both when the kwargs did not
      // set it, so Muse's answer lands in content instead of the reasoning channel.
      if (!et || et->is_null()) {
        if (const Value* top = r.get("enable_thinking"); top && !top->is_null()) et = top;
        else if (const Value* thinking = r.get_object("thinking")) {
          if (const Value* type = thinking->get("type"); type && type->is_string()) {
            if (type->str == "disabled") et = &kFalse;
            else if (type->str == "enabled") et = &kTrue;
          }
        }
      }
      if (const Value* top = r.get("reasoning_effort"); top && !top->is_null() && !(top->is_string() && top->str == "auto")) {
        opt.reasoning_effort = top;
        const bool off = top->is_string() && (top->str == "none" || (top->str == "off" && chat_fmt->effort_off_disables_thinking()));
        if (!et) et = off ? &kFalse : &kTrue;
      }
      if (const Value* d = thinking_default(et, opt.reasoning_effort)) et = d;
      Value effort_word;  // the effort as a level this format has
      if (opt.reasoning_effort && opt.reasoning_effort->is_string())
        if (const std::string_view level = chat_fmt->effort_level(opt.reasoning_effort->str); !level.empty()) {
          effort_word = Value::string(level);
          opt.reasoning_effort = &effort_word;
        }
      // A Jinja chat template (Muse runs with XEN_CHAT_TEMPLATE=jinja) may reject the client's
      // reasoning_effort="none" even though thinking is off, so the request's effort is dropped before rendering
      // instead of failing the request. Muse's template states an effort in every prompt and takes a missing one as
      // xhigh, the most reasoning, which without a reasoning message makes answers long and repetitive: a request without
      // tools gets its lowest. With tools the default stays: at the lowest the model calls tools that nothing asks for.
      static const Value kLowEffort = Value::string("low");
      if (et && et->type == json::Type::boolean && !et->b) {
        const Value* given = r.get("tools");  // (an empty list was refused above)
        const bool has_tools = given && !given->is_null();
        opt.reasoning_effort = cfg.arch == "muse_glimmer" && !has_tools ? &kLowEffort : nullptr;
      }
      // A Messages effort sets the level of a format that has levels, only where thinking stays on: Claude Code sends one
      // with every request, and it must not turn on thinking that the request or the server left off.
      static const Value kLevels[] = {Value::string("low"), Value::string("high"), Value::string("xhigh")};
      if (anthropic_effort && !opt.reasoning_effort && chat_fmt->effort_levels() && chat_fmt->thinking_with_effort(et, nullptr))
        for (const Value& l : kLevels)
          if (l.str == anthropic_effort) opt.reasoning_effort = &l;
      opt.enable_thinking = text::flag_of(et);
      opt.preserve_thinking = text::flag_of(kw ? kw->get("preserve_thinking") : nullptr);
      opt.kwargs = kw;
      if (!read_bool(r, "add_generation_prompt", opt.add_generation_prompt, err)) return send_error(err);

      std::string choice_mode, choice_name;
      if (!parse_tool_choice(r, choice_mode, choice_name, err)) return send_error(err);
      const Value* tools = r.get("tools");
      Value filtered;
      if (tools && tools->is_array() && !tools->arr.empty()) {
        if (choice_mode == "none") {
          // the tools are rendered anyway and only the tool parser is skipped; a format that excludes the tools
          // on tool_choice "none" (Flint) renders none
          if (chat_fmt->exclude_tools_on_none()) tools = nullptr;
        } else if (choice_mode == "function") {
          bool found = false;
          filtered = Value::array();
          for (const Value& t : tools->arr) {
            const Value* f = t.get_object("function");
            const std::string* tn = f ? f->get_string("name") : nullptr;
            if (tn && *tn == choice_name) {
              filtered.push(t);
              found = true;
            }
          }
          if (!found)
            return send_error({400,
                               "Invalid value for 'tool_choice': function \"" + choice_name +
                                   "\" is not in the request's tools.",
                               "BadRequestError", "tool_choice"});
          tools = &filtered;
        }
      }
      // The image_url parts in the order the template prints them (messages, then parts), and the video_url
      // parts (their own placeholder token, their own order)
      std::vector<const std::string*> image_urls, video_urls;
      if (messages->is_array())
        for (const Value& msg : messages->arr) {
          const Value* content = msg.is_object() ? msg.get("content") : nullptr;
          if (!content || !content->is_array()) continue;
          for (const Value& part : content->arr) {
            if (!part.is_object()) continue;
            const std::string* type = part.get_string("type");
            const bool video = type ? *type == "video_url" : !part.get("image_url") && part.get("video_url");
            if (!video && (type ? *type != "image_url" && *type != "input_image" : !part.get("image_url"))) continue;
            const Value* iu = part.get(video ? "video_url" : "image_url");
            const std::string* url = iu && iu->is_string() ? &iu->str : iu && iu->is_object() ? iu->get_string("url") : nullptr;
            if (url) (video ? video_urls : image_urls).push_back(url);
          }
        }
      if ((!image_urls.empty() || !video_urls.empty()) && !cfg.media)
        return send_error({400, std::string(image_urls.empty() ? "video" : "image") +
                                    " input is off on this server: start it with --vision on (XEN_VISION=1) on a model with a vision tower",
                           "BadRequestError", "messages"});
      if ((!image_urls.empty() || !video_urls.empty()) && !p.media_lane)  // ran as text: it must not hold a text lane with media work
        return send_error({400, "write the image_url / video_url keys of media parts plainly, not with JSON escapes", "BadRequestError", "messages"});
      opt.images = cfg.media != nullptr;
      opt.muse_media = cfg.arch == "muse_glimmer";  // Muse parts carry only the pad token; wrappers are added below by id
      Value noted;  // the messages with the constraint told (constraint_note)
      {
        bool tell = cfg.constraint_in_prompt;
        if (!read_bool(r, "constraint_in_prompt", tell, err)) return send_error(err);
        if (tell)
          if (const std::string note = detail::constraint_note(constraint_schema, constrained, raw_choice, xg.on, static_cast<int>(xg.kind), xg.source); !note.empty()) {
            noted = detail::with_constraint_note(*messages, note);
            messages = &noted;
          }
      }
      std::vector<text::PromptSegment> segments;
      std::string terr;
      if (!chat_fmt->render_segments(*messages, tools, opt, segments, terr)) return send_error({400, terr});
      // Muse's bundled template leaves the recipient open even with thinking disabled: the model then writes a message to
      // itself first (its reasoning), hidden from the reply but still spending the request's tokens. A direct answer (no
      // tools, or tool_choice "none") gets its header before tokenization. With tools the model must pick the recipient, so its message to itself is there
      // already, empty, and it goes on with a tool, a commentary or the user.
      if (opt.muse_media && opt.enable_thinking == text::Flag::no && opt.add_generation_prompt && !segments.empty() &&
          segments.back().special && segments.back().text.ends_with("<|start|>assistant")) {
        const bool no_tools = choice_mode == "none" || !tools || tools->is_null() || (tools->is_array() && tools->arr.empty());
        segments.back().text += no_tools ? " to=user<|message|>" : " to=self<|message|><|eom|><|start|>assistant";
      }
      prompt.clear();
      std::string rendered;  // the whole prompt text (the placeholder-literal path below)
      bool data_segments = false;  // message data tokenized without special tokens (Qwen4): a quoted placeholder is text already
      for (const auto& seg : segments) {  // scaffolding with special tokens, message data as plain text (Qwen4)
        const auto ids = text::encode_segment(tok, seg);
        prompt.insert(prompt.end(), ids.begin(), ids.end());
        rendered += seg.text;
        data_segments |= !seg.special;
      }
      if (!image_urls.empty() || !video_urls.empty()) {  // each placeholder token -> the image's / the video frames' tokens
        util::FetchBudget fetch_budget = util::fetch_budget(cfg.fetch);  // all of this request's downloads together
        // Each image and video frame puts its tokens in the prompt. Once they pass the context no output fits, so the
        // request is refused before the next part is fetched and decoded: copies of one image share their image rows,
        // so only this bounds how many a body can carry.
        long long media_tokens = 0;
        const auto past_context = [&](long long more) {
          media_tokens += more;
          return static_cast<long long>(prompt.size()) + media_tokens >= model.max_model_len;
        };
        const auto context_refusal = [&](const std::string& part) {
          return send_error({400, part + ": the prompt with its images and video frames needs more than this model's maximum context length (" +
                                      std::to_string(model.max_model_len) + " tokens); send fewer or smaller images",
                             "BadRequestError", "messages"});
        };
        std::vector<server::MediaHook::Tokens> imgs;
        const auto client_left = [&](const std::string& part) {
          return send_error({400, part + ": not read, the client closed its connection", "BadRequestError", "messages"});
        };
        // One deadline for all of the request's media work (Config::media_work): checked before each part, and the
        // video tools stop at it.
        const auto media_deadline = std::chrono::steady_clock::now() + cfg.media_work;
        const auto out_of_time = [&](const std::string& part) {
          return send_error({400, part + ": not read, the request's images and videos took longer than the " + std::to_string(cfg.media_work.count()) +
                                      " s the server gives one request's media; send fewer or smaller ones",
                             "BadRequestError", "messages"});
        };
        for (size_t k = 0; k < image_urls.size(); ++k) {
          if (p.abandoned) return client_left("image " + std::to_string(k + 1));
          if (std::chrono::steady_clock::now() >= media_deadline) return out_of_time("image " + std::to_string(k + 1));
          std::string bytes, ierr;
          util::ImageHostMs host;
          const auto fetch_t0 = std::chrono::steady_clock::now();
          if (!util::load_media_url(*image_urls[k], cfg.fetch, fetch_budget, bytes, ierr)) return send_error({400, "image " + std::to_string(k + 1) + ": " + ierr, "BadRequestError", "messages"});
          const auto decode_t0 = std::chrono::steady_clock::now();
          util::Image im;
          if (!util::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), im, ierr))
            return send_error({400, "image " + std::to_string(k + 1) + ": " + ierr, "BadRequestError", "messages"});
          host.fetch_ms = std::chrono::duration<double, std::milli>(decode_t0 - fetch_t0).count();
          host.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decode_t0).count();
          server::MediaHook::Tokens t;
          int status = 400;
          if (!cfg.media->add_image(im, host, t, status, ierr))
            return send_error({status, "image " + std::to_string(k + 1) + ": " + ierr, status == 503 ? "ServiceUnavailableError" : "BadRequestError", "messages"});
          if (past_context(t.count)) return context_refusal("image " + std::to_string(k + 1));
          imgs.push_back(std::move(t));
        }
        // a video's expansion = per frame: its timestamp's tokens, <|vision_start|>, its ids, <|vision_end|>
        std::vector<std::vector<int32_t>> vids;
        for (size_t k = 0; k < video_urls.size(); ++k) {
          if (p.abandoned) return client_left("video " + std::to_string(k + 1));
          if (std::chrono::steady_clock::now() >= media_deadline) return out_of_time("video " + std::to_string(k + 1));
          std::string bytes, verr;
          if (!util::load_media_url(*video_urls[k], cfg.fetch, fetch_budget, bytes, verr)) return send_error({400, "video " + std::to_string(k + 1) + ": " + verr, "BadRequestError", "messages"});
          std::vector<server::MediaHook::Tokens> frames;
          std::vector<std::string> stamps;
          int status = 400;
          if (!cfg.media->add_video(bytes, media_deadline, frames, stamps, status, verr))
            return send_error({status, "video " + std::to_string(k + 1) + ": " + verr, status == 503 ? "ServiceUnavailableError" : "BadRequestError", "messages"});
          long long frame_tokens = 0;
          for (const server::MediaHook::Tokens& f : frames) frame_tokens += f.count;
          if (past_context(frame_tokens)) return context_refusal("video " + std::to_string(k + 1));
          std::vector<int32_t> ids;
          // Muse wraps the whole video once (200082 ... 200083) and separates its temporal patches with 200087;
          // every other arch keeps its per-frame <|vision_start|> ... <|vision_end|> expansion unchanged.
          const int32_t sep = cfg.media->frame_separator();
          if (sep >= 0) ids.push_back(cfg.media->video_vision_start());
          for (size_t f = 0; f < frames.size(); ++f) {
            if (f < stamps.size())
              for (int32_t t : tok.encode(stamps[f])) ids.push_back(t);
            if (sep < 0) ids.push_back(cfg.media->vision_start());
            for (int i = 0; i < frames[f].count; ++i) ids.push_back(static_cast<int32_t>(frames[f].base + i));
            if (sep < 0) ids.push_back(cfg.media->vision_end());
            else if (f + 1 < frames.size()) ids.push_back(sep);
            p.media.push_back(std::move(frames[f].lease));
          }
          if (sep >= 0) ids.push_back(cfg.media->video_vision_end());
          vids.push_back(std::move(ids));
        }
        const int32_t pad = cfg.media->image_token(), vpad = cfg.media->video_token();
        auto count_placeholders = [&] {
          std::pair<size_t, size_t> n{0, 0};  // image, video
          for (int32_t t : prompt) n.first += t == pad, n.second += vpad >= 0 && t == vpad;
          return n;
        };
        auto [found, vfound] = count_placeholders();
        // the text quotes a placeholder: read those as text. A segment-wise format (Qwen4) never parses special tokens in
        // message data, so its extra placeholders are the template's own and the request is refused as it stands.
        if ((found > imgs.size() || vfound > vids.size()) && !data_segments) {
          const int32_t placeholder_ids[] = {pad, vpad};
          if (auto as_text = encode_placeholder_literals_as_text({.format = *chat_fmt, .messages = *messages, .tools = tools, .options = opt},
                                                                 rendered, tok, placeholder_ids)) {
            prompt = std::move(*as_text);
            std::tie(found, vfound) = count_placeholders();
          }
        }
        if (found != imgs.size() || vfound != vids.size())
          return send_error({400, "the rendered prompt has " + std::to_string(found) + " image and " + std::to_string(vfound) + " video placeholders for " +
                                      std::to_string(imgs.size()) + " images and " + std::to_string(vids.size()) + " videos",
                             "BadRequestError", "messages"});
        std::vector<int32_t> expanded;
        size_t k = 0, j = 0;
        for (int32_t t : prompt) {
          if (t == pad) {
            if (!imgs[k].ids.empty()) {
              expanded.insert(expanded.end(), imgs[k].ids.begin(), imgs[k].ids.end());
            } else {
              // Muse's rendered part is pad-only; the arch's own image wrapper ids are inserted here numerically.
              if (opt.muse_media) expanded.push_back(cfg.media->vision_start());
              for (int i = 0; i < imgs[k].count; ++i) expanded.push_back(static_cast<int32_t>(imgs[k].base + i));
              if (opt.muse_media) expanded.push_back(cfg.media->vision_end());
            }
            p.media.push_back(std::move(imgs[k].lease));
            ++k;
          } else if (vpad >= 0 && t == vpad) {
            expanded.insert(expanded.end(), vids[j].begin(), vids[j].end());
            ++j;
          } else {
            expanded.push_back(t);
          }
        }
        prompt = std::move(expanded);
      }
      thinking = chat_fmt->thinking_of(et, kw, opt.reasoning_effort);
      tools_on = tools && tools->is_array() && !tools->arr.empty();
      no_tool_parse = tools_on && choice_mode == "none";
      if (tools_on) tools_val = *tools;
      if (!read_bool(r, "parallel_tool_calls", parallel_calls, err)) return send_error(err);
      // tool_choice named / required: the output is guided by the function's parameters schema (named)
      // or an array of {name, parameters} (required)
      if (tools_on && (choice_mode == "function" || choice_mode == "required")) {
        if (constrained)
          return send_error({400, "tool_choice \"" + choice_mode + "\" cannot be combined with response_format / guided decoding", "BadRequestError", "tool_choice"});
        const auto params_of = text::tool_arguments_schema;
        if (choice_mode == "function") {
          forced = 1;
          forced_name = choice_name;
          constraint_schema = params_of(tools->arr[0]);
        } else {
          forced = 2;
          constraint_schema = text::required_calls_schema(*tools, parallel_calls);
          // Muse told to write this JSON without thinking first often fills in the first tool with placeholders. After
          // thinking it does not, and the JSON holds every rule of the schemas (its own calls: MuseForm's)
          if (frame && !thinking && text::xgrammar_available())
            if (const Value tag = chat_fmt->calls_or_answer_grammar(*tools, parallel_calls, true, false); tag.is_object()) calls_only = json::dump(tag);
        }
        constrained = true;
        raw_choice = false;
      } else if (tools_on && (choice_mode.empty() || choice_mode == "auto") && text::xgrammar_available()) {
        // tool_choice auto (XEN_TOOL_GRAMMAR, or the request's tool_grammar): a call the model starts is well-formed
        // (syntax), or also one of the offered tools with its parameters' names and types (strict)
        // (ChatFormat::tool_call_grammar); text and reasoning stay free
        int level = cfg.tool_grammar;
        if (const Value *tg = r.get("tool_grammar"); tg && !tg->is_null()) {
          if (tg->is_bool()) level = tg->b ? 2 : 0;
          else if (tg->is_string() && (tg->str == "off" || tg->str == "syntax" || tg->str == "strict"))
            level = tg->str == "off" ? 0 : tg->str == "syntax" ? 1 : 2;
          else return send_error({400, "tool_grammar is \"off\", \"syntax\", \"strict\", true (strict) or false (off)", "BadRequestError", "tool_grammar"});
        }
        if (constrained || xg.on) {  // a client's own structural tag says itself where calls go
          if (frame && !(xg.on && xg.kind == text::XgrammarKind::structural_tag))
            if (const Value tag = chat_fmt->calls_or_answer_grammar(*tools, parallel_calls, level == 2, true); tag.is_object()) calls_or_answer = json::dump(tag);
        } else if (level > 0) {
          if (const Value tag = chat_fmt->tool_call_grammar(*tools, parallel_calls, level == 2); tag.is_object()) {
            xg.on = true;
            xg.kind = text::XgrammarKind::structural_tag;
            xg.source = json::dump(tag);
            xg.param = "tools";
            xg.server_chosen = true;
            xg.client_text = level == 2 || frame;  // the offered tools' schemas (Muse: their names); else one fixed text
            constrained = true;
          }
        }
      }
    } else {
      const Value* pv = r.get("prompt");
      if (pv && pv->is_array() && pv->arr.size() == 1 && pv->arr[0].is_string()) pv = &pv->arr[0];
      if (!pv) return send_error({400, "prompt is required", "BadRequestError", "prompt"});
      if (pv->is_string()) {
        prompt = tok.encode(pv->str);
        prompt_text = pv->str;
      } else if (pv->is_array() && !pv->arr.empty() && pv->arr[0].is_number()) {
        const int32_t vocab = tok.vocab_size();
        for (const Value& t : pv->arr) {
          if (!t.is_int() || t.num < 0 || t.num >= vocab)
            return send_error({400, "prompt token ids must be integers in [0, vocab)", "BadRequestError", "prompt"});
          prompt.push_back(static_cast<int32_t>(t.num));
        }
        for (int32_t t : prompt) tok.decode_piece(t, prompt_text, false);
      } else {
        return send_error({400, "prompt must be a string, one-element list of strings, or a list of token ids",
                              "BadRequestError", "prompt"});
      }
    }
    if (prompt.empty()) return send_error({400, "the prompt is empty", "BadRequestError", "prompt"});

    if (p.anthropic)  // Messages clients send their own model's output limit (Claude Code: 128000): cut to the room left
      if (const Value* mt = r.get("max_tokens"); mt && mt->is_int())
        if (const long long room = static_cast<long long>(model.max_model_len) - static_cast<long long>(prompt.size()); room > 0 && mt->num > room)
          r.set("max_tokens", Value::integer(room));

    core::SamplingParams& sp = p.sp;
    std::vector<std::string>& stops = p.stops;
    if (!parse_sampling(r, chat, prompt.size(), sp, stops, err)) return send_error(err);
    {  // vLLM's `thinking_token_budget`: checked on every generation request, acting only where the prompt ends inside a reasoning block
      std::string berr;
      if (!check_thinking_token_budget(r, berr)) return send_error({400, berr, "BadRequestError", "thinking_token_budget"});
    }
    // parse_sampling() starts from model.default_sampling, so the flags are set after it, never before
    sp.reasoning_open = chat && thinking;
    // the request's reasoning-token budget: its own thinking_token_budget, else the per-effort table, else (-2) the
    // engine's --thinking-budget
    if (chat && (cfg.thinking_table.on || (r.get("thinking_token_budget") && r.get("thinking_token_budget")->is_number())))
      sp.thinking_budget = thinking_budget_for(cfg.thinking_table, r, !thinking);
    {
      const std::string schema = cfg.cjk_mask && constrained && !xg.on ? json::dump(constraint_schema) : std::string();
      if (!cjk_resolve(r, chat, prompt_text, {schema, xg.source, calls_only, calls_or_answer}, sp, err)) return send_error(err);
    }
    if (!spec_resolve(r, sp, err)) return send_error(err);
    // the prefix cache's mark of a chat request = where its last message header (the generation
    // prompt, "<|im_start|>assistant\n...") starts: the conversation's next turn renders everything before it the same
    // way and differs from there (the reply, rendered back without its reasoning, or other text)
    if (chat && im_start >= 0)
      for (size_t i = prompt.size(); i-- > 0;)
        if (prompt[i] == im_start) {
          sp.prefix_mark = static_cast<int32_t>(i);
          break;
        }
    if (!read_steering(r, prompt, chat, sp.steer, err)) return send_error(err);
    sp.steer.tools = tools_on;
    // the prefix cache's head mark = where the leading system turns end: the first message header that is not a system
    // turn. Qwen4 renders the reasoning-effort line and the tools as a system turn of their own and the request's system
    // message as a second one; new conversations with the same system prompt and tools render the same tokens up to here.
    if (chat && im_start >= 0 && prompt.size() > 2 && prompt[0] == im_start) {
      auto role_at = [&](size_t h) {  // the role after a header (a tokenizer may split it into several pieces)
        std::string role;
        for (size_t k = h + 1; k < prompt.size() && k < h + 9 && role.size() < 6; ++k) tok.decode_piece(prompt[k], role, false);
        return role;
      };
      if (role_at(0).rfind("system", 0) == 0)
        for (size_t i = 1; i < prompt.size() && static_cast<int64_t>(i) < sp.prefix_mark; ++i)
          if (prompt[i] == im_start && role_at(i).rfind("system", 0) != 0) {
            sp.prefix_head = static_cast<int32_t>(i);
            break;
          }
    }
    bool& echo = p.echo;
    bool& token_ids = p.token_ids;
    if (!chat && !read_bool(r, "echo", echo, err)) return send_error(err);
    if (!read_bool(r, "return_tokens_as_token_ids", token_ids, err)) return send_error(err);
    const int explicit_prompt_lp = p.explicit_prompt_lp = sp.prompt_logprobs;
    if (explicit_prompt_lp >= 0 && stream)
      return send_error({400, "prompt_logprobs is not supported with stream: true", "BadRequestError", "prompt_logprobs"});
    if (echo && sp.logprobs >= 0) sp.prompt_logprobs = std::max(sp.prompt_logprobs, sp.logprobs);
    if (sp.prompt_logprobs >= 0 && !model.prompt_logprobs)
      return send_error({400, "prompt logprobs (prompt_logprobs, or echo with logprobs) are not supported by this engine yet",
                            "BadRequestError", "prompt_logprobs"});
    if (constrained)
      p.constraint_request = ConstraintRequest{.schema = std::move(constraint_schema),
                                               .raw_choice = raw_choice,
                                               .xg = std::move(xg),
                                               .calls_only = std::move(calls_only),
                                               .calls_or_answer = std::move(calls_or_answer)};
    const PrepareStep step = attach_constraint(p, grammar_workers ? SpecCache::Wait::defer : SpecCache::Wait::bounded);
    if (step == PrepareStep::ready) p.prep_s = p.seconds_preparing();
    return step;
  }

  // The request's structured output as a constraint on p.sp, its specs from the cache or compiled here. With Wait::defer
  // (prepare threads) a client grammar its lane must compile comes back deferred, p.grammar_lane set; that lane's worker
  // calls this again with Wait::bounded (or Wait::expired). Each call rebuilds p.sp's constraint from the start, so the
  // second call gives the constraint the first would have, its specs from the cache or compiled on the worker.
  PrepareStep attach_constraint(Prepared& p, SpecCache::Wait wait) {
    if (!p.constraint_request) return PrepareStep::ready;
    const auto& [constraint_schema, raw_choice, xg, calls_only, calls_or_answer] = *p.constraint_request;
    const bool chat = p.chat, thinking = p.thinking;
    const std::vector<int32_t>& prompt = p.prompt;
    int& forced = p.forced;
    core::SamplingParams& sp = p.sp;
    sp.constraint = nullptr;
    const auto deferred = [&p](const SpecCache::Result& c) {
      p.grammar_lane = c.deferred;
      return c.deferred.has_value();
    };
    // a thinking chat is constrained after its reasoning ends (</think>)
    const bool framed = frame && chat && prompt.size() >= frame_prompt.size() && std::equal(frame_prompt.rbegin(), frame_prompt.rend(), prompt.rbegin());
    const bool headers = xg.on && xg.server_chosen && frame;  // Muse's tool grammar: the whole reply, its message headers included
    const int32_t after = chat && thinking && !headers ? think_end : -1;
    auto refuse = [&](const SpecCache::Result& c, const std::string& param) {
      ApiError e{c.busy ? 503 : 400, "structured output: " + c.err, c.busy ? "ServiceUnavailableError" : "BadRequestError", param};
      if (c.busy) e.retry_after_s = 1;
      return p.refuse(e);
    };
    SpecCache::Result own;
    if (framed && !calls_only.empty()) own = constraint_xg(text::XgrammarKind::structural_tag, calls_only, -1, SpecCache::Lane::single, wait);
    if (deferred(own)) return PrepareStep::deferred;
    if (own.spec) {
      sp.constraint = own.spec;
      forced = 0;  // read as any reply's calls
    } else if (headers && !framed) {
      // a reply that goes on inside a message has no header to follow: unconstrained
    } else if (xg.on) {
      // the output parser also reads a call opened inside the reasoning: the tool grammar starts there once the model has
      // written <tool_call> and <function= itself (a <tool_call> alone may be a mention, and is never made into a call)
      text::StartWith with;
      if (xg.server_chosen && after >= 0) with = {tok.token_id("<tool_call>"), static_cast<int>(std::string_view("\n<function=").size())};
      const SpecCache::Result c = constraint_xg(xg.kind, xg.source, after, xg.client_text ? SpecCache::Lane::single : SpecCache::Lane::open, wait, with);
      if (deferred(c)) return PrepareStep::deferred;
      sp.constraint = c.spec;
      sp.constraint_optional = xg.server_chosen;
      // the tool-call grammar is the server's own choice, not the client's: a tool list it cannot compile runs the
      // request unconstrained (reported once) instead of failing it
      if (!sp.constraint && xg.server_chosen) {
        static std::once_flag told;
        std::call_once(told, [&] { std::fprintf(stderr, "server: tool-call grammar not compiled (%s); such requests run unconstrained\n", c.err.c_str()); });
      } else if (!sp.constraint) {
        return refuse(c, xg.param);
      }
    } else {
      const Value& s = raw_choice ? *constraint_schema.get("enum") : constraint_schema;
      // the native grammar takes a number of any size: a schema that limits one goes to xgrammar, when it is built in
      const bool limits = !raw_choice && text::xgrammar_available() && text::has_number_limits(s);
      SpecCache::Result c = constraint_for(s, raw_choice, after);
      const SpecCache::Result without = c;
      if (limits && c.spec) c = {.spec = nullptr, .err = "number limits"};
      // A schema the native grammar cannot express (pattern, if/then/else, ...): xgrammar, when it is built in.
      // Not one with a rule xgrammar would drop: a 400 instead of a reply that may break the client's schema. A forced
      // tool call goes on without the rule: the call is what the client asked for.
      const std::string dropped = !c.spec && !raw_choice && forced == 0 ? text::unenforced_schema_rule(s) : std::string();
      if (!dropped.empty()) {
        c.err = "the schema rule " + dropped + " cannot be enforced";
      } else if (!c.spec && !raw_choice && text::xgrammar_available()) {
        SpecCache::Result x = constraint_xg(text::XgrammarKind::json_schema, json::dump(s), after, without.spec ? SpecCache::Lane::limits : SpecCache::Lane::single, wait);
        if (deferred(x)) return PrepareStep::deferred;
        if (!x.spec) x.err = c.err + " (xgrammar: " + x.err + ")";
        c = std::move(x);
        // xgrammar only adds the number limits here: a forced call (what the client asked for), or a check that could not
        // judge the schema (the checker did not start, its answer was unreadable), goes on with the native grammar
        if (!c.spec && without.spec && (forced != 0 || c.undecided)) {
          static std::once_flag told;
          std::call_once(told, [&] { std::fprintf(stderr, "server: number limits not enforced (%s); said once\n", c.err.c_str()); });
          c = without;
        }
      }
      sp.constraint = c.spec;
      if (!sp.constraint) return refuse(c, raw_choice ? "guided_choice" : forced ? "tool_choice" : "response_format");
    }
    // no </think> to wait for: the format is the answer message's, after the reasoning message
    bool either = false;
    // the reply's end for the calls-or-answer grammar: an end token that does not also end a reasoning message
    const auto reply_end = frame ? std::ranges::find_if(cfg.eos_ids, [&](int32_t id) { return id != frame->end; }) : cfg.eos_ids.end();
    if (framed && !calls_or_answer.empty() && sp.constraint && reply_end != cfg.eos_ids.end()) {
      const SpecCache::Result c = constraint_xg(text::XgrammarKind::structural_tag, calls_or_answer, -1, SpecCache::Lane::single, wait);
      if (deferred(c)) return PrepareStep::deferred;
      // the server chose this grammar: busy, the format holds the whole answer and the reply makes no calls (said once)
      if (c.busy) {
        static std::once_flag told;
        std::call_once(told, [&] { std::fprintf(stderr, "server: calls-or-answer grammar busy (%s); such a request answers in its format, without calls\n", c.err.c_str()); });
      }
      if ((either = c.spec != nullptr)) sp.constraint = text::answer_or_calls_constraint(std::move(sp.constraint), c.spec, frame_answer_marker, *reply_end);
    }
    if (framed && thinking && !headers && !either)
      sp.constraint = text::frame_constraint(std::move(sp.constraint), frame);
    return PrepareStep::ready;
  }

  // 429 with Retry-After when `n` more engine requests would queue behind more than Config::max_queue.
  bool refuse_if_queue_full(Conn* c, int n, const Prepared& p) {
    if (cfg.max_queue <= 0) return false;
    const core::Stats st = engine.stats();
    const long wait_after = static_cast<long>(st.waiting) + st.running + n - st.slots;
    if (st.slots <= 0 || wait_after <= cfg.max_queue) return false;
    rejected.fetch_add(1, std::memory_order_relaxed);
    ApiError full{429, "The queue is full (" + std::to_string(st.waiting) + " waiting, limit " + std::to_string(cfg.max_queue) + "); retry later.",
                  "TooManyRequestsError"};
    full.anthropic = p.anthropic;
    const std::string body = error_body(full);
    http::write_head(c->out, 429, "application/json", body.size(), p.ka, cors() + "Retry-After: 1\r\n");
    c->out += body;
    mark_dirty(c);
    return true;
  }

  // The loop thread's part: the queue cap, the Gen, the stream head, submit.
  void commit(Conn* c, Prepared& p) {
    if (p.speech) return commit_speech(c, p);
    const bool ka = p.ka, chat = p.chat;
    prepare_hist.observe(p.prep_s);
    const int n = p.n;
    const bool stream = p.stream, include_usage = p.include_usage, thinking = p.thinking, tools_on = p.tools_on,
               no_tool_parse = p.no_tool_parse, parallel_calls = p.parallel_calls, echo = p.echo, token_ids = p.token_ids;
    const int forced = p.forced, explicit_prompt_lp = p.explicit_prompt_lp;
    const auto& prompt = p.prompt;
    const auto& model = engine.model();
    const core::SamplingParams& sp = p.sp;
    if (p.count_only) {  // /v1/messages/count_tokens: the prompt's size, nothing generated
      send_json(c, 200, "{\"input_tokens\":" + std::to_string(prompt.size()) + "}", ka);
      return;
    }
    if (refuse_if_queue_full(c, n, p)) return;

    auto g = std::make_unique<Gen>();
    g->id = ++next_id;
    g->conn = c;
    g->chat = chat;
    g->stream = stream;
    g->include_usage = include_usage;
    g->keep_alive = ka;
    g->echo = echo;
    g->prompt_tokens = static_cast<int32_t>(prompt.size());
    g->top_n = sp.logprobs;
    g->prompt_lp = explicit_prompt_lp;
    g->forced = forced;
    g->tool_parse_log = chat && tools_on && !forced && !no_tool_parse && tool_parse_log_on();
    g->forced_name = p.forced_name;
    g->parallel_calls = parallel_calls;
    if (explicit_prompt_lp >= 0) {
      g->prompt_ids = prompt;
      if (!p.media.empty())  // image ids are listed as the image token
        for (int32_t& t : g->prompt_ids)
          if (cfg.vocab > 0 && t >= cfg.vocab) t = cfg.media->pad_token(t);  // <|video_pad|> at video frames
    }
    g->media = std::move(p.media);
    g->rid = (chat ? "chatcmpl-" : "cmpl-") + random_hex(32);
    g->created = static_cast<long long>(std::time(nullptr));
    g->client = std::move(p.client);
    g->t_submit = clock::now();
    g->context_limit_tokens = std::min<int64_t>(model.max_model_len, static_cast<int64_t>(prompt.size()) + sp.max_tokens);
    if (exporter) {
      g->trace_parent = std::move(p.trace_parent);
      g->temperature = sp.temperature;
      g->top_p = sp.top_p;
      g->max_tokens = sp.max_tokens;
    }
    g->trace = p.trace && chat && stream && !p.responses && !p.anthropic;  // the trace rides on chat chunks
    if (p.anthropic) {
      g->anthropic = true;
      g->rid = "msg_" + random_hex(24);
      if (stream) {
        http::write_chunked_head(c->out, 200, "text/event-stream", ka, (cors() + "Cache-Control: no-cache\r\n").c_str());
        g->last_write = std::chrono::steady_clock::now();  // message_start waits for the first event; keep-alives fill the wait
        mark_dirty(c);
      }
    }
    if (p.responses) {
      g->responses = true;
      g->rid = "resp_" + random_hex(32);
      g->meta.id = g->rid;
      g->meta.model = model.name;
      g->meta.created = g->created;
      g->meta.request = std::move(p.resp_request);
      g->meta.tool_names = std::move(p.resp_tool_names);
      g->meta.temperature = sp.temperature;
      g->meta.top_p = sp.top_p;
      g->meta.max_output_tokens = sp.max_tokens;
      g->meta.top_logprobs = std::max(0, sp.logprobs);
      if (stream) {
        http::write_chunked_head(c->out, 200, "text/event-stream", ka, (cors() + "Cache-Control: no-cache\r\n").c_str());
        std::string sse;
        g->rstream.created(g->meta, sse);
        http::write_chunk(c->out, sse);
        g->last_write = std::chrono::steady_clock::now();
        mark_dirty(c);
      }
    }

    if (stream && !g->responses && !g->anthropic) {
      std::string& h = g->chunk_head;
      h = "data: {\"id\":";
      json::write_string(g->rid, h);
      h += chat ? ",\"object\":\"chat.completion.chunk\",\"created\":" : ",\"object\":\"text_completion\",\"created\":";
      append_int(h, g->created);
      h += ",\"model\":";
      json::write_string(model.name, h);
      h += ",\"system_fingerprint\":";
      json::write_string(fingerprint, h);
      h += ",\"choices\":[{\"index\":";
      http::write_chunked_head(c->out, 200, "text/event-stream", ka, (cors() + "Cache-Control: no-cache\r\n").c_str());
      if (chat) {  // OpenAI opens with a role-only delta for every choice
        std::string sse;
        for (int i = 0; i < n; ++i) {
          sse += h;
          append_int(sse, i);
          sse += ",\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n";
        }
        http::write_chunk(c->out, sse);
      }
      g->last_write = std::chrono::steady_clock::now();
      mark_dirty(c);
    }

    g->tools = std::move(p.tools_val);
    c->gen = g.get();
    Gen* gp = g.get();
    gens.emplace(gp->id, std::move(g));
    for (int i = 0; i < n; ++i) {
      auto ch = std::make_unique<Choice>(tok);
      ch->engine_id = ++next_id;
      ch->stop = text::StopMatcher(p.stops);
      if (chat) {
        ch->parser = forced ? chat_fmt->parser(thinking, nullptr)
                     : no_tool_parse ? chat_fmt->parser_no_tool_calls(thinking)
                                     : chat_fmt->parser(thinking, tools_on ? &gp->tools : nullptr);
        ch->detok.keep_special(parser_markup);  // the parser reads the markup as text
      }
      ch->echo_text = p.prompt_text;
      ch->token_ids = token_ids;
      if (echo && sp.prompt_logprobs >= 0) ch->prompt_ids = prompt;
      core::SamplingParams csp = sp;
      if (csp.has_seed) csp.seed += static_cast<uint64_t>(i);  // every draw is a function of (seed, position): one seed gives n equal choices
      slots.emplace(ch->engine_id, std::make_pair(gp, static_cast<size_t>(i)));
      const uint64_t id = ch->engine_id;
      gp->choices.push_back(std::move(ch));
      engine.submit(id, prompt, csp);
    }
    gp->remaining = gp->choices.size();
  }

  // ---- streaming pieces (per choice)

  // `top_members`: `,"key":value` members after `choices` (the stream's last choice chunk: the request's timings).
  void choice_chunk(const Gen& g, size_t idx, std::string& sse, std::string_view delta_json, const char* finish,
                    std::string_view lp_json = "null", std::string_view top_members = {}) {
    sse += g.chunk_head;
    append_int(sse, static_cast<long long>(idx));
    sse += ",\"delta\":";
    sse += delta_json;
    sse += ",\"logprobs\":";
    sse += lp_json;
    sse += ",\"finish_reason\":";
    if (finish) {
      sse += '"';
      sse += finish;
      sse += '"';
    } else {
      sse += "null";
    }
    sse += "}]";
    if (!finish) sse += trace_json;  // a traced stream's tokens: how they were made (empty otherwise)
    sse += top_members;
    sse += "}\n\n";
  }

  void text_chunk(const Gen& g, size_t idx, std::string& sse, std::string_view text, const char* finish,
                  std::string_view lp_json = "null", std::string_view top_members = {}) {
    sse += g.chunk_head;
    append_int(sse, static_cast<long long>(idx));
    sse += ",\"text\":";
    json::write_string(text, sse);
    sse += ",\"logprobs\":";
    sse += lp_json;
    sse += ",\"finish_reason\":";
    if (finish) {
      sse += '"';
      sse += finish;
      sse += '"';
    } else {
      sse += "null";
    }
    sse += ",\"stop_reason\":null}]";
    sse += top_members;
    sse += "}\n\n";
  }

  // The prompt tokens the request's prefix cache served: the first choice's (the prompt is counted once in the
  // usage); 0 where the engine never ran it.
  static int32_t cached_tokens(const Gen& g) {
    return g.choices.empty() ? 0 : std::clamp(g.choices[0]->cached_tokens, 0, g.prompt_tokens);
  }

  // What the server saw of the request over its choices; the requests log and the answer's timings both read it. The
  // slot wait is the first choice's, as the prompt's cached tokens are.
  static RequestClock request_clock(const Gen& g) {
    RequestClock rc;
    rc.submitted = g.t_submit;
    rc.prompt_tokens = g.prompt_tokens;
    rc.cached_tokens = cached_tokens(g);
    if (!g.choices.empty() && g.choices.front()->queue_s >= 0) rc.queue_s = static_cast<double>(g.choices.front()->queue_s);
    for (const auto& ch : g.choices) {
      rc.completion_tokens += ch->completion_tokens;
      rc.steps += ch->steps;
      rc.drafted_tokens += ch->drafted_tokens;
      rc.accepted_tokens += ch->accepted_tokens;
      if (!ch->t_first || !ch->t_last) continue;
      ++rc.choices_with_tokens;
      if (!rc.first_token || *ch->t_first < *rc.first_token) rc.first_token = ch->t_first;
      if (!rc.last_token || *ch->t_last > *rc.last_token) rc.last_token = ch->t_last;
    }
    return rc;
  }

  // The request's `timings` object (an extension beside `usage`) once it has a first token; nothing before it.
  static std::optional<json::Value> timings_value(const Gen& g) {
    const std::optional<RequestTimings> t = timings_of(request_clock(g));
    return t ? std::optional<json::Value>(to_json(*t)) : std::nullopt;
  }

  // `,"timings":{...}` when timings_value has one.
  static void append_timings(const Gen& g, std::string& s) {
    const std::optional<json::Value> t = timings_value(g);
    if (!t) return;
    s += ",\"timings\":";
    json::write(*t, s);
  }

  void usage_json(const Gen& g, std::string& s) {
    long long completion = 0;
    for (const auto& ch : g.choices) completion += ch->completion_tokens;
    s += "{\"prompt_tokens\":";
    append_int(s, g.prompt_tokens);
    s += ",\"total_tokens\":";
    append_int(s, static_cast<long long>(g.prompt_tokens) + completion);
    s += ",\"completion_tokens\":";
    append_int(s, completion);
    s += ",\"prompt_tokens_details\":{\"cached_tokens\":";
    append_int(s, cached_tokens(g));
    s += "}}";
  }

  // tool_choice named / required: the collected JSON content -> ch.calls (a named call's arguments
  // are the text itself; required parses [{name, parameters}...])
  void forced_calls(const Gen& g, Choice& ch) {
    std::string_view body(ch.content);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.front()))) body.remove_prefix(1);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.back()))) body.remove_suffix(1);
    if (g.forced == 1) {
      if (!body.empty()) ch.calls.push_back({"chatcmpl-tool-" + random_hex(32), g.forced_name, ch.content});
    } else {
      Value arr;
      if (json::parse(body, arr) && arr.is_array())
        for (const Value& x : arr.arr) {
          const std::string* nm = x.get_string("name");
          const Value* ps = x.get("parameters");
          if (nm && ps) ch.calls.push_back({"chatcmpl-tool-" + random_hex(32), *nm, json::dump(*ps, json::Style::python)});
        }
    }
    if (!g.parallel_calls && ch.calls.size() > 1) ch.calls.resize(1);
    ch.content.clear();
  }

  void stream_deltas(Gen& g, Choice& ch, size_t idx, const std::vector<text::Delta>& deltas, std::string& sse) {
    using text::Delta;
    std::string d;
    for (const Delta& x : deltas) {
      if (!g.parallel_calls && (x.kind == Delta::tool_start || x.kind == Delta::tool_args) && x.index > 0) continue;
      d.clear();
      switch (x.kind) {
        case Delta::reasoning:
          d = "{\"reasoning\":";
          json::write_string(x.text, d);
          d += "}";
          break;
        case Delta::content:
          d = "{\"content\":";
          json::write_string(x.text, d);
          d += "}";
          break;
        case Delta::tool_start: {
          ch.stream_call_ids.push_back("chatcmpl-tool-" + random_hex(32));
          d = "{\"tool_calls\":[{\"index\":";
          append_int(d, x.index);
          d += ",\"id\":";
          json::write_string(ch.stream_call_ids.back(), d);
          d += ",\"type\":\"function\",\"function\":{\"name\":";
          json::write_string(x.text, d);
          d += ",\"arguments\":\"\"}}]}";
          break;
        }
        case Delta::tool_args:
          d = "{\"tool_calls\":[{\"index\":";
          append_int(d, x.index);
          d += ",\"function\":{\"arguments\":";
          json::write_string(x.text, d);
          d += "}}]}";
          break;
      }
      choice_chunk(g, idx, sse, d, nullptr);
    }
  }

  void accumulate(Choice& ch, const std::vector<text::Delta>& deltas) {
    using text::Delta;
    for (const Delta& x : deltas) {
      switch (x.kind) {
        case Delta::reasoning: ch.reasoning += x.text; break;
        case Delta::content: ch.content += x.text; break;
        case Delta::tool_start: ch.calls.push_back({"chatcmpl-tool-" + random_hex(32), x.text, "{}"}); break;
        case Delta::tool_args:
          if (!ch.calls.empty()) ch.calls.back().arguments = x.text;
          break;
      }
    }
  }

  // ---- logprobs

  // A token as text for logprobs: its bytes when they are valid UTF-8, else the
  // "bytes:\\xNN" spelling.
  std::string token_str(int32_t id, bool as_ids = false) const {
    if (as_ids) return "token_id:" + std::to_string(id);
    std::string piece;
    tok.decode_piece(id, piece, false);
    for (size_t i = 0; i < piece.size();) {
      size_t len = 1;
      if (text::utf8_at(piece, i, len) != text::Utf8::complete) {
        std::string b = "bytes:";
        char x[8];
        for (unsigned char ch : piece) {
          std::snprintf(x, sizeof(x), "\\x%02x", ch);
          b += x;
        }
        return b;
      }
      i += len;
    }
    return piece;
  }

  static size_t code_points(std::string_view s) {
    size_t n = 0;
    for (unsigned char ch : s) n += (ch & 0xC0) != 0x80;
    return n;
  }

  static void lp_number(std::string& out, float v, bool chat) {
    if (std::isnan(v)) out += "null";
    else if (std::isinf(v)) out += chat ? "-9999.0" : "-Infinity";
    else out += json::python_float_repr(static_cast<double>(v));
  }

  static void sep(std::string& s) {
    if (!s.empty()) s += ',';
  }

  // One token into the completions arrays (`lp` null: the prompt's first token).
  void add_completion_lp(Choice& ch, int32_t t, const core::TokenLogprob* lp) {
    const std::string ts = token_str(t, ch.token_ids);
    sep(ch.lp_tokens);
    json::write_string(ts, ch.lp_tokens);
    sep(ch.lp_values);
    if (lp) lp_number(ch.lp_values, lp->logprob, false);
    else ch.lp_values += "null";
    sep(ch.lp_top);
    if (!lp) {
      ch.lp_top += "null";
    } else {
      ch.lp_top += '{';
      bool first = true, has_self = false;
      for (const auto& [id, v] : lp->top) {
        if (!first) ch.lp_top += ',';
        first = false;
        has_self |= id == t;
        json::write_string(token_str(id, ch.token_ids), ch.lp_top);
        ch.lp_top += ':';
        lp_number(ch.lp_top, v, false);
      }
      if (!has_self) {  // the chosen token is listed too
        if (!first) ch.lp_top += ',';
        json::write_string(ts, ch.lp_top);
        ch.lp_top += ':';
        lp_number(ch.lp_top, lp->logprob, false);
      }
      ch.lp_top += '}';
    }
    sep(ch.lp_offsets);
    append_int(ch.lp_offsets, static_cast<long long>(ch.text_chars));
    ch.text_chars += code_points(ts);
  }

  void chat_lp_entry(std::string& out, int32_t t, float v, bool as_ids) const {
    const std::string ts = token_str(t, as_ids);
    std::string piece;
    tok.decode_piece(t, piece, false);
    out += "{\"token\":";
    json::write_string(ts, out);
    out += ",\"logprob\":";
    lp_number(out, v, true);
    out += ",\"bytes\":[";
    for (size_t i = 0; i < piece.size(); ++i) {
      if (i) out += ',';
      append_int(out, static_cast<unsigned char>(piece[i]));
    }
    out += ']';
  }

  void add_chat_lp(Choice& ch, int32_t t, const core::TokenLogprob& lp) const {
    sep(ch.lp_content);
    chat_lp_entry(ch.lp_content, t, lp.logprob, ch.token_ids);
    ch.lp_content += ",\"top_logprobs\":[";
    for (size_t i = 0; i < lp.top.size(); ++i) {
      if (i) ch.lp_content += ',';
      chat_lp_entry(ch.lp_content, lp.top[i].first, lp.top[i].second, ch.token_ids);
      ch.lp_content += '}';
    }
    ch.lp_content += "]}";
  }

  // The prompt_logprobs list: null for the first token, then per prompt token an
  // object keyed by token id: the token itself and the top k, each {logprob, rank, decoded_token}.
  std::string prompt_lp_list(const std::vector<int32_t>& ids, const std::vector<core::TokenLogprob>& lps, bool as_ids) const {
    std::string s = "[";
    for (size_t i = 0; i < ids.size() && i < lps.size(); ++i) {
      if (i) s += ',';
      if (i == 0) {
        s += "null";
        continue;
      }
      const core::TokenLogprob& lp = lps[i];
      s += '{';
      auto entry = [&](int32_t id, float v, int32_t rank) {
        s += '"';
        append_int(s, id);
        s += "\":{\"logprob\":";
        lp_number(s, v, false);
        s += ",\"rank\":";
        append_int(s, rank);
        s += ",\"decoded_token\":";
        json::write_string(token_str(id, as_ids), s);
        s += '}';
      };
      bool self_in_top = false;
      for (const auto& [id, v] : lp.top) self_in_top |= id == ids[i];
      if (!self_in_top) {
        entry(ids[i], lp.logprob, lp.rank);
        if (!lp.top.empty()) s += ',';
      }
      for (size_t k = 0; k < lp.top.size(); ++k) {
        if (k) s += ',';
        entry(lp.top[k].first, lp.top[k].second, static_cast<int32_t>(k + 1));
      }
      s += '}';
    }
    s += ']';
    return s;
  }

  std::string completion_lp_json(const Choice& ch, size_t t0, size_t v0, size_t p0, size_t o0) const {
    auto tail = [](const std::string& s, size_t from) {
      std::string_view v(s);
      v.remove_prefix(std::min(from, v.size()));
      if (!v.empty() && v.front() == ',') v.remove_prefix(1);
      return v;
    };
    std::string s = "{\"text_offset\":[";
    s += tail(ch.lp_offsets, o0);
    s += "],\"token_logprobs\":[";
    s += tail(ch.lp_values, v0);
    s += "],\"tokens\":[";
    s += tail(ch.lp_tokens, t0);
    s += "],\"top_logprobs\":[";
    s += tail(ch.lp_top, p0);
    s += "]}";
    return s;
  }

  // XEN_TOOL_PARSE_LOG=1: one stderr line per finished choice of a request with tools whose output looks like it
  // meant a call the parser did not return (tool markup in the text, or an answer that ends on ':' at a stop), with
  // the tail of the raw generated text; and one line when a call was recovered from a malformed form.
  static bool tool_parse_log_on() {
    static const bool on = util::env_flag("XEN_TOOL_PARSE_LOG");
    return on;
  }

  void log_tool_parse_miss(const Gen& g, size_t idx, const Choice& ch) const {
    const std::string& raw = ch.raw;
    const int calls = ch.parser->tool_calls();
    const char* reason = nullptr;
    if (calls > 0) {
      if (raw.find("<function=") != std::string::npos) return;  // the ordinary form
      reason = raw.find("<tool_call>") != std::string::npos ? "json_call" : "missing_function_prefix";
    } else if (raw.find("<tool_call>") != std::string::npos) {
      reason = "tool_call_tag_without_call";
    } else if (raw.find("<function=") != std::string::npos) {
      reason = "function_tag_without_call";
    } else if (raw.find("<parameter=") != std::string::npos) {
      reason = "parameter_tag_without_call";
    } else if (ch.parser->tool_markup()) {
      reason = "markup_without_call";
    } else {
      size_t e = raw.size();
      while (e > 0 && (raw[e - 1] == ' ' || raw[e - 1] == '\n' || raw[e - 1] == '\t' || raw[e - 1] == '\r')) --e;
      if (e > 0 && raw[e - 1] == ':' && std::strcmp(ch.finish, "stop") == 0) reason = "colon_stop";
    }
    if (!reason) return;
    size_t from = raw.size() > 600 ? raw.size() - 600 : 0;
    while (from > 0 && from < raw.size() && (static_cast<unsigned char>(raw[from]) & 0xC0) == 0x80) ++from;
    std::string tail;
    json::write_string(std::string_view(raw).substr(from), tail);
    std::fprintf(stderr, "%s id=%s choice=%zu reason=%s finish=%s calls=%d tokens=%d raw_bytes=%zu tail=%s\n",
                 calls > 0 ? "TOOL_PARSE_RECOVERED" : "TOOL_PARSE_MISS", g.rid.c_str(), idx, reason, ch.finish, calls,
                 ch.completion_tokens, raw.size(), tail.c_str());
  }

  // Muse's Jinja template ends its thinking trace with `assistant to=<recipient><answer>`.
  // When the parser produced no content, that tail is the actual reply; lift it into content.
  static std::string muse_answer_from_reasoning(const std::string& r) {
    static constexpr std::string_view marker = "assistant to=";
    size_t p = r.rfind(marker);
    if (p == std::string::npos) return {};
    p += marker.size();
    for (const char* who : {"user", "self", "tool", "assistant"}) {
      const size_t n = std::strlen(who);
      if (r.compare(p, n, who) == 0) { p += n; break; }
    }
    if (p < r.size() && r[p] == ':') ++p;
    while (p < r.size() && (r[p] == ' ' || r[p] == '\t' || r[p] == '\n' || r[p] == '\r')) ++p;
    return r.substr(p);
  }

  void message_json(const Choice& ch, std::string& s, bool forced = false) const {
    std::string content = ch.content;
    // A turn that issued tool calls has no answer yet: the client will call them and ask again.
    if (content.empty() && muse_answer_fallback && ch.calls.empty() && !ch.reasoning.empty()) {
      std::string answer = muse_answer_from_reasoning(ch.reasoning);
      if (!answer.empty()) content = std::move(answer);
    }
    s += "\"message\":{\"role\":\"assistant\",\"content\":";
    if (content.empty() && !ch.calls.empty() && !forced) s += "null";
    else json::write_string(content, s);
    s += ",\"reasoning\":";
    if (ch.reasoning.empty()) s += "null";
    else json::write_string(ch.reasoning, s);
    s += ",\"refusal\":null,\"tool_calls\":[";
    for (size_t i = 0; i < ch.calls.size(); ++i) {
      if (i) s += ",";
      s += "{\"id\":";
      json::write_string(ch.calls[i].id, s);
      s += ",\"type\":\"function\",\"function\":{\"name\":";
      json::write_string(ch.calls[i].name, s);
      s += ",\"arguments\":";
      json::write_string(ch.calls[i].arguments, s);
      s += "}}";
    }
    s += "]}";
  }

  std::string final_body(const Gen& g) {
    const auto& model = engine.model();
    std::string s = "{\"id\":";
    json::write_string(g.rid, s);
    s += g.chat ? ",\"object\":\"chat.completion\",\"created\":" : ",\"object\":\"text_completion\",\"created\":";
    append_int(s, g.created);
    s += ",\"model\":";
    json::write_string(model.name, s);
    s += ",\"system_fingerprint\":";
    json::write_string(fingerprint, s);
    s += ",\"choices\":[";
    for (size_t i = 0; i < g.choices.size(); ++i) {
      const Choice& ch = *g.choices[i];
      if (i) s += ",";
      s += "{\"index\":";
      append_int(s, static_cast<long long>(i));
      s += ",";
      if (g.chat) {
        message_json(ch, s, g.forced != 0);
        s += ",\"logprobs\":";
        if (g.top_n >= 0) s += "{\"content\":[" + ch.lp_content + "]}";
        else s += "null";
      } else {
        s += "\"text\":";
        json::write_string(g.echo ? ch.echo_text + ch.text : ch.text, s);
        s += ",\"logprobs\":";
        if (g.top_n >= 0) s += completion_lp_json(ch, 0, 0, 0, 0);
        else s += "null";
      }
      s += ",\"finish_reason\":\"";
      s += ch.finish;
      s += "\"";
      if (!g.chat) s += ",\"stop_reason\":null";
      if (!g.chat && g.prompt_lp >= 0) s += ",\"prompt_logprobs\":" + (g.prompt_lp_json.empty() ? std::string("null") : g.prompt_lp_json);
      s += "}";
    }
    s += "]";
    if (g.chat && g.prompt_lp >= 0) s += ",\"prompt_logprobs\":" + (g.prompt_lp_json.empty() ? std::string("null") : g.prompt_lp_json);
    s += ",\"usage\":";
    usage_json(g, s);
    append_timings(g, s);
    s += "}";
    return s;
  }

  // A finished Responses request's output items, usage and status (one choice).
  const char* responses_result(const Gen& g, json::Value& output, json::Value& use) const {
    const Choice& ch = *g.choices[0];
    std::vector<responses::Call> calls;
    for (const auto& k : ch.calls) calls.push_back({k.id, k.name, k.arguments});
    output = responses::output_items(ch.reasoning, ch.content, ch.lp_content, g.top_n >= 0, calls, g.meta.tool_names);
    const long long reasoning = ch.reasoning.empty() ? 0 : static_cast<long long>(tok.encode(ch.reasoning).size());
    use = responses::usage(g.prompt_tokens, cached_tokens(g), ch.completion_tokens, reasoning);
    return std::strcmp(ch.finish, "length") == 0 ? "incomplete" : "completed";
  }

  // A finished Messages request's content blocks, usage, stop reason and the stop sequence that ended it (one choice).
  const char* messages_result(const Gen& g, json::Value& content, json::Value& use, const std::string*& stop_sequence) const {
    const Choice& ch = *g.choices[0];
    std::vector<messages::Call> calls;
    for (const auto& k : ch.calls) calls.push_back({k.name, k.arguments});
    content = messages::content_blocks(ch.reasoning, ch.content, calls);
    use = messages::usage(g.prompt_tokens, cached_tokens(g), ch.completion_tokens);
    stop_sequence = ch.stop.stopped() ? &ch.stop.matched() : nullptr;
    return messages::stop_reason(ch.finish, !calls.empty(), stop_sequence != nullptr);
  }

  // The engine's event for one choice: the progress the console's views read, then its chunks / text. A traced chat
  // stream writes the step's accepted drafts and the model's own tokens as chunks of their own.
  void on_engine_event(const core::Event& ev) {
    if (const auto speech = speech_jobs.find(ev.id); speech != speech_jobs.end()) return on_speech_event(*speech->second, ev);
    const auto sit = slots.find(ev.id);
    if (sit == slots.end()) {
      if (!late_by_engine.empty()) late_facts(ev);
      return;
    }
    Gen& g = *sit->second.first;
    Choice& ch = *g.choices[sit->second.second];
    if (!ch.done) {
      note_progress(ch, ev);
    } else if (ev.finish != core::Finish::none) {
      ch.engine_ended = true;
      if (ev.facts) ch.facts = ev.facts;
    }
    if (g.trace && !ch.done && ev.n > 0) return emit_traced(ev, ch.steps, std::chrono::duration<double, std::milli>(clock::now() - *ch.t_first).count());
    emit_event(ev);
  }

  void note_progress(Choice& ch, const core::Event& ev) {
    ch.completion_tokens += ev.n;
    if (ev.queue_s >= 0) ch.queue_s = ev.queue_s;
    if (ev.facts) ch.facts = ev.facts;
    ch.drafted_tokens += ev.drafted;
    ch.accepted_tokens += ev.accepted;
    if (ev.n == 0) return;
    ++ch.steps;
    if (ev.drafted > 0) {
      ++ch.spec_steps;
      ch.draft_depth_max = std::max<int32_t>(ch.draft_depth_max, ev.drafted);
      ch.drafted += ev.drafted;
      ch.accepted += ev.accepted;
    }
    const auto now = clock::now();
    if (!ch.t_first) ch.t_first = now;
    ch.t_last = now;
  }

  // The tokens [from, to) of an event as an event of their own: the first part keeps what the engine sends once (the
  // prompt's logprobs, the cached count), the last part the finish.
  static core::Event event_part(const core::Event& ev, int from, int to) {
    const bool first = from == 0, last = to == ev.n;
    core::Event e;
    e.id = ev.id;
    e.n = static_cast<uint8_t>(to - from);
    std::copy(ev.tokens + from, ev.tokens + to, e.tokens);
    if (static_cast<size_t>(to) <= ev.logprobs.size()) e.logprobs.assign(ev.logprobs.begin() + from, ev.logprobs.begin() + to);
    if (first) {
      e.prompt_logprobs = ev.prompt_logprobs;
      e.cached_tokens = ev.cached_tokens;
      e.queue_s = ev.queue_s;
    }
    if (last) {
      e.finish = ev.finish;
      e.stop_token = ev.stop_token;
      e.error = ev.error;
    }
    return e;
  }

  // The summed logprob of an event's tokens [from, to): the logprob of that part of the step's output; nullopt when the
  // request did not ask for logprobs (the engine then computes none, and the trace adds no device work for them).
  static std::optional<float> part_logprob(const core::Event& ev, int from, int to) {
    if (static_cast<size_t>(to) > ev.logprobs.size()) return std::nullopt;
    float sum = 0;
    for (int i = from; i < to; ++i) sum += ev.logprobs[static_cast<size_t>(i)].logprob;
    return sum;
  }

  // A traced stream's step: its leading accepted drafts, then the model's own tokens, each part's chunks carrying
  // xenithium {step, drafted, accepted, source, logprob, t_ms}: the part's summed logprob (null without logprobs in the
  // request) and the ms since the request's first token when the step's event reached the server. The text is the same
  // as untraced: the detokenizer, the stop matcher and the output parser take any split of the tokens. (A stop string
  // inside the drafts ends the choice there; the model's token of that step then sends no logprobs entry, as its text
  // is cut anyway.)
  void emit_traced(const core::Event& ev, int32_t step, double t_ms) {
    const int drafts = std::min<int>(ev.accepted, ev.n);
    const auto annotate = [&](std::string_view source, int from, int to) {
      trace_json = ",\"xenithium\":{\"step\":";
      append_int(trace_json, step);
      trace_json += ",\"drafted\":";
      append_int(trace_json, ev.drafted);
      trace_json += ",\"accepted\":";
      append_int(trace_json, ev.accepted);
      trace_json += ",\"source\":\"";
      trace_json += source;
      trace_json += "\",\"logprob\":";
      if (const std::optional<float> lp = part_logprob(ev, from, to)) lp_number(trace_json, *lp, true);
      else trace_json += "null";
      trace_json += ",\"t_ms\":";
      trace_json += json::python_float_repr(t_ms);
      trace_json += "}";
    };
    const std::string_view draft_source = ev.draft_source == core::DraftSource::lookup ? "lookup" : "draft";
    if (drafts == 0 || drafts == ev.n) {
      annotate(drafts == 0 ? std::string_view("model") : draft_source, 0, ev.n);
      emit_event(ev);
    } else {
      annotate(draft_source, 0, drafts);
      emit_event(event_part(ev, 0, drafts));
      annotate("model", drafts, ev.n);
      emit_event(event_part(ev, drafts, ev.n));  // a no-op when the drafts' part finished the choice
    }
    trace_json.clear();
  }

  // One event's chunks / accumulated text for its choice.
  void emit_event(const core::Event& ev) {
    auto sit = slots.find(ev.id);
    if (sit == slots.end()) return;
    Gen* gp = sit->second.first;
    const size_t idx = sit->second.second;
    Gen& g = *gp;
    Choice& ch = *g.choices[idx];
    const bool final_event = ev.finish != core::Finish::none;
    if (ch.done) {
      if (final_event) slots.erase(sit);
      return;
    }

    if (ev.cached_tokens >= 0) ch.cached_tokens = ev.cached_tokens;
    if (g.prompt_lp >= 0 && g.prompt_lp_json.empty() && !ev.prompt_logprobs.empty())
      g.prompt_lp_json = prompt_lp_list(g.prompt_ids, ev.prompt_logprobs, ch.token_ids);
    // Logprobs of this event: the echoed prompt's (first event), then each token's.
    const size_t t0 = ch.lp_tokens.size(), v0 = ch.lp_values.size(), p0 = ch.lp_top.size(), o0 = ch.lp_offsets.size();
    const size_t c0 = ch.lp_content.size();
    std::string echo_now;
    if (g.echo && !ch.echo_text.empty() && !ch.echo_sent) {
      ch.echo_sent = true;
      echo_now = ch.echo_text;
      if (g.top_n >= 0 && !ev.prompt_logprobs.empty())
        for (size_t i = 0; i < ch.prompt_ids.size() && i < ev.prompt_logprobs.size(); ++i)
          add_completion_lp(ch, ch.prompt_ids[i], i == 0 ? nullptr : &ev.prompt_logprobs[i]);
      else
        ch.text_chars += code_points(ch.echo_text);
    }
    if (g.top_n >= 0)
      for (int i = 0; i < ev.n && static_cast<size_t>(i) < ev.logprobs.size(); ++i) {
        if (g.chat) add_chat_lp(ch, ev.tokens[i], ev.logprobs[static_cast<size_t>(i)]);
        else add_completion_lp(ch, ev.tokens[i], &ev.logprobs[static_cast<size_t>(i)]);
      }

    std::string piece;
    for (int i = 0; i < ev.n - (ev.stop_token ? 1 : 0); ++i) ch.detok.push(ev.tokens[i]);
    if (final_event) ch.detok.flush(piece);
    else ch.detok.take(piece);

    std::string out_text;
    const bool stopped = ch.stop.feed(piece, out_text);
    if (final_event && !stopped) ch.stop.flush(out_text);
    const bool finishing = final_event || stopped;

    std::vector<text::Delta> deltas;
    if (ch.parser) {
      if (g.tool_parse_log) ch.raw += out_text;
      ch.parser->feed(out_text, deltas);
      if (finishing && !stopped && ev.finish == core::Finish::length) ch.parser->cut();
      if (finishing) ch.parser->finish(deltas);
    }
    if (g.forced) {  // the content is the call(s): collected, never sent as content
      for (const auto& d : deltas)
        if (d.kind == text::Delta::content) ch.content += d.text;
      deltas.erase(std::remove_if(deltas.begin(), deltas.end(), [](const text::Delta& d) { return d.kind == text::Delta::content; }), deltas.end());
    }

    if (finishing) {
      if (stopped) {
        ch.finish = "stop";
      } else {
        switch (ev.finish) {
          case core::Finish::stop: ch.finish = "stop"; break;
          case core::Finish::length: ch.finish = "length"; break;
          case core::Finish::cancelled: ch.finish = "abort"; break;
          case core::Finish::expired: ch.finish = "error"; g.expired = true; break;
          default:
            ch.finish = "error";
            if (ev.error_status != 0 && g.err_status == 0) g.err_status = ev.error_status, g.err_msg = ev.error;
            break;
        }
      }
      if (ch.parser && ch.parser->tool_calls() > 0 && std::strcmp(ch.finish, "stop") == 0) ch.finish = "tool_calls";
      if (g.tool_parse_log && ch.parser) {
        log_tool_parse_miss(g, idx, ch);
        ch.raw.clear();
        ch.raw.shrink_to_fit();
      }
      if (g.forced) {
        forced_calls(g, ch);
        // the finish reason: "tool_calls" for required, "stop" for a named function
        if (g.forced == 2 && !ch.calls.empty() && std::strcmp(ch.finish, "stop") == 0) ch.finish = "tool_calls";
        if (g.stream)
          for (size_t i = 0; i < ch.calls.size(); ++i) {
            deltas.push_back({text::Delta::tool_start, ch.calls[i].name, static_cast<int>(i)});
            deltas.push_back({text::Delta::tool_args, ch.calls[i].arguments, static_cast<int>(i)});
          }
      }
    }
    const bool engine_error =
        finishing && !stopped && (ev.finish == core::Finish::error || ev.finish == core::Finish::expired);
    if (engine_error && g.error.empty()) g.error = ev.error;

    Conn* c = g.conn;
    if (c && (g.responses || g.anthropic)) {  // Responses / Messages events / items
      if (g.stream) {
        std::string sse;
        if (g.anthropic && !g.mstarted) {  // the first event: the cache share is known now
          g.mstream.start(g.rid, engine.model().name, g.prompt_tokens, cached_tokens(g), sse);
          g.mstarted = true;
        }
        if (g.top_n >= 0 && ch.lp_content.size() != c0) {
          std::string_view v(ch.lp_content);
          v.remove_prefix(c0);
          if (!v.empty() && v.front() == ',') v.remove_prefix(1);
          sep(g.pending_lp);
          g.pending_lp += v;
        }
        for (const text::Delta& x : deltas) {
          if (!g.parallel_calls && (x.kind == text::Delta::tool_start || x.kind == text::Delta::tool_args) && x.index > 0) continue;
          if (g.anthropic) {
            switch (x.kind) {
              case text::Delta::reasoning: g.mstream.reasoning(x.text, sse); break;
              case text::Delta::content: g.mstream.content(x.text, sse); break;
              case text::Delta::tool_start: g.mstream.tool_start(x.text, sse); break;
              case text::Delta::tool_args: g.mstream.tool_args(x.text, sse); break;
            }
            continue;
          }
          switch (x.kind) {
            case text::Delta::reasoning: g.rstream.reasoning(x.text, sse); break;
            case text::Delta::content:
              g.rstream.content(x.text, g.pending_lp, sse);
              if (!x.text.empty()) g.pending_lp.clear();
              break;
            case text::Delta::tool_start: g.rstream.tool_start(responses::resolve_tool(g.meta.tool_names, x.text), x.index, sse); break;
            case text::Delta::tool_args: g.rstream.tool_args(x.text, sse); break;
          }
        }
        if (!sse.empty()) {
          http::write_chunk(c->out, sse);
          g.last_write = std::chrono::steady_clock::now();
          mark_dirty(c);
        }
      }
      if (!g.forced) accumulate(ch, deltas);
      else
        for (const auto& d : deltas)
          if (d.kind == text::Delta::reasoning) ch.reasoning += d.text;
      if (finishing && !g.forced && ch.parser) chat_fmt->finish_content(ch.content, ch.parser->tool_markup());
      if (finishing && !g.parallel_calls && ch.calls.size() > 1) ch.calls.resize(1);
    } else if (c) {
      if (g.stream) {
        std::string sse;
        const bool new_lp = g.chat ? ch.lp_content.size() != c0 : ch.lp_tokens.size() != t0;
        if (g.chat) {
          // The stream path still needs the accumulators: the finishing fallback and usage read them.
          if (!g.forced) accumulate(ch, deltas);
          stream_deltas(g, ch, idx, deltas, sse);
          if (new_lp) {
            std::string_view v(ch.lp_content);
            v.remove_prefix(c0);
            if (!v.empty() && v.front() == ',') v.remove_prefix(1);
            choice_chunk(g, idx, sse, "{}", nullptr, "{\"content\":[" + std::string(v) + "]}");
          }
        } else if (!out_text.empty() || !echo_now.empty() || new_lp || (ev.n > 0 && !finishing)) {
          // a step's tokens get a chunk even when they add no text (an EOS under
          // ignore_eos, text held back by the stop matcher or an incomplete UTF-8 sequence);
          // the finishing step's chunk below carries it otherwise
          text_chunk(g, idx, sse, echo_now + out_text, nullptr,
                     new_lp ? completion_lp_json(ch, t0, v0, p0, o0) : std::string("null"));
        }
        if (finishing) {
          if (engine_error) {
            sse += "data: ";
            sse += ev.finish == core::Finish::expired
                       ? error_body({503, "The request waited longer than the queue deadline; retry later.",
                                     "ServiceUnavailableError"})
                       : ev.error_status == 400 ? error_body({400, ev.error, "BadRequestError"})
                       : error_body({500, ev.error.empty() ? "engine error" : ev.error, "InternalServerError"});
            sse += "\n\n";
          } else {
            // The stream's last choice chunk carries the request's timings, unless the usage chunk follows (it does then).
            std::string timings;
            if (g.remaining == 1 && !g.include_usage) append_timings(g, timings);
            if (g.chat) {
              // Mirror the non-stream fallback: clients that render only content need Muse's
              // final answer even when thinking was enabled and every delta was reasoning.
              if (muse_answer_fallback && ch.content.empty() && ch.calls.empty() && !ch.reasoning.empty()) {
                const std::string answer = muse_answer_from_reasoning(ch.reasoning);
                if (!answer.empty())
                  stream_deltas(g, ch, idx, {{text::Delta::content, answer, 0}}, sse);
              }
              choice_chunk(g, idx, sse, "{}", ch.finish, "null", timings);
            } else {
              text_chunk(g, idx, sse, "", ch.finish, "null", timings);
            }
          }
        }
        if (!sse.empty()) {
          http::write_chunk(c->out, sse);
          g.last_write = std::chrono::steady_clock::now();
          mark_dirty(c);
        }
      } else {
        if (g.chat) {
          if (!g.forced) accumulate(ch, deltas);
          else
            for (const auto& d : deltas)
              if (d.kind == text::Delta::reasoning) ch.reasoning += d.text;
          if (finishing && !g.forced && ch.parser) chat_fmt->finish_content(ch.content, ch.parser->tool_markup());
          if (finishing && !g.parallel_calls && ch.calls.size() > 1) ch.calls.resize(1);
        } else {
          ch.text += out_text;
        }
      }
    }

    if (!finishing) return;

    // This choice is over.
    ch.done = true;
    // ended by a stop string with other choices still running: its entry waits for the engine's last event (its facts)
    if (final_event || !c || g.remaining == 1) slots.erase(sit);
    if (!final_event && c) {  // a stop string ended it: free the slot now
      engine.cancel(ch.engine_id);
      ch.engine_cancelled = true;
    }
    if (--g.remaining > 0) return;
    for (const auto& x : g.choices)
      if (x->engine_cancelled && !x->engine_ended) slots.erase(x->engine_id);  // (late_spans takes that event from here)

    // Last choice: finish the response.
    if (c && g.anthropic) {
      const bool err = g.expired || std::strcmp(ch.finish, "error") == 0;
      const int status = g.expired ? 503 : g.err_status != 0 ? g.err_status : 500;
      const std::string emsg = g.expired ? "The request waited longer than the queue deadline; retry later."
                                         : g.err_status != 0 ? g.err_msg : ev.error.empty() ? std::string("engine error") : ev.error;
      if (g.stream) {
        std::string sse;
        if (err) {
          g.mstream.error(status, emsg, sse);
        } else {
          json::Value content, use;
          const std::string* seq = nullptr;
          const char* stop = messages_result(g, content, use, seq);
          g.mstream.finish(stop, seq, use, sse);
        }
        http::write_chunk(c->out, sse);
        http::write_last_chunk(c->out);
        mark_dirty(c);
      } else if (err) {
        ApiError e{status, emsg, g.expired ? "ServiceUnavailableError" : "InternalServerError"};
        e.anthropic = true;
        send_error(c, e, g.keep_alive);
      } else {
        json::Value content, use;
        const std::string* seq = nullptr;
        const char* stop = messages_result(g, content, use, seq);
        send_json(c, 200, messages::message_json(g.rid, engine.model().name, &content, stop, &use, seq), g.keep_alive);
      }
      c->gen = nullptr;
    } else if (c && g.responses) {
      const bool err = g.expired || std::strcmp(ch.finish, "error") == 0;
      const std::string emsg = g.expired ? "The request waited longer than the queue deadline; retry later."
                                         : g.err_status != 0 ? g.err_msg : ev.error.empty() ? std::string("engine error") : ev.error;
      const std::optional<json::Value> timings = err ? std::nullopt : timings_value(g);
      const json::Value* timings_or_null = timings ? &*timings : nullptr;
      if (g.stream) {
        std::string sse;
        if (err) {
          g.rstream.error(g.expired ? 503 : g.err_status != 0 ? g.err_status : 500, emsg, sse);
        } else {
          json::Value output, use;
          const char* status = responses_result(g, output, use);
          g.rstream.completed(g.meta, status, output, use, timings_or_null, sse);
        }
        http::write_chunk(c->out, sse);
        http::write_last_chunk(c->out);
        mark_dirty(c);
      } else if (err) {
        send_error(c, {g.expired ? 503 : g.err_status != 0 ? g.err_status : 500, emsg,
                       g.expired ? "ServiceUnavailableError" : g.err_status != 0 ? "BadRequestError" : "InternalServerError"},
                   g.keep_alive);
      } else {
        json::Value output, use;
        const char* status = responses_result(g, output, use);
        send_json(c, 200, responses::response_json(g.meta, status, &output, &use, timings_or_null), g.keep_alive);
      }
      c->gen = nullptr;
    } else if (c) {
      if (g.stream) {
        std::string sse;
        if (g.include_usage) {
          sse += g.chunk_head.substr(0, g.chunk_head.size() - std::strlen("[{\"index\":")) + "[]";
          sse += ",\"usage\":";
          usage_json(g, sse);
          append_timings(g, sse);
          sse += "}\n\n";
        }
        sse += "data: [DONE]\n\n";
        http::write_chunk(c->out, sse);
        http::write_last_chunk(c->out);
        mark_dirty(c);
      } else {
        bool any_error = false;
        for (const auto& x : g.choices) any_error |= std::strcmp(x->finish, "error") == 0;
        if (g.expired) {
          const std::string body = error_body({503, "The request waited longer than the queue deadline; retry later.",
                                               "ServiceUnavailableError"});
          http::write_head(c->out, 503, "application/json", body.size(), g.keep_alive, cors() + "Retry-After: 1\r\n");
          c->out += body;
          mark_dirty(c);
        } else if (any_error && g.err_status != 0) send_error(c, {g.err_status, g.err_msg, "BadRequestError"}, g.keep_alive);
        else if (any_error) send_error(c, {500, g.error.empty() ? "engine error" : g.error, "InternalServerError"}, g.keep_alive);
        else send_json(c, 200, final_body(g), g.keep_alive);
      }
      c->gen = nullptr;
    }
    record_finished(g);
    const bool ka = g.keep_alive;
    const uint64_t gid = g.id;
    gens.erase(gid);  // frees `g`
    live.store(gens.size() + speech_jobs.size(), std::memory_order_relaxed);
    if (c) response_done(c, ka);
  }

  // ---- POST /v1/audio/speech: an utterance's frames to the speech hook, its samples to the client

  // Prepare thread: the request checked, the hook's prompt, the sampling (the model's defaults, the request's fields
  // over them) and a token budget of the hook's frames, under the context.
  PrepareStep prepare_speech(Prepared& p) {
    p.prep_started = std::chrono::steady_clock::now();
    Value r;
    std::string perr;
    if (!json::parse(p.body, r, &perr) || !r.is_object()) return p.refuse({400, perr.empty() ? "request body must be a JSON object" : "Invalid JSON: " + perr});
    p.body.clear();
    p.body.shrink_to_fit();
    const core::ModelInfo& model = engine.model();
    if (const std::string* m = r.get_string("model"); m && !m->empty() && *m != model.name)
      return p.refuse({404, "The model `" + *m + "` does not exist.", "NotFoundError", "model"});
    const auto parsed = parse_speech_request(r);
    if (const auto* no = std::get_if<SpeechRefusal>(&parsed)) return p.refuse({400, no->message, "BadRequestError", no->param});
    const SpeechRequest& sr = std::get<SpeechRequest>(parsed);
    auto prompt = cfg.speech->prompt(sr);
    if (const auto* no = std::get_if<SpeechRefusal>(&prompt)) return p.refuse({400, no->message, "BadRequestError", no->param});
    p.prompt = std::move(std::get<std::vector<int32_t>>(prompt));
    const int64_t room = static_cast<int64_t>(model.max_model_len) - static_cast<int64_t>(p.prompt.size());
    if (room < 1)
      return p.refuse({400, "The input makes a prompt of " + std::to_string(p.prompt.size()) + " tokens, which leaves no room for speech in the " +
                                std::to_string(model.max_model_len) + "-token context; shorten it",
                       "BadRequestError", "input"});
    p.sp = model.default_sampling;
    if (sr.temperature) p.sp.temperature = *sr.temperature;
    if (sr.top_p) p.sp.top_p = *sr.top_p;
    if (sr.top_k) p.sp.top_k = *sr.top_k;
    if (sr.seed) {
      p.sp.has_seed = true;
      p.sp.seed = *sr.seed;
    }
    // The frames the utterance may have, then its tokens: an event carries the frame its fed token completed, so a
    // request stopped at its budget ends on a token that completes none and needs one token past its frames.
    int64_t frames = cfg.speech->max_frames();
    if (sr.max_duration_s)
      frames = std::min(frames, frames_for_duration(*sr.max_duration_s, cfg.speech->sample_rate(), cfg.speech->samples_per_frame()));
    p.sp.max_tokens = static_cast<int32_t>(std::min(room, frames + 1));
    p.audio_format = sr.format;
    p.prep_s = p.seconds_preparing();
    return PrepareStep::ready;
  }

  // Loop thread: the utterance's decoder opened, its engine request submitted.
  void commit_speech(Conn* c, Prepared& p) {
    prepare_hist.observe(p.prep_s);
    if (refuse_if_queue_full(c, 1, p)) return;
    auto job = std::make_unique<SpeechJob>();
    job->engine_id = ++next_id;
    job->conn = c;
    job->format = p.audio_format;
    job->keep_alive = p.ka;
    c->speech = job.get();
    const uint64_t id = job->engine_id;
    speech_jobs.emplace(id, std::move(job));
    cfg.speech->open(id);
    engine.submit(id, std::move(p.prompt), p.sp);
  }

  // An engine event of an utterance: its frame goes to the decoder; the request's end finishes the decode (its last
  // samples follow) or, ended by an error, fails the utterance.
  void on_speech_event(SpeechJob& job, const core::Event& ev) {
    if (!ev.frame.empty()) cfg.speech->push(job.engine_id, ev.frame);
    if (ev.finish == core::Finish::none) return;
    if (ev.finish == core::Finish::stop || ev.finish == core::Finish::length) {
      job.engine_done = true;
      cfg.speech->finish(job.engine_id);
      return;
    }
    job.engine_done = true;  // the engine ended it: nothing to cancel
    const bool busy = ev.finish == core::Finish::expired;
    fail_speech(job, busy ? 503 : 500,
                busy ? "The request waited too long for a slot; retry later." : "The utterance failed: " + (ev.error.empty() ? std::string(core::finish_name(ev.finish)) : ev.error));
  }

  // A run of samples from the decoder: pcm sends it as a chunk, wav keeps it; the last run ends the response.
  void on_speech_audio(SpeechHook::Audio& a) {
    const auto it = speech_jobs.find(a.id);
    if (it == speech_jobs.end()) return;  // dropped (the client left): a run already queued is discarded
    SpeechJob& job = *it->second;
    if (!a.error.empty()) return fail_speech(job, 500, "The utterance's decode failed: " + a.error);
    Conn* c = job.conn;
    if (job.format == AudioFormat::pcm) {
      if (!job.head_sent) {
        http::write_chunked_head(c->out, 200, "audio/pcm", job.keep_alive, cors());
        job.head_sent = true;
      }
      if (!a.samples.empty()) http::write_chunk(c->out, util::pcm16(a.samples));
      if (a.last) http::write_last_chunk(c->out);
    } else {
      job.samples.insert(job.samples.end(), a.samples.begin(), a.samples.end());
      if (a.last) {
        const std::string wav = util::wav_pcm16(job.samples, cfg.speech->sample_rate());
        http::write_head(c->out, 200, "audio/wav", wav.size(), job.keep_alive, cors());
        c->out += wav;
      }
    }
    mark_dirty(c);
    if (a.last) end_speech(job);
  }

  // The utterance cannot finish: an error answer when nothing was sent yet, else the connection closes (a chunked
  // body cannot change its status).
  void fail_speech(SpeechJob& job, int status, const std::string& message) {
    Conn* c = job.conn;
    const bool sent = job.head_sent;
    std::fprintf(stderr, "server: speech request %llu: %s\n", static_cast<unsigned long long>(job.engine_id), message.c_str());
    drop_speech(job);  // frees `job`
    if (sent) return close_conn(c);
    send_error(c, {status, message, status == 503 ? "ServiceUnavailableError" : "InternalServerError"}, false);
    response_done(c, false);
  }

  // The utterance leaves the server before its end: its engine request cancelled, its decoder dropped.
  void drop_speech(SpeechJob& job) {
    const uint64_t id = job.engine_id;
    if (!job.engine_done) engine.cancel(id);
    cfg.speech->drop(id);
    job.conn->speech = nullptr;
    speech_jobs.erase(id);  // frees `job`
  }

  // The last run went out: the connection takes its next request.
  void end_speech(SpeechJob& job) {
    Conn* c = job.conn;
    const bool ka = job.keep_alive;
    speech_jobs.erase(job.engine_id);  // frees `job`
    response_done(c, ka);
  }
};

// =====================================================================================

void fill_launch(Config &cfg, const std::vector<std::string> &args, const std::vector<std::string> &env) {
  constexpr const char *hidden = "(hidden)";
  for (size_t a = 0; a < args.size(); ++a) {
    const std::string &arg = args[a];
    const size_t eq = arg.find('=');
    const bool flag_eq = arg.rfind("--", 0) == 0 && eq != std::string::npos;
    if (flag_eq && (secret_name(arg.substr(0, eq)) || secret_value(std::string_view(arg).substr(eq + 1))))
      cfg.launch_args.push_back(arg.substr(0, eq) + "=" + hidden);
    else if ((a > 0 && args[a - 1].rfind("--", 0) == 0 && secret_name(args[a - 1])) || secret_value(arg))
      cfg.launch_args.emplace_back(hidden);
    else
      cfg.launch_args.push_back(hide_url_credentials(arg));
  }
  for (const std::string &kv : env) {
    const size_t eq = kv.find('=');
    if (eq == std::string::npos || kv.rfind("XEN_", 0) != 0) continue;
    const std::string name = kv.substr(0, eq), value = kv.substr(eq + 1);
    cfg.launch_env.push_back({name, secret_name(name) || secret_value(value) ? hidden : hide_url_credentials(value)});
  }
  std::sort(cfg.launch_env.begin(), cfg.launch_env.end());
}

Server::Server(Config cfg, core::Engine& engine, const text::Tokenizer& tok, const text::ChatFormat* chat)
    : impl_(std::make_unique<Impl>(std::move(cfg), engine, tok, chat)) {}
Server::~Server() = default;
bool Server::listen(std::string& err) { return impl_->listen(err); }
int Server::port() const { return impl_->bound_port; }
core::EventSink* Server::sink() { return impl_.get(); }
void Server::run() { impl_->run(); }
void Server::stop() {
  impl_->stopping.store(true);
  impl_->wake();
}
size_t Server::live_generations() const { return impl_->live.load(std::memory_order_relaxed); }

}  // namespace xenithium:server
