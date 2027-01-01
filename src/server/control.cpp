#include "xenithium/server/control.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>
#include <string_view>

namespace xenithium::server::control {

namespace {

using json::Value;

constexpr double kMaxMs = 60'000;  // a prompt call or part longer than this is no balance but a stall

// What a server may change while it serves, but not in this version. They are null in the state.
constexpr std::string_view kNotYet[] = {"vision_tower", "kv_offload"};

Value now_and_start(double now, double start) {
  Value v = Value::object();
  v.set("value", Value::real(now));
  v.set("start", Value::real(start));
  return v;
}

std::string number(double v) { return json::dump(Value::real(v)); }

// One key of a section. Returns why its value cannot be taken; empty = taken.
using Setter = std::string (*)(const Value &v, const core::Controls &c, core::ControlValues &out);

std::string set_ms(const Value &v, double start, double &out) {
  if (v.is_null()) return out = start, std::string();
  if (!v.is_number() || !(v.num >= 0 && v.num <= kMaxMs)) return "must be a number of ms in [0, " + number(kMaxMs) + "], or null for the value at the start";
  out = v.num;
  return {};
}

std::string set_bool(const Value &v, bool &out) {
  if (!v.is_bool()) return "must be true or false";
  out = v.b;
  return {};
}

std::string set_stall(const Value &v, const core::Controls &c, core::ControlValues &out) { return set_ms(v, c.start.prefill_stall_ms, out.prefill_stall_ms); }
std::string set_part(const Value &v, const core::Controls &c, core::ControlValues &out) { return set_ms(v, c.start.prefill_part_ms, out.prefill_part_ms); }
std::string set_drafting(const Value &v, const core::Controls &, core::ControlValues &out) { return set_bool(v, out.drafting); }
std::string set_paused(const Value &v, const core::Controls &, core::ControlValues &out) { return set_bool(v, out.exchange_paused); }
std::string set_max_drafts(const Value &v, const core::Controls &c, core::ControlValues &out) {
  if (v.is_null()) return out.max_draft_tokens = c.start.max_draft_tokens, std::string();
  if (!v.is_number() || v.num != std::floor(v.num) || v.num < 1 || v.num > c.draft_tokens_limit)
    return "must be an integer in [1, " + std::to_string(c.draft_tokens_limit) + "] (the drafter was loaded for " + std::to_string(c.draft_tokens_limit) +
           "), or null for that; \"enabled\": false turns drafting off";
  out.max_draft_tokens = static_cast<int>(v.num);
  return {};
}

std::string set_pool(const Value &v, const core::Controls &c, core::ControlValues &out) {
  if (v.is_null()) return out.kv_pool_tokens = c.start.kv_pool_tokens, std::string();
  if (!v.is_number() || v.num != std::floor(v.num) || v.num < static_cast<double>(c.kv_pool_floor) || v.num > static_cast<double>(c.start.kv_pool_tokens))
    return "must be an integer in [" + std::to_string(c.kv_pool_floor) + ", " + std::to_string(c.start.kv_pool_tokens) + "]: from the floor to the size the pool was loaded with, or null for that";
  out.kv_pool_tokens = static_cast<int64_t>(v.num);
  return {};
}

struct Key {
  std::string_view name;
  Setter set;
};
struct Section {
  std::string_view name;
  std::string (*missing)(const core::Controls &c);  // why this server has none; empty: it has
  Key keys[2];
};

const Section kSections[] = {
    {"schedule", [](const core::Controls &) { return std::string(); }, {{"prefill_stall_ms", set_stall}, {"prefill_part_ms", set_part}}},
    {"speculation", [](const core::Controls &c) { return c.draft_tokens_limit > 0 ? std::string() : std::string("no drafter is loaded"); },
     {{"enabled", set_drafting}, {"max_draft_tokens", set_max_drafts}}},
    {"expert_exchange", [](const core::Controls &c) { return c.exchange_missing; }, {{"paused", set_paused}, {}}},
    {"kv_pool", [](const core::Controls &c) { return c.kv_pool_fixed; }, {{"tokens", set_pool}, {}}},
};

}  // namespace

Value state_body(const core::Controls &c) {
  const core::ControlValues &v = c.asked;
  Value body = Value::object();
  body.set("schema", Value::string("xenithium.control/1"));
  body.set("revision", Value::integer(static_cast<int64_t>(c.revision)));
  body.set("applied_revision", Value::integer(static_cast<int64_t>(c.applied_revision)));
  Value schedule = Value::object();
  schedule.set("prefill_stall_ms", now_and_start(v.prefill_stall_ms, c.start.prefill_stall_ms));
  schedule.set("prefill_part_ms", now_and_start(v.prefill_part_ms, c.start.prefill_part_ms));
  body.set("schedule", std::move(schedule));
  Value speculation;
  if (c.draft_tokens_limit > 0) {
    speculation = Value::object();
    speculation.set("enabled", Value::boolean(v.drafting));
    speculation.set("max_draft_tokens", Value::integer(v.max_draft_tokens));
    speculation.set("limit", Value::integer(c.draft_tokens_limit));
  }
  body.set("speculation", std::move(speculation));
  Value exchange;
  if (c.exchange_missing.empty()) {
    exchange = Value::object();
    exchange.set("paused", Value::boolean(v.exchange_paused));
  }
  body.set("expert_exchange", std::move(exchange));
  Value pool;
  if (c.kv_pool_fixed.empty()) {
    pool = Value::object();
    Value tokens = Value::object();
    tokens.set("value", Value::integer(v.kv_pool_tokens));
    tokens.set("start", Value::integer(c.start.kv_pool_tokens));
    pool.set("tokens", std::move(tokens));
    pool.set("floor", Value::integer(c.kv_pool_floor));
  }
  body.set("kv_pool", std::move(pool));
  for (const std::string_view name : kNotYet) body.set(name, Value());
  Value unavailable = Value::object();  // the reason beside every null section
  for (const Section &s : kSections)
    if (const std::string why = s.missing(c); !why.empty()) unavailable.set(s.name, Value::string(why));
  for (const std::string_view name : kNotYet) unavailable.set(name, Value::string("not changeable while serving in this version"));
  body.set("unavailable", std::move(unavailable));
  return body;
}

std::variant<core::ControlValues, Refusal> read_change(const Value &body, const core::Controls &c) {
  if (!body.is_object() || body.obj.empty()) return Refusal{.message = "the body must be a JSON object naming what to change, as {\"speculation\": {\"enabled\": false}}", .param = {}};
  core::ControlValues next = c.asked;
  for (const json::Member &part : body.obj) {
    if (std::ranges::find(kNotYet, part.first) != std::end(kNotYet))
      return Refusal{.status = 409, .message = part.first + " cannot be changed while serving in this version", .param = part.first};
    const auto section = std::ranges::find(kSections, std::string_view(part.first), &Section::name);
    if (section == std::end(kSections)) {
      std::string known;
      for (const Section &s : kSections) known += (known.empty() ? "" : ", ") + std::string(s.name);
      return Refusal{.message = part.first + " is not a control of this server; it has " + known, .param = part.first};
    }
    if (const std::string why = section->missing(c); !why.empty())
      return Refusal{.status = 409, .message = part.first + " cannot be changed on this server: " + why, .param = part.first};
    if (!part.second.is_object() || part.second.obj.empty()) return Refusal{.message = part.first + " must be an object with at least one key", .param = part.first};
    for (const json::Member &change : part.second.obj) {
      const std::string param = part.first + "." + change.first;
      const auto key = std::ranges::find_if(section->keys, [&](const Key &k) { return k.set && k.name == change.first; });
      if (key == std::end(section->keys)) return Refusal{.message = param + " is not a control of this server", .param = param};
      if (const std::string why = key->set(change.second, c, next); !why.empty()) return Refusal{.message = param + " " + why, .param = param};
    }
  }
  return next;
}

}  // namespace xenithium::server::control
