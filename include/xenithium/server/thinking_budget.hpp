// Per-effort thinking budgets and the OpenRouter-style {"reasoning":{"effort":X}} alias. Header-only so the host
// gate drives the very code the server runs. Semantics:
//   * the effort is the request's reasoning_effort (top level, "auto" = unset), else reasoning.effort (the alias; only
//     none/off/minimal/low/medium/high/xhigh/max/ultra count), else chat_template_kwargs.reasoning_effort, else "default";
//   * enable_thinking=false, or an effort of none/off/false/0/disabled (any case), means no budget;
//   * the table maps effort -> reasoning tokens ("default" = no effort sent / an effort the table does not name);
//     an empty value or -1 = no budget for that effort; no "default" entry = no budget for unlisted efforts;
//   * a request's own thinking_token_budget wins. It is vLLM's request field with vLLM's rules: absent or null = unset,
//     an integer >= 0 = that many reasoning tokens, -1 = unlimited (no budget, whatever the table says); a float, a
//     boolean, a string or an integer below -1 is a 400 (check_thinking_token_budget).
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// Taken from b-line (nxtlvlyt/b-line); the request field's checks follow vLLM (vllm/sampling_params.py, validate_thinking_token_budget).
#pragma once
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>

#include "xenithium/util/json.hpp"

namespace xenithium::server {

// What the engine writes to close a reasoning block when --thinking-end-str is empty (the block's own end token follows
// when the text lacks it).
inline constexpr const char *kDefaultThinkingEnd = "\n\nI have thought enough; time to answer.\n</think>\n\n";

struct ThinkingTable {
  bool on = false;
  std::map<std::string, int> by_effort;  // -1 = no budget
  int def = -1;                          // the "default" entry (-1 = none)
};

inline std::string thinking_lower_trim(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  std::string o = s.substr(a, b - a);
  for (char &c : o) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return o;
}

inline bool thinking_effort_off(const std::string &e) {
  return e == "none" || e == "off" || e == "false" || e == "0" || e == "disabled";
}

// "off" counts too - Qwen4's own name for no thinking ({"reasoning":{"effort":"off"}} was ignored,
// so the request ran with thinking on).
inline bool thinking_alias_effort_ok(const std::string &e) {
  return e == "none" || e == "off" || e == "minimal" || e == "low" || e == "medium" || e == "high" || e == "xhigh" || e == "max" || e == "ultra";
}

// "minimal=512,low=512,...,default=8192". false + err on a malformed entry.
inline bool parse_thinking_table(const std::string &spec, ThinkingTable &t, std::string &err) {
  t = ThinkingTable{};
  if (thinking_lower_trim(spec).empty()) return true;
  size_t a = 0;
  while (a <= spec.size()) {
    size_t b = spec.find(',', a);
    if (b == std::string::npos) b = spec.size();
    const std::string kv = spec.substr(a, b - a);
    a = b + 1;
    if (thinking_lower_trim(kv).empty()) continue;
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) { err = "thinking budget table: '" + kv + "' is not effort=tokens"; return false; }
    const std::string k = thinking_lower_trim(kv.substr(0, eq));
    const std::string v = thinking_lower_trim(kv.substr(eq + 1));
    int n = -1;
    if (!v.empty()) {
      char *end = nullptr;
      const long x = std::strtol(v.c_str(), &end, 10);
      if (end == v.c_str() || *end != '\0' || x < -1 || x > 1000000) {
        err = "thinking budget table: '" + kv + "' needs a token count 0..1000000 or -1";
        return false;
      }
      n = static_cast<int>(x);
    }
    if (k.empty()) { err = "thinking budget table: an entry has no effort name"; return false; }
    if (k == "default") t.def = n; else t.by_effort[k] = n;
  }
  t.on = true;
  return true;
}

// The engine-wide default a table implies (the BatchConfig budget that switches the feature on): its "default" entry,
// else the largest entry.
inline int thinking_table_engine_default(const ThinkingTable &t) {
  if (t.def > 0) return t.def;
  int m = 0;
  for (const auto &kv : t.by_effort) m = std::max(m, kv.second);
  return m;
}

// The request's effective effort, lower-cased ("" = none sent). alias_used (optional) tells whether reasoning.effort supplied it.
inline std::string request_effort(const json::Value &r, bool *alias_used = nullptr) {
  if (alias_used) *alias_used = false;
  if (const json::Value *top = r.get("reasoning_effort"); top && !top->is_null() && !(top->is_string() && top->str == "auto")) {
    if (top->is_string()) return thinking_lower_trim(top->str);
    if (top->is_number() && top->num == 0) return "0";
    if (top->is_bool() && !top->b) return "false";  // the JSON false is off (chat_reasoning_options agrees)
    return "?";  // a defined but odd value: the template decides; no table entry will match
  }
  if (const json::Value *rs = r.get_object("reasoning"))
    if (const json::Value *e = rs->get("effort"); e && e->is_string()) {
      const std::string s = thinking_lower_trim(e->str);
      if (thinking_alias_effort_ok(s)) { if (alias_used) *alias_used = true; return s; }
    }
  if (const json::Value *kw = r.get_object("chat_template_kwargs"))
    if (const json::Value *e = kw->get("reasoning_effort"); e && !e->is_null()) {
      if (e->is_string()) return thinking_lower_trim(e->str);
      if (e->is_number() && e->num == 0) return "0";
      if (e->is_bool() && !e->b) return "false";
      return "?";
    }
  return "";
}

// The request's own `thinking_token_budget` as vLLM takes it (validate_thinking_token_budget): absent or null is
// fine (unset); an integer >= -1 is fine; anything else is refused with `err` set. A field that passes is read by
// thinking_budget_for.
inline bool check_thinking_token_budget(const json::Value &r, std::string &err) {
  const json::Value *b = r.get("thinking_token_budget");
  if (!b || b->is_null()) return true;
  if (!b->is_int() || b->num < -1) {
    err = "`thinking_token_budget` must be a non-negative integer or -1 for unlimited.";
    return false;
  }
  return true;
}

// The reasoning-token budget of one request: >= 0 = that many, -1 = none. `thinking_off` = the request's enable_thinking is false.
// A valid own field (check_thinking_token_budget) wins over the table; -1 is "unlimited": no budget.
inline int thinking_budget_for(const ThinkingTable &t, const json::Value &r, bool thinking_off) {
  if (const json::Value *b = r.get("thinking_token_budget"); b && b->is_number())
    return b->num < 0 ? -1 : (b->num > INT_MAX ? INT_MAX : static_cast<int>(b->num));
  if (!t.on || thinking_off) return -1;
  const std::string e = request_effort(r);
  if (thinking_effort_off(e)) return -1;
  const std::string key = e.empty() ? "default" : e;
  const auto it = t.by_effort.find(key);
  return it != t.by_effort.end() ? it->second : t.def;
}

}  // namespace xenithium::server
