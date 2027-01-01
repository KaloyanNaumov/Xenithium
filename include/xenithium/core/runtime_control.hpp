// Xenithium · the runtime control's engine-side vocabulary: what a verb asks, what it changes, what a parameter is.
// vLLM's runtime control (POST /runtime_control/<verb>, GET /runtime_control/schema) names its settings in each verb's body; the
// server parses those bodies into CtlArgs (typed, nothing interpreted), the engine validates and applies them between two steps on
// its own thread and answers a CtlResult (what changed, or why not), and a CtlParam describes one setting for the schema (its unit,
// range, value now, whether it can change while serving). The engine's verbs: sched.set, kv.set, eplb.*, debug.set and the engine
// part of defaults.set; spec.set and kv.resize / kv.fit have their own typed calls (core/engine.hpp).
#pragma once

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::core {

struct CtlValue {
  enum class Kind : uint8_t { null, boolean, integer, real, text };
  Kind kind = Kind::null;
  bool b = false;
  int64_t i = 0;
  double d = 0;
  std::string s;

  static CtlValue none() { return {}; }
  static CtlValue boolean(bool v) {
    CtlValue c;
    c.kind = Kind::boolean, c.b = v;
    return c;
  }
  static CtlValue integer(int64_t v) {
    CtlValue c;
    c.kind = Kind::integer, c.i = v;
    return c;
  }
  static CtlValue real(double v) {
    CtlValue c;
    c.kind = Kind::real, c.d = v;
    return c;
  }
  static CtlValue text(std::string v) {
    CtlValue c;
    c.kind = Kind::text, c.s = std::move(v);
    return c;
  }
  bool is_null() const { return kind == Kind::null; }
  bool is_number() const { return kind == Kind::integer || kind == Kind::real; }
  bool is_integer() const { return kind == Kind::integer; }
  double num() const { return kind == Kind::integer ? static_cast<double>(i) : d; }
  bool operator==(const CtlValue &o) const {
    if (kind != o.kind) return is_number() && o.is_number() && num() == o.num();
    switch (kind) {
      case Kind::null: return true;
      case Kind::boolean: return b == o.b;
      case Kind::integer: return i == o.i;
      case Kind::real: return d == o.d;
      case Kind::text: return s == o.s;
    }
    return false;
  }
  bool operator!=(const CtlValue &o) const { return !(*this == o); }
};

using CtlArgs = std::vector<std::pair<std::string, CtlValue>>;

inline const CtlValue *ctl_find(const CtlArgs &a, const std::string &key) {
  for (const auto &kv : a)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

struct CtlChange {
  std::string name;
  CtlValue before, after;
};

// The answer of one verb. ok = applied (changes may be empty: nothing differed). !ok: nothing changed; restart_required says only a
// restart with other flags gets there; invalid says the ask itself is wrong (an unknown key, a wrong type, a number outside what the
// setting ever takes: the server answers 400), else it is a refusal (this engine, now: 409). `extra` carries what a verb reports
// besides changes (a path, a count).
struct CtlResult {
  bool ok = false;
  bool restart_required = false;
  bool invalid = false;
  std::string reason;
  std::vector<CtlChange> changes;
  std::vector<std::pair<std::string, CtlValue>> extra;

  static CtlResult refuse(std::string why, bool restart = false) {
    CtlResult r;
    r.reason = std::move(why), r.restart_required = restart;
    return r;
  }
  static CtlResult bad(std::string why) {
    CtlResult r;
    r.reason = std::move(why), r.invalid = true;
    return r;
  }
};

// One setting as the schema lists it. `verb` is the verb that sets it (the key is `name` without its group prefix); live false =
// not changeable while serving (restart_reason: why / with what) or not in this engine (unavailable).
struct CtlParam {
  std::string name;  // "<part>.<key>", e.g. "sched.max_num_active_seqs"
  std::string type;  // "int" | "float" | "bool" | "str"
  std::string description;
  std::string verb;  // "sched.set"
  std::string unit;
  std::optional<double> lo, hi;
  bool nullable = false;
  bool live = true;
  std::string restart_reason, unavailable;
  std::string no_effect;  // settable, but another setting or the model overrules it now: which one (empty: it acts)
  CtlValue value;  // now
  CtlValue start;  // at start (null: not kept)

  std::string key() const { return name.substr(name.find('.') + 1); }
  std::string part() const { return name.substr(0, name.find('.')); }
};


// ---- reading a verb's arguments (every reader leaves `why` set and returns false on a wrong type or a number out of range) ----------

inline std::string ctl_unknown(const CtlArgs &a, std::initializer_list<const char *> known) {
  for (const auto &kv : a) {
    bool ok = false;
    for (const char *k : known) ok |= kv.first == k;
    if (!ok) {
      std::string list;
      for (const char *k : known) list += (list.empty() ? "" : ", ") + std::string(k);
      return "unknown setting `" + kv.first + "`; known: " + list;
    }
  }
  return {};
}

inline bool ctl_int(const CtlArgs &a, const char *key, int64_t lo, int64_t hi, std::optional<int64_t> &out, std::string &why) {
  const CtlValue *v = ctl_find(a, key);
  if (!v) return true;
  if (!v->is_integer()) return why = std::string(key) + " must be an integer", false;
  if (v->i < lo || v->i > hi) return why = std::string(key) + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got " + std::to_string(v->i), false;
  out = v->i;
  return true;
}

inline bool ctl_num(const CtlArgs &a, const char *key, double lo, double hi, std::optional<double> &out, std::string &why) {
  const CtlValue *v = ctl_find(a, key);
  if (!v) return true;
  if (!v->is_number() || !std::isfinite(v->num())) return why = std::string(key) + " must be a number", false;
  if (v->num() < lo || v->num() > hi) return why = std::string(key) + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got " + std::to_string(v->num()), false;
  out = v->num();
  return true;
}

inline bool ctl_bool(const CtlArgs &a, const char *key, std::optional<bool> &out, std::string &why) {
  const CtlValue *v = ctl_find(a, key);
  if (!v) return true;
  if (v->kind != CtlValue::Kind::boolean) return why = std::string(key) + " must be true or false", false;
  out = v->b;
  return true;
}

inline bool ctl_text(const CtlArgs &a, const char *key, std::initializer_list<const char *> one_of, std::optional<std::string> &out, std::string &why) {
  const CtlValue *v = ctl_find(a, key);
  if (!v) return true;
  if (v->kind != CtlValue::Kind::text) return why = std::string(key) + " must be a string", false;
  if (one_of.size()) {
    bool ok = false;
    std::string list;
    for (const char *k : one_of) ok |= v->s == k, list += (list.empty() ? "" : ", ") + std::string(k);
    if (!ok) return why = std::string(key) + " must be one of " + list + ", got `" + v->s + "`", false;
  }
  out = v->s;
  return true;
}

// A parameter's schema entry, built compactly.
inline CtlParam ctl_param(const char *name, const char *type, const char *verb, const char *description, CtlValue value, const char *unit = "",
                          std::optional<double> lo = std::nullopt, std::optional<double> hi = std::nullopt) {
  CtlParam p;
  p.name = name, p.type = type, p.verb = verb, p.description = description, p.value = std::move(value), p.unit = unit, p.lo = lo, p.hi = hi;
  return p;
}

}  // namespace xenithium::core
