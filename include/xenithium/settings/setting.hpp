// Xenithium · one server setting as data: its name, flag, type, bounds, the serve::Options field it fills, what a
// runtime must have to read it, and its description. The catalog (catalog.hpp) holds every entry; the server's flags,
// the docs tables, the launcher's rows and the JSON schema are generated from it.
#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

#include "xenithium/serve/options.hpp"

namespace xenithium::settings {

enum class Kind : uint8_t { integer, duration, real, toggle, choice, path, text, int_list, choice_list };

// Display order of the front ends.
enum class Group : uint8_t { model_network, capacity, speculative, prompt, numerics, trained_select, sampling, queue, runtime, diagnostics, adapters };
inline constexpr int kGroupCount = 11;

// What a non-default value does to the output bits.
enum class Output : uint8_t { same, numerics, run_to_run };

// How the server receives the value: a command-line flag; read from its environment; not at all (a front end's own).
enum class Delivery : uint8_t { flag, environment, front_end };

// The per-model file a front end saves the setting in: the setup's file (models/<id>.tp<N>.env) or the model's.
enum class FileScope : uint8_t { setup, model };

// Which picker a front end opens for a path and what "exists" means for it.
enum class PathRole : uint8_t { none, directory, created_directory, file, program, checkpoint, mtp, block_drafter, select_bank, ranking };

// What a runtime has that a setting may need. A capability names a feature, never a model; it exists when it gates
// two settings or more, or two archs or more have it. `arch_listed`: no runtime has it; a setting that needs it applies
// only where an arch profile lists the key in `reads` (a one-setting one-arch oddity).
enum class Capability : uint8_t {
  arch_listed,
  dense_runtime_cards,
  moe_runtime_cards,
  expert_tiering,
  moe_numerics,
  qsa_prompt,
  layer_pipeline,
  page_select,
  trained_select,
  decode_numerics,
  segment_rows,
  int4_prefill_gemm,
  int4_prefill_numerics,
  two_stage_head,
  lm_head_formats,
  block_drafter,
  drafter_switch,
  two_drafters,
  draft_trees,
  draft_scheduling,
  onednn_prefill,
  vision,
  kv_lend,
  kv_offload,
  dense_step,
  gqa_prefill,
  adapters,
  yarn,
  step_graphs,
  expert_store,  // glm53, deepseek41: the routed experts are read through the IQ expert store (--expert-store-config)
  tower_placement,  // qwen38: the vision tower can wait in host memory and come up on need (--vision-tower dynamic; needs an extensible KV pool)
  resume_align,
  deny_tokens,
};
inline constexpr int kCapabilityCount = 33;

class Capabilities {
 public:
  constexpr Capabilities() = default;
  constexpr Capabilities(std::initializer_list<Capability> caps) {
    for (const Capability c : caps) bits_ |= bit(c);
  }
  [[nodiscard]] constexpr bool has(Capability c) const { return (bits_ & bit(c)) != 0; }
  [[nodiscard]] constexpr bool covers(Capabilities need) const { return (bits_ & need.bits_) == need.bits_; }
  [[nodiscard]] constexpr bool empty() const { return bits_ == 0; }

 private:
  static constexpr uint64_t bit(Capability c) { return uint64_t{1} << static_cast<unsigned>(c); }
  uint64_t bits_ = 0;
};

// What the server does with a non-default value of a setting it does not read now: says so once and goes on, or refuses.
enum class Unsupported : uint8_t { ignored, refused };

// A value of a closed list (Kind::choice) or a suggestion (other kinds) and what a front end shows for it.
struct Choice {
  std::string_view value{};
  std::string_view name{};  // empty = the value itself
};

inline constexpr double kUnbounded = std::numeric_limits<double>::infinity();

// A value of the setting's type that is refused with its own reason (XEN_KV_POOL_TOKENS 0: the removed per-slot layout).
struct RefusedValue {
  std::string_view value{};
  std::string_view why{};
};

struct Bounds {
  double lo = -kUnbounded, hi = kUnbounded;  // integer / real / int_list items
  int64_t multiple_of = 0;  // integer: 0 = any
  std::span<const Choice> choices{};  // choice: the closed list; choice_list: its items' closed list; other kinds: suggestions
  std::span<const std::string_view> words{};  // accepted beside the type ("auto", "self")
  std::span<const RefusedValue> refused{};
  bool empty_ok = false;  // empty = unset (the description says what that means); a text without it must not be empty
  bool zero_is_off = false;  // integer: 0 accepted below `lo` (0 | 32..4096)
  bool lo_open = false, hi_open = false;  // the bound itself is outside (top_p in (0, 1])
  int max_items = 0;  // int_list / choice_list: the most items (0 = any)
};

// The C++ type of the serve::Options field an entry binds (the test checks it against the kind).
enum class FieldType : uint8_t { none, int32, int64, real, boolean, text };

// Typed access to one serve::Options field; both null = no field (Delivery::environment / front_end).
struct Binding {
  std::string (*get)(const serve::Options &) = nullptr;
  bool (*set)(serve::Options &, std::string_view text) = nullptr;  // false: the text is not a value of the field's type
  const void *(*field)(const serve::Options &) = nullptr;  // the field's address (the test counts distinct fields)
  FieldType type = FieldType::none;
};

// ---- strict value text <-> field (the whole text; "abc" for a number is not 0) ----
template <class T>
[[nodiscard]] bool parse_value(std::string_view s, T &out) {
  if constexpr (std::is_same_v<T, std::string>) {
    out.assign(s);
    return true;
  } else if constexpr (std::is_same_v<T, bool>) {
    if (s == "1") return out = true, true;
    if (s == "0") return out = false, true;
    return false;
  } else {
    if (s.empty()) return false;
    T v{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size()) return false;
    if constexpr (std::is_floating_point_v<T>)
      if (!std::isfinite(v)) return false;
    out = v;
    return true;
  }
}

// Duration text for a seconds field: a whole number of seconds, or an integer with s / m / h / d
// (24h = 86400). Rejects signs, fractions, unknown suffixes and overflow.
[[nodiscard]] inline bool parse_duration_seconds(std::string_view s, int64_t &out) {
  if (s.empty()) return false;
  size_t i = 0;
  uint64_t n = 0;
  constexpr uint64_t kMax = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
    const uint64_t d = static_cast<uint64_t>(s[i] - '0');
    if (n > (kMax - d) / 10) return false;
    n = n * 10 + d;
    ++i;
  }
  if (i == 0) return false;
  uint64_t mult = 1;
  if (i < s.size()) {
    const char c = s[i++];
    if (i != s.size()) return false;
    if (c == 's') mult = 1;
    else if (c == 'm') mult = 60;
    else if (c == 'h') mult = 3600;
    else if (c == 'd') mult = 86400;
    else return false;
  }
  if (n > kMax / mult) return false;
  out = static_cast<int64_t>(n * mult);
  return true;
}


template <class T>
[[nodiscard]] std::string format_value(const T &v) {
  if constexpr (std::is_same_v<T, std::string>) {
    return v;
  } else if constexpr (std::is_same_v<T, bool>) {
    return v ? "1" : "0";
  } else if constexpr (std::is_floating_point_v<T>) {
    char buf[64];
    const auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
    return ec == std::errc() ? std::string(buf, end) : std::string();
  } else {
    return std::to_string(v);
  }
}

namespace detail {
template <class M>
struct member_of;
template <class C, class T>
struct member_of<T C::*> {
  using type = T;
};
template <class T>
consteval FieldType field_type() {
  if constexpr (std::is_same_v<T, int>) return FieldType::int32;
  else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, long long>) return FieldType::int64;
  else if constexpr (std::is_same_v<T, double>) return FieldType::real;
  else if constexpr (std::is_same_v<T, bool>) return FieldType::boolean;
  else return FieldType::text;
}
}  // namespace detail

template <class T>
concept BindableField = std::is_same_v<T, int> || std::is_same_v<T, int64_t> || std::is_same_v<T, long long> || std::is_same_v<T, double> ||
                        std::is_same_v<T, bool> || std::is_same_v<T, std::string>;

// The binding of one serve::Options member.
template <auto Member>
  requires std::is_member_object_pointer_v<decltype(Member)> && BindableField<typename detail::member_of<decltype(Member)>::type>
constexpr Binding bind() {
  using T = typename detail::member_of<decltype(Member)>::type;
  return {.get = [](const serve::Options &o) { return format_value(o.*Member); },
          .set = [](serve::Options &o, std::string_view s) { return parse_value(s, o.*Member); },
          .field = [](const serve::Options &o) -> const void * { return &(o.*Member); },
          .type = detail::field_type<T>()};
}

// A number member whose sentinel `Sentinel` is spelled "auto" (XEN_KV_POOL_TOKENS: -1 = auto).
template <auto Member, auto Sentinel>
  requires std::is_member_object_pointer_v<decltype(Member)> && std::is_arithmetic_v<typename detail::member_of<decltype(Member)>::type>
constexpr Binding bind_auto() {
  using T = typename detail::member_of<decltype(Member)>::type;
  return {.get = [](const serve::Options &o) { return o.*Member == Sentinel ? std::string("auto") : format_value(o.*Member); },
          .set = [](serve::Options &o, std::string_view s) {
            if (s == "auto") return o.*Member = Sentinel, true;
            return parse_value(s, o.*Member);
          },
          .field = [](const serve::Options &o) -> const void * { return &(o.*Member); },
          .type = detail::field_type<T>()};
}

// An integer member whose 0 may also be written "auto" (XEN_STEP_ROWS: 0 = the model's own default); it reads back as 0.
template <auto Member>
  requires std::is_member_object_pointer_v<decltype(Member)> && std::is_integral_v<typename detail::member_of<decltype(Member)>::type>
constexpr Binding bind_auto_is_zero() {
  using T = typename detail::member_of<decltype(Member)>::type;
  return {.get = [](const serve::Options &o) { return format_value(o.*Member); },
          .set = [](serve::Options &o, std::string_view s) {
            if (s == "auto") return o.*Member = T{0}, true;
            return parse_value(s, o.*Member);
          },
          .field = [](const serve::Options &o) -> const void * { return &(o.*Member); },
          .type = detail::field_type<T>()};
}

// A seconds field that also accepts duration suffixes (s, m, h, d).
template <auto Member>
  requires std::is_member_object_pointer_v<decltype(Member)> && std::is_integral_v<typename detail::member_of<decltype(Member)>::type>
constexpr Binding bind_duration() {
  using T = typename detail::member_of<decltype(Member)>::type;
  return {.get = [](const serve::Options &o) { return format_value(o.*Member); },
          .set = [](serve::Options &o, std::string_view s) { return parse_duration_seconds(s, o.*Member); },
          .field = [](const serve::Options &o) -> const void * { return &(o.*Member); },
          .type = detail::field_type<T>()};
}

struct Setting {
  std::string_view key{};  // "XEN_SLOTS"; empty for a flag-only entry
  std::string_view flag{};  // "--slots"; empty unless Delivery::flag
  std::string_view label{};  // "Slots"
  Group group = Group::runtime;
  Kind kind = Kind::text;
  Bounds bounds{};
  std::span<const Choice> names{};  // display names of values outside the list ("" -> "auto (as many as fit)")
  Binding bind{};
  std::string_view unit{};  // "seq", "tokens", "GiB/card", "ms"
  std::string_view value_hint{};  // the flag's value in --help ("N", "auto|N", "DIR"); empty = from the kind and bounds
  Delivery delivery = Delivery::flag;
  bool presence_flag = false;  // a flag without a value: given = 1 (--stub)
  Capabilities needs{};  // what a runtime must have to read it; none = every model
  Unsupported unsupported = Unsupported::ignored;  // a non-default value on a runtime without `needs`
  Output output = Output::same;
  bool moves_memory = false;  // the memory plan reads it
  bool stub_reads = false;  // read behind --stub too
  bool hidden = false;  // present and honoured, not listed by front ends unless asked (listed())
  FileScope file = FileScope::setup;
  PathRole path = PathRole::none;
  // The default when it is not the field's initialiser: an unbound entry's, or a word / path the resolver turns into the
  // field's value (XEN_HOT_RANK auto, XEN_HOT empty = as many as fit).
  std::optional<std::string_view> default_text{};
  std::string_view default_note{};  // the docs' default cell when words are needed
  std::string_view brief{};  // the description: help panel and docs row
  std::string_view docs{};  // the docs cell when it is not the brief; empty = the brief
  std::span<const std::string_view> former_keys{};  // older names, accepted with a notice
  // Other spellings with the SAME meaning (decision D4: where this engine has a native name, the native name stays canonical and
  // vLLM's is an alias; where the meaning differs there is no alias). Accepted without a notice; the docs and --help show them
  // beside the native name; both spellings in one command line, file layer or environment are refused.
  std::span<const std::string_view> flag_aliases{};  // "--max-num-seqs" for "--slots"
  std::span<const std::string_view> key_aliases{};  // a key in a settings file or the environment

  // The name a value of this setting is stored under: the key, or the flag for a flag-only entry.
  [[nodiscard]] constexpr std::string_view id() const { return key.empty() ? flag : key; }
  [[nodiscard]] constexpr bool bound() const { return bind.get != nullptr; }
  // `f` is this setting's flag or one of its aliases.
  [[nodiscard]] constexpr bool has_flag(std::string_view f) const {
    if (!flag.empty() && flag == f) return true;
    for (const std::string_view a : flag_aliases)
      if (a == f) return true;
    return false;
  }
  // `k` is one of the names a file or the environment may use for it besides the id: an alias (no notice) or a former key.
  [[nodiscard]] constexpr bool has_alias_key(std::string_view k) const {
    for (const std::string_view a : key_aliases)
      if (a == k) return true;
    return false;
  }
  [[nodiscard]] constexpr bool has_former_key(std::string_view k) const {
    for (const std::string_view a : former_keys)
      if (a == k) return true;
    return false;
  }
};

[[nodiscard]] std::string_view kind_name(Kind k);
[[nodiscard]] std::string_view output_name(Output o);
[[nodiscard]] std::string_view delivery_name(Delivery d);
[[nodiscard]] std::string_view path_role_name(PathRole p);
[[nodiscard]] std::string_view capability_name(Capability c);

}  // namespace xenithium::settings
