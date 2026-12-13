// Xenithium · request fields a vLLM client sends under another name. Header-only, so the host gate drives the very code the
// server runs.
//
// The rule (decision D4): where this engine already has a native name for a request field, the native name stays canonical
// and vLLM's is accepted with the same meaning; a request that gives both spellings is refused with a 400 naming both. Only
// the names the engine's real clients send are listed (the Han mask in vllm_xargs, vLLM's structured_outputs members).
#pragma once

#include <optional>
#include <string_view>

#include "xenithium/util/json.hpp"

namespace xenithium::server::compat {

// A request field as this engine names it and as vLLM names it ("a" = a top-level field, "a.b" = a member of the object a).
struct FieldAlias {
  std::string_view native, vllm;
};

inline constexpr FieldAlias kFieldAliases[] = {
    {"cjk_mask", "vllm_xargs.cjk_mask"},  // the Han mask: ours is a top-level field, the vLLM line sends it in vllm_xargs
    {"xen_speculative", "vllm_xargs.xen_speculative"},  // the per-request drafting opt-out: Xenithium's own field, carried in vllm_xargs by clients that only have that
    {"guided_json", "structured_outputs.json"},  // vLLM's current spelling of its own guided_json
    {"guided_choice", "structured_outputs.choice"},
};

// The member at `path` ("a" or "a.b"); nullptr when it is absent or null (null = not given, as everywhere in the parser).
inline const json::Value *field_at(const json::Value &r, std::string_view path) {
  const size_t dot = path.find('.');
  const json::Value *v = r.get(path.substr(0, dot));
  if (dot != std::string_view::npos) v = v && v->is_object() ? v->get(path.substr(dot + 1)) : nullptr;
  return v && !v->is_null() ? v : nullptr;
}

// The first pair of spellings the request gives together.
inline std::optional<FieldAlias> duplicate_spelling(const json::Value &r) {
  for (const FieldAlias &a : kFieldAliases)
    if (field_at(r, a.native) && field_at(r, a.vllm)) return a;
  return std::nullopt;
}

}  // namespace xenithium::server::compat
