// Xenithium · the llama arch's settings profile (Nanbeige4.3 on the qwen35 runtime): no drafter, dense attention, the
// zero-point int4 matrices' dequantised prefill.
#include "xenithium/arch/llama/settings.hpp"

#include "xenithium/arch/qwen35/settings.hpp"

namespace xenithium::arch::llama {

namespace st = settings;

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = qwen35::runtime_profile({.arch = "llama", .drafts = false});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::lm_head_formats, C::dense_step, C::gqa_prefill, C::adapters, C::yarn, C::deny_tokens};
  qwen35::refuse_dense27_features(p);
  p.rules.insert(p.rules.begin(), st::Rule{.id = "mtp-depth.no-mtp-layer", .keys = {"XEN_MTP_DEPTH"}, .when = st::never(), .why = "no MTP layer"});
  return p;
}

}  // namespace xenithium::arch::llama
