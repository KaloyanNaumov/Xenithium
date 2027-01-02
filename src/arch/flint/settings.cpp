// Xenithium · the flint arch's settings profile (Recursive Flint INT4 on the qwen35 runtime): a DFlash 2 drafter and no
// MTP layer, 8-row steps, decode step graphs always on, rotary attention inside its windows only.
#include "xenithium/arch/flint/settings.hpp"

#include <vector>

#include "xenithium/arch/qwen35/settings.hpp"

namespace xenithium::arch::flint {

namespace st = settings;

namespace {

// The rows of each of its steps (one per stream without drafts).
constexpr double kStepRows = 8;

std::vector<st::Rule> own_rules() {
  const st::Condition block_drafter = st::all_of({st::is("XEN_DRAFTER", "1"), st::set("XEN_DRAFTER_MODEL")});
  return {
      {.id = "step-graphs.always-on", .keys = {"XEN_STEP_GRAPHS"}, .when = st::never(), .why = "flint always replays step graphs (XEN_GRAPHS)"},
      {.id = "drafter.needs-block-drafter", .keys = {"XEN_DRAFTER"}, .when = st::set("XEN_DRAFTER_MODEL"),
       .why = "flint has no MTP layer: needs a DFlash drafter (XEN_DRAFTER_MODEL)"},
      {.id = "drafter.switches-need-block-drafter", .keys = {"XEN_DRAFTER_DEFER", "XEN_DRAFTER_CUT", "XEN_DRAFT_DEPTHS", "XEN_ADAPTIVE_DEPTH"},
       .when = block_drafter, .why = "needs the DFlash drafter (XEN_DRAFTER on + XEN_DRAFTER_MODEL)"},
      {.id = "mtp-depth.no-mtp-layer", .keys = {"XEN_MTP_DEPTH"}, .when = st::never(), .why = "no MTP layer"},
      // its steps hold 8 rows whatever XEN_STEP_ROWS says (8: the generic rule says it)
      {.id = "step-rows.eight-rows-always", .kind = st::RuleKind::refuses, .keys = {"XEN_STEP_ROWS"},
       .when = st::all_of({st::is_not("XEN_STEP_ROWS", "8"), st::at_least("XEN_SLOTS", kStepRows + 1)}), .why = "8-row steps hold at most 8 streams: XEN_SLOTS 1..8"},
  };
}

}  // namespace

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = qwen35::runtime_profile({.arch = "flint", .step_graph_switch = false, .fixed_rows = true});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::int4_prefill_numerics, C::block_drafter, C::drafter_switch, C::dense_step, C::gqa_prefill, C::step_graphs, C::deny_tokens};
  p.windowed_rotary = true;
  qwen35::refuse_dense27_features(p);
  std::vector<st::Rule> rules = own_rules();
  rules.insert(rules.end(), p.rules.begin(), p.rules.end());
  p.rules = std::move(rules);
  return p;
}

}  // namespace xenithium::arch::flint
