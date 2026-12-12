// Xenithium · qwen38's default step rows, resolved after the memory plan's fit: the one function --plan and the load both
// call. The gates (step_budget.hpp) set the widest shape the default may take; each shape from the smallest up is then
// planned as the load would size it (the demand with that shape's scratch) and fitted to the cards' free memory
// (memory::fit), and the climb stops at the first shape whose plan refuses or leaves the KV pool below its floor.
// Nothing here opens a device: the demand is the checkpoint's headers and the options, the free memory is sysman's
// reading (memory::read_available), so the load (before it opens the cards) and --plan (offline) take the same inputs
// and give the same rows.
#pragma once

#include <algorithm>
#include <cstdint>

#include "xenithium/arch/qwen38/step_budget.hpp"
#include "xenithium/memory/plan.hpp"

namespace xenithium::arch::qwen38 {

// The KV pool a plan must still hold for a shape to pass: the pool the load cannot do with less. A pool of a set size
// is that size; per-slot, every slot's context; the auto pool of a dense card, one max context; the auto pool of a MoE
// card, its least (it grows past it only into room every routed expert leaves, which the scratch may take back).
// Hot experts are not part of the floor: a shape that costs experts their VRAM costs decode speed, not the pool.
[[nodiscard]] inline int64_t kv_floor_tokens(const memory::Demand &d) {
  const int64_t page = std::max<int64_t>(1, d.kv.page_tokens);
  const auto whole_pages = [page](int64_t tokens) { return (tokens + page - 1) / page * page; };
  const int64_t all = static_cast<int64_t>(d.slots) * whole_pages(d.context);
  switch (d.kv.sizing) {
    case memory::PoolSizing::fixed: return whole_pages(d.kv.asked_tokens);
    case memory::PoolSizing::per_slot: return all;
    case memory::PoolSizing::vram_left: return whole_pages(d.context);
    case memory::PoolSizing::after_experts: return std::min(whole_pages(d.kv.least_tokens), all);
  }
  return all;
}

// Whether a load at the demand fits the memory with its KV floor whole.
[[nodiscard]] inline bool fits_with_floor(const memory::Demand &d, const memory::Available &a) {
  const memory::Plan p = memory::fit(d, a);
  return p.vram_refusal() == nullptr && p.kv_tokens >= kv_floor_tokens(d);
}

struct StepRowsChoice {
  Budget budget{};
  double free_gib = 0;  // the tightest card's free memory the choice was fitted to
};

// The default step rows of a load whose gates are (layout, form): `demand_at(rows)` is the load's demand with steps of up
// to `rows` rows (its scratch included), `a` the memory it is fitted to.
template <class DemandAt>
[[nodiscard]] StepRowsChoice resolve_step_rows(WideLayout layout, ExpertForm form, const memory::Available &a, DemandAt &&demand_at) {
  return {step_budget_by(layout, form, [&](int rows) { return fits_with_floor(demand_at(rows), a); }), a.tightest_free_gib()};
}

}  // namespace xenithium::arch::qwen38
