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
#include <optional>
#include <string>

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
  double free_gib = 0;         // the tightest card's free memory the choice was fitted to
  bool memory_unread = false;  // the free memory cannot hold the load even at the smallest shape: the memory leg was not applied
};

// The default step rows of a load whose gates are (layout, form): `demand_at(rows)` is the load's demand with steps of up
// to `rows` rows (its scratch included), `a` the memory it is fitted to.
//
// The climb asks whether one more shape's scratch still leaves the KV floor whole, which is a question about the room
// beside a load that fits at all. When the reading cannot hold the load at the smallest shape (the cards read as nearly
// full: held by another process, or a run before this one still releasing them), every wider shape fails for a reason that
// is not its scratch, and the default drops to 16 rows (-31 % at c16 against 32 at two cards, measured) on a load that
// then runs fine, because the KV pool is committed after the experts and the capture, from what is really left. The
// memory leg is then not applied and the gates decide; the choice says so (memory_unread, choice_text), and a load that
// does not fit fails in its own words.
template <class DemandAt>
[[nodiscard]] StepRowsChoice resolve_step_rows(WideLayout layout, ExpertForm form, const memory::Available &a, DemandAt &&demand_at) {
  std::optional<bool> readable;  // asked once, when the climb first asks about memory
  bool unread = false;
  const Budget b = step_budget_by(layout, form, [&](int rows) {
    if (!readable) readable = fits_with_floor(demand_at(kShapes.front()), a);
    unread = !*readable;
    return unread || fits_with_floor(demand_at(rows), a);
  });
  return {b, a.tightest_free_gib(), unread};
}

// The banner's words after the rows: the budget and its leg, the free memory, and when the reading could not hold the load
// at the smallest shape, that the memory leg was not applied.
[[nodiscard]] inline std::string choice_text(const StepRowsChoice &c) {
  std::string s = budget_text(c.budget, c.free_gib);
  if (c.memory_unread)
    s += "; the memory leg was NOT applied: the free memory read before the load cannot hold it even at the smallest step shape (the cards are held "
         "by another process or a previous run is still releasing them), so the gates decided";
  return s;
}

}  // namespace xenithium::arch::qwen38
