// Xenithium · qwen38's step budget: how many rows a decode step may carry, and how many streams a slot table holds. One
// function over the compiled step shapes, the room the card has for their scratch, the KV pool's floor and the gates
// that still stand; no card count appears in it except where the gate table names the layout a card count gives.
//
// A shape (16, 32, 64, 128 rows) costs scratch (runtime_vram.hpp's plan: 0.42 GiB per card at 64 rows) that comes out of
// the KV pool, so the default is the largest shape whose scratch leaves the pool's floor whole. Whether it does is the
// memory plan's own fit of the load at that shape (step_rows_fit.hpp), asked after the gates have set the ceiling. A gate is a statement
// about a path nobody has run (or a kernel's limit), keyed by what the path needs: the layout the step's rows run in
// (WideLayout) and the experts' form. Lifting one is editing its row of kGates.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen38 {

// How a wide step's rows (past 32) run on the cards, which the card count decides and nothing else does.
enum class WideLayout : uint8_t {
  single_card,  // no peer: nothing sums a wide step's rows
  every_card,   // every card runs every row, a peer wire sums them (the pair wire)
  by_owner,     // each row runs on one card, the owner sums combine them (the four-card wire)
};
inline constexpr int kOwnerRowsCards = 4;  // cards from which rows run by owner (kernels::kWireCardsMax; model.cpp checks it)
[[nodiscard]] constexpr WideLayout wide_layout_of(int cards) {
  return cards >= kOwnerRowsCards ? WideLayout::by_owner : cards >= 2 ? WideLayout::every_card : WideLayout::single_card;
}

// The routed experts' form, as far as the caller knows it: `unknown` (settings are judged before the checkpoint is
// read) passes every gate that is about a form.
enum class ExpertForm : uint8_t { unknown, int4, w8 };

// A limit on the rows of a step. `explicit_max`: the most an explicit --step-rows may ask (0 = no limit from this gate).
// `auto_max`: the most the default takes (0 = none): a default stays narrow where wide steps are opt-in until they are
// measured there. A gate holds where its layout matches (any_layout: every layout) and its form is the experts' (any_form:
// every form). kernel_limit: the row is a kernel's guard, not an untested path: no device test lifts it, a kernel does.
struct Gate {
  std::string_view name;
  WideLayout layout;
  bool any_form;
  ExpertForm form;
  int explicit_max;
  int auto_max;
  std::string_view why;
  bool any_layout = false;
  bool kernel_limit = false;
};

// The gates. Edit a row to lift it (the device test that justifies the edit comes first):
//   every-card-64-unmeasured: where every card runs every row the default stops at 32 rows (SR measured 16 and 32 rows at
//     two cards: +13..+29 % from 16 streams); the 64-row shape's device test (TF-3a: moe_decode at 64 rows, int4, two cards, against the
//     32-row run and the four-card owner run) and its measured c16 / c32 move auto_max.
//   single-card-default-unmeasured: one card's default stays 16 rows: no c16 / c32 run is on record there (an explicit ask
//     takes up to 128: every launch of a step is local).
//   owner-rows-8bit-untested: the 8-bit kernels have no device test on the owner layout above 32 rows.
//   owner-rows-128-opt-in: the default stops at 64 where rows run by owner; 128 is asked for (--step-rows 128).
//   w8-experts-64-rows-kernel: a KERNEL LIMIT, not an untested path: moe_decode refuses 8-bit experts' steps above 64 rows.
// The other kernel limit, the int4 GDN projections' 32 rows, depends on options and is checked by the model (kW4GemmRows).
inline constexpr std::array<Gate, 5> kGates = {{
    {"w8-experts-64-rows-kernel", WideLayout::single_card, false, ExpertForm::w8, kernels::kStepRows64, 0,
     "moe_decode takes FP8 / int8 experts' steps of 64 rows at most (the w8 guard in kernels/moe/moe.cpp)", true, true},
    {"single-card-default-unmeasured", WideLayout::single_card, true, ExpertForm::unknown, 0, kernels::kStepRows16,
     "one card's default stays at the 16-row shape: 32 and 64 rows were measured at two and four cards only"},
    {"owner-rows-128-opt-in", WideLayout::by_owner, true, ExpertForm::unknown, 0, kernels::kStepRows64,
     "the 128-row shape's gain was measured from 48 streams (step_model.hpp), at twice the 64-row shape's scratch: it is asked for"},
    {"every-card-64-unmeasured", WideLayout::every_card, true, ExpertForm::unknown, 0, kernels::kStepRows32,
     "every card runs every row of a wide step: 32 rows are measured at two cards (+13..+29 % from 16 streams), 64 have no device run on record"},
    {"owner-rows-8bit-untested", WideLayout::by_owner, false, ExpertForm::w8, kernels::kStepRows32, 0,
     "four cards run a wide step's rows by owner and the 8-bit kernels have no device test on that layout"},
}};

// Kernel limits on a card's rows (the guard that throws is named; a gate's device test does not lift these, a kernel does).
// The model checks them where the cards run every row of a step (single_card, every_card).
inline constexpr int kW4GemmRows = kernels::kStepRows32;  // w4a16_gemm_rows / _swiglu: "rows 1..32" (w4a16_gemm.cpp): the int4 GDN projections and the MTP head

// The compiled step shapes, ascending. A step's capacity is one of them (ModelOptions::step_rows_cap: 32 is the model's
// own floor, wider ones are asked for).
inline constexpr std::array<int, 4> kShapes = {kernels::kStepRows16, kernels::kStepRows32, kernels::kStepRows64, kernels::kMaxRows};

// The compiled shape after `rows` (the widest when there is none).
[[nodiscard]] constexpr int next_shape_after(int rows) {
  for (const int s : kShapes)
    if (s > rows) return s;
  return kShapes.back();
}

struct ShapeCost {
  int rows;
  uint64_t scratch_bytes;  // the step buffers of this shape on a card, beyond the smallest shape's (runtime_vram.hpp)
};

struct BudgetInput {
  WideLayout layout = WideLayout::every_card;
  ExpertForm form = ExpertForm::unknown;
  // What the shapes cost, ascending; empty or a shape missing = no cost known for it (it passes the memory leg).
  std::span<const ShapeCost> costs{};
  // The card's room for scratch and the KV floor together; nullopt = not measured (the memory leg passes).
  std::optional<uint64_t> free_bytes{};
  uint64_t kv_floor_bytes = 0;
};

struct Budget {
  int rows = kernels::kStepRows16;     // the largest shape the budget allows
  const Gate *gate = nullptr;          // the gate that set the ceiling; nullptr when the shapes or the memory did
  bool memory_limited = false;         // a wider shape would have passed the gates and not the memory leg
  int gate_rows = kernels::kMaxRows;   // the ceiling the gates alone give (what the budget would be with room to spare)
};

[[nodiscard]] constexpr bool gate_holds(const Gate &g, WideLayout layout, ExpertForm form) {
  return (g.any_layout || g.layout == layout) && (g.any_form || g.form == form);
}

// The most an explicit --step-rows may ask: the tightest explicit_max of the gates that hold (the widest shape when
// none does). `gate` names the one that set it.
[[nodiscard]] constexpr Budget explicit_budget(WideLayout layout, ExpertForm form) {
  Budget b{.rows = kShapes.back()};
  for (const Gate &g : kGates)
    if (gate_holds(g, layout, form) && g.explicit_max > 0 && g.explicit_max < b.rows) b.rows = g.explicit_max, b.gate = &g;
  return b;
}

// The default (--step-rows 0): the largest compiled shape that the gates' explicit and default ceilings allow and for
// which `fits(rows)` holds (the memory leg: the shape's scratch leaves the KV pool its floor in the room the card has).
// The ladder of shapes is climbed from the smallest: the first gate or the first shape that does not fit stops it, and
// the Budget says which of the two did. Never below the smallest shape (the model's own floor, not asked of `fits`), and
// `fits` is not asked of a shape past the gates' ceiling.
template <class Fits>
[[nodiscard]] constexpr Budget step_budget_by(WideLayout layout, ExpertForm form, Fits &&fits) {
  Budget ceiling = explicit_budget(layout, form);
  for (const Gate &g : kGates)
    if (gate_holds(g, layout, form) && g.auto_max > 0 && g.auto_max < ceiling.rows) ceiling.rows = g.auto_max, ceiling.gate = &g;
  Budget out{.rows = kShapes.front(), .gate = nullptr, .memory_limited = false, .gate_rows = ceiling.rows};
  for (const int shape : kShapes) {
    if (shape > ceiling.rows) {
      out.gate = ceiling.gate;
      break;
    }
    if (shape != kShapes.front() && !fits(shape)) {
      out.memory_limited = true;
      break;
    }
    out.rows = shape;
  }
  return out;
}

// The same over a table: the shapes' scratch, the card's room for scratch and the KV floor together.
[[nodiscard]] constexpr Budget step_budget(const BudgetInput &in) {
  return step_budget_by(in.layout, in.form, [&](int shape) {
    if (!in.free_bytes) return true;
    for (const ShapeCost &c : in.costs)
      if (c.rows == shape && c.scratch_bytes + in.kv_floor_bytes > *in.free_bytes) return false;
    return true;
  });
}

// The banner's words after the rows: the budget, which leg set it (a gate, the memory, or neither: the widest shape),
// and the free VRAM it was weighed against when that is known.
[[nodiscard]] inline std::string budget_text(const Budget &b, std::optional<double> free_gib = std::nullopt) {
  std::string s = "budget " + std::to_string(b.rows);
  if (b.memory_limited)
    s += ", decided by memory: the " + std::to_string(next_shape_after(b.rows)) +
         "-row shape's scratch would cut the KV pool below its floor (the gates allow " + std::to_string(b.gate_rows) + ")";
  else if (b.gate)
    s += ", gate " + std::string(b.gate->name);
  else
    s += ", the widest shape";
  if (free_gib) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "; %.2f GiB free per card", *free_gib);
    s += buf;
  }
  return s;
}

// The words a refusal ends with: "128 rows exceeds the budget: 64 (every-card-64-unmeasured: ...)".
[[nodiscard]] inline std::string exceeds_budget_text(int asked, const Budget &b, std::string_view what = "rows") {
  std::string s = std::to_string(asked) + " " + std::string(what) + " exceeds the budget: " + std::to_string(b.rows);
  if (b.gate) s += " (" + std::string(b.gate->name) + ": " + std::string(b.gate->why) + ")";
  return s;
}

// ---- the ladder: the budget a step takes by its sequences ----
// A step of fewer sequences than a shape's rung keeps the narrower shape's budget (its drafts per sequence and layouts are
// that shape's), so few streams keep their narrow steps under a wide capacity. MEASURED ON FOUR CARDS (TP4) ONLY: the
// other card counts take the same breakpoints until they are measured there. Two cards' default (32 rows) runs the 6-stream
// rung: a fixed 32-row step measured +13..+29 % at 16-32 streams and -15 % at 8 streams on prose, so where two cards'
// rung belongs is open (one row of a table to move).
//   32: from 6 sequences.
//   64: from 9. Served, 9 / 10 / 12 streams decode +3 / +3 / +19 % per stream on it, 7 and 8 streams lose (their steps
//       grow by more than their tokens).
//   128: from 48. Two rows each, where the 64-row budget leaves most of them without a draft. Served at 64 slots, decode
//       per stream on it against the 64-row budget: 52 / 56 / 64 streams +10 / +14 / +15 %, 48 streams a tie (-3..+5 %
//       over five pairs of runs, +1 % in all streams together); 44 streams lose 5 % (88 rows: the 128-row shape costs
//       4.4 ms over the 64-row step before its rows pay). 36-42 streams gain 2-8 % at three rows each, but a budget that
//       returns to 64 rows for 43-47 loses at every edge (36 / 44 streams -2 / -4 %): as requests come and go the step
//       crosses it, and the drafts made for the other budget are dropped.
struct LadderRung {
  int shape;
  int from;  // sequences
};
inline constexpr std::array<LadderRung, 4> kLadder = {{{kernels::kStepRows16, 0}, {kernels::kStepRows32, 6}, {kernels::kStepRows64, 9}, {kernels::kMaxRows, 48}}};

// The rows of a step of `sequences` sequences when the model runs `step_rows` (4, 8, 16, 32, 64 or 128): the widest
// rung at or under it that the sequences reach; the narrow shapes (up to 16) have no ladder.
[[nodiscard]] constexpr int ladder_rows_at(int step_rows, int sequences) {
  if (step_rows <= kLadder.front().shape) return step_rows;
  int rows = kLadder.front().shape;
  for (const LadderRung &r : kLadder)
    if (r.shape <= step_rows && sequences >= r.from) rows = r.shape;
  return rows;
}

// ---- the rows from which a decode step runs by owner ----
// `dflt` (model.hpp kDecOwnerMinRows) unless `asked` is above 0 (XEN_DEC_OWNER_MIN_ROWS, a card-window knob for the four-card
// round: a step of fewer rows runs every row on every card). Clamped to the least a step by owner needs (a row for every
// card) and one past the widest shape (never by owner). The mode stays a function of the step's rows alone.
[[nodiscard]] constexpr int dec_owner_min_rows(long long asked, int dflt) {
  if (asked <= 0) return dflt;
  return static_cast<int>(asked < kOwnerRowsCards ? kOwnerRowsCards : asked > kernels::kMaxRows + 1 ? kernels::kMaxRows + 1 : asked);
}

// ---- slots ----
// The streams a slot table holds: the segment records of the kernels' launches are sized by kMaxSegs on every layout (every
// qwen38 table is: model_internal.hpp, drafter.cpp, the step's seg_words_). The 16 the two-card and one-card setups stopped at
// was qwen35's table size (kSegs16), never qwen38's.
[[nodiscard]] constexpr int slot_budget() { return kernels::kMaxSegs; }

}  // namespace xenithium::arch::qwen38
