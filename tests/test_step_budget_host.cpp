// Xenithium · gate step-budget-host: qwen38's step budget (arch/qwen38/step_budget.hpp), the same code the server and
// the model run. Written for this engine. Host only.
// step_budget is a pure function over (the shapes' costs, the room, the KV floor, the gates): the table below is its
// expected output for one, two and four cards with int4 and 8-bit experts, with the memory leg unmeasured (the gates alone) and
// measured as a table (the server fits the plan instead: step-rows-fit-host). The gates stand by name; an explicit ask
// past the budget is refused in words that name it; the ladder takes the rungs it took before it was a table.
#include <array>
#include <cstdio>
#include <string>

#include "xenithium/arch/qwen38/step_budget.hpp"
#include "xenithium/kernels/rows.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

namespace q = xenithium::arch::qwen38;
namespace k = xenithium::kernels;

constexpr uint64_t kMiB = 1ull << 20;
// The scratch the shapes add on a card (plan(): 0.42 GiB at 64 rows, twice that at 128).
constexpr std::array<q::ShapeCost, 4> kCosts = {{{16, 0}, {32, 90 * kMiB}, {64, 430 * kMiB}, {128, 860 * kMiB}}};

const char *gate_name(const q::Budget &b) { return b.gate ? b.gate->name.data() : "-"; }

struct Row {
  int cards;
  q::ExpertForm form;
  int auto_rows;        // step_budget, memory unmeasured
  const char *gate;     // the gate that set it ("-": none)
  int explicit_rows;    // the most an explicit --step-rows takes
};

void budget_table() {
  using F = q::ExpertForm;
  // TP4 int4: 64 (today's default), 128 only asked for. TP2: 32 by default (measured), 64 asked for with either form of
  // experts (TF-3a: the int4 gate is gone). TP1: 16, 32 asked for. TP4 with 8-bit experts: the owner layout's untested
  // 8-bit kernels hold the budget at 32 (the load refused today's 64 there).
  const Row rows[] = {
      {4, F::int4, 64, "owner-rows-128-opt-in", 128},
      {4, F::w8, 32, "owner-rows-8bit-untested", 32},
      {4, F::unknown, 64, "owner-rows-128-opt-in", 128},
      {2, F::int4, 32, "every-card-64-unmeasured", 64},
      {2, F::w8, 32, "every-card-64-unmeasured", 64},
      {2, F::unknown, 32, "every-card-64-unmeasured", 64},
      {1, F::int4, 16, "single-card-wide-rows", 32},
      {1, F::w8, 16, "single-card-wide-rows", 32},
  };
  for (const Row &r : rows) {
    const q::BudgetInput in{.layout = q::wide_layout_of(r.cards), .form = r.form};
    const q::Budget a = q::step_budget(in), e = q::explicit_budget(in.layout, in.form);
    CHECK(a.rows == r.auto_rows, "TP%d form %d: the default is %d rows, got %d", r.cards, static_cast<int>(r.form), r.auto_rows, a.rows);
    CHECK(std::string(gate_name(a)) == r.gate, "TP%d form %d: the default's gate is %s, got %s", r.cards, static_cast<int>(r.form), r.gate, gate_name(a));
    CHECK(e.rows == r.explicit_rows, "TP%d form %d: an explicit ask takes up to %d rows, got %d", r.cards, static_cast<int>(r.form), r.explicit_rows, e.rows);
  }
  // the card count only reaches the budget as a layout
  CHECK(q::wide_layout_of(1) == q::WideLayout::single_card && q::wide_layout_of(2) == q::WideLayout::every_card && q::wide_layout_of(3) == q::WideLayout::every_card &&
            q::wide_layout_of(4) == q::WideLayout::by_owner,
        "layouts by cards");
  CHECK(q::kOwnerRowsCards == 4, "four cards run by owner");
}

void memory_leg() {
  // TP4 int4 with the room measured: the budget is the largest shape whose scratch leaves the floor whole.
  const std::span<const q::ShapeCost> costs = kCosts;
  const uint64_t floor = 8192 * kMiB;
  auto at = [&](uint64_t free_mib, q::WideLayout l = q::WideLayout::by_owner) {
    return q::step_budget({.layout = l, .form = q::ExpertForm::int4, .costs = costs, .free_bytes = free_mib * kMiB, .kv_floor_bytes = floor});
  };
  CHECK(at(floor / kMiB + 430).rows == 64 && !at(floor / kMiB + 430).memory_limited, "room for the 64-row scratch over the floor: 64 rows");
  const q::Budget tight = at(floor / kMiB + 429);
  CHECK(tight.rows == 32 && tight.memory_limited, "one MiB short of the 64-row scratch: 32 rows, limited by memory (got %d)", tight.rows);
  CHECK(tight.gate == nullptr && tight.gate_rows == 64, "the memory stopped it, not a gate: the gates allow 64 (got %d)", tight.gate_rows);
  CHECK(at(floor / kMiB + 89).rows == 16 && at(floor / kMiB + 89).memory_limited, "short of the 32-row scratch: 16 rows");
  CHECK(at(0).rows == 16, "no room at all: the smallest shape stays (it is the model's own floor)");
  // the gates still hold with room to spare
  CHECK(at(1u << 20).rows == 64, "the ample room does not lift the 128-row opt-in");
  CHECK(at(1u << 20, q::WideLayout::every_card).rows == 32, "the ample room does not lift the every-card default past its measured 32");
  // TP2 with the room measured: the default takes the 32-row shape where its scratch leaves the floor whole, else 16
  CHECK(at(floor / kMiB + 90, q::WideLayout::every_card).rows == 32 && at(floor / kMiB + 89, q::WideLayout::every_card).rows == 16 &&
            at(floor / kMiB + 89, q::WideLayout::every_card).memory_limited,
        "two cards: 32 rows where the memory leg allows, 16 where it does not");
  // unmeasured room: the memory leg passes
  CHECK(q::step_budget({.layout = q::WideLayout::by_owner, .form = q::ExpertForm::int4, .costs = costs, .kv_floor_bytes = floor}).rows == 64, "room unmeasured: the gates decide");
}

void refusal_words() {
  const q::Budget two = q::explicit_budget(q::WideLayout::every_card, q::ExpertForm::int4);
  CHECK(two.rows == 64 && two.gate && std::string(two.gate->name) == "every-card-64-unmeasured", "two cards, int4: an explicit ask takes up to 64 rows (TF-3a)");
  const std::string text = q::exceeds_budget_text(128, two);
  CHECK(text.find("128 rows exceeds the budget: 64") == 0, "the refusal names the budget: %s", text.c_str());
  CHECK(text.find("every-card-64-unmeasured") != std::string::npos, "and the gate that set it: %s", text.c_str());
  const q::Budget one = q::explicit_budget(q::WideLayout::single_card, q::ExpertForm::unknown);
  CHECK(q::exceeds_budget_text(64, one).find("exceeds the budget: 32 (single-card-wide-rows") != std::string::npos, "one card: 64 rows refused naming 32");
  const q::Budget four = q::explicit_budget(q::WideLayout::by_owner, q::ExpertForm::int4);
  CHECK(four.rows == k::kMaxRows && four.gate == nullptr, "four cards with int4 experts ask up to 128 rows with no gate");
}

void gate_table() {
  // every gate is named, has a reason, and its limits are compiled shapes (or 0: none from it)
  for (const q::Gate &g : q::kGates) {
    CHECK(!g.name.empty() && !g.why.empty(), "a gate has a name and a reason");
    auto shape = [](int rows) { return rows == 0 || rows == 16 || rows == 32 || rows == 64 || rows == 128; };
    CHECK(shape(g.explicit_max) && shape(g.auto_max), "gate %s limits are compiled shapes", g.name.data());
  }
  // TF-3a deleted the int4 gate: the two-card ask is the same for either form of experts
  for (const q::Gate &g : q::kGates) CHECK(g.name != "every-card-int4-64-untested", "the int4 64-row gate is gone");
  CHECK(q::explicit_budget(q::WideLayout::every_card, q::ExpertForm::int4).rows == q::explicit_budget(q::WideLayout::every_card, q::ExpertForm::w8).rows,
        "two cards: int4 and 8-bit experts ask the same");
  CHECK(q::kW4GemmRows == k::kStepRows32, "the int4 projections' kernel limit is a constant, not a gate");
}

void slots() {
  CHECK(q::slot_budget(q::WideLayout::by_owner) == k::kMaxSegs && q::slot_budget(q::WideLayout::every_card) == k::kSegs16 &&
            q::slot_budget(q::WideLayout::single_card) == k::kSegs16,
        "slots: 64 where rows run by owner, 16 elsewhere");
}

// The ladder as it ran before it was a table (the three constants and the nested conditionals).
int old_ladder(int step_rows, int sequences) {
  constexpr int r32 = 6, r64 = 9, r128 = 48;
  if (step_rows <= k::kStepRows16) return step_rows;
  if (sequences < r32) return k::kStepRows16;
  if (step_rows <= k::kStepRows32 || sequences < r64) return k::kStepRows32;
  return step_rows > k::kStepRows64 && sequences < r128 ? k::kStepRows64 : step_rows;
}

void ladder() {
  for (const int step_rows : {4, 8, 16, 32, 64, 128})
    for (int n = 0; n <= 70; ++n)
      CHECK(q::ladder_rows_at(step_rows, n) == old_ladder(step_rows, n), "ladder: step rows %d at %d sequences: %d, was %d", step_rows, n, q::ladder_rows_at(step_rows, n),
            old_ladder(step_rows, n));
  CHECK(q::ladder_rows_at(64, 9) == 64 && q::ladder_rows_at(64, 8) == 32 && q::ladder_rows_at(128, 47) == 64 && q::ladder_rows_at(128, 48) == 128 &&
            q::ladder_rows_at(32, 5) == 16 && q::ladder_rows_at(32, 6) == 32,
        "ladder: the TP4-measured breakpoints 6 / 9 / 48");
  // keyed by shape, ascending, one rung per compiled shape
  for (size_t i = 0; i < q::kLadder.size(); ++i) {
    CHECK(q::kLadder[i].shape == q::kShapes[i], "ladder rung %zu is shape %d", i, q::kShapes[i]);
    if (i) CHECK(q::kLadder[i].from > q::kLadder[i - 1].from, "ladder rungs ascend");
  }
}

}  // namespace

int main() {
  budget_table();
  memory_leg();
  refusal_words();
  gate_table();
  slots();
  ladder();
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
