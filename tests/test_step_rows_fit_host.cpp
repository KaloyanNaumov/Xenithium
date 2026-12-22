// Xenithium · gate step-rows-fit-host: qwen38's default step rows resolved after the memory plan's fit
// (arch/qwen38/step_rows_fit.hpp), the same code --plan and the load both call. Written for this engine. Host only.
// The step-down is a pure function over (the gates' ceiling, the shapes' scratch, the free memory, the KV floor): here the
// demand is written out with a scratch per shape (the table of the step budget's test), fitted by memory::fit as the load
// is, and the resolution is checked against the plan itself: the rows it returns fit with the floor whole, the next shape
// up does not (when the memory stopped the climb), and a gate stops it without the plan being asked.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "xenithium/arch/qwen38/step_rows_fit.hpp"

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
namespace mem = xenithium::memory;

// What a shape's step buffers add on a card, GiB (the step budget's table: 0.42 GiB at 64 rows, twice that at 128).
double scratch_gib(int rows) {
  switch (rows) {
    case 16: return 0.0;
    case 32: return 0.09;
    case 64: return 0.43;
    default: return 0.86;
  }
}

mem::Available cards_with(double free_gib, int cards = 4) {
  mem::Available a{.host = {.total_gib = 256, .available_gib = 200, .ok = true}};
  for (int i = 0; i < cards; ++i) a.cards.push_back({.pci = "card" + std::to_string(i), .free_gib = free_gib, .idle_free_gib = 31.85});
  return a;
}

// A MoE load as qwen38 books it: every expert's blob is 1 MiB on a card (24 GiB: more than the cards in these cases hold,
// so the pool stays at its least and the experts take what is left), the least pool 4 GiB, 3 GiB weights, 4 GiB runtime
// and the shape's scratch, 0.25 GiB reserve.
mem::Demand moe_at(int rows) {
  constexpr double kMiB = 1048576.0;
  return {.arch = "moe",
          .cards = 4,
          .slots = 16,
          .context = 524288,
          .card = {.weights_gib = 3, .runtime_gib = 4 + scratch_gib(rows), .reserve_gib = 0.25},
          .kv = {.sizing = mem::PoolSizing::after_experts, .bytes_per_token = 8192, .page_tokens = 64, .least_tokens = 524288, .first_check_keep_gib = 0.25,
                 .grown_keep_gib = 0.5},
          .experts = mem::ExpertDemand{.total = 24576, .moe_layers = 48, .card_bytes_each = std::vector<double>(4, kMiB), .host_bytes_each = kMiB},
          .host = {.embed_gib = 1, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
}

// A dense load with a pool of a set size (4 GiB of 1 MiB pages), 10 GiB weights, 1.5 GiB runtime and the scratch.
mem::Demand fixed_at(int rows) {
  return {.arch = "dense",
          .cards = 2,
          .slots = 4,
          .context = 262144,
          .card = {.weights_gib = 10, .state_gib = 0, .runtime_gib = 1.5 + scratch_gib(rows), .reserve_gib = 0.25},
          .kv = {.sizing = mem::PoolSizing::fixed, .bytes_per_token = 16384, .page_tokens = 64, .asked_tokens = 262144, .first_check_keep_gib = 0.25},
          .host = {.embed_gib = 2, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
}

struct Resolved {
  q::StepRowsChoice choice;
  int calls = 0;      // shapes the plan was asked about
  int widest = 0;     // the widest of them
};

template <class DemandOf>
Resolved resolve(q::WideLayout layout, q::ExpertForm form, const mem::Available &a, DemandOf demand_of) {
  Resolved r;
  r.choice = q::resolve_step_rows(layout, form, a, [&](int rows) {
    ++r.calls;
    r.widest = std::max(r.widest, rows);
    return demand_of(rows);
  });
  return r;
}

// The room the MoE case has beside what is fixed: 3 + 4 + 0.25 + the 4 GiB least pool = 11.25 GiB, then the scratch.
void memory_decides() {
  using L = q::WideLayout;
  using F = q::ExpertForm;
  // ample room: the gates decide (four cards, int4: 64, the 128-row shape is asked for)
  const Resolved ample = resolve(L::by_owner, F::int4, cards_with(31.85), moe_at);
  CHECK(ample.choice.budget.rows == 64 && !ample.choice.budget.memory_limited && ample.choice.budget.gate && ample.choice.budget.gate->name == "owner-rows-128-opt-in",
        "ample room: 64 rows by the gate (got %d)", ample.choice.budget.rows);
  CHECK(ample.calls == 3 && ample.widest == 64 && !ample.choice.memory_unread,
        "the plan is asked of 16 (once: can the load be read at all), 32 and 64: not past the gates' ceiling (%d calls, widest %d)", ample.calls, ample.widest);
  // 11.25 + 0.43 = 11.68 GiB holds the 64-row shape with the floor whole; 0.01 GiB less does not, and 32 rows (11.34) do
  const Resolved edge = resolve(L::by_owner, F::int4, cards_with(11.69), moe_at);
  CHECK(edge.choice.budget.rows == 64, "11.69 GiB: the 64-row scratch and the floor fit (got %d)", edge.choice.budget.rows);
  const Resolved short64 = resolve(L::by_owner, F::int4, cards_with(11.67), moe_at);
  CHECK(short64.choice.budget.rows == 32 && short64.choice.budget.memory_limited && short64.choice.budget.gate == nullptr && short64.choice.budget.gate_rows == 64,
        "11.67 GiB: 32 rows, decided by memory with the gates allowing 64 (got %d)", short64.choice.budget.rows);
  const Resolved short32 = resolve(L::by_owner, F::int4, cards_with(11.33), moe_at);
  CHECK(short32.choice.budget.rows == 16 && short32.choice.budget.memory_limited, "11.33 GiB: 16 rows, by memory (got %d)", short32.choice.budget.rows);
  // a reading with no room for the model itself says nothing about the scratch: the memory leg is not applied, the gates
  // decide (here 64) and the choice says so; the load that does not fit then fails in the plan's own words
  const Resolved none = resolve(L::by_owner, F::int4, cards_with(8.0), moe_at);
  CHECK(none.choice.budget.rows == 64 && !none.choice.budget.memory_limited && none.choice.memory_unread, "no room for the load: the gates' 64 rows, memory unread (got %d)",
        none.choice.budget.rows);
  CHECK(none.calls == 1 && none.widest == 16, "the plan is asked of the smallest shape once, found unreadable, and nothing wider (%d calls, widest %d)", none.calls, none.widest);
  CHECK(q::choice_text(none.choice).find("the memory leg was NOT applied") != std::string::npos, "the banner says the memory leg was not applied: %s", q::choice_text(none.choice).c_str());
  // the card's free memory is the tightest card's
  mem::Available uneven = cards_with(31.85);
  uneven.cards[2].free_gib = 11.67;
  CHECK(resolve(L::by_owner, F::int4, uneven, moe_at).choice.budget.rows == 32, "the tightest card bounds every card alike");
  CHECK(std::abs(short64.choice.free_gib - 11.67) < 1e-9, "the choice names the free memory it was fitted to (%.2f)", short64.choice.free_gib);
}

void gate_decides() {
  using L = q::WideLayout;
  using F = q::ExpertForm;
  // two cards: the default stops at the measured 32 (the gate), whatever the room, and the plan is asked of 32 only
  const Resolved two = resolve(L::every_card, F::int4, cards_with(31.85), moe_at);
  CHECK(two.choice.budget.rows == 32 && two.choice.budget.gate && two.choice.budget.gate->name == "every-card-64-unmeasured" && !two.choice.budget.memory_limited,
        "two cards: 32 rows by the gate");
  CHECK(two.calls == 2 && two.widest == 32, "a gate at 32 asks the plan of 16 and 32 only (%d calls, widest %d)", two.calls, two.widest);
  const Resolved two_tight = resolve(L::every_card, F::int4, cards_with(11.33), moe_at);
  CHECK(two_tight.choice.budget.rows == 16 && two_tight.choice.budget.memory_limited && two_tight.choice.budget.gate_rows == 32,
        "two cards, short of the 32-row scratch: 16 rows, by memory, the gate allowing 32");
  // four cards, 8-bit experts: the gate's 32 with the room, memory's 16 without; the budget says which leg
  const Resolved w8 = resolve(L::by_owner, F::w8, cards_with(31.85), moe_at);
  CHECK(w8.choice.budget.rows == 32 && w8.choice.budget.gate && w8.choice.budget.gate->name == "owner-rows-8bit-untested" && !w8.choice.budget.memory_limited,
        "four cards, 8-bit experts, room: 32 rows by the gate");
  const Resolved w8_tight = resolve(L::by_owner, F::w8, cards_with(11.33), moe_at);
  CHECK(w8_tight.choice.budget.rows == 16 && w8_tight.choice.budget.memory_limited && w8_tight.choice.budget.gate_rows == 32,
        "four cards, 8-bit experts, short of the 32-row scratch: 16 rows, by memory, the gate allowing 32");
}

// The card window's case (W3, util 1.0, two cards, int4): the free memory read before the load was 0.03-0.06 GiB per card
// and the default came out 16 rows (-31 % at c16 against 32). A reading that cannot hold the load at 16 rows does not
// decide the scratch: the gates do (32 at two cards, TF3's cap), the banner names the leg, and a reading that holds the
// load still decides by the memory.
void tp2_util1() {
  using L = q::WideLayout;
  using F = q::ExpertForm;
  const auto two_at = [](int rows) {
    mem::Demand d = moe_at(rows);
    d.cards = 2;
    return d;
  };
  for (const double free_gib : {0.03, 0.06}) {
    const Resolved r = resolve(L::every_card, F::int4, cards_with(free_gib, 2), two_at);
    CHECK(r.choice.budget.rows == 32 && !r.choice.budget.memory_limited && r.choice.memory_unread && r.choice.budget.gate &&
              r.choice.budget.gate->name == "every-card-64-unmeasured",
          "%.2f GiB read at util 1.0: 32 rows by the gate (got %d)", free_gib, r.choice.budget.rows);
    const std::string t = q::choice_text(r.choice);
    CHECK(t.find("budget 32, gate every-card-64-unmeasured") == 0 && t.find("GiB free per card") != std::string::npos && t.find("NOT applied") != std::string::npos,
          "the banner names the leg that decided and that memory was not applied: %s", t.c_str());
  }
  const Resolved room = resolve(L::every_card, F::int4, cards_with(31.85, 2), two_at);
  CHECK(room.choice.budget.rows == 32 && !room.choice.memory_unread && !room.choice.budget.memory_limited, "a card with room: 32 rows by the gate, memory read");
  const Resolved tight = resolve(L::every_card, F::int4, cards_with(11.3, 2), two_at);
  CHECK(tight.choice.budget.rows == 16 && tight.choice.budget.memory_limited && !tight.choice.memory_unread,
        "a reading that holds the load but not the 32-row scratch: 16 rows by memory (got %d)", tight.choice.budget.rows);
  // a load that fits nowhere on a single card: the same (the gate's 16 here, nothing wider to take)
  const Resolved one = resolve(L::single_card, F::int4, cards_with(0.06, 1), two_at);
  CHECK(one.choice.budget.rows == 16 && !one.choice.budget.memory_limited, "one card: its 16-row default");
}

// The plan the resolution is made from is the plan of the load: the rows it returns fit with the KV floor whole, and
// when the memory stopped the climb, the next shape up does not.
void plan_agrees() {
  using L = q::WideLayout;
  using F = q::ExpertForm;
  for (const double free_gib : {31.85, 12.0, 11.69, 11.67, 11.5, 11.35, 11.33, 11.26}) {
    const mem::Available a = cards_with(free_gib);
    const q::StepRowsChoice c = resolve(L::by_owner, F::int4, a, moe_at).choice;
    const bool floor_whole = q::fits_with_floor(moe_at(c.budget.rows), a);
    CHECK(floor_whole || c.budget.rows == 16, "%.2f GiB: the rows chosen (%d) hold the floor in the plan", free_gib, c.budget.rows);
    if (c.budget.memory_limited)
      CHECK(!q::fits_with_floor(moe_at(q::next_shape_after(c.budget.rows)), a), "%.2f GiB: the next shape past %d does not fit", free_gib, c.budget.rows);
    else
      CHECK(c.budget.rows == c.budget.gate_rows, "%.2f GiB: no memory limit, so the gates' ceiling (%d, got %d)", free_gib, c.budget.gate_rows, c.budget.rows);
    // --plan and the load resolve from the same inputs, by the same function: independent callers with the same free
    // bytes give the same rows, the same leg
    const q::StepRowsChoice again = resolve(L::by_owner, F::int4, cards_with(free_gib), moe_at).choice;
    CHECK(again.budget.rows == c.budget.rows && again.budget.memory_limited == c.budget.memory_limited && again.budget.gate == c.budget.gate,
          "%.2f GiB: two resolutions agree", free_gib);
  }
}

// The floor by how the pool is sized, and a pool of a set size deciding the rows.
void floors() {
  mem::Demand d = moe_at(16);
  CHECK(q::kv_floor_tokens(d) == 524288, "MoE auto pool: its least (%lld)", static_cast<long long>(q::kv_floor_tokens(d)));
  d.kv.least_tokens = 1 << 30;
  CHECK(q::kv_floor_tokens(d) == 16 * 524288, "MoE auto pool: at most every slot at the max context");
  d = fixed_at(16);
  CHECK(q::kv_floor_tokens(d) == 262144, "a set pool: its size");
  d.kv.sizing = mem::PoolSizing::per_slot;
  CHECK(q::kv_floor_tokens(d) == 4 * 262144, "per-slot: every slot's context");
  d.kv.sizing = mem::PoolSizing::vram_left;
  CHECK(q::kv_floor_tokens(d) == 262144, "dense auto pool: one max context");
  // a pool of 4 GiB on a card with 10 + 1.5 + 0.25 + 4 = 15.75 GiB fixed and the scratch: 64 rows need 16.18, 32 need 15.84
  const auto at = [](double free_gib) { return resolve(q::WideLayout::by_owner, q::ExpertForm::int4, cards_with(free_gib, 2), fixed_at).choice.budget; };
  CHECK(at(16.19).rows == 64 && at(16.17).rows == 32 && at(15.85).rows == 32 && at(15.83).rows == 16, "a set pool: the shape that leaves it whole (%d %d %d %d)", at(16.19).rows,
        at(16.17).rows, at(15.85).rows, at(15.83).rows);
}

void words() {
  using L = q::WideLayout;
  using F = q::ExpertForm;
  const q::StepRowsChoice gate = resolve(L::by_owner, F::int4, cards_with(31.85), moe_at).choice;
  const std::string g = q::budget_text(gate.budget, gate.free_gib);
  CHECK(g == "budget 64, gate owner-rows-128-opt-in; 31.85 GiB free per card", "gate banner: %s", g.c_str());
  const q::StepRowsChoice mem_leg = resolve(L::by_owner, F::int4, cards_with(11.5), moe_at).choice;
  const std::string m = q::budget_text(mem_leg.budget, mem_leg.free_gib);
  CHECK(m.find("budget 32, decided by memory: the 64-row shape's scratch would cut the KV pool below its floor (the gates allow 64)") == 0 &&
            m.find("11.50 GiB free per card") != std::string::npos,
        "memory banner: %s", m.c_str());
  CHECK(q::budget_text(q::explicit_budget(L::by_owner, F::int4)) == "budget 128, the widest shape", "no leg: the widest shape (%s)",
        q::budget_text(q::explicit_budget(L::by_owner, F::int4)).c_str());
}

}  // namespace

int main() {
  memory_decides();
  gate_decides();
  tp2_util1();
  plan_agrees();
  floors();
  words();
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
