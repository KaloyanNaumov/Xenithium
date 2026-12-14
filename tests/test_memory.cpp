// Xenithium · gate memory: the memory calculator (memory/plan.hpp) on demands and machines written out here.
// Written for this engine. Host only: the dense pool sized to the VRAM left and capped at every slot's context; a pool
// of a set size refused with the most it can hold; a model whose fixed part exceeds the card; the MoE pool kept at its
// least while experts stay cold, the hot experts after it, a pinned hot count cut, the step graphs' room kept under the
// least once every expert is hot; the host RAM: the prefix cache pinned at start and cut to the RAM left, the pinned set
// past the free RAM refused; a card other processes hold memory on; the largest values a refusal names; the JSON a
// front end reads back, the split by card; the words every front end prints.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/memory/plan.hpp"
#include "xenithium/memory/pool_after_experts.hpp"
#include "xenithium/settings/rule.hpp"

namespace {

namespace mem = xenithium::memory;
namespace st = xenithium::settings;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

// A B70's idle free memory (util::kCards), the figure every card of these cases starts from.
constexpr double kIdleGib = 31.85;
constexpr double kMiB = 1048576.0;

mem::Available idle_cards(int cards, double host_available_gib = 50) {
  mem::Available a{.host = {.total_gib = 60, .available_gib = host_available_gib, .ok = true}};
  for (int i = 0; i < cards; ++i) a.cards.push_back({.pci = "card" + std::to_string(i), .free_gib = kIdleGib, .idle_free_gib = kIdleGib});
  return a;
}

// A dense model on two cards: 10 GiB weights, 1 GiB state, 1.5 GiB runtime, a 16 KiB KV token (1 MiB pages).
mem::Demand dense(mem::PoolSizing sizing, int slots, int64_t context, int64_t asked = 0) {
  return {.arch = "dense",
          .cards = 2,
          .slots = slots,
          .context = context,
          .card = {.weights_gib = 10, .state_gib = 1, .runtime_gib = 1.5, .reserve_gib = 0.25},
          .kv = {.sizing = sizing, .bytes_per_token = 16384, .page_tokens = 64, .asked_tokens = asked, .first_check_keep_gib = 1.26, .auto_keep_gib = 0.25},
          .host = {.embed_gib = 2, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
}

// A MoE model: 24,576 experts of 1 MiB per card (2 MiB pinned while cold), an 8 KiB KV token (0.5 MiB pages).
mem::Demand moe(std::optional<int64_t> pinned_hot = std::nullopt) {
  return {.arch = "moe",
          .cards = 2,
          .slots = 16,
          .context = 524288,
          .card = {.weights_gib = 3, .runtime_gib = 4, .reserve_gib = 0.25},
          .kv = {.sizing = mem::PoolSizing::after_experts, .bytes_per_token = 8192, .page_tokens = 64, .least_tokens = 524288, .first_check_keep_gib = 0.25,
                 .grown_keep_gib = 0.5},
          .experts = mem::ExpertDemand{.total = 24576, .moe_layers = 48, .card_bytes_each = kMiB, .host_bytes_each = 2 * kMiB, .pinned_hot = pinned_hot},
          .host = {.embed_gib = 1, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
}

const st::Finding *finding_of(const mem::Plan &p, st::EngineRule r) {
  for (const st::Finding &f : p.findings)
    if (f.rule == st::engine_rule(r).id) return &f;
  return nullptr;
}

void test_dense_pool() {
  // room = 31.85 - 10 - 1 - 1.5 = 19.35 GiB; the auto pool keeps the reserve: 19.1 GiB = 19,558 pages of 1 MiB
  const mem::Plan p = mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), idle_cards(2));
  CHECK(!p.first_error() && p.kv_tokens == 19558 * 64, "auto pool: the VRAM left after the reserve (%lld tokens)", static_cast<long long>(p.kv_tokens));
  CHECK(std::fabs(p.runtime_gib - 1.75) < 1e-12 && std::fabs(p.vram_used_gib() - (12.5 + 0.25 + p.kv_gib)) < 1e-9, "the reserve shows in the runtime part");
  const mem::Plan capped = mem::fit(dense(mem::PoolSizing::vram_left, 4, 262144), idle_cards(2));
  CHECK(capped.kv_tokens == 4 * 262144, "auto pool: at most every slot at the max context (%lld)", static_cast<long long>(capped.kv_tokens));
  const mem::Plan per_slot = mem::fit(dense(mem::PoolSizing::per_slot, 4, 262144), idle_cards(2));
  CHECK(!per_slot.first_error() && per_slot.kv_tokens == 4 * 262144, "per-slot pool: every slot's context");
}

void test_dense_refusals() {
  // the first check keeps 1.26 GiB: 18.09 GiB = 18,524 pages hold 1,185,536 tokens
  const mem::Plan big = mem::fit(dense(mem::PoolSizing::fixed, 4, 262144, 30000000), idle_cards(2));
  const st::Finding *f = big.first_error();
  CHECK(f && f->rule == "memory.does-not-fit" && has(f->message, "XEN_KV_POOL_TOKENS=30000000 holds at most 1185536 tokens here"),
        "a set pool past the card names the most it holds (%s)", f ? f->message.c_str() : "none");
  mem::Demand heavy = dense(mem::PoolSizing::vram_left, 4, 262144);
  heavy.card.weights_gib = 31;
  const mem::Plan heavy_plan = mem::fit(heavy, idle_cards(2));
  const st::Finding *g = heavy_plan.first_error();
  CHECK(g && has(g->message, "the model does not fit") && has(g->message, "weights 31.00"), "fixed part past the card (%s)", g ? g->message.c_str() : "none");
  // one max context of 8,388,608 tokens (128 GiB of KV) never fits: the longest context at 4 slots does, with 0.75 GiB
  // to spare: 17.34 GiB = 17,756 pages = 1,136,384 tokens, in whole steps of 1,024 tokens 1,135,616
  const mem::Demand huge = dense(mem::PoolSizing::vram_left, 4, 8388608);
  const mem::Plan hp = mem::fit(huge, idle_cards(2));
  CHECK(hp.first_error() && has(hp.first_error()->message, "one max context"), "an auto pool below one max context is refused");
  const mem::DemandOf at = [](const mem::Variation &v) -> std::optional<mem::Demand> {
    return dense(mem::PoolSizing::vram_left, v.slots.value_or(4), v.context.value_or(8388608));
  };
  const std::string fix = mem::fitting_values(huge, at, idle_cards(2));
  CHECK(has(fix, "XEN_CONTEXT=1135616 at XEN_SLOTS=4") && !has(fix, "XEN_SLOTS=3"), "the fitting values: the longest context, no fewer slots (%s)", fix.c_str());
}

void test_moe() {
  // the pool's least (8,192 pages = 4 GiB): the 0.1 GiB every expert leaves is below it; the hot experts after it fill
  // 31.85 - 3 - 4 - 4.25 = 20.6 GiB = 21,094 experts; 3,482 stay cold (2 MiB pinned each)
  const mem::Plan p = mem::fit(moe(), idle_cards(2));
  CHECK(!p.first_error() && p.kv_tokens == 524288 && p.hot_experts == 21094, "MoE: the least pool, then the hot experts (%lld tokens, %lld hot)",
        static_cast<long long>(p.kv_tokens), static_cast<long long>(p.hot_experts));
  CHECK(std::fabs(p.cold_gib - 3482 * 2.0 / 1024) < 1e-9, "MoE: the cold experts' pinned RAM (%.3f GiB)", p.cold_gib);
  const mem::Plan pinned = mem::fit(moe(23000), idle_cards(2));
  CHECK(pinned.hot_experts == 21094 && finding_of(pinned, st::EngineRule::hot_cut), "a pinned hot count past the fit is cut, with a warning");
  CHECK(!finding_of(mem::fit(moe(20000), idle_cards(2)), st::EngineRule::hot_cut), "a pinned hot count within the fit: no warning");
  const mem::Plan fewer = mem::fit(moe(20000), idle_cards(2));
  CHECK(fewer.hot_experts == 20000 && fewer.hot_fit == 21094 && p.hot_fit == p.hot_experts,
        "the most that fit stays known below a pinned count (%lld hot of %lld that fit)", static_cast<long long>(fewer.hot_experts),
        static_cast<long long>(fewer.hot_fit));
  mem::Available roomy = idle_cards(2);
  for (mem::CardMemory &c : roomy.cards) c.free_gib = c.idle_free_gib = 60;  // every expert fits: the pool grows into the rest
  const mem::Plan grown = mem::fit(moe(), roomy);
  CHECK(grown.kv_tokens > 524288 && grown.hot_experts == 24576 && std::fabs(grown.runtime_gib - 4.75) < 1e-12,
        "MoE on a large card: the pool grows past its least and keeps its graphs' share free");
  // the slots' state is held beside the grown pool too: the pool gives it up (within a page), every expert stays hot
  mem::Demand with_state = moe();
  with_state.card.state_gib = 1.5;
  const mem::Plan grown_state = mem::fit(with_state, roomy);
  CHECK(grown_state.hot_experts == 24576 && std::fabs(grown.kv_gib - grown_state.kv_gib - 1.5) < 0.5 / 1024,
        "MoE on a large card: the grown pool leaves the state's VRAM (%.4f -> %.4f GiB, %lld hot)", grown.kv_gib, grown_state.kv_gib,
        static_cast<long long>(grown_state.hot_experts));
  // every expert hot beside the least (4 contexts of 131,072 = 4 GiB) but not with the graphs' 0.5 GiB too: the pool
  // gives up the graphs' room under its least (4.25 - 0.5 GiB = 7,680 pages), every expert stays hot
  mem::Demand short_ctx = moe();
  short_ctx.context = 131072;
  mem::Available tight = idle_cards(2);
  for (mem::CardMemory &c : tight.cards) c.free_gib = c.idle_free_gib = 3 + 4.25 + 24 + 4.25;
  const mem::Plan yielded = mem::fit(short_ctx, tight);
  CHECK(!yielded.first_error() && yielded.kv_tokens == 7680 * 64 && yielded.hot_experts == 24576 && std::fabs(yielded.runtime_gib - 4.75) < 1e-12,
        "MoE, every expert hot beside the least: the pool keeps the graphs' room under its least (%lld tokens, %lld hot)",
        static_cast<long long>(yielded.kv_tokens), static_cast<long long>(yielded.hot_experts));
  // the experts' keep (a drafter's warm-up graphs, 0.25 GiB): out of the hot experts while some stay cold (256 fewer of
  // 1 MiB); inside the graphs' room, counted once, when the pool keeps that room
  mem::Demand keep = moe();
  keep.experts->keep_gib = 0.25;
  const mem::Plan kept_cold = mem::fit(keep, idle_cards(2));
  CHECK(kept_cold.kv_tokens == 524288 && kept_cold.hot_experts == 21094 - 256 && std::fabs(kept_cold.runtime_gib - 4.5) < 1e-12,
        "experts cold: their keep comes out of the hot experts (%lld hot)", static_cast<long long>(kept_cold.hot_experts));
  keep.kv.grown_keep_gib = 0.5 + 0.25;
  const mem::Plan kept_grown = mem::fit(keep, roomy);
  CHECK(kept_grown.pool_keeps_graph_room && kept_grown.hot_experts == 24576 && std::fabs(kept_grown.runtime_gib - 5.0) < 1e-12,
        "every expert hot: the keep is in the graphs' room, counted once (%.3f GiB runtime)", kept_grown.runtime_gib);
  // the cold experts' set-aside follows how many stay cold before it (an auto fetch sizes itself from them): 3,482 cold
  // before it, one blob each per 10 of them = 349 blobs (1 MiB) out of the hot experts; none while every expert is hot
  mem::Demand aside = moe();
  int64_t asked_cold = -1;
  aside.experts->cold_set_aside = [&asked_cold](int64_t cold) { return asked_cold = cold, (cold + 9) / 10; };
  const mem::Plan set_aside = mem::fit(aside, idle_cards(2));
  CHECK(asked_cold == 3482 && set_aside.hot_experts == 21094 - 349 && std::fabs(set_aside.runtime_gib - (4.25 + 349 / 1024.0)) < 1e-12,
        "experts cold: the set-aside is sized from the experts cold before it (%lld cold asked, %lld hot)", static_cast<long long>(asked_cold),
        static_cast<long long>(set_aside.hot_experts));
  asked_cold = -1;
  CHECK(mem::fit(aside, roomy).hot_experts == 24576 && asked_cold == -1, "every expert hot: no set-aside asked for");
  // the rule itself: cold experts keep the least; never under one context, and then no graph room is counted
  constexpr mem::PoolAfterExpertsRoom kRoom{.least_pages = 100, .one_context_pages = 25, .all_pages = 400, .beside_experts_pages = 90, .beside_graphs_pages = 80};
  CHECK(mem::pool_after_experts(kRoom).pages == 100 && !mem::pool_after_experts(kRoom).keeps_graph_room, "experts cold beside the least: the least");
  constexpr mem::PoolAfterExpertsRoom kHot{.least_pages = 100, .one_context_pages = 25, .all_pages = 400, .beside_experts_pages = 105, .beside_graphs_pages = 95};
  CHECK(mem::pool_after_experts(kHot).pages == 95 && mem::pool_after_experts(kHot).keeps_graph_room, "every expert hot: the graphs' room under the least");
  constexpr mem::PoolAfterExpertsRoom kTiny{.least_pages = 30, .one_context_pages = 25, .all_pages = 400, .beside_experts_pages = 30, .beside_graphs_pages = 20};
  CHECK(mem::pool_after_experts(kTiny).pages == 25 && !mem::pool_after_experts(kTiny).keeps_graph_room, "never under one context");
}

void test_host() {
  // pinned for the process's life: cold 6.8 + embedding 1; room = 20 - 2.5 - 2 = 15.5; the prefix cache gets 7.7 of 8
  const mem::Plan p = mem::fit(moe(), idle_cards(2, 20));
  CHECK(!p.first_error() && finding_of(p, st::EngineRule::prefix_cut) && std::fabs(p.prefix_gib - (15.5 - p.cold_gib - 1)) < 1e-9,
        "the prefix cache is cut to the RAM left (%.3f GiB)", p.prefix_gib);
  CHECK(std::fabs(p.pinned_gib() - (p.cold_gib + 1 + p.prefix_gib)) < 1e-12, "the prefix cache counts as pinned");
  const mem::Plan none = mem::fit(moe(), idle_cards(2, 10));
  const st::Finding *f = none.first_error();
  CHECK(f && f->rule == "memory.host-ram" && has(f->message, "cold experts") && none.prefix_gib == 0, "pinned RAM past the free RAM is an error (%s)",
        f ? f->message.c_str() : "none");
  mem::Demand peak = moe();
  peak.host.load_peak_gib = 9;
  CHECK(finding_of(mem::fit(peak, idle_cards(2, 20)), st::EngineRule::host_memory), "the load's read-ahead counts against the free RAM");
  CHECK(!finding_of(mem::fit(moe(), idle_cards(2, 50)), st::EngineRule::prefix_cut), "enough RAM: the whole prefix cache, no warning");
}

void test_busy_cards() {
  mem::Available a = idle_cards(2);
  a.cards[1].free_gib = 20;
  a.cards[1].source = mem::Source::measured;
  const mem::Plan p = mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), a);
  const st::Finding *f = finding_of(p, st::EngineRule::cards_busy);
  CHECK(f && has(f->message, "card 1") && p.card_gib == 20, "a card other processes hold memory on: a warning, the plan on what is free (%s)",
        f ? f->message.c_str() : "none");
  CHECK(!finding_of(mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), idle_cards(2)), st::EngineRule::cards_busy), "idle cards: no warning");
}

void test_json() {
  const mem::Plan p = mem::fit(moe(23000), idle_cards(2, 20));
  mem::Plan back;
  CHECK(mem::from_json(mem::to_json(p), back), "the JSON reads back");
  CHECK(back.kv_tokens == p.kv_tokens && back.hot_experts == p.hot_experts && back.demand.experts && back.demand.experts->total == 24576 &&
            back.available.cards.size() == 2 && back.findings.size() == p.findings.size(),
        "the JSON keeps the pool, the experts, the cards and the findings");
  CHECK(back.hot_fit == p.hot_fit && back.hot_fit >= back.hot_experts && back.demand.experts->card_bytes_each == p.demand.experts->card_bytes_each &&
            back.demand.experts->host_bytes_each == p.demand.experts->host_bytes_each && back.demand.experts->pinned_hot == p.demand.experts->pinned_hot,
        "the JSON keeps what prices moving experts: the most that fit, the count asked, one expert's VRAM and host bytes");
  CHECK(std::fabs(back.vram_used_gib() - p.vram_used_gib()) < 1e-3 && std::fabs(back.pinned_gib() - p.pinned_gib()) < 2e-3 &&
            std::fabs(back.host_room_gib() - p.host_room_gib()) < 2e-3,
        "the figures a front end shows read back to 3 decimals");
  CHECK(has(mem::to_json(p), "{\"arch\":\"moe\",\"exact\":false,\"cards\":2,\"card_gib\":31.850,"), "the first fields keep --plan's earlier names");
  CHECK(!mem::from_json("{\"arch\":\"\"}", back) && !mem::from_json("not json", back), "not a plan: false");
  mem::Demand counted = moe(23000);
  counted.decode_step_bytes = 2.5e9;
  mem::Plan counted_back;
  CHECK(!back.demand.decode_step_bytes && mem::from_json(mem::to_json(mem::fit(counted, idle_cards(2, 20))), counted_back) &&
            counted_back.demand.decode_step_bytes == 2.5e9,
        "the decode step's bytes read back, and stay unset when the runtime counts none");
}

// The split by card every front end shows: the parts add up to the VRAM the plan uses, the reserve apart from the
// runtime; each card's usable VRAM is its reading, or the tightest figure for every card of the setup without one.
void test_by_card() {
  const mem::Plan p = mem::fit(moe(23000), idle_cards(2, 20));
  const mem::CardParts c = mem::card_parts(p);
  const double sum = c.weights_gib + c.slot_state_gib + c.buffers_gib + c.hot_experts_gib + c.kv_pool_gib + c.reserve_gib;
  CHECK(std::fabs(sum - p.vram_used_gib()) < 1e-9 && c.reserve_gib == 0.25 && c.hot_experts_gib == p.hot_gib && c.weights_gib == 3,
        "card parts add up to the VRAM used (%.6f of %.6f GiB), the reserve apart", sum, p.vram_used_gib());
  mem::Available unread = idle_cards(2, 20);
  unread.cards.clear();
  const mem::Plan blind = mem::fit(dense(mem::PoolSizing::vram_left, 4, 32768), unread);
  const bool read_each = mem::usable_gib_by_card(p) == std::vector<double>(2, kIdleGib);
  const bool tightest_each = mem::usable_gib_by_card(blind) == std::vector<double>(2, blind.card_gib);
  CHECK(read_each && tightest_each, "usable VRAM per card: each card's reading, else the tightest figure for each of the setup's cards");
  const xenithium::json::Value v = mem::by_card_json(p);
  const xenithium::json::Value *cards = v.get_array("cards");
  const xenithium::json::Value *first = cards && cards->arr.size() == 2 ? cards->arr[0].get_object("parts_gib") : nullptr;
  bool parts_ok = first != nullptr;
  for (const char *k : {"weights", "slot_state", "buffers", "hot_experts", "kv_pool", "reserve"}) parts_ok = parts_ok && first->get(k) && first->get(k)->is_number();
  CHECK(parts_ok && cards->arr[1].get_string("pci") && *cards->arr[1].get_string("pci") == "card1" && v.get("kv_tokens")->num == static_cast<double>(p.kv_tokens) &&
            v.get("experts_total")->num == 24576 && v.get_object("host") && v.get_object("host")->get("prefix_cache_gib"),
        "by_card_json: two cards with their pci and every part, the pool, the experts, the host RAM (%s)", xenithium::json::dump(v).substr(0, 160).c_str());
}

void test_words() {
  CHECK(mem::kv_capacity_text(1112000, 524288, 16) == "2 requests at the full 524,288-token max context, or all 16 slots at 69,440 tokens each",
        "kv_capacity_text: full contexts, or every slot at once");
  CHECK(mem::kv_capacity_text(262144, 32768, 8) == "every one of the 8 slots can reach the full 32,768-token max context at once", "kv_capacity_text: every slot");
  CHECK(mem::kv_capacity_text(1000, 32768, 1) == "less than one request at the full 32,768-token max context" && mem::kv_capacity_text(0, 1, 1).empty(),
        "kv_capacity_text: below one context");
  CHECK(mem::kv_delta_text(556000, 1112000) == "-50 %" && mem::kv_delta_text(1150000, 1112000) == "+3.4 %" && mem::kv_delta_text(1112000, 1112000) == "same" &&
            mem::kv_delta_text(0, 5).empty(),
        "kv_delta_text");
  CHECK(mem::gib_text(31.85) == "31.9" && mem::gib_text(120.4) == "120", "gib_text");
}

}  // namespace

int main() {
  test_dense_pool();
  test_dense_refusals();
  test_moe();
  test_host();
  test_busy_cards();
  test_json();
  test_by_card();
  test_words();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
