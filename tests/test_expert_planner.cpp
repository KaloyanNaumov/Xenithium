// Xenithium · gate expert planner (model/expert_planner.hpp). Written for this engine. Host only: --eplb-config's keys and
// refusals; the measured load's decay, seed, hit ratio and curve; the VRAM budget for TP1/TP2/TP4 cards; the planner's
// swaps (layer and global scope) past the hysteresis and the minimum gain, bounded in moves and bytes, converging without
// thrash, honouring the in-flight masks, undo, resize; one planner per card with the TP4 budgets of unequal cards.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "xenithium/model/expert_planner.hpp"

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

using namespace xenithium::model;

constexpr double kGiB = 1073741824.0;

bool has(const std::string &s, const char *w) { return s.find(w) != std::string::npos; }

int layer_hot(const ExpertPlanner &p, int l, int E) {
  int n = 0;
  for (int e = 0; e < E; ++e) n += p.hot(l, e) ? 1 : 0;
  return n;
}

std::vector<uint8_t> first_hot(int L, int E, int per) {
  std::vector<uint8_t> hot(static_cast<size_t>(L) * E, 0);
  for (int l = 0; l < L; ++l)
    for (int e = 0; e < per; ++e) hot[static_cast<size_t>(l) * E + e] = 1;
  return hot;
}

void config_cases() {
  EplbConfig c;
  std::string err;
  CHECK(parse_eplb_config("", c, err) && !c.any && c.window_size == 0 && c.scope == PlanScope::layer, "empty text = the defaults");
  CHECK(parse_eplb_config(
            "{\"window_size\":600,\"step_interval\":8,\"max_moves_per_rank\":4,\"move_min_gain\":0.001,\"tier_hysteresis\":1.1,"
            "\"state_path\":\"/var/x/rank.xrc\",\"log_balancedness\":true,\"policy\":\"incremental\",\"use_async\":true,"
            "\"num_redundant_experts\":0,\"xen_scope\":\"global\",\"xen_round_mib\":64}",
            c, err),
        "vLLM's keys and ours: %s", err.c_str());
  CHECK(c.any && c.window_size == 600 && c.step_interval == 8 && c.max_moves_per_rank == 4 && c.move_min_gain == 0.001 && c.tier_hysteresis == 1.1 &&
            c.state_path == "/var/x/rank.xrc" && c.log_balancedness && c.scope == PlanScope::global && c.round_mib == 64,
        "every key read");
  CHECK(!parse_eplb_config("{\"policy\":\"default\"}", c, err) && has(err, "policy \"default\"") && has(err, "incremental"), "policy default refused: %s", err.c_str());
  CHECK(!parse_eplb_config("{\"use_async\":false}", c, err) && has(err, "use_async must be true"), "blocking rearrangement refused");
  CHECK(!parse_eplb_config("{\"num_redundant_experts\":8}", c, err) && has(err, "num_redundant_experts must be 0"), "replicas refused");
  CHECK(!parse_eplb_config("{\"communicator\":\"torch_gloo\"}", c, err) && has(err, "\"communicator\"") && has(err, "window_size") && has(err, "xen_scope"),
        "an unknown key names the keys taken: %s", err.c_str());
  CHECK(!parse_eplb_config("{\"window_size\":0}", c, err) && has(err, "window_size"), "window_size 0 refused");
  CHECK(!parse_eplb_config("{\"window_size\":1.5}", c, err), "a fraction is not a step count");
  CHECK(!parse_eplb_config("{\"move_min_gain\":2}", c, err) && has(err, "[0, 1]"), "gain past 1 refused");
  CHECK(!parse_eplb_config("{\"tier_hysteresis\":0.9}", c, err), "hysteresis under 1 refused");
  CHECK(!parse_eplb_config("{\"xen_scope\":\"card\"}", c, err) && has(err, "layer") && has(err, "global"), "scope words");
  CHECK(!parse_eplb_config("[1]", c, err) && has(err, "not a JSON object"), "not an object");
  CHECK(!parse_eplb_config("{\"state_path\":\"\"}", c, err), "empty state path refused");
}

void load_cases() {
  const int L = 2, E = 4;
  ExpertLoad ld(L, E, 100);
  std::vector<double> d(static_cast<size_t>(L) * E, 0.0);
  d[0] = 100;
  ld.add(d, 1);
  CHECK(std::fabs(ld.total() - 100) < 1e-9 && ld.steps() == 1, "first reads counted whole");
  std::fill(d.begin(), d.end(), 0.0);
  ld.add(d, 100);  // one half-life later
  CHECK(std::fabs(ld.loads()[0] - 50) < 1e-9, "a read 100 steps old weighs half: %f", ld.loads()[0]);
  ld.add(d, 100);
  CHECK(std::fabs(ld.loads()[0] - 25) < 1e-9, "and a quarter after two");
  CHECK(std::fabs(ld.window_steps() - 200) < 1e-9, "the window holds at most two half-lives of steps");

  ExpertLoad nd(L, E, 0);  // no decay
  std::vector<double> d2(static_cast<size_t>(L) * E, 0.0);
  d2[3] = 7;
  nd.add(d2, 1000);
  nd.add(d2, 1000);
  CHECK(nd.loads()[3] == 14, "half-life 0: nothing decays");

  ExpertLoad s(L, E, 100);
  std::vector<double> prior(static_cast<size_t>(L) * E, 0.0);
  prior[0] = 30, prior[1] = 10;  // layer 0; layer 1 all zero
  s.seed(prior, 16);
  CHECK(std::fabs(s.loads()[0] - 12) < 1e-9 && std::fabs(s.loads()[1] - 4) < 1e-9 && s.layer_total(1) == 0, "the ranking scaled per layer to 16 reads");

  // hit ratio and the curve
  ExpertLoad h(1, 8, 0);
  std::vector<double> v = {50, 20, 10, 8, 6, 4, 2, 0};
  h.add(v, 1);
  std::vector<uint8_t> hot = {1, 1, 0, 0, 0, 0, 0, 0};
  CHECK(std::fabs(h.hit_ratio(hot) - 0.70) < 1e-9, "two hottest hold 70 %% of the reads");
  CHECK(std::fabs(h.layer_hit_ratio(hot, 0) - 0.70) < 1e-9, "one layer: the same");
  CHECK(std::fabs(h.best_hit_ratio(3) - 0.80) < 1e-9, "best of three: 80 %%");
  const auto cv = h.curve({0, 1, 4, 99});
  CHECK(cv.size() == 4 && cv[0].second == 0 && std::fabs(cv[1].second - 0.5) < 1e-9 && std::fabs(cv[2].second - 0.88) < 1e-9 && cv[3].first == 8 && std::fabs(cv[3].second - 1.0) < 1e-9,
        "the curve, counts cut at the experts");
  CHECK(h.hot_for_hit(0.5) == 1 && h.hot_for_hit(0.85) == 4 && h.hot_for_hit(0.9) == 5 && h.hot_for_hit(1.0) == 7, "hot count for a hit target");
  ExpertLoad empty(1, 2, 0);
  CHECK(empty.hit_ratio({1, 0}) == 0 && empty.best_hit_ratio(1) == 0 && empty.hot_for_hit(0.9) == 0, "no load: zeros");
}

void budget_cases() {
  // TP2: a card's blob is half an expert (1.5 MiB); 3 layers x 8 experts is not the model, the table is the point
  HotBudget b;
  b.stride = 1572864;
  b.total = 10240;
  b.spare_blobs = 32;
  b.reserve_bytes = 2 * kGiB, b.step_bytes = 1.5 * kGiB, b.kv_bytes = 6 * kGiB;
  b.free_bytes = 14 * kGiB;  // 4.5 GiB left = 3072 blobs, 32 of them spares
  CHECK(hot_blobs_for(b) == 3040, "TP2 card 0: 3040 hot, got %lld", static_cast<long long>(hot_blobs_for(b)));
  b.free_bytes = 13.5 * kGiB;  // 4 GiB = 2730 blobs
  CHECK(hot_blobs_for(b) == 2698, "TP2 card 1: 2698 hot, got %lld", static_cast<long long>(hot_blobs_for(b)));
  int64_t unused = -1;
  CHECK(shared_budget({3040, 2698}, &unused) == 2698 && unused == 342, "TP2 shared: the smaller card, 342 blobs unused on the other");
  b.asked = 1000;
  CHECK(hot_blobs_for(b) == 1000, "--hot caps the budget");
  b.asked = -1, b.free_bytes = 14 * kGiB, b.cold_bytes = 1.5 * kGiB, b.spare_blobs = 0;  // the cold set's buffers: 4.5 - 1.5 = 3 GiB = 2048 blobs
  CHECK(hot_blobs_for(b) == 2048, "the cold set's own buffers come off before the count: %lld", static_cast<long long>(hot_blobs_for(b)));
  b.cold_bytes = 0, b.spare_blobs = 32, b.free_bytes = 9 * kGiB;  // the reserve, step and KV take it all
  CHECK(hot_blobs_for(b) == 0, "nothing left: 0");
  b.free_bytes = 100 * kGiB;
  CHECK(hot_blobs_for(b) == 10240, "plenty: every blob (no cold experts, the exchange has nothing to do)");

  // TP4: a blob is a quarter expert (0.75 MiB); the cards leave unequal room (card 3 holds the lm_head / drafter)
  HotBudget q;
  q.stride = 786432;
  q.total = 10240;
  q.spare_blobs = 32;
  q.reserve_bytes = 2 * kGiB, q.step_bytes = 1.5 * kGiB, q.kv_bytes = 6 * kGiB;
  const double free_gib[4] = {20, 20, 20, 17};
  std::vector<int64_t> per;
  for (double f : free_gib) {
    q.free_bytes = f * kGiB;
    per.push_back(hot_blobs_for(q));
  }
  CHECK(per[0] == 10240 && per[1] == 10240 && per[2] == 10240 && per[3] == 10208, "TP4: three cards hold every expert, card 3 is 32 short of it (spares): %lld",
        static_cast<long long>(per[3]));
  CHECK(shared_budget(per, &unused) == 10208 && unused == 96, "TP4 shared: 10208 on every card, 96 blobs unused over three cards");
  CHECK(shared_budget({}, &unused) == 0 && unused == 0, "no cards");
  HotBudget z;  // no stride: the cap or the total
  z.total = 50, z.asked = 20;
  CHECK(hot_blobs_for(z) == 20, "no stride: the cap");
}

void planner_cases() {
  const int L = 3, E = 8;
  const std::vector<uint8_t> start = first_hot(L, E, 4);
  std::vector<double> d(static_cast<size_t>(L) * E, 0.0);

  {  // layer scope: a layer keeps its hot count; the largest gaps first; the hysteresis holds
    PlannerOptions o;
    o.scope = PlanScope::layer;
    ExpertPlanner p(L, E, start, o);
    CHECK(p.plan(d, 12).moves.empty(), "no load, no move");
    d[0 * E + 6] = 10, d[0 * E + 0] = 5, d[0 * E + 1] = 5, d[0 * E + 2] = 5, d[0 * E + 3] = 3;  // layer 0: cold 6 beats hot 3
    d[1 * E + 7] = 2;                                                                            // layer 1: 2 > 0 x 1.25 + 1
    d[2 * E + 5] = 1;                                                                            // layer 2: 1 is not > 0 + 1
    const Plan r = p.plan(d, 12);
    CHECK(r.moves.size() == 2, "two swaps, got %zu", r.moves.size());
    if (r.moves.size() == 2) {
      CHECK(r.moves[0].in_layer == 0 && r.moves[0].in_expert == 6 && r.moves[0].out_expert == 3 && r.moves[0].gain == 7, "largest gap first: 6 in, 3 out");
      CHECK(r.moves[1].in_layer == 1 && r.moves[1].in_expert == 7 && r.moves[1].out_expert == 0, "layer 1: 7 in, the lowest id of the weakest ties out");
    }
    CHECK(layer_hot(p, 0, E) == 4 && layer_hot(p, 1, E) == 4 && layer_hot(p, 2, E) == 4, "every layer keeps 4 hot");
    CHECK(r.hit_after > r.hit_before && r.hot_now == 12 && r.budget == 12, "the hit ratio rose, the count held");
  }
  {  // global scope: hot experts nobody reads give their slots to another layer's cold ones
    PlannerOptions o;
    o.scope = PlanScope::global;
    ExpertPlanner p(L, E, start, o);
    std::vector<double> g(static_cast<size_t>(L) * E, 0.0);
    for (int e = 4; e < 8; ++e) g[1 * E + e] = 50;  // layer 1: its four cold experts carry the traffic
    for (int e = 0; e < 4; ++e) g[1 * E + e] = 1;   // and its hot ones barely; layers 0 and 2: nothing read
    const Plan r = p.plan(g, 12);
    CHECK(r.moves.size() == 4, "four swaps, got %zu", r.moves.size());
    int cross = 0;
    for (const Move &m : r.moves) cross += m.in_layer != m.out_layer ? 1 : 0;
    CHECK(cross >= 1, "at least one swap crosses layers (a layer-0 slot for a layer-1 expert)");
    CHECK(layer_hot(p, 1, E) > 4, "layer 1 holds more than its share now (%d)", layer_hot(p, 1, E));
    CHECK(p.hot_count() == 12, "the total held");
    ExpertPlanner q(L, E, start, PlannerOptions{});  // the same load, layer scope: layer 1 swaps inside itself only
    const Plan s = q.plan(g, 12);
    bool inside = true;
    for (const Move &m : s.moves) inside = inside && m.in_layer == m.out_layer;
    CHECK(inside && layer_hot(q, 1, E) == 4, "layer scope keeps each swap in its layer");
    CHECK(r.hit_after > s.hit_after, "global reaches a higher hit ratio on skewed layers (%.3f vs %.3f)", r.hit_after, s.hit_after);
  }
  {  // bounds: moves and bytes
    PlannerOptions o;
    o.scope = PlanScope::global;
    o.max_moves = 2;
    o.stride = 1000;
    ExpertPlanner p(L, E, start, o);
    std::vector<double> g(static_cast<size_t>(L) * E, 0.0);
    for (int e = 4; e < 8; ++e) g[e] = 40 + e;
    const Plan r = p.plan(g, 12);
    CHECK(r.moves.size() == 2 && r.capped, "max_moves 2: two moves, capped");
    CHECK(r.bytes_in == 2000 && r.bytes_out == 2000, "bytes counted per card: 2 blobs each way");
    CHECK(r.moves[0].in_expert == 7 && r.moves[1].in_expert == 6, "the strongest first");
    PlannerOptions ob;
    ob.max_moves = 32, ob.stride = 1000, ob.max_bytes = 3500;  // 3 blobs a round
    ExpertPlanner pb(L, E, start, ob);
    const Plan rb = pb.plan(g, 12);
    CHECK(rb.moves.size() == 3 && rb.bytes_in == 3000, "the byte cap: 3 blobs a round, got %zu", rb.moves.size());
    PlannerOptions oz = ob;
    oz.max_bytes = 500;  // under one blob: nothing moves
    ExpertPlanner pz(L, E, start, oz);
    CHECK(pz.plan(g, 12).moves.empty(), "a cap under one blob moves nothing");
  }
  {  // hysteresis and the minimum gain
    PlannerOptions o;
    ExpertPlanner p(1, 4, std::vector<uint8_t>{1, 1, 0, 0}, o);
    CHECK(p.plan({10, 10, 13, 0}, 2).moves.empty(), "13 is not past 10 x 1.25 + 1");
    CHECK(p.plan({10, 10, 14, 0}, 2).moves.size() == 1, "14 is");
    PlannerOptions og;
    og.min_gain = 0.2;
    ExpertPlanner pg(1, 4, std::vector<uint8_t>{1, 1, 0, 0}, og);
    CHECK(pg.plan({10, 10, 14, 0}, 2).moves.empty(), "a swap worth 4 of 34 reads (12 %%) is under a 20 %% minimum gain");
    CHECK(pg.plan({10, 0, 40, 0}, 2).moves.size() == 1, "one worth 40 of 50 (80 %%) is over it");
  }
  {  // incremental: one move a round converges on the top set, and then stops
    PlannerOptions o;
    o.scope = PlanScope::global;
    o.max_moves = 1;
    ExpertPlanner p(L, E, start, o);
    std::vector<double> g(static_cast<size_t>(L) * E, 0.0);
    for (int l = 0; l < L; ++l)
      for (int e = 0; e < E; ++e) g[static_cast<size_t>(l) * E + e] = ((l * 7 + e * 5) % 11) * 10.0;  // a fixed pattern of 11 levels
    int rounds = 0;
    while (!p.plan(g, 12).moves.empty() && rounds < 50) ++rounds;
    CHECK(rounds > 1 && rounds < 50, "the set moves in several bounded rounds (%d) and settles", rounds);
    CHECK(p.plan(g, 12).moves.empty() && p.plan(g, 12).moves.empty(), "settled: no thrash");
    std::vector<double> sorted = g;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    double best = 0, got = 0;
    for (int i = 0; i < 12; ++i) best += sorted[static_cast<size_t>(i)];
    for (size_t i = 0; i < g.size(); ++i) got += p.flags()[i] ? g[i] : 0;
    CHECK(got >= best * 0.9, "the settled set holds %.0f of the best %.0f reads (the hysteresis leaves near-ties)", got, best);
  }
  {  // masks and undo
    PlannerOptions o;
    ExpertPlanner p(1, 4, std::vector<uint8_t>{1, 1, 0, 0}, o);
    std::vector<uint8_t> no_enter = {0, 0, 1, 0}, no_leave = {1, 0, 0, 0};
    const std::vector<double> g = {0, 0, 50, 30};
    Plan r = p.plan(g, 2, &no_enter, &no_leave);
    CHECK(r.moves.size() == 1 && r.moves[0].in_expert == 3 && r.moves[0].out_expert == 1, "2 may not enter, 0 may not leave: 3 in, 1 out");
    p.undo(r.moves[0]);
    CHECK(p.hot(0, 1) && !p.hot(0, 3) && p.moves() == 0, "undo restores the flags and the count");
  }
  {  // resize: the budget moved (the KV pool grew, or --hot changed): drops and adds
    PlannerOptions o;
    o.resize = true;
    ExpertPlanner p(1, 8, std::vector<uint8_t>{1, 1, 1, 1, 0, 0, 0, 0}, o);
    const std::vector<double> g = {5, 1, 9, 3, 7, 2, 0, 4};
    Plan down = p.plan(g, 2);
    CHECK(p.hot_count() == 2 && p.hot(0, 0) && p.hot(0, 2) && !p.hot(0, 1) && !p.hot(0, 3), "a budget of 2: the two weakest hot (1 and 3) are dropped; 4 (7) is not past 0 (5) x 1.25 + 1: hot %lld", static_cast<long long>(p.hot_count()));
    CHECK(down.hot_now == 2 && down.budget == 2, "the plan says so");
    Plan up = p.plan(g, 5);
    CHECK(p.hot_count() == 5 && p.hot(0, 0) && p.hot(0, 7) && p.hot(0, 3), "a budget of 5: the next strongest are added");
    PlannerOptions fixed;  // the engine's mode: the count stays, the gap is reported
    ExpertPlanner f(1, 8, std::vector<uint8_t>{1, 1, 1, 1, 0, 0, 0, 0}, fixed);
    Plan r = f.plan(g, 2);
    CHECK(f.hot_count() == 4 && r.hot_now == 4 && r.budget == 2, "without resize the hot count stays at 4 and the budget 2 is reported");
  }
}

void per_card_cases() {
  // TP4: four cards, unequal budgets, one load. Each card's hot set is the top of the same ranking, so the smaller sets nest.
  const int L = 2, E = 8;
  PlannerOptions o;
  o.scope = PlanScope::global;
  o.resize = true;
  o.max_moves = 64;
  o.hysteresis = 1.0, o.margin = 0.0;  // exact top sets
  PerCardPlanner pc(L, E, 4, first_hot(L, E, 4), o);
  std::vector<double> g(static_cast<size_t>(L) * E);
  for (size_t i = 0; i < g.size(); ++i) g[i] = static_cast<double>((i * 7) % 16) * 3.0 + static_cast<double>(i % 3);
  const std::vector<int64_t> budgets = {8, 8, 6, 4};
  const std::vector<Plan> r = pc.plan(g, budgets);
  CHECK(r.size() == 4, "a plan per card");
  for (int c = 0; c < 4; ++c) CHECK(pc.card(c).hot_count() == budgets[static_cast<size_t>(c)], "card %d holds its budget (%lld)", c, static_cast<long long>(pc.card(c).hot_count()));
  bool nest = true;
  for (size_t i = 0; i < g.size(); ++i) {
    if (pc.card(3).flags()[i] && !pc.card(2).flags()[i]) nest = false;
    if (pc.card(2).flags()[i] && !pc.card(0).flags()[i]) nest = false;
  }
  CHECK(nest, "the smaller card's set is inside the larger card's");
  CHECK(pc.card(0).flags() == pc.card(1).flags(), "equal budgets, equal sets");
  ExpertLoad ld(L, E, 0);
  ld.add(g, 1);
  const double h0 = ld.hit_ratio(pc.card(0).flags()), h3 = ld.hit_ratio(pc.card(3).flags());
  CHECK(h0 > h3 && std::fabs(h3 - ld.best_hit_ratio(4)) < 1e-9, "the card with room hits more; each holds the best set its budget allows (%.3f vs %.3f)", h0, h3);
  // the shared layout the engine runs: one set at the smallest card's budget
  int64_t unused = 0;
  const int64_t sb = shared_budget(budgets, &unused);
  CHECK(sb == 4 && unused == 4 + 4 + 2, "shared budget 4, %lld blobs unused on the other cards", static_cast<long long>(unused));
  bool threw = false;
  try {
    pc.plan(g, {1, 2});
  } catch (const std::exception &) {
    threw = true;
  }
  CHECK(threw, "a budget per card is required");

  // TP2: two cards, the same budget: both sets equal, and the swaps are the same
  PlannerOptions o2;
  o2.scope = PlanScope::layer;
  PerCardPlanner p2(L, E, 2, first_hot(L, E, 4), o2);
  const std::vector<Plan> r2 = p2.plan(g, {8, 8});
  CHECK(p2.card(0).flags() == p2.card(1).flags() && r2[0].moves.size() == r2[1].moves.size(), "TP2: both cards plan alike");
}

// Load from both phases, the pause, and the state across a restart: what the engine does with the two counter blocks.
void parity_cases() {
  EplbConfig c;
  std::string err;
  CHECK(parse_eplb_config("{\"decode_token_weight\":1,\"prefill_token_weight\":0.01,\"xen_pause\":true}", c, err) && c.decode_token_weight == 1 &&
            c.prefill_token_weight == 0.01 && c.paused,
        "the phase weights and the pause parse (%s)", err.c_str());
  CHECK(parse_eplb_config("{}", c, err) && c.decode_token_weight < 0 && c.prefill_token_weight < 0 && !c.paused, "unset: the engine's own (decode only, as before)");
  CHECK(!parse_eplb_config("{\"prefill_token_weight\":-1}", c, err) && has(err, "prefill_token_weight"), "a negative weight is refused");
  CHECK(!parse_eplb_config("{\"xen_pause\":1}", c, err) && has(err, "xen_pause"), "xen_pause is a boolean");

  const int L = 2, E = 8, hot_n = 3;
  const size_t n = static_cast<size_t>(L) * E;
  // decode reads concentrate on experts 0..2, the prompt calls' picks on 5..7 (a long document the traffic reads cold)
  std::vector<double> dec(n, 0.0), pf(n, 0.0);
  for (int l = 0; l < L; ++l) {
    for (int e = 0; e < 3; ++e) dec[static_cast<size_t>(l) * E + e] = 100;
    for (int e = 5; e < 8; ++e) pf[static_cast<size_t>(l) * E + e] = 4096.0 * 8 / 3;  // one chunk's picks
  }
  const std::vector<double> d_only = combine_loads(dec, 1.0, pf, 0.0);
  CHECK(d_only == dec, "prefill weight 0: the planning load is the decode load (today's behaviour)");
  const std::vector<double> mixed = combine_loads(dec, 1.0, pf, 0.01);
  CHECK(std::fabs(mixed[5] - 4096.0 * 8 / 3 * 0.01) < 1e-9 && mixed[0] == 100, "weights scale each phase: decode %g, prefill %g", mixed[0], mixed[5]);
  CHECK(combine_loads(dec, 0.0, pf, 1.0)[0] == 0.0, "a zero decode weight leaves decode out");

  PlannerOptions o;
  o.scope = PlanScope::layer;
  o.max_per_layer = 8, o.max_moves = 16;
  // hot set = experts 0..2 of each layer (placed from the decode ranking)
  auto start = [&] { return ExpertPlanner(L, E, first_hot(L, E, hot_n), o); };
  {  // decode only: nothing to move
    ExpertPlanner p = start();
    const Plan r = p.plan(d_only, hot_n * L);
    CHECK(r.moves.empty() && layer_hot(p, 0, E) == 3 && p.hot(0, 0), "decode-only load keeps the decode ranking hot");
  }
  {  // a prompt-weighted load moves the experts the prompts read into the hot set, at the same hot count
    ExpertPlanner p = start();
    const std::vector<double> pf_heavy = combine_loads(dec, 1.0, pf, 1.0);  // 10922 per prompt expert against 100 per decode expert
    const Plan r = p.plan(pf_heavy, hot_n * L);
    CHECK(r.moves.size() == 6 && layer_hot(p, 0, E) == 3 && layer_hot(p, 1, E) == 3, "prompt-heavy: %zu swaps, each layer keeps its count", r.moves.size());
    CHECK(p.hot(0, 5) && p.hot(1, 7) && !p.hot(0, 0), "the prompt experts are hot, the decode ones left");
    CHECK(r.hit_after > r.hit_before, "hit ratio rises %.3f -> %.3f", r.hit_before, r.hit_after);
  }
  {  // the shared window: the same mix at a small weight keeps the decode set (hysteresis and the gain test hold it)
    ExpertPlanner p = start();
    const Plan r = p.plan(combine_loads(dec, 1.0, pf, 0.005), hot_n * L);  // 55 per prompt expert against 100
    CHECK(r.moves.empty(), "a prompt weight too small to outweigh decode leaves the set (%zu moves)", r.moves.size());
  }
  {  // pause: no round, no moves, the flags stay; resume: the same plan as a fresh planner
    ExpertPlanner p = start();
    const std::vector<double> heavy = combine_loads(dec, 1.0, pf, 1.0);
    p.set_paused(true);
    const Plan r = p.plan(heavy, hot_n * L);
    CHECK(r.moves.empty() && p.rounds() == 0 && p.paused_rounds() == 1 && p.flags() == first_hot(L, E, hot_n), "paused: no moves, no round counted, flags unchanged");
    p.set_paused(false);
    const Plan r2 = p.plan(heavy, hot_n * L);
    CHECK(r2.moves.size() == 6 && p.rounds() == 1, "resumed: the round runs (%zu swaps)", r2.moves.size());
  }
  {  // the two phases' hit ratios against one placement (what the readout reports)
    ExpertLoad ld(L, E, 0), lp(L, E, 0);
    ld.add(dec, 1);
    lp.add(pf, 1);
    const std::vector<uint8_t> h = first_hot(L, E, hot_n);
    CHECK(std::fabs(ld.hit_ratio(h) - 1.0) < 1e-9 && lp.hit_ratio(h) == 0.0, "decode hits the boot set, the prompt calls miss it (cold-staged): %.2f / %.2f", ld.hit_ratio(h), lp.hit_ratio(h));
  }
}

}  // namespace

int main() {
  config_cases();
  parity_cases();
  load_cases();
  budget_cases();
  planner_cases();
  per_card_cases();
  std::printf("expert planner: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
