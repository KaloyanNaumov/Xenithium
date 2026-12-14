// Xenithium · gate expert-plan-view-host: /metrics and GET /xenithium/v1/experts carry the expert planner's view
// (server/expert_plan_view.hpp). Written for this engine. Host only: no card, no server, no network.
// No plan (the load is not measured): no series, the endpoint says why. With a plan: exactly the series list below with its
// types, the card / layer / target labels next to the model label, the values the plan's; the endpoint's fields and its
// detail block (the load and the hot flags of every expert).
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <string>

#include "xenithium/server/expert_plan_view.hpp"

namespace core = xenithium::core;
namespace server = xenithium::server;
namespace json = xenithium::json;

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

struct Parsed {
  std::map<std::string, std::string> type, sample;
};

Parsed parse(const std::string &text) {
  Parsed p;
  std::istringstream in(text);
  std::string ln;
  while (std::getline(in, ln)) {
    if (ln.rfind("# TYPE ", 0) == 0) {
      std::istringstream t(ln.substr(7));
      std::string n, ty;
      t >> n >> ty;
      p.type[n] = ty;
    } else if (!ln.empty() && ln[0] != '#') {
      const size_t sp = ln.rfind(' ');
      p.sample[ln.substr(0, sp)] = ln.substr(sp + 1);
    }
  }
  return p;
}

}  // namespace

int main() {
  const std::string label = "{model_name=\"m\"}";
  core::Stats st;
  {
    std::string s;
    server::append_expert_plan_metrics(s, st, label);
    CHECK(s.empty(), "no plan: no series");
    const json::Value o = server::expert_plan_json(st, true);
    const json::Value *on = o.get("on");
    CHECK(on && on->is_bool() && !on->b && o.get("reason") && !o.get("detail"), "no plan: the endpoint says it is off and why");
  }
  auto p = std::make_shared<core::ExpertPlanInfo>();
  p->layers = 2, p->experts = 4, p->cards = 4;
  p->exchange = true, p->scope = "global", p->layout = "shared";
  p->window_steps = 200, p->window_reads = 1234.5, p->half_life = 100;
  p->hit_ratio = 0.75, p->hit_ratio_best = 0.8;
  p->hot_now = 4, p->hot_total = 8;
  p->budget_blobs = {10, 10, 10, 8};
  p->shared_budget = 8, p->unused_blobs = 6;
  p->stride = 786432;
  p->layer_reads = {800, 434.5}, p->layer_hit = {0.9, 0.5}, p->layer_hot = {3, 1};
  p->curve = {{0, 0.0}, {4, 0.8}, {8, 1.0}};
  p->hot_for_95 = 6, p->hot_for_99 = 7;
  p->round_moves = 3, p->round_bytes = 3 * 786432, p->rounds = 41;
  p->decode_weight = 1, p->prefill_weight = 0.01;
  p->reads_decode = 400, p->reads_prefill = 834.5, p->hit_ratio_decode = 0.9, p->hit_ratio_prefill = 0.5;
  p->decode_reads_total = 5000, p->prefill_reads_total = 900000, p->paused = true, p->deferred_prefill = 7;
  p->state_path = "/x/hot-rank.xrc", p->state_loaded = true, p->state_saves = 5, p->state_age_s = 12.5;
  p->loads = {5, 4, 3, 2, 1, 0, 0, 7};
  p->hot = {1, 1, 1, 0, 0, 0, 0, 1};
  st.expert_exchange.plan = p;
  st.expert_exchange.swaps = 9, st.expert_exchange.deferred = 2;

  {
    std::string s;
    server::append_expert_plan_metrics(s, st, label);
    const Parsed m = parse(s);
    const char *gauges[] = {"xenithium:expert_load_window_reads", "xenithium:expert_load_window_steps", "xenithium:expert_hot_hit_ratio",
                            "xenithium:expert_hot_hit_ratio_best", "xenithium:expert_layer_hot_hit_ratio", "xenithium:expert_hot_budget_blobs",
                            "xenithium:expert_hot_budget_unused_blobs", "xenithium:expert_hot_for_hit_blobs", "xenithium:expert_round_moves",
                            "xenithium:expert_round_bytes", "xenithium:expert_state_age_seconds"};
    for (const char *g : gauges) CHECK(m.type.count(g) && m.type.at(g) == "gauge", "%s is a gauge", g);
    CHECK(m.type.count("xenithium:expert_state_saves_total") && m.type.at("xenithium:expert_state_saves_total") == "counter", "saves is a counter named _total");
    CHECK(m.type.size() == 18, "exactly 18 series, got %zu", m.type.size());
    CHECK(m.sample.at("xenithium:expert_phase_hot_hit_ratio{model_name=\"m\",phase=\"prefill\"}") == "0.5", "the prompt calls' hit ratio carries the phase label");
    CHECK(m.sample.at("xenithium:expert_phase_hot_hit_ratio{model_name=\"m\",phase=\"decode\"}") == "0.9", "the decode hit ratio");
    CHECK(m.sample.at("xenithium:expert_reads_total{model_name=\"m\",phase=\"prefill\"}") == "900000", "reads counted, whole");
    CHECK(m.sample.at("xenithium:expert_load_weight{model_name=\"m\",phase=\"prefill\"}") == "0.01", "the prefill weight");
    CHECK(m.sample.at("xenithium:expert_planner_paused{model_name=\"m\"}") == "1", "paused");
    CHECK(m.sample.at("xenithium:expert_rounds_deferred_prefill_total{model_name=\"m\"}") == "7", "rounds put off for a prompt call");
    CHECK(m.type.at("xenithium:expert_reads_total") == "counter" && m.type.at("xenithium:expert_planner_paused") == "gauge", "types of the new series");
    CHECK(m.sample.at("xenithium:expert_hot_hit_ratio{model_name=\"m\"}") == "0.75", "hit ratio value");
    CHECK(m.sample.at("xenithium:expert_hot_hit_ratio_best{model_name=\"m\"}") == "0.8", "best value");
    CHECK(m.sample.at("xenithium:expert_layer_hot_hit_ratio{model_name=\"m\",layer=\"1\"}") == "0.5", "a layer's hit ratio carries the layer label");
    CHECK(m.sample.at("xenithium:expert_hot_budget_blobs{model_name=\"m\",card=\"3\"}") == "8", "the budget per card (card 3 has the least room)");
    CHECK(m.sample.at("xenithium:expert_hot_budget_unused_blobs{model_name=\"m\"}") == "6", "unused blobs");
    CHECK(m.sample.at("xenithium:expert_hot_for_hit_blobs{model_name=\"m\",target=\"0.95\"}") == "6", "hot count for 95 %%");
    CHECK(m.sample.at("xenithium:expert_round_bytes{model_name=\"m\"}") == "2359296", "round bytes, whole");
    CHECK(m.sample.at("xenithium:expert_state_saves_total{model_name=\"m\"}") == "5", "saves value");
    CHECK(m.sample.at("xenithium:expert_state_age_seconds{model_name=\"m\"}") == "12.5", "state age");
    std::string t;
    server::append_expert_plan_metrics(t, st, "");
    CHECK(t.find("xenithium:expert_layer_hot_hit_ratio{layer=\"0\"} 0.9") != std::string::npos, "no model label: the layer label alone");
    p->state_path.clear();
    std::string u;
    server::append_expert_plan_metrics(u, st, label);
    CHECK(u.find("state_saves") == std::string::npos && u.find("state_age") == std::string::npos, "not recorded: no state series");
    p->state_path = "/x/hot-rank.xrc";
  }
  {
    const json::Value o = server::expert_plan_json(st, false);
    const json::Value *hot = o.get("hot"), *bud = o.get("budget"), *st_ = o.get("state"), *pl = o.get("planner"), *lay = o.get("layers");
    CHECK(o.get("schema") && o.get("schema")->str == "xenithium.experts/1", "schema");
    CHECK(o.get("scope") && o.get("scope")->str == "global" && o.get("exchange") && o.get("exchange")->b, "scope and exchange");
    CHECK(hot && hot->get("hit_ratio") && hot->get("hit_ratio")->num == 0.75 && hot->get("now")->num == 4 && hot->get("for_95")->num == 6, "hot block");
    CHECK(bud && bud->get("per_card_blobs") && bud->get("per_card_blobs")->arr.size() == 4 && bud->get("shared_blobs")->num == 8 && bud->get("unused_blobs")->num == 6 &&
              bud->get("blob_bytes")->num == 786432,
          "budget block");
    CHECK(lay && lay->arr.size() == 2 && lay->arr[1].get("hot")->num == 1, "a row per layer");
    CHECK(o.get("curve") && o.get("curve")->arr.size() == 3, "the curve");
    CHECK(pl && pl->get("rounds")->num == 41 && pl->get("swaps_total")->num == 9 && pl->get("deferred_total")->num == 2, "planner block takes the exchange's totals");
    CHECK(st_ && st_->get("saves")->num == 5 && st_->get("seeded_from_file")->b && st_->get("age_s")->num == 12.5, "state block");
    const json::Value *ph = o.get("phases");
    CHECK(ph && ph->get("prefill_weight")->num == 0.01 && ph->get("hit_ratio_prefill")->num == 0.5 && ph->get("prefill_reads_total")->num == 900000, "phases block");
    CHECK(pl->get("paused")->b && pl->get("deferred_prefill_total")->num == 7, "planner block: paused, rounds put off for a prompt call");
    CHECK(o.get("window")->get("reads_prefill")->num == 834.5, "window reads per phase");
    CHECK(!o.get("detail"), "no detail unless asked");
    const std::string text = json::dump(o);
    json::Value back;
    CHECK(json::parse(text, back) && back.is_object(), "the body parses back");
  }
  {
    const json::Value o = server::expert_plan_json(st, true);
    const json::Value *d = o.get("detail");
    CHECK(d && d->get("loads") && d->get("loads")->arr.size() == 8 && d->get("hot")->arr.size() == 8 && d->get("loads")->arr[7].num == 7 && d->get("hot")->arr[3].num == 0,
          "detail: a load and a flag per (layer, expert)");
  }
  std::printf("expert plan view: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
