// Xenithium · the expert planner: see model/expert_planner.hpp.
#include "xenithium/model/expert_planner.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "xenithium/util/json.hpp"

namespace xenithium::model {

// ---- --eplb-config ---------------------------------------------------------------------------------------------------

namespace {

constexpr const char *kKeys =
    "window_size step_interval max_moves_per_rank move_min_gain tier_hysteresis state_path log_balancedness policy use_async "
    "num_redundant_experts decode_token_weight prefill_token_weight xen_scope xen_round_mib xen_pause";

bool fail(std::string &err, const std::string &why) {
  err = "--eplb-config: " + why;
  return false;
}

bool want_int(const json::Value &v, const char *key, double lo, double &out, std::string &err) {
  if (!v.is_number() || v.num != std::floor(v.num) || v.num < lo || v.num > 9.0e15)
    return fail(err, std::string(key) + " must be an integer >= " + std::to_string(static_cast<long long>(lo)));
  out = v.num;
  return true;
}

}  // namespace

bool parse_eplb_config(std::string_view text, EplbConfig &out, std::string &err) {
  out = EplbConfig{};
  err.clear();
  if (text.empty()) return true;
  json::Value cfg;
  std::string perr;
  if (!json::parse(text, cfg, &perr) || !cfg.is_object()) return fail(err, "not a JSON object" + (perr.empty() ? std::string() : ": " + perr));
  out.any = !cfg.obj.empty();
  for (const auto &kv : cfg.obj) {
    const std::string &k = kv.first;
    const json::Value &v = kv.second;
    double n = 0;
    if (k == "window_size") {
      if (!want_int(v, "window_size", 1, n, err)) return false;
      out.window_size = static_cast<int>(std::min(n, 1.0e9));
    } else if (k == "step_interval") {
      if (!want_int(v, "step_interval", 0, n, err)) return false;
      out.step_interval = static_cast<int>(std::min(n, 1.0e9));
    } else if (k == "max_moves_per_rank") {
      if (!want_int(v, "max_moves_per_rank", 1, n, err)) return false;
      out.max_moves_per_rank = static_cast<int>(std::min(n, 1.0e6));
    } else if (k == "move_min_gain") {
      if (!v.is_number() || !(v.num >= 0.0) || v.num > 1.0) return fail(err, "move_min_gain must be a number in [0, 1] (a fraction of the window's reads)");
      out.move_min_gain = v.num;
    } else if (k == "tier_hysteresis") {
      if (!v.is_number() || !(v.num >= 1.0)) return fail(err, "tier_hysteresis must be a number >= 1");
      out.tier_hysteresis = v.num;
    } else if (k == "state_path") {
      if (!v.is_string() || v.str.empty()) return fail(err, "state_path must be a non-empty string (the ranking file)");
      out.state_path = v.str;
    } else if (k == "log_balancedness") {
      if (!v.is_bool()) return fail(err, "log_balancedness must be true or false");
      out.log_balancedness = v.b;
    } else if (k == "policy") {
      if (!v.is_string() || v.str != "incremental")
        return fail(err, "policy " + (v.is_string() ? "\"" + v.str + "\"" : std::string("(not a string)")) +
                             ": this build moves a bounded number of experts a round from the placement it has (\"incremental\"); it never places every expert anew");
    } else if (k == "use_async") {
      if (!v.is_bool() || !v.b) return fail(err, "use_async must be true: the copies always run beside the step (there is no blocking rearrangement)");
    } else if (k == "num_redundant_experts") {
      if (!want_int(v, "num_redundant_experts", 0, n, err)) return false;
      if (n != 0) return fail(err, "num_redundant_experts must be 0: this build holds no expert twice (the experts are split over the cards, not replicated)");
    } else if (k == "decode_token_weight" || k == "prefill_token_weight") {
      if (!v.is_number() || !(v.num >= 0.0) || v.num > 1.0e9) return fail(err, k + " must be a number >= 0 (0 leaves that phase out of the load)");
      (k == "decode_token_weight" ? out.decode_token_weight : out.prefill_token_weight) = v.num;
    } else if (k == "xen_pause") {
      if (!v.is_bool()) return fail(err, "xen_pause must be true or false");
      out.paused = v.b;
    } else if (k == "xen_scope") {
      if (!v.is_string() || (v.str != "layer" && v.str != "global")) return fail(err, "xen_scope must be \"layer\" (a layer keeps its hot count) or \"global\" (one budget over all layers)");
      out.scope = v.str == "global" ? PlanScope::global : PlanScope::layer;
    } else if (k == "xen_round_mib") {
      if (!want_int(v, "xen_round_mib", 0, n, err)) return false;
      out.round_mib = static_cast<int64_t>(n);
    } else {
      return fail(err, "the key \"" + k + "\" is not applied by this build (it takes: " + kKeys + ")");
    }
  }
  return true;
}

// ---- the measured load -----------------------------------------------------------------------------------------------

std::vector<double> combine_loads(const std::vector<double> &decode, double decode_weight, const std::vector<double> &prefill, double prefill_weight) {
  std::vector<double> out(decode.size(), 0.0);
  for (size_t i = 0; i < out.size(); ++i) out[i] = decode_weight * decode[i] + (i < prefill.size() ? prefill_weight * prefill[i] : 0.0);
  return out;
}

ExpertLoad::ExpertLoad(int layers, int experts, double half_life_steps)
    : L_(layers), E_(experts), half_(half_life_steps), load_(static_cast<size_t>(std::max(layers, 0)) * static_cast<size_t>(std::max(experts, 0)), 0.0) {
  if (layers < 1 || experts < 1) throw std::invalid_argument("expert load: shape");
}

void ExpertLoad::seed(const std::vector<double> &prior, double reads) {
  if (prior.size() != load_.size()) return;
  for (int l = 0; l < L_; ++l) {
    double tot = 0;
    const size_t b = static_cast<size_t>(l) * static_cast<size_t>(E_);
    for (int e = 0; e < E_; ++e) tot += prior[b + static_cast<size_t>(e)];
    if (tot <= 0) continue;
    for (int e = 0; e < E_; ++e) load_[b + static_cast<size_t>(e)] = prior[b + static_cast<size_t>(e)] / tot * reads;
  }
  total_ = 0;
  for (double v : load_) total_ += v;
}

void ExpertLoad::add(const std::vector<double> &delta, int64_t steps) {
  if (delta.size() != load_.size()) throw std::invalid_argument("expert load: counts of another shape");
  const double k = half_ > 0 && steps > 0 ? std::exp2(-static_cast<double>(steps) / half_) : 1.0;
  total_ = 0;
  for (size_t i = 0; i < load_.size(); ++i) {
    load_[i] = load_[i] * k + delta[i];
    total_ += load_[i];
  }
  if (steps > 0) steps_ += steps;
}

double ExpertLoad::layer_total(int layer) const {
  double t = 0;
  const size_t b = static_cast<size_t>(layer) * static_cast<size_t>(E_);
  for (int e = 0; e < E_; ++e) t += load_[b + static_cast<size_t>(e)];
  return t;
}

double ExpertLoad::window_steps() const {
  const double s = static_cast<double>(steps_);
  return half_ > 0 ? std::min(s, 2 * half_) : s;
}

double ExpertLoad::hit_ratio(const std::vector<uint8_t> &hot) const {
  if (hot.size() != load_.size() || total_ <= 0) return 0.0;
  double h = 0;
  for (size_t i = 0; i < load_.size(); ++i)
    if (hot[i]) h += load_[i];
  return h / total_;
}

double ExpertLoad::layer_hit_ratio(const std::vector<uint8_t> &hot, int layer) const {
  const double t = layer_total(layer);
  if (hot.size() != load_.size() || t <= 0) return 0.0;
  const size_t b = static_cast<size_t>(layer) * static_cast<size_t>(E_);
  double h = 0;
  for (int e = 0; e < E_; ++e)
    if (hot[b + static_cast<size_t>(e)]) h += load_[b + static_cast<size_t>(e)];
  return h / t;
}

namespace {
std::vector<double> sorted_desc(const std::vector<double> &v) {
  std::vector<double> s(v);
  std::sort(s.begin(), s.end(), std::greater<double>());
  return s;
}
}  // namespace

double ExpertLoad::best_hit_ratio(int64_t n) const {
  if (total_ <= 0 || n <= 0) return 0.0;
  const std::vector<double> s = sorted_desc(load_);
  double h = 0;
  for (int64_t i = 0; i < std::min<int64_t>(n, static_cast<int64_t>(s.size())); ++i) h += s[static_cast<size_t>(i)];
  return h / total_;
}

std::vector<std::pair<int64_t, double>> ExpertLoad::curve(const std::vector<int64_t> &counts) const {
  const std::vector<double> s = sorted_desc(load_);
  std::vector<double> prefix(s.size() + 1, 0.0);
  for (size_t i = 0; i < s.size(); ++i) prefix[i + 1] = prefix[i] + s[i];
  std::vector<std::pair<int64_t, double>> out;
  for (int64_t n : counts) {
    const int64_t c = std::clamp<int64_t>(n, 0, static_cast<int64_t>(s.size()));
    out.emplace_back(c, total_ > 0 ? prefix[static_cast<size_t>(c)] / total_ : 0.0);
  }
  return out;
}

int64_t ExpertLoad::hot_for_hit(double target) const {
  const std::vector<double> s = sorted_desc(load_);
  if (total_ <= 0) return 0;
  double h = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    h += s[i];
    if (h / total_ >= target) return static_cast<int64_t>(i) + 1;
  }
  return static_cast<int64_t>(s.size());
}

// ---- the VRAM budget -------------------------------------------------------------------------------------------------

int64_t hot_blobs_for(const HotBudget &b) {
  int64_t n = b.total;
  if (b.stride > 0) {
    const double avail = b.free_bytes - b.reserve_bytes - b.step_bytes - b.kv_bytes - b.cold_bytes;
    if (avail <= 0) return 0;
    n = static_cast<int64_t>(std::floor(avail / static_cast<double>(b.stride))) - std::max(b.spare_blobs, 0);
  }
  n = std::clamp<int64_t>(n, 0, std::max<int64_t>(b.total, 0));
  if (b.asked >= 0) n = std::min(n, b.asked);
  return n;
}

int64_t shared_budget(const std::vector<int64_t> &per_card, int64_t *unused) {
  if (per_card.empty()) {
    if (unused) *unused = 0;
    return 0;
  }
  const int64_t m = *std::min_element(per_card.begin(), per_card.end());
  if (unused) {
    *unused = 0;
    for (int64_t b : per_card) *unused += b - m;
  }
  return m;
}

// ---- one hot set -----------------------------------------------------------------------------------------------------

ExpertPlanner::ExpertPlanner(int layers, int experts, std::vector<uint8_t> hot, const PlannerOptions &o)
    : L_(layers), E_(experts), o_(o), hot_(std::move(hot)) {
  if (layers < 1 || experts < 1 || hot_.size() != static_cast<size_t>(layers) * static_cast<size_t>(experts) || o.max_moves < 0 || o.max_per_layer < 0)
    throw std::invalid_argument("expert planner: shape / options");
}

int64_t ExpertPlanner::hot_count() const { return std::count(hot_.begin(), hot_.end(), uint8_t{1}); }

namespace {
struct Item {
  int l, e;
  double v;
};
}  // namespace

Plan ExpertPlanner::plan(const std::vector<double> &loads, int64_t budget, const std::vector<uint8_t> *no_enter, const std::vector<uint8_t> *no_leave) {
  if (loads.size() != hot_.size()) throw std::invalid_argument("expert planner: loads of another shape");
  if (no_enter && no_enter->size() != hot_.size()) throw std::invalid_argument("expert planner: no_enter of another shape");
  if (no_leave && no_leave->size() != hot_.size()) throw std::invalid_argument("expert planner: no_leave of another shape");
  Plan p;
  p.budget = budget;
  if (paused_) {
    ++paused_rounds_;
    p.hot_now = hot_count();
    return p;
  }
  double total = 0;
  for (double v : loads) total += v;
  auto ratio = [&] {
    if (total <= 0) return 0.0;
    double h = 0;
    for (size_t i = 0; i < loads.size(); ++i)
      if (hot_[i]) h += loads[i];
    return h / total;
  };
  p.hit_before = ratio();
  int64_t limit = o_.max_moves;
  if (o_.stride > 0 && o_.max_bytes > 0) limit = std::min<int64_t>(limit, o_.max_bytes / static_cast<int64_t>(o_.stride));

  auto apply = [&](const Move &m) {
    if (m.out_expert >= 0) hot_[idx(m.out_layer, m.out_expert)] = 0;
    if (m.in_expert >= 0) hot_[idx(m.in_layer, m.in_expert)] = 1;
    p.moves.push_back(m);
  };
  auto eligible_hot = [&](size_t i) { return hot_[i] && (!no_leave || !(*no_leave)[i]); };
  auto eligible_cold = [&](size_t i) { return !hot_[i] && (!no_enter || !(*no_enter)[i]); };
  auto weaker = [](const Item &a, const Item &b) { return a.v != b.v ? a.v < b.v : a.l != b.l ? a.l < b.l : a.e < b.e; };
  auto stronger = [](const Item &a, const Item &b) { return a.v != b.v ? a.v > b.v : a.l != b.l ? a.l < b.l : a.e < b.e; };
  auto collect = [&](bool want_hot, int l0, int l1) {
    std::vector<Item> v;
    for (int l = l0; l < l1; ++l)
      for (int e = 0; e < E_; ++e) {
        const size_t i = idx(l, e);
        if (want_hot ? eligible_hot(i) : eligible_cold(i)) v.push_back({l, e, loads[i]});
      }
    return v;
  };
  auto top = [&](std::vector<Item> &v, size_t k, bool strong) {
    k = std::min(k, v.size());
    if (strong) std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end(), stronger);
    else std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end(), weaker);
    return k;
  };

  // 1 the budget: a hot set past it drops its weakest, one below it adds its strongest (opt-in: the engine's spare blobs
  // keep the count fixed, so it only reports the gap)
  if (o_.resize && limit > 0) {
    const int64_t cnt = hot_count();
    if (cnt > budget) {
      std::vector<Item> v = collect(true, 0, L_);
      const size_t k = top(v, static_cast<size_t>(std::min<int64_t>(cnt - budget, limit)), false);
      for (size_t i = 0; i < k; ++i) apply({-1, -1, v[i].l, v[i].e, -v[i].v});
    } else if (cnt < budget) {
      std::vector<Item> v = collect(false, 0, L_);
      const size_t k = top(v, static_cast<size_t>(std::min<int64_t>(budget - cnt, limit)), true);
      for (size_t i = 0; i < k; ++i) apply({v[i].l, v[i].e, -1, -1, v[i].v});
    }
  }

  // 2 swaps: the strongest cold for the weakest hot, past the hysteresis and the minimum gain; the largest gaps first
  const int64_t room = limit - static_cast<int64_t>(p.moves.size());
  auto worth = [&](const Item &c, const Item &h) { return c.v > h.v * o_.hysteresis + o_.margin && total > 0 && (c.v - h.v) >= o_.min_gain * total; };
  if (room > 0) {
    std::vector<Move> cand;
    if (o_.scope == PlanScope::global) {
      std::vector<Item> hv = collect(true, 0, L_), cv = collect(false, 0, L_);
      const size_t k = top(hv, static_cast<size_t>(room) + 1, false), kc = top(cv, static_cast<size_t>(room) + 1, true);
      for (size_t i = 0; i < std::min(k, kc); ++i) {
        if (!worth(cv[i], hv[i])) break;
        cand.push_back({cv[i].l, cv[i].e, hv[i].l, hv[i].e, cv[i].v - hv[i].v});
      }
    } else {
      for (int l = 0; l < L_; ++l) {
        std::vector<Item> hv = collect(true, l, l + 1), cv = collect(false, l, l + 1);
        const size_t want = static_cast<size_t>(o_.max_per_layer);
        const size_t k = top(hv, want, false), kc = top(cv, want, true);
        for (size_t i = 0; i < std::min(k, kc); ++i) {
          if (!worth(cv[i], hv[i])) break;
          cand.push_back({cv[i].l, cv[i].e, hv[i].l, hv[i].e, cv[i].v - hv[i].v});
        }
      }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Move &a, const Move &b) { return a.gain > b.gain; });
    if (cand.size() > static_cast<size_t>(room)) {
      cand.resize(static_cast<size_t>(room));
      p.capped = true;
    }
    for (const Move &m : cand) apply(m);
  }

  for (const Move &m : p.moves) {
    if (m.in_expert >= 0) p.bytes_in += static_cast<int64_t>(o_.stride);
    if (m.out_expert >= 0) p.bytes_out += static_cast<int64_t>(o_.stride);
  }
  p.hot_now = hot_count();
  p.hit_after = ratio();
  moves_ += static_cast<int64_t>(p.moves.size());
  ++rounds_;
  return p;
}

void ExpertPlanner::undo(const Move &m) {
  if (m.in_expert >= 0) hot_[idx(m.in_layer, m.in_expert)] = 0;
  if (m.out_expert >= 0) hot_[idx(m.out_layer, m.out_expert)] = 1;
  --moves_;
}

PerCardPlanner::PerCardPlanner(int layers, int experts, int cards, const std::vector<uint8_t> &hot, const PlannerOptions &o) {
  if (cards < 1) throw std::invalid_argument("per-card planner: cards");
  for (int c = 0; c < cards; ++c) cards_.emplace_back(layers, experts, hot, o);
}

std::vector<Plan> PerCardPlanner::plan(const std::vector<double> &loads, const std::vector<int64_t> &budgets, const std::vector<uint8_t> *no_enter,
                                       const std::vector<uint8_t> *no_leave) {
  if (budgets.size() != cards_.size()) throw std::invalid_argument("per-card planner: one budget per card");
  std::vector<Plan> out;
  for (size_t c = 0; c < cards_.size(); ++c) out.push_back(cards_[c].plan(loads, budgets[c], no_enter, no_leave));
  return out;
}

}  // namespace xenithium::model
