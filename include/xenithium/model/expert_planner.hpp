// Xenithium · the expert planner: which routed experts are hot (in VRAM) on the cards, from the load the engine measured.
// Host only. The engine (qwen38::Model) feeds it and carries the moves out; the tests replay loads through the same code.
//
//   ExpertLoad     the measured load: decode reads per (layer, expert), decayed with a half-life in decode steps (the
//                  window; vLLM's EPLB `window_size`), seeded from the recorded ranking at load. Gives the hit ratio of a
//                  placement (the share of reads that hit an expert in VRAM) and the curve of hit ratio over hot count.
//   hot_blobs_for  how many expert blobs a card can keep in VRAM: what is free less the reserve, the step budget, the KV
//                  and the exchange's spare blobs, over the blob stride.
//   ExpertPlanner  one hot set: given the loads and a budget, the next round's moves, bounded in count and bytes
//                  (vLLM's `max_moves_per_rank`), each swap only past a hysteresis and a minimum hit-ratio gain.
//   PerCardPlanner one ExpertPlanner per card: with the expert TP layout every card holds a slice of every expert and its
//                  own table, so a card with less free VRAM keeps fewer experts hot than its neighbour. The engine runs
//                  the shared layout (one set, the smallest card's budget) until the tables' per-card sets are proven.
//   parse_eplb_config  --eplb-config JSON (vLLM's keys, as a subset; every other key refused with the list it takes).
//   combine_loads      the planning load of the two phases: decode_weight x decode reads + prefill_weight x prefill reads.
//
// Scores: a read is one expert in one decode step (the union over the step's rows). The loads are those reads, decayed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xenithium::model {

// ---- --eplb-config ---------------------------------------------------------------------------------------------------

enum class PlanScope : uint8_t { layer, global };  // layer: a layer keeps its hot count; global: one budget over all layers

struct EplbConfig {
  int window_size = 0;           // decode steps; the load's weight halves every window_size / 2 steps. 0 = the engine's own (137)
  int step_interval = 0;         // decode steps between rounds. 0 = the engine's own (4)
  int max_moves_per_rank = 0;    // swaps per round (per card). 0 = the spare blobs the VRAM plan holds
  double move_min_gain = 0;      // a swap must raise the hit ratio by this fraction of the window's reads (0..1)
  double tier_hysteresis = 0;    // a cold expert replaces a hot one when its load > hot x this. 0 = the engine's own (1.25)
  std::string state_path;        // the ranking file (XRC1): the load at the last save, read at the next start
  bool log_balancedness = false; // one log line per round: hit ratio, moves, bytes
  // this engine's own keys
  PlanScope scope = PlanScope::layer;  // xen_scope: "layer" | "global"
  int64_t round_mib = 0;               // xen_round_mib: bytes one card copies per round in one direction; 0 = no cap
  // vLLM's decode_token_weight / prefill_token_weight: whose routing the placement serves. A decode read is one expert in
  // one decode step (the union over the step's rows); a prefill read is one routed pick of one prompt row (a 4096-row
  // chunk makes 4096 x topk of them). -1 = the engine's own (decode 1, prefill 0: the placement follows decode, as before).
  double decode_token_weight = -1;
  double prefill_token_weight = -1;
  bool paused = false;                 // paused (vLLM's eplb.pause): the load is measured, no round runs and the ranking file is not rewritten
  bool any = false;                    // the text named at least one key
};

// vLLM's EPLBConfig subset: window_size, step_interval, max_moves_per_rank, move_min_gain, tier_hysteresis, state_path,
// log_balancedness, plus the ones this build holds at their only value (policy "incremental", use_async true,
// num_redundant_experts 0). Empty text = the defaults. false: `err` says which key or value is refused and why.
bool parse_eplb_config(std::string_view text, EplbConfig &out, std::string &err);

// The load a round plans by: the two phases' reads (same shape), each times its weight. A zero weight leaves the phase out.
std::vector<double> combine_loads(const std::vector<double> &decode, double decode_weight, const std::vector<double> &prefill, double prefill_weight);

// ---- the measured load -----------------------------------------------------------------------------------------------

class ExpertLoad {
 public:
  // half_life_steps <= 0: no decay (the loads only grow).
  ExpertLoad(int layers, int experts, double half_life_steps);
  // The recorded ranking as the first load: each layer scaled to `reads` reads (so the traffic soon decides).
  void seed(const std::vector<double> &prior, double reads = 16);
  // `delta` [layer][expert]: reads counted over `steps` decode steps. The older load decays by those steps first.
  void add(const std::vector<double> &delta, int64_t steps);

  int layers() const { return L_; }
  int experts() const { return E_; }
  const std::vector<double> &loads() const { return load_; }
  double total() const { return total_; }
  double layer_total(int layer) const;
  int64_t steps() const { return steps_; }          // decode steps counted since the start
  double half_life() const { return half_; }
  // The window changes for the steps counted from now on (the load held so far keeps its weight; runtime control, eplb.set).
  void set_half_life(double half_life_steps) { half_ = half_life_steps; }
  // The window as a number of steps: how many steps of traffic the loads hold now (min(steps, 2 x half-life)).
  double window_steps() const;

  // The share of the loads that hit an expert flagged hot ([layer][expert] flags); 0 with no load.
  double hit_ratio(const std::vector<uint8_t> &hot) const;
  double layer_hit_ratio(const std::vector<uint8_t> &hot, int layer) const;
  // The best a hot set of `n` experts can do: the n largest loads' share of the total.
  double best_hit_ratio(int64_t n) const;
  // (hot count, best hit ratio) at the given hot counts (ascending or not; counts past the experts are cut).
  std::vector<std::pair<int64_t, double>> curve(const std::vector<int64_t> &counts) const;
  // The least hot count whose best hit ratio reaches `target` (0..1); the total when none does.
  int64_t hot_for_hit(double target) const;

 private:
  int L_, E_;
  double half_;
  std::vector<double> load_;
  double total_ = 0;
  int64_t steps_ = 0;
};

// ---- the VRAM budget -------------------------------------------------------------------------------------------------

struct HotBudget {
  double free_bytes = 0;     // free on the card when the experts are placed
  double reserve_bytes = 0;  // kept free (--reserve) and other fixed claims (the oneDNN repack slots)
  double step_bytes = 0;     // the step budget's buffers still to come
  double kv_bytes = 0;       // the KV pool still to come
  double cold_bytes = 0;     // the cold set's own buffers (prompt staging, layer-ahead fetch, the spares' bytes), taken before the count
  size_t stride = 0;         // bytes of one expert's blob on a card
  int spare_blobs = 0;       // the exchange's spare VRAM blobs (the cold set's copies land in them)
  int64_t total = 0;         // blobs the card could hold (layers x experts)
  int64_t asked = -1;        // --hot: a cap; -1 = as many as fit
};

// Blobs a card keeps hot: (free - reserve - step - kv - cold) / stride, less the spare blobs, in [0, total], capped by `asked`.
int64_t hot_blobs_for(const HotBudget &b);
// The shared layout's budget: the smallest card's. `unused` (optional) = the blobs the richer cards could hold beyond it.
int64_t shared_budget(const std::vector<int64_t> &per_card, int64_t *unused = nullptr);

// ---- one hot set -----------------------------------------------------------------------------------------------------

struct PlannerOptions {
  PlanScope scope = PlanScope::layer;
  int max_moves = 32;        // swaps (or drops / adds) per round
  int max_per_layer = 16;    // scope layer: swaps per layer per round
  int64_t max_bytes = 0;     // bytes one card copies in one direction per round (swaps x stride); 0 = no cap
  size_t stride = 0;         // bytes of one blob on a card (0: the byte cap and the byte counts are off)
  double hysteresis = 1.25;  // a cold expert replaces a hot one when its load > hot x hysteresis + margin
  double margin = 1.0;       // reads
  double min_gain = 0.0;     // ... and the swap raises the hit ratio by at least this fraction of the total load
  bool resize = false;       // follow the budget: drop the weakest hot experts past it, add the strongest cold below it
};

struct Move {
  int in_layer = -1, in_expert = -1;    // the cold expert that enters VRAM (-1: none, a drop)
  int out_layer = -1, out_expert = -1;  // the hot expert that leaves (-1: none, an add)
  double gain = 0;                      // load(in) - load(out) when chosen
  bool swap() const { return in_expert >= 0 && out_expert >= 0; }
};

struct Plan {
  std::vector<Move> moves;
  int64_t hot_now = 0;          // hot experts after the moves
  int64_t budget = 0;           // what the card can hold
  double hit_before = 0, hit_after = 0;
  int64_t bytes_in = 0;         // blob bytes one card copies host -> card for the moves (needs stride)
  int64_t bytes_out = 0;        // card -> host
  bool capped = false;          // more moves were wanted than the round's bounds allow
};

class ExpertPlanner {
 public:
  // hot: [layer][expert] flags, the placement the cards hold now.
  ExpertPlanner(int layers, int experts, std::vector<uint8_t> hot, const PlannerOptions &o);

  // One round. The flags show the moves from here on (undo() one the caller could not make).
  // no_enter (optional, [layer][expert]): cold experts that may not enter this round (already in VRAM elsewhere, or one
  // whose exit is in flight). no_leave: hot experts that may not leave (one whose entry is in flight).
  Plan plan(const std::vector<double> &loads, int64_t budget_blobs, const std::vector<uint8_t> *no_enter = nullptr,
            const std::vector<uint8_t> *no_leave = nullptr);
  void undo(const Move &m);
  // Paused (vLLM's eplb.pause): plan() answers an empty plan, counts no round and leaves the flags as they are.
  void set_paused(bool p) { paused_ = p; }
  bool paused() const { return paused_; }
  int64_t paused_rounds() const { return paused_rounds_; }  // rounds asked for while paused

  bool hot(int layer, int expert) const { return hot_[idx(layer, expert)] != 0; }
  const std::vector<uint8_t> &flags() const { return hot_; }
  int64_t hot_count() const;
  int64_t rounds() const { return rounds_; }
  int64_t moves() const { return moves_; }
  const PlannerOptions &options() const { return o_; }
  // The bounds and thresholds of the next rounds (the scope and the stride stay: they shaped the planner's tables; runtime control).
  void set_bounds(int max_moves, int64_t max_bytes, double hysteresis, double min_gain) {
    o_.max_moves = max_moves, o_.max_bytes = max_bytes, o_.hysteresis = hysteresis, o_.min_gain = min_gain;
  }

 private:
  size_t idx(int l, int e) const { return static_cast<size_t>(l) * static_cast<size_t>(E_) + static_cast<size_t>(e); }
  int L_, E_;
  PlannerOptions o_;
  std::vector<uint8_t> hot_;
  int64_t rounds_ = 0, moves_ = 0, paused_rounds_ = 0;
  bool paused_ = false;
};

// One planner per card, each with its own budget (the expert TP layout: a table per card). The flags of a card are its own.
class PerCardPlanner {
 public:
  PerCardPlanner(int layers, int experts, int cards, const std::vector<uint8_t> &hot, const PlannerOptions &o);
  std::vector<Plan> plan(const std::vector<double> &loads, const std::vector<int64_t> &budgets, const std::vector<uint8_t> *no_enter = nullptr,
                         const std::vector<uint8_t> *no_leave = nullptr);
  const ExpertPlanner &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  ExpertPlanner &card(int c) { return cards_[static_cast<size_t>(c)]; }
  int cards() const { return static_cast<int>(cards_.size()); }

 private:
  std::vector<ExpertPlanner> cards_;
};

}  // namespace xenithium::model
