// Xenithium · what the live expert exchange reports to the engine's stats (the server turns it into xenithium:expert_*).
// vLLM has no such series (no swapping of experts between VRAM and host), so the names keep the xenithium: prefix.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::core {

// The expert planner's view (model/expert_planner.hpp): the measured load and where the hot set stands against it. Built
// by the model about once a second while it decodes, shared (const) with the stats; the server renders it as the
// xenithium:expert_* gauges and as GET /xenithium/v1/experts. Present whenever the load is measured (also with the
// exchange off, and with every expert in VRAM).
struct ExpertPlanInfo {
  int layers = 0, experts = 0, cards = 0;
  bool exchange = false;                  // the live exchange moves experts (otherwise the set placed at load stays)
  std::string scope, layout;              // "layer" | "global"; "shared"
  double window_steps = 0, window_reads = 0;  // decode steps the load holds / its reads (decayed)
  double half_life = 0;                   // steps
  double hit_ratio = 0, hit_ratio_best = 0;   // reads that hit VRAM now / the best set of this size would
  int64_t hot_now = 0, hot_total = 0;     // experts in VRAM (all layers) / all routed experts
  std::vector<int64_t> budget_blobs;      // per card: what its VRAM could hold hot (the VRAM plan)
  int64_t shared_budget = 0, unused_blobs = 0;  // the shared layout's (the smallest card's) and what the richer cards leave
  size_t stride = 0;                      // bytes of one blob on a card
  std::vector<double> layer_reads, layer_hit;   // [layer]
  std::vector<int> layer_hot;             // [layer]
  std::vector<std::pair<int64_t, double>> curve;  // (hot count, best hit ratio): the marginal value of VRAM
  int64_t hot_for_95 = 0, hot_for_99 = 0;       // hot counts that would reach those hit ratios
  uint64_t round_moves = 0, round_bytes = 0;    // the last round that moved experts
  uint64_t rounds = 0;                    // planner rounds run
  std::string state_path;                 // the ranking file; empty = not recorded
  bool state_loaded = false;              // the load was seeded from it
  uint64_t state_saves = 0;
  double state_age_s = -1;                // since the last save; -1 never
  // The two phases (the planning load is decode_weight x decode + prefill_weight x prefill; the figures above are of it).
  double decode_weight = 1, prefill_weight = 0;
  double reads_decode = 0, reads_prefill = 0;          // the window's reads of each phase, unweighted (decayed)
  double hit_ratio_decode = 0, hit_ratio_prefill = 0;  // share of each phase's reads that hit an expert in VRAM now
  uint64_t decode_reads_total = 0, prefill_reads_total = 0;  // cumulative counts since the start (warm-up excluded)
  bool paused = false;                    // no round runs, the ranking file is not rewritten (the load is still measured)
  uint64_t deferred_prefill = 0;          // rounds put off because a prompt call was in flight (a subset of the exchange's deferred)
  std::vector<float> loads;               // [layer][experts] the decayed reads (the planning load)
  std::vector<uint8_t> hot;               // [layer][experts] flags
};

// One drive of the expert store (arch/common/iq_expert_store.hpp IqDirStats): where the GLM / DeepSeek cold experts are read
// from, and what the reads cost. The server turns it into xenithium:expert_store_*{dir}.
struct ExpertStoreDir {
  std::string path;
  double weight = 1;
  uint64_t placed_bytes = 0, experts = 0;  // stripes: what the drive holds
  int readers = 0;                         // threads of its direct-cache pool
  uint64_t read_bytes = 0, reads = 0;      // cumulative: bytes returned, experts read
  double read_s = 0, max_read_ms = 0;      // the reads' wall times summed, the longest
  std::vector<uint64_t> buckets;           // per bound of ExpertStoreInfo::bounds (not cumulative), then +Inf
  uint64_t buffered = 0;                   // reads that O_DIRECT refused
  int inflight = 0;                        // reads running now
  uint64_t queued = 0;                     // reads waiting for a thread of its pool
};
struct ExpertStoreInfo {
  bool striped = false;                    // the experts are read from stripe files on several drives (--expert-store-config dirs)
  std::vector<double> bounds;              // the histogram's upper bounds, seconds
  std::vector<ExpertStoreDir> dirs;        // [drive]; one entry for the GGUF read in place
};

struct ExpertExchangeInfo {
  bool on = false;                                // the exchange is running (ModelOptions::exchange and its plan held)
  bool paused = false;                            // eplb.pause: no rounds start (one in flight completes); eplb.resume
  uint64_t rounds = 0;                            // rounds that moved experts, cumulative
  uint64_t swaps = 0;                             // experts moved: one cold in and one hot out per swap, cumulative
  uint64_t deferred = 0;                          // rounds put off (a split prompt call in flight, or the copies not done)
  uint64_t bytes_in = 0, bytes_out = 0;           // blob bytes copied host -> cards and cards -> host, all cards, cumulative
  uint64_t hot_experts = 0, experts = 0;          // experts in VRAM now / all routed experts (layers x experts per layer)
  std::shared_ptr<const ExpertPlanInfo> plan;     // the planner's view; null while no load is measured
  double host_s = 0;                              // host time the rounds took in the step tail, cumulative: what a running request waits through
};

}  // namespace xenithium::core
