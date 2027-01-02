// Xenithium · the frame model's capability table (frame_caps.hpp). One predicate per row: the answer the batch
// engine's plain step path assumes, with the line that reads it. The predicates only ask questions - none may change
// the model's state or depend on a call that ran before it, since they run once, at construction, before the model
// has seen a request. A row that turns out to cost nothing is dropped here and not left as an unexplained no.
#include "xenithium/core/frame_caps.hpp"

#include <string>

#include "xenithium/core/batch_engine.hpp"

namespace xenithium::core {

namespace {

// the step is one plain call: no draft tree to verify and no re-prefill of a sequence from its tokens
bool drafts_off(const StepModel &m, const BatchConfig &) { return m.draft_depth(1) == 0; }
std::string draft_depth_note(const StepModel &m) { return " (draft depth " + std::to_string(m.draft_depth(1)) + ")"; }
// a sequence lives in the model's own per-slot state for its whole life: nothing gives its pages up and nothing
// re-prefills it from its tokens when the pool runs short
bool own_state(const StepModel &m, const BatchConfig &) { return m.kv_pool_tokens() == 0; }
// the engine only touches snapshots with the prefix cache on (BatchEngine::pc_on_); a frame sequence is never forked
// or continued from one, so the cache being asked of a model that has them is the refusal, not the model
bool no_snapshot_cache(const StepModel &m, const BatchConfig &cfg) { return m.snap_capacity() == 0 || !cfg.prefix_cache; }
bool one_rope_tier(const StepModel &m, const BatchConfig &) { return m.rope_tiers() == 1; }
// a merged call's members are read through prefill_result, and the frame model's prefill_pick / prefill_logits
// answer for the one call it ran itself: a second request in the call would read another sequence's rows. The cap is
// the whole question - the engine takes min(BatchConfig::prefill_merge, this) and never asks prefill_mergeable below
// two, so the guard does not either (it would have to invent a probe row to ask it with).
bool merge_cap_is_one(const StepModel &m, const BatchConfig &) { return m.prefill_merge_max() <= 1; }
// a recorded step is not timed, and the prefill's stall and part budgets read those times
bool steps_are_timed(const StepModel &m, const BatchConfig &) { return !m.step_recorded(); }
// a call split into layer parts is advanced between decode steps by prefill_begin / prefill_advance, which a frame
// model does not implement: its call is one step over its rows
bool calls_are_whole(const StepModel &m, const BatchConfig &) { return !m.prefill_long_parts(); }
// a shorter segment or a per-sequence row count means the step runs in several calls, which would move a frame's
// rows between calls; the plain path runs the whole step at once
bool rows_are_flat(const StepModel &m, const BatchConfig &) { return m.seg_rows_max() == m.max_rows() && m.step_rows_at(1) == m.max_rows(); }
// a candidate row replaces the logits the sampler reads, so the code-0 rules a frame model writes into its logits
// would be skipped; and its picks() must stay the argmax of that masked row
bool picks_from_logits(const StepModel &m, const BatchConfig &) { return m.cand_tiles() == 0 && m.cand_cards() == 0; }

}  // namespace

std::span<const FrameCapability> frame_capabilities() {
  static constexpr FrameCapability caps[] = {
      {"StepModel::draft_depth", "it drafts", "src/core/batch_engine.cpp:764 (one step per row: a tree sizes the segment)", drafts_off, draft_depth_note},
      {"StepModel::kv_pool_tokens", "it keeps a shared KV pool", "src/core/batch_engine.cpp:143 (a preempted request would be re-prefilled from its tokens)",
       own_state, nullptr},
      {"StepModel::snap_capacity", "the prefix cache is on",
       "src/core/batch_engine.cpp:146 (a sequence would continue from a saved state; turn BatchConfig::prefix_cache off)", no_snapshot_cache, nullptr},
      {"StepModel::rope_tiers", "it has more than one rope tier", "src/core/batch_engine.cpp:153 (rows are placed by tier)", one_rope_tier, nullptr},
      {"StepModel::prefill_merge_max", "it merges prefill calls", "src/core/batch_engine.cpp:3133 (several requests' prompts share one call)", merge_cap_is_one,
       nullptr},
      {"StepModel::step_recorded", "it records its steps", "src/core/batch_engine.cpp:1324 (a recorded step is not timed; the budgets read the times)",
       steps_are_timed, nullptr},
      {"StepModel::prefill_long_parts", "it splits prefill calls into layer parts", "src/core/batch_engine.cpp:3083 (prefill_begin / prefill_advance drive it)",
       calls_are_whole, nullptr},
      {"StepModel::seg_rows_max / step_rows_at", "it segments the step's rows", "src/core/batch_engine.cpp:1219 (a step of more than one call)", rows_are_flat,
       nullptr},
      {"StepModel::cand_tiles", "it answers with sampling candidates", "src/core/batch_engine.cpp:613 (the candidates replace the logits row)", picks_from_logits,
       nullptr},
  };
  return caps;
}

void frame_check(const StepModel &m, const BatchConfig &cfg) {
  if (m.frame_width() <= 0) return;
  for (const FrameCapability &c : frame_capabilities())
    if (!c.allowed(m, cfg)) {
      std::string what = c.phrase;
      if (c.note) what += c.note(m);
      throw std::invalid_argument("batch engine: a model of frames (speech) runs plain steps on its own per-slot state; " + what + " (" + c.capability + " read at " +
                                  c.reads + ")");
    }
}

}  // namespace xenithium::core
