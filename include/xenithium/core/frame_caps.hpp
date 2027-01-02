// Xenithium · the frame model's capability guard. A model whose output is frames of codes (arch qwen3_tts) is stepped
// by the batch engine's plain path: one call per step over the step's slots, no drafts, no call shared between two
// requests' prompts, no re-prefill of a sequence from its tokens, and the model's own per-slot state. Some of what the
// path needs comes from the batch's configuration (the lookup's drafts, a media token) and is refused by
// BatchEngine::check_frame_model directly; what the MODEL reports is this table: every capability the step or a
// prefill call reads, with the answer that keeps the plain path. A frame model answering otherwise is refused at
// construction, naming the capability and where the engine reads it, so a StepModel question is never covered by an
// inherited default that happens to be correct.
//
// A row that only bites for some configurations reads the BatchConfig it is handed (snap_capacity, which the engine
// consults only with the prefix cache on), so the guard refuses exactly what the old hand-written check did - a
// tightening is its own change, not a side effect of a refactor.
//
// Not in the table, and why. The draft-shape questions (draft_parents, verifies_trees, accept, spec_cost,
// layout_depth, spec_cost_rows, unequal_segments, unequal_classes, deep_depth, draft_pass_ms, conf_layouts,
// conf_replays, conf_update_ms, draft_probs, first_drafts, draft_cands, want_draft_cands, draft_sampling,
// wide_depth, wide_from, kv_ahead) are read only with a depth above 0, which the drafter's row removes. The logprob
// hooks (prompt_logprobs, device_logprobs, row_logprobs, prefill_logprobs, prefill_row_logprobs, logits_cands,
// logits_cands_masked) answer about a feature the model implements or not, so an inherited no is the truth rather
// than a default that could go stale; the engine's own refusal of a prompt-logprobs request it cannot serve is at
// src/core/batch_engine.cpp:2840. prefill_inputs_begin / _advance / _abort do no work by default and change no bits.
// deny_tokens / deny_slot serve --cjk-mask alone, which a profile without Capability::deny_tokens refuses.
// note_prompt, steer_begin / _end and frame_begin are observations. kv_reserve / kv_release matter only with the
// shared pool (refused by the kv_pool_tokens row).
#pragma once

#include <span>
#include <string>

namespace xenithium::core {

class StepModel;
struct BatchConfig;

struct FrameCapability {
  const char *capability = nullptr;  // the StepModel question, as the refusal names it
  const char *phrase = nullptr;  // what a model answering otherwise has: "it keeps a shared KV pool"
  const char *reads = nullptr;  // the engine's call site: file:line and what it does with the answer
  bool (*allowed)(const StepModel &, const BatchConfig &) = nullptr;  // true = the plain step path holds with this answer
  std::string (*note)(const StepModel &) = nullptr;  // a value the refusal quotes (the draft's depth); null = none
};

// The capabilities a frame model (frame_width() > 0) must answer as the plain step path assumes them.
std::span<const FrameCapability> frame_capabilities();

// The table for one model, in its rows' order: every capability the plain step path assumes. Throws
// std::invalid_argument naming the first capability the model breaks and where the engine reads it. A text model
// (frame_width() == 0) is never asked. BatchEngine::check_frame_model calls this after its configuration checks.
void frame_check(const StepModel &m, const BatchConfig &cfg);

}  // namespace xenithium::core
