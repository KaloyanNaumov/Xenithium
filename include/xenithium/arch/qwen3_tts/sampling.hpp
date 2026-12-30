// Xenithium · how a Qwen3-TTS frame's codes are chosen.
//   code 0 (the talker's head, sampled by the batch engine like a token): the reference's rules beside the request's
//     penalty - every control id of the codec vocabulary (at or above the codebook size) refused except eos, eos
//     refused for the first kMinFrames frames - written as -inf into the logits before the engine samples them;
//   codes 1 .. (the code predictor's heads, drawn inside the step on the card: code_pick.hpp): the request's
//     temperature, top-k and top-p (the reference's subtalker_* parameters default to its talker ones) as a CodeDraw.
//     A draw's noise is keyed by the request's seed, the frame and the group, so a sequence's codes do not depend on
//     the others in its steps. pick_code_ref is the card's pick on the host, bit for bit.
#pragma once

#include <cstdint>
#include <span>

#include "xenithium/arch/qwen3_tts/arch.hpp"

namespace xenithium::arch::qwen3_tts {

inline constexpr int kMinFrames = 2;  // the reference's generate(): min_new_tokens

// The code-0 rules on one logits row [talker vocab] after `frames` frames of the sequence.
void refuse_code0(const Config &c, std::span<float> logits, int64_t frames, int min_frames = kMinFrames);

// A request's sampling of codes 1 ...
struct CodeSampling {
  float temperature = 0;  // <= 0: the largest logit (the lower id among equals)
  int top_k = 0;          // 0: every id
  float top_p = 1;        // the smallest set of the most likely ids whose probability reaches it
  uint64_t seed = 0;
};

// One sequence's draw of codes 1 .. in a step, as the card's pick reads it: code g of the frame draws noise
// (key, draw + g, id).
struct CodeDraw {
  uint64_t key = 0;   // the sequence's noise key (its seed, mixed)
  uint64_t draw = 0;  // the frame's draws start here: frames before it x code groups
  float inv_t = 0;    // 1 / temperature; 0 = the largest logit
  int32_t top_k = 0;  // 0 = every id
  float top_p = 1;    // in (0, 1]
};

// A sequence's draw from its request's sampling, at its first frame. Throws on a top_p outside (0, 1] or a negative
// top_k.
[[nodiscard]] CodeDraw code_draw(const CodeSampling &s);

// Code `group` of a frame from one logits row by `d`, as the card picks it (pick_math.hpp).
[[nodiscard]] int32_t pick_code_ref(const CodeDraw &d, int group, std::span<const float> logits);

}  // namespace xenithium::arch::qwen3_tts
