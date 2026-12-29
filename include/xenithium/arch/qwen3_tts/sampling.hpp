// Xenithium · how a Qwen3-TTS frame's codes are chosen, on the host.
//   code 0 (the talker's head, sampled by the batch engine like a token): the reference's rules beside the request's
//     penalty - every control id of the codec vocabulary (at or above the codebook size) refused except eos, eos
//     refused for the first kMinFrames frames - written as -inf into the logits before the engine samples them;
//   codes 1 .. (the code predictor's heads, drawn inside the step): the request's temperature, top-k and top-p (the
//     reference's subtalker_* parameters default to its talker ones), one generator per sequence seeded from the
//     request, so a sequence's codes do not depend on the others in its steps.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"

namespace xenithium::arch::qwen3_tts {

inline constexpr int kMinFrames = 2;  // the reference's generate(): min_new_tokens

// The code-0 rules on one logits row [talker vocab] after `frames` frames of the sequence.
void refuse_code0(const Config &c, std::span<float> logits, int64_t frames, int min_frames = kMinFrames);

struct CodeSampling {
  float temperature = 0;  // <= 0: the largest logit (the lowest id among equals)
  int top_k = 0;          // 0: every id
  float top_p = 1;        // the smallest set of the most likely ids whose probability reaches it
  uint64_t seed = 0;
};

class CodeSampler {
 public:
  explicit CodeSampler(const CodeSampling &s);
  // One code from a logits row: temperature, then top-k, then top-p, then a draw (double precision).
  [[nodiscard]] int32_t pick(std::span<const float> logits);

 private:
  CodeSampling s_;
  std::mt19937_64 rng_;
  std::vector<std::pair<float, int32_t>> order_;
  std::vector<double> prob_;
};

}  // namespace xenithium::arch::qwen3_tts
