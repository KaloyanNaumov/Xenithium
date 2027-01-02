// Xenithium · the Qwen3-TTS talker and code predictor on the host: prompt rows -> frames of codes, in fp32
// activations with double sums over the checkpoint's bf16 weights (host_ops.hpp). The truth the card's talker is
// bounded against, and the gate's reading of the checkpoint against the reference's generation. Host only
// (xenithium_model).
//
// A sequence: prefill(prompt) runs the talker over the prompt rows and returns the first frame's code-0 logits (the
// codec head over the last normed hidden). Then per frame, step(code0): the code predictor starts a fresh sequence
// [the talker's last normed hidden, codec_embedding(code0)] through small_to_mtp_projection, head 0 scores code 1;
// pass g (1 .. groups - 2) embeds code g with predictor embedding g - 1 and head g scores code g + 1; the talker's
// next input is codec_embedding(code0) + sum_g predictor_embedding_g(code g + 1) + text_projection(tts_pad), and its
// forward gives the next frame's code-0 logits.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/prompt.hpp"
#include "xenithium/arch/qwen3_tts/sampling.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::qwen3_tts {

class SpeechRef {
 public:
  // Reads the talker's and the code predictor's tensors (`talker.*`, BF16) from model.safetensors. Throws naming a
  // tensor that is missing or not BF16 of its expected shape.
  SpeechRef(const Config &c, const model::Checkpoint &ck, int threads);
  ~SpeechRef();
  SpeechRef(const SpeechRef &) = delete;
  SpeechRef &operator=(const SpeechRef &) = delete;

  // Starts a sequence on the prompt; returns the first frame's code-0 logits [talker vocab].
  [[nodiscard]] std::vector<float> prefill(std::span<const PromptRow> prompt);

  // Picks code `group` (1 .. code_groups - 1) of a frame from the code predictor's logits [codebook size].
  using CodePick = std::function<int32_t(int group, std::span<const float> logits)>;
  struct Frame {
    std::vector<int32_t> codes;      // [code_groups], code 0 first
    std::vector<float> next_logits;  // the next frame's code-0 logits
  };
  // Completes the frame whose code 0 is `code0` (a codebook entry, below the codebook size) and runs the talker on it.
  [[nodiscard]] Frame step(int32_t code0, const CodePick &pick);

  // Talker positions held (prompt rows + frames stepped).
  [[nodiscard]] int64_t positions() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The reference's generation rules for code 0, as a greedy pick: a repetition penalty over the code 0s generated so
// far (a logit l of such an id becomes l / p when positive, l x p otherwise), every control id (at or above the
// codebook size) refused except eos, eos refused for the first min_frames frames. The penalty comes from
// generation_config.json; min_frames is fixed by the reference's generate().
struct Code0Rules {
  double repetition_penalty = 1.0;
  int min_frames = kMinFrames;
};
[[nodiscard]] int32_t greedy_code0(const Config &c, std::span<const float> logits, std::span<const int32_t> generated, const Code0Rules &rules);

// The index of the largest value (the lowest index among equals).
[[nodiscard]] int32_t argmax(std::span<const float> v);

}  // namespace xenithium::arch::qwen3_tts
