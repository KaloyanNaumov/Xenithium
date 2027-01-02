// Xenithium · the Qwen3-TTS model as the batch engine's frame model (core::StepModel with frame_width = code groups).
//   prompt: each prompt token is a prompt row (prompt.hpp: prompt_token), prefilled in calls of kMaxCallRows rows;
//   code 0: a step's token, drawn by the engine from logits() with the request's sampling and penalty; picks() and
//     logits() carry the code-0 rules (sampling.hpp: refuse_code0) for each row's frame count;
//   codes 1 ..: drawn inside the step on the card from the code predictor's logits with the request's sampling
//     (frame_begin), one CodeDraw per slot; step_frames() hands the step's frames to the engine.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "xenithium/arch/qwen3_tts/model.hpp"
#include "xenithium/arch/qwen3_tts/sampling.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::qwen3_tts {

class SpeechStepModel final : public core::StepModel {
 public:
  explicit SpeechStepModel(SpeechModel &m);

  int slots() const override;
  int64_t capacity() const override;
  int64_t vocab() const override;
  int max_rows() const override;
  int prefill_chunk() const override;
  int frame_width() const override;

  void begin(int slot) override;
  void frame_begin(int slot, const core::SamplingParams &p) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;
  void step_frames(int rows, int32_t *out) override;

 private:
  // The last call's code-0 logits [rows][vocab] with the rules applied for rows' slots.
  void read_logits(const std::vector<int> &slots);

  SpeechModel &m_;
  const Config &c_;
  std::vector<int64_t> frames_fed_;              // per slot: frames stepped since begin
  std::vector<std::optional<CodeDraw>> draws_;   // per slot: its request's draw of codes 1 .. (at its first frame)
  std::vector<CodeDraw> step_draws_;             // the step's rows' draws, at their frames
  std::vector<float> logits_;                    // the last call's rows, rules applied
  std::vector<int32_t> frames_;                  // the last step's [rows][code groups]
  int rows_ = 0;
};

}  // namespace xenithium::arch::qwen3_tts
