// Xenithium · the Qwen3-TTS batch-engine adapter (step_model.hpp).
#include "xenithium/arch/qwen3_tts/step_model.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>

#include "xenithium/arch/qwen3_tts/prompt.hpp"

namespace xenithium::arch::qwen3_tts {

SpeechStepModel::SpeechStepModel(SpeechModel &m)
    : m_(m), c_(m.config()), frames_fed_(static_cast<size_t>(m.options().slots), 0), codes_(static_cast<size_t>(m.options().slots)) {}

int SpeechStepModel::slots() const { return m_.options().slots; }
int64_t SpeechStepModel::capacity() const { return m_.options().context; }
int64_t SpeechStepModel::vocab() const { return c_.talker.vocab; }
int SpeechStepModel::max_rows() const { return m_.options().slots; }
int SpeechStepModel::prefill_chunk() const { return kMaxCallRows; }
int SpeechStepModel::frame_width() const { return c_.code_groups; }

void SpeechStepModel::begin(int slot) {
  m_.begin(slot);
  frames_fed_.at(static_cast<size_t>(slot)) = 0;
}

void SpeechStepModel::frame_begin(int slot, const core::SamplingParams &p) {
  // an unseeded request draws its own seed, as the engine's sampler does for code 0
  const uint64_t seed = p.has_seed ? p.seed : std::random_device{}();
  codes_.at(static_cast<size_t>(slot)).emplace(CodeSampling{.temperature = p.temperature, .top_k = p.top_k, .top_p = p.top_p, .seed = seed});
}

void SpeechStepModel::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;
  std::vector<PromptRow> rows;
  for (int i = 0; i < n; ++i) {
    const std::optional<PromptRow> row = prompt_row(c_, tokens[i]);
    if (!row) throw std::invalid_argument("qwen3_tts: prompt token " + std::to_string(tokens[i]) + " is no prompt row (prompt_token makes them)");
    rows.push_back(*row);
  }
  m_.prefill(slot, rows);
  read_logits({slot});
}

int32_t SpeechStepModel::prefill_pick() {
  int32_t out = 0;
  picks(1, &out);
  return out;
}

void SpeechStepModel::prefill_logits(std::vector<float> &row) { row.assign(logits_.begin(), logits_.begin() + c_.talker.vocab); }

void SpeechStepModel::step(const std::vector<int> &slots, const int32_t *tokens) {
  const size_t rows = slots.size();
  std::vector<CodeSampler *> samplers;
  for (const int slot : slots) {
    std::optional<CodeSampler> &s = codes_.at(static_cast<size_t>(slot));
    if (!s) throw std::logic_error("qwen3_tts: a step on slot " + std::to_string(slot) + " before its request's frame_begin");
    samplers.push_back(&*s);
  }
  frames_.assign(rows * static_cast<size_t>(c_.code_groups), 0);
  m_.step(slots, std::span<const int32_t>(tokens, rows), [&](int group, int n, std::span<const float> l, std::span<int32_t> codes) {
    (void)group;
    const size_t width = l.size() / static_cast<size_t>(n);
    for (int r = 0; r < n; ++r) codes[static_cast<size_t>(r)] = samplers[static_cast<size_t>(r)]->pick(l.subspan(static_cast<size_t>(r) * width, width));
  }, frames_);
  for (const int slot : slots) ++frames_fed_.at(static_cast<size_t>(slot));
  read_logits(slots);
}

void SpeechStepModel::read_logits(const std::vector<int> &slots) {
  m_.logits(logits_);
  rows_ = static_cast<int>(slots.size());
  const size_t V = static_cast<size_t>(c_.talker.vocab);
  for (size_t r = 0; r < slots.size(); ++r) refuse_code0(c_, std::span<float>(logits_.data() + r * V, V), frames_fed_.at(static_cast<size_t>(slots[r])));
}

void SpeechStepModel::picks(int rows, int32_t *out) {
  const size_t V = static_cast<size_t>(c_.talker.vocab);
  for (int r = 0; r < std::min(rows, rows_); ++r) {
    const float *row = logits_.data() + static_cast<size_t>(r) * V;
    out[r] = static_cast<int32_t>(std::max_element(row, row + V) - row);
  }
}

void SpeechStepModel::logits(int rows, std::vector<float> &out) {
  out.assign(logits_.begin(), logits_.begin() + static_cast<long>(std::min(rows, rows_)) * c_.talker.vocab);
}

void SpeechStepModel::step_frames(int rows, int32_t *out) {
  std::copy_n(frames_.begin(), static_cast<size_t>(std::min(rows, rows_)) * static_cast<size_t>(c_.code_groups), out);
}

}  // namespace xenithium::arch::qwen3_tts
