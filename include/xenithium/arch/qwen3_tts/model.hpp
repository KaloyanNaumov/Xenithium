// Xenithium · the Qwen3-TTS talker and code predictor on one card (semantics as speech_ref.hpp, in bf16 at the
// checkpoint's rounding points): prompt rows -> frames of codes for several sequences at once.
//
// A sequence lives in a slot. begin(slot) starts it; prefill(slot, rows) runs the talker over prompt rows after what
// the slot holds (calls of at most kMaxCallRows rows) and leaves the code-0 logits after the last. step(slots,
// code0s) completes each row's frame: the code predictor's 15 passes run every row together (pass g scores code
// g + 1, picked on the card by each row's draw, or on the host by a `pick` from the logits), then the talker runs the
// frames' inputs and leaves the next code-0 logits. logits() reads the last call's code-0 logits.
//
// Rounding points (the bf16 model's): every Linear's output bf16 (with its bias: one rounding of the sum), the
// residual stream bf16 (one rounding of residual + the block's fp32 output: rms_norm's fp32 add), the norms'
// two roundings (Qwen3RMSNorm), SwiGLU's (kernels/gemm/mlp.hpp), the attention's (kernels/attention/slot_attn.hpp),
// a frame input's (device_ops.hpp: frame_input). Logits fp32 from the bf16 hidden.
//
// The rows of a call are independent: a sequence's bits do not depend on which other sequences share its calls (the
// GEMMs' rows, the norms', the attention's), so batched == alone, bit for bit.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/prompt.hpp"
#include "xenithium/arch/qwen3_tts/sampling.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen3_tts {

inline constexpr int kMaxCallRows = 128;  // rows of one talker call (dense_gemm's largest)
static_assert(2 * kMaxSlots <= kMaxCallRows, "a talker call carries two rows a slot");

struct ModelOptions {
  int slots = 1;              // sequences held at once
  int64_t context = 4096;     // talker positions per slot: prompt rows + frames
  int dense_bytes = 2;        // the matrices on the card: 2 = bf16 (as stored), 1 = int8 per row
  bool embed_on_host = true;  // the text embedding table in pinned host memory (only prompts read it)
  int threads = 16;           // load threads
};

class SpeechModel {
 public:
  // Loads `dir`'s talker and code predictor onto card 0 of `fab` (the arch's dense plan). Throws naming the setting or
  // the tensor at fault.
  SpeechModel(Fabric &fab, const std::string &dir, const ModelOptions &opt);
  ~SpeechModel();
  SpeechModel(const SpeechModel &) = delete;
  SpeechModel &operator=(const SpeechModel &) = delete;

  [[nodiscard]] const Config &config() const;
  [[nodiscard]] const ModelOptions &options() const;

  // A fresh sequence on slot `slot` (position 0; its previous one dropped).
  void begin(int slot);
  // The prompt rows after what slot `slot` holds (any count: calls of at most kMaxCallRows rows); logits() then holds
  // the code-0 logits after the last of them (1 row).
  void prefill(int slot, std::span<const PromptRow> prompt);

  // Picks code `group` (1 .. code_groups - 1) of every row from the code predictor's logits [rows][codebook size]:
  // codes[r] for row r.
  using CodePick = std::function<void(int group, int rows, std::span<const float> logits, std::span<int32_t> codes)>;
  // Completes the frames of slots[r] whose code 0 is code0[r] (a codebook entry) and runs the talker on them: frames
  // [rows][code_groups] gets every row's codes (code 0 first); logits() then holds the rows' next code-0 logits.
  // Codes 1 .. are drawn on the card by draws[r] (sampling.hpp), with no host round trip between the passes.
  void step(std::span<const int> slots, std::span<const int32_t> code0, std::span<const CodeDraw> draws, std::span<int32_t> frames);
  // The same with codes 1 .. chosen on the host by `pick` from each pass's logits (teacher forcing, the gates): each
  // pass waits for its logits.
  void step(std::span<const int> slots, std::span<const int32_t> code0, const CodePick &pick, std::span<int32_t> frames);

  // The last call's code-0 logits [rows][talker vocab] (fp32).
  void logits(std::vector<float> &out);
  [[nodiscard]] int logit_rows() const;

  // Talker positions slot `slot` holds (prompt rows + frames).
  [[nodiscard]] int64_t positions(int slot) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::qwen3_tts
