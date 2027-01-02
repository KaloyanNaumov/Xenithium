// Xenithium · the Qwen3-TTS codec decoder on the host: frame codes -> waveform in fp32 activations with double sums, no
// other rounding. The truth the card's decoder is bounded against, and the gate's reading of the checkpoint against the
// reference's decode. Host only (xenithium_model).
//
// The decoder (speech_tokenizer/model.safetensors `decoder.*`, every op causal in time):
//   1. split RVQ: per codebook the entry embedding_sum[code] / max(cluster_usage[code], 1e-5), summed per group (the
//      semantic codebook, then the acoustic ones), each group's sum through its 1x1 output projection, the groups added;
//   2. pre_conv: causal conv codebook_dim -> latent_dim, kernel 3;
//   3. the transformer over time: input_proj (+bias) -> layers of [RMSNorm, attention (rope theta, rotate-half, causal,
//      each position sees the last `sliding_window` positions including itself), layer scale, residual; RMSNorm, SwiGLU
//      MLP, layer scale, residual] -> RMSNorm -> output_proj (+bias);
//   4. per upsampling ratio r: transposed conv latent -> latent (kernel = stride = r), then a ConvNeXt block (causal
//      depthwise conv k7, LayerNorm over channels eps 1e-6, Linear x4, exact GELU, Linear back, x gamma, residual);
//   5. causal conv latent -> decoder_dim k7; per upsample rate s a block [SnakeBeta, transposed conv kernel 2s stride s
//      trimmed to s x frames, residual units of dilation 1, 3, 9: (SnakeBeta, conv k7 dilated, SnakeBeta, conv k1) +
//      residual]; SnakeBeta; causal conv -> 1 channel k7; clamp to [-1, 1].
// SnakeBeta: x + sin(x e^alpha)^2 / (e^beta + 1e-9), per channel.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::qwen3_tts {

class CodecDecoderRef {
 public:
  // Reads the decoder's tensors (codec_decoder_tensors) from the speech tokenizer's checkpoint. Throws naming a tensor
  // that is missing or not F32.
  CodecDecoderRef(const CodecDecoderConfig &c, const model::Checkpoint &ck);

  // An intermediate result: its stage name ("quantized", "pre_conv", "pre_transformer", "upsample<i>.<j>",
  // "decoder<i>", "wav") and its values channel-major [channels][time].
  using StageFn = std::function<void(std::string_view stage, int channels, int time, std::span<const float> values)>;

  // The tensors this read of the checkpoint holds (F32, the shapes codec_decoder_tensors expects) and the codebook
  // entries it built from them: the card's decoder loads the same bytes through these, so one file read, one
  // validation and one reading of the quantizer's normalisation serve both sides.
  [[nodiscard]] std::span<const float> weight(const std::string &name) const { return at(name).v; }
  [[nodiscard]] const std::vector<std::vector<float>> &codebooks() const { return codebooks_; }

  // codes [frames][quantizers] (every code in [0, codebook_size)) -> samples [frames x samples_per_frame], whole (no
  // chunking). `threads` splits channels over host threads; the result does not depend on it. on_stage (optional)
  // sees every stage.
  [[nodiscard]] std::vector<float> decode(std::span<const int32_t> codes, int frames, int threads, const StageFn &on_stage = {}) const;

  [[nodiscard]] const CodecDecoderConfig &config() const { return c_; }

 private:
  struct Tensor {
    std::vector<float> v;
    std::vector<int64_t> shape;
  };
  [[nodiscard]] const Tensor &at(const std::string &name) const;

  CodecDecoderConfig c_;
  std::vector<std::pair<std::string, Tensor>> tensors_;  // sorted by name
  std::vector<std::vector<float>> codebooks_;  // per quantizer [codebook_size][vq_dim]: embedding_sum / usage
};

}  // namespace xenithium::arch::qwen3_tts
