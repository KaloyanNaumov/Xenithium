// Xenithium · arch module "qwen3_tts": Qwen3-TTS 12 Hz text-to-speech (HF model_type qwen3_tts).
//
// Three networks make one 80 ms audio frame (12.5 Hz, `samples_per_frame` samples at `sample_rate`):
//   - the talker, a Qwen3 decoder (GQA with per-head q / k RMS norms, SwiGLU MLP, full rotary) over dual-track inputs:
//     every position is text_projection(text_embedding[text id]) + codec_embedding[codec id]; its head scores the
//     first code of the frame (codebook 0 plus the control ids of the codec vocabulary);
//   - the code predictor, a small Qwen3 decoder that draws the frame's other `code_groups - 1` codes one after another
//     from the talker's last hidden and code 0 (the checkpoint names its input projection `small_to_mtp_projection`);
//   - the codec decoder of the speech tokenizer (speech_tokenizer/ beside the checkpoint): split residual VQ, a
//     sliding-window transformer and a causal convolutional upsampler from the frame's codes to the waveform.
// The rope is interleaved M-RoPE in config.json, but a TTS position has equal temporal, height and width indices, so
// it is the plain 1-D rope over all head dims. Served: the voice-design checkpoints (tts_model_type voice_design); the
// voice-clone kind needs the speech encoder and is refused by name.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::qwen3_tts {

// One Qwen3 decoder stack: the talker or the code predictor.
struct DecoderConfig {
  int layers = 0;
  int hidden = 0;
  int inter = 0;  // SwiGLU intermediate size
  int q_heads = 0, kv_heads = 0, head_dim = 0;
  int64_t vocab = 0;  // ids one head scores
  int64_t max_positions = 0;
  double rms_eps = 0;
  double rope_theta = 0;

  [[nodiscard]] int64_t q_rows() const { return static_cast<int64_t>(q_heads) * head_dim; }
  [[nodiscard]] int64_t kv_rows() const { return static_cast<int64_t>(kv_heads) * head_dim; }
};

// The control ids of the talker's codec vocabulary (above the codebook's codes).
struct CodecIds {
  int64_t pad = -1, bos = -1, eos = -1;
  int64_t think = -1, nothink = -1, think_bos = -1, think_eos = -1;
  std::vector<std::pair<std::string, int64_t>> languages;  // "english" -> its id, in config.json order
};

// speech_tokenizer/config.json `decoder_config`: codes -> waveform.
struct CodecDecoderConfig {
  int quantizers = 0;           // codebooks per frame (one semantic, the rest acoustic)
  int semantic_quantizers = 0;
  int codebook_size = 0;        // entries per codebook
  int codebook_dim = 0;         // the quantizer's output channels; each codebook stores codebook_dim / 2 values
  int latent_dim = 0;           // the transformer's input / output channels and the upsampler's
  int decoder_dim = 0;          // the first convolutional block's channels (halved per block)
  int hidden = 0, inter = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0;
  int sliding_window = 0;       // the transformer attends this many positions back
  double rms_eps = 0;
  double rope_theta = 0;
  std::vector<int> upsampling_ratios;  // transposed-conv + ConvNeXt stages after the transformer
  std::vector<int> upsample_rates;     // the convolutional blocks' strides
  int sample_rate = 0;
  int samples_per_frame = 0;  // decode_upsample_rate: the product of every ratio and rate

  [[nodiscard]] int vq_dim() const { return codebook_dim / 2; }
  // Channels after convolutional block `b` (decoder_dim halved per block).
  [[nodiscard]] int block_out(int b) const { return decoder_dim >> (b + 1); }
};

// How many frames of history a chunk needs so that every sample it keeps is produced from the same inputs a whole
// decode would give it: every causal reach on the path, walked back op by op from a frame's first sample in whole
// positions at each op's rate. `codec_deep_context` is the part of that below the latent stages (what the
// convolutional blocks need on their own), `codec_left_context` the whole path.
// Both are the chunking's safety condition, not a tuning knob: one frame short and the first samples of a chunk are
// computed from a truncated history.
[[nodiscard]] int codec_left_context(const CodecDecoderConfig &c);
[[nodiscard]] int codec_deep_context(const CodecDecoderConfig &c);

struct Config {
  DecoderConfig talker, predictor;
  int code_groups = 0;  // codes per frame: code 0 from the talker, the rest from the code predictor
  int text_hidden = 0;
  int64_t text_vocab = 0;
  std::string model_kind;  // tts_model_type
  int64_t im_start = -1, im_end = -1, assistant = -1;
  int64_t tts_bos = -1, tts_eos = -1, tts_pad = -1;  // text-track ids of the speech segment
  CodecIds codec;
  CodecDecoderConfig codec_decoder;
  std::string codec_dir;  // the speech tokenizer's folder (absolute)

  // config.json + speech_tokenizer/config.json -> the typed configuration. Throws std::runtime_error naming the key or
  // the broken invariant.
  static Config parse(const model::ModelConfig &mc);
};

inline constexpr const char *kTalker = "talker.";
inline constexpr const char *kPredictor = "talker.code_predictor.";
inline constexpr const char *kCodecDir = "speech_tokenizer";  // the speech tokenizer's folder inside the checkpoint's

// The most sequences the card model holds at once: a talker call carries two rows a slot, and its largest call is
// model.hpp's kMaxCallRows (128), which static_asserts this.
inline constexpr int kMaxSlots = 64;

// The codec decoder's fixed layout: set by the speech tokenizer's module definitions, not by config.json.
inline constexpr int kPreConvKernel = 3;   // codebook_dim -> latent_dim causal conv
inline constexpr int kWaveConvKernel = 7;  // latent -> decoder_dim, the last conv to one channel, a residual unit's first conv
inline constexpr int kConvNextKernel = 7;  // the ConvNeXt block's depthwise conv
inline constexpr int kConvNextExpand = 4;  // the ConvNeXt block's pointwise expansion
inline constexpr int kBlockKernelPerStride = 2;  // an upsampling block's transposed conv: kernel 2 x its stride
inline constexpr std::array<int, 3> kResidualDilations = {1, 3, 9};  // the residual units of every upsampling block

// The codec decoder's tensors (speech_tokenizer/model.safetensors `decoder.*`, all F32) with their expected shapes:
// what validate() checks and what the decoder's store loads. Neither the speech encoder (`encoder.*`) nor the
// quantizers' input projections (encoding only) are among them.
struct CodecTensor {
  std::string name;
  std::vector<int64_t> shape;
};
[[nodiscard]] std::vector<CodecTensor> codec_decoder_tensors(const CodecDecoderConfig &c);

model::ArchEntry entry();

}  // namespace xenithium::arch::qwen3_tts
