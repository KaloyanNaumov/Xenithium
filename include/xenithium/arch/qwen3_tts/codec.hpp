// Xenithium · the Qwen3-TTS codec decoder on the card: a chunk of frame codes -> that chunk's waveform.
//
// The decoder (codec_ref.hpp states the network) runs every op of a chunk in one pass: the split vector quantizer, the
// pre-convolution, the sliding-window transformer and the two upsampling stages at latent rate (a chunk of `frames`
// frames is `frames` positions there, four times that after the stages), then the convolutional blocks in sub-chunks of
// frames, because their time resolution is 1,920 positions a frame. Every op is causal in time, so a pass that starts
// `reach` frames before the frames it keeps gives those frames exactly the outputs a whole decode gives them: the
// runtime feeds each pass the frames' own codes plus `left_context()` of history, and each sub-chunk the frames before
// it up to the convolutional chain's own reach (`deep_context()`), which is why the chunked decode equals a whole one
// bit for bit rather than only within a tolerance.
//
// The weights are the checkpoint's F32, read through the host reference (one reading of the file for both) and
// repacked once at load into the tap-major form the ops read (codec_ops.hpp). The ConvNeXt block's output scale
// `gamma` is folded into its second pointwise convolution's weight rows and bias, which is the same fp32 product the
// reference applies after the fact.
//
// One card. Buffers are sized for `Options::max_chunk_frames` of latent-rate positions and
// `Options::sub_chunk_frames + deep_context()` of waveform-rate positions, allocated at construction and reused.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/codec_ref.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen3_tts {

struct CodecOptions {
  int chunk_frames = 300;       // frames a decode passes through the latent-rate part at once (the reference's 300)
  int sub_chunk_frames = 64;    // frames a pass gives to the convolutional blocks at once
  int threads = 16;             // host threads reading the checkpoint
  int max_positions = 8000;     // the rope table's length: the frames one utterance may span
};

class CodecDecoder {
 public:
  // Loads the speech tokenizer's decoder onto card 0 of `fab` and keeps the host reference (its tensors and its
  // codebooks) for the weights. Every op runs on `q`, an in-order queue of card 0 (a server gives the decoder its own,
  // so a decode never waits behind a step or a step behind a decode's waits). Throws naming the tensor or the setting
  // at fault.
  CodecDecoder(Fabric &fab, sycl::queue &q, const std::string &codec_dir, const CodecDecoderConfig &c, const CodecOptions &opt);
  ~CodecDecoder();
  CodecDecoder(const CodecDecoder &) = delete;
  CodecDecoder &operator=(const CodecDecoder &) = delete;

  [[nodiscard]] const CodecDecoderConfig &config() const;
  [[nodiscard]] const CodecOptions &options() const;

  // Frames of codes a pass needs beyond the frames it keeps, and frames a sub-chunk of the convolutional blocks needs
  // beyond the frames it keeps. Both cover every causal reach of what they cover, so no kept sample is truncated.
  [[nodiscard]] int left_context() const;
  [[nodiscard]] int deep_context() const;

  // codes [frames][quantizers] -> samples [frames x samples_per_frame], clamped to [-1, 1] (the reference's last op).
  // `chunk_frames` is the frames per pass and `sub_chunk_frames` the frames of the convolutional part at once; 0 takes
  // the option's. Both may only be smaller than what the buffers were sized for. A stage report needs one pass and one
  // sub-chunk (its shapes are then the whole decode's): on_stage sees every stage in the reference's channel-major
  // form, in the reference's names, as the decode produces it.
  [[nodiscard]] std::vector<float> decode(std::span<const int32_t> codes, int frames, int chunk_frames = 0, int sub_chunk_frames = 0,
                                         const CodecDecoderRef::StageFn &on_stage = {});
  // The samples of frames [first, frames) of `codes` (the frames before `first` are their history): what a stream
  // that already holds the samples before `first` needs next. Bit for bit the same samples as the whole decode's,
  // for the reason above.
  [[nodiscard]] std::vector<float> decode_from(std::span<const int32_t> codes, int frames, int first, int chunk_frames = 0, int sub_chunk_frames = 0);

  // Every stage of the last `decode`: its name and the channel-major values as read back (the gate's comparator).
  // Only when the decode ran in one pass.
  [[nodiscard]] const std::vector<std::tuple<std::string, int, int, std::vector<float>>> &stages() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::qwen3_tts
