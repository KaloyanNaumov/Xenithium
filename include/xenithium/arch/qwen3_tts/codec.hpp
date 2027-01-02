// Xenithium · the Qwen3-TTS codec decoder on the card: an utterance's frame codes -> its waveform, run by run.
//
// The decoder (codec_ref.hpp states the network) runs a pass of frames through the latent-rate part at once: the
// split vector quantizer, the pre-convolution, the sliding-window transformer and the two upsampling stages (a pass of
// `frames` frames is `frames` positions there, four times that after the stages), then the convolutional blocks in
// sub-chunks of frames, because their time resolution is 1,920 positions a frame.
//
// Every op is causal in time, and only a few read earlier positions: the pre-convolution, each transformer layer's
// attention (its window), each ConvNeXt depthwise conv and every convolution of the convolutional blocks with more
// than one tap. A CodecStream keeps, per such op, the last positions of its input that the op can still reach (its
// tail): the next pass or sub-chunk puts them in front of its new positions and runs the op over both, so each new
// position gets exactly the sum a whole decode gives it, in the same order, and nothing before the new frames is
// computed again. A run of frames therefore costs the same per frame whatever the utterance's length so far, and the
// samples equal the whole decode's bit for bit wherever the runs, passes and sub-chunks fall.
//
// The weights are the checkpoint's F32, read through the host reference (one reading of the file for both) and
// repacked once at load into the tap-major form the ops read (codec_ops.hpp). The ConvNeXt block's output scale
// `gamma` is folded into its second pointwise convolution's weight rows and bias, which is the same fp32 product the
// reference applies after the fact.
//
// One card. Buffers are sized for `chunk_frames` of latent-rate positions and `sub_chunk_frames` of waveform-rate
// positions, each with room in front for the longest tail read at its rate, allocated at construction and reused.
// Stream states (stream_state_bytes() each) come from a pool that grows to the most streams open at once.
#pragma once

#include <cstddef>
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

// The convolutional blocks' convs (decoder.0 and every block's transposed conv and residual units): fp32 as the
// checkpoint, or bf16 operands with fp32 sums on the XMX engine (codec_conv_bf16.hpp), about a third of the time and
// half the weight bytes, a numerics change. The latent-rate part and the last conv to one channel stay fp32.
enum class CodecConvNumerics { fp32, bf16 };

struct CodecOptions {
  int chunk_frames = 300;       // frames a decode passes through the latent-rate part at once (the reference's 300)
  int sub_chunk_frames = 64;    // frames a pass gives to the convolutional blocks at once
  int threads = 16;             // host threads reading the checkpoint
  int max_positions = 8000;     // the rope table's length: the frames one utterance may span
  CodecConvNumerics conv = CodecConvNumerics::fp32;
};

class CodecDecoder;

// One utterance's place in the decode: the frames decoded so far and the tails of the ops that read earlier
// positions, in a block of card memory lent by its decoder. Move-only; it gives the block back when destroyed, so it
// must not outlive the decoder. Used from the decoder's thread only.
class CodecStream {
 public:
  CodecStream() = default;
  CodecStream(CodecStream &&other) noexcept;
  CodecStream &operator=(CodecStream &&other) noexcept;
  CodecStream(const CodecStream &) = delete;
  CodecStream &operator=(const CodecStream &) = delete;
  ~CodecStream();

  [[nodiscard]] bool open() const { return owner_ != nullptr; }
  [[nodiscard]] int frames() const { return frames_; }  // frames decoded so far

 private:
  friend class CodecDecoder;
  void close();

  CodecDecoder *owner_ = nullptr;
  float *state_ = nullptr;
  int frames_ = 0;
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

  // A new utterance at frame 0, its state from the decoder's pool.
  [[nodiscard]] CodecStream open_stream();
  // Card memory one open stream holds: every tail, in whole rows.
  [[nodiscard]] size_t stream_state_bytes() const;

  // The utterance's next `frames` frames: codes [frames][quantizers] (those frames' own, not the history's) ->
  // samples [frames x samples_per_frame], clamped to [-1, 1] (the reference's last op). Bit for bit the samples a
  // whole decode of the utterance gives those frames. `chunk_frames` is the frames per pass and `sub_chunk_frames`
  // the frames of the convolutional part at once; 0 takes the option's; both may only be smaller than what the
  // buffers were sized for.
  [[nodiscard]] std::vector<float> decode_next(CodecStream &s, std::span<const int32_t> codes, int frames, int chunk_frames = 0,
                                               int sub_chunk_frames = 0);
  // A whole utterance: decode_next of all its frames on a fresh stream. A stage report needs one pass and one
  // sub-chunk (its shapes are then the whole decode's): on_stage sees every stage in the reference's channel-major
  // form, in the reference's names, as the decode produces it.
  [[nodiscard]] std::vector<float> decode(std::span<const int32_t> codes, int frames, int chunk_frames = 0, int sub_chunk_frames = 0,
                                         const CodecDecoderRef::StageFn &on_stage = {});

  // Every stage of the last `decode`: its name and the channel-major values as read back (the gate's comparator).
  // Only when the decode ran in one pass.
  [[nodiscard]] const std::vector<std::tuple<std::string, int, int, std::vector<float>>> &stages() const;

 private:
  friend class CodecStream;
  void give_back(float *state);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::qwen3_tts
