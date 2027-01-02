// Xenithium · the Qwen3-TTS codec decoder's bf16 convolution: an opt-in form of codec_conv (codec_ops.hpp) for the
// convolutional blocks, on the card's XMX engine.
//
// The same op as codec_conv with the input and the weight rounded to bf16 (nearest, ties to even) and the products
// summed in fp32 on the XMX engine: the bias first, then the taps in weight order, 16 input channels a DPAS step. The
// order of the sums inside a step is the hardware's, so the op is bounded against codec_conv_bf16_ref (double sums of
// the same bf16 operands) instead of matched bit for bit; it repeats bit for bit run to run.
//
// Weights: for each tap slice, input block of 16 channels and output block of 16 channels, a 16 x 16 block of bf16 in
// the XMX's pairwise order (two input channels side by side per output channel), 512 bytes each.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/qwen3_tts/codec_ops.hpp"

namespace xenithium::arch::qwen3_tts {

inline constexpr int kCodecBf16Inputs = 16;    // input channels one DPAS step sums
inline constexpr int kCodecBf16Block = 16;     // output channels one DPAS result holds
inline constexpr int kCodecBf16Channels = 32;  // output channels one thread holds: two DPAS results

// What the bf16 form takes: input channels in whole steps, output channels in whole thread tiles, rows on 64-byte
// lines (as the tiled fp32 form needs).
[[nodiscard]] bool codec_conv_bf16_fits(const CodecConv &c);

// bf16 elements of a weight of `taps` tap slices.
[[nodiscard]] size_t codec_conv_bf16_weight_elems(int taps, int in_channels, int out_channels);

// The checkpoint's conv weight in the bf16 form's layout (header comment), each element rounded to bf16. A plain conv
// is [out][in][k], a transposed one [in][out][k], as for codec_repack_conv.
[[nodiscard]] std::vector<uint16_t> codec_repack_conv_bf16(std::span<const float> ckpt, int in_channels, int out_channels, int kernel,
                                                           bool transposed);

// out = conv(bf16(in), w) + bias over `c` (codec_ops.hpp's CodecConv). Throws when the shape or the pointers do not fit.
sycl::event codec_conv_bf16(sycl::queue &q, const CodecConv &c, const uint16_t *w, const float *bias, const float *in, float *out);

// The reference: the same bf16 operands, the sums in double. `magnitude` (nullable, the output's layout) receives
// |bias| + sum |w x| per output, the scale the card's fp32 sums are bounded against.
void codec_conv_bf16_ref(const CodecConv &c, const uint16_t *w, const float *bias, const float *in, float *out, float *magnitude);

// fp32 -> bf16 bits, nearest with ties to even (finite values), and back.
[[nodiscard]] uint16_t codec_bf16_bits(float v);
[[nodiscard]] float codec_bf16_value(uint16_t bits);

}  // namespace xenithium::arch::qwen3_tts
