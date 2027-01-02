// Xenithium · the Qwen3-TTS codec decoder's ops on the card. The truth they are bounded against is the host reference
// (codec_ref.hpp); the talker and code predictor are model.hpp and device_ops.hpp. The decoder is F32 in the checkpoint
// and stays F32 here: no activation is rounded narrower than fp32, so the card's waveform is bounded by the fp32
// arithmetic and not by a store's precision.
//
// Activations are fp32 and time-major: `time` positions of `channels` channels, a position's row of `ld` floats
// (codec_pitch: a whole number of 64-byte lines). Every op here has a host reference beside it in the same translation
// unit, running the same arithmetic in the same order, with the reciprocal, square root, exponential, sigmoid and erf
// of the shared codec_math.hpp: those ops are bit-exact against their reference. The one function the shared math does
// not carry is SnakeBeta's sin, so codec_snake is gated to a bound and to run-to-run identity instead of to bits.
//
// An op covers its block in whole vectors, so it may read a tile's tail past a row's channels; it never stores one.
// Every activation, weight and per-channel table buffer therefore carries kCodecSlack floats past its last row (the
// codec_block_floats and codec_channel_block_floats sizes include it), and a pad lane's value is never read back.
//
// Weights are stored tap-major with the output channel innermost: tap[k][in][out], which is what a conv wants (its
// innermost loop reads whole vectors of one tap's weights for consecutive output channels). codec_repack_conv builds
// that from the checkpoint's layout; a transposed conv's [in][out][k] is the same law.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

namespace xenithium::arch::qwen3_tts {

inline constexpr int kCodecLane = 16;    // floats in a row's 64-byte line: every activation row's stride is this wide
inline constexpr int kCodecSlack = 128;  // floats past the last row that an op's tile tail may read
constexpr int codec_pitch(int channels) { return (channels + kCodecLane - 1) / kCodecLane * kCodecLane; }

// Floats to hold a block of `time` positions of `channels` channels, tile tail included.
[[nodiscard]] constexpr size_t codec_block_floats(int time, int channels) {
  return static_cast<size_t>(time) * codec_pitch(channels) + kCodecSlack;
}
// Floats to hold one per-channel table (a conv's bias, SnakeBeta's constants): a pitch-wide row and the tail.
[[nodiscard]] size_t codec_channel_block_floats(int channels);

// ---- the weights -------------------------------------------------------------------------------------------------------
// A conv's tap-major weight: `taps` slices of [in_channels][out_channels], tap k at (k x in + i) x pitch(out) + o, the
// tail included. The reference reads the same law, so a repacked weight is the layout both sides use.
[[nodiscard]] size_t codec_conv_weight_floats(int taps, int in_channels, int out_channels);

// The checkpoint's conv weight to that layout. A plain conv is [out][in][k] (PyTorch's), a transposed conv
// [in][out][k]: `transposed` says which, so tap_major[k][i][o] = ckpt(k, i, o) either way.
[[nodiscard]] std::vector<float> codec_repack_conv(std::span<const float> ckpt, int in_channels, int out_channels, int kernel, bool transposed);
// The ConvNeXt block's depthwise conv [channels][k] to [k][pitch(channels)]: one tap's slice holds every channel.
[[nodiscard]] std::vector<float> codec_repack_depthwise(std::span<const float> ckpt, int channels, int kernel);

// ---- the convolutions ---------------------------------------------------------------------------------------------------
// One convolution shape. `phases` is the output positions per input position: 1 for a causal conv, the stride for a
// transposed one. A transposed conv of kernel K and stride s, causal-trimmed to time x s outputs, gives position
// n = m x s + phase exactly the taps phase, phase + s, ... of its weight at input positions m, m - 1, ...: it is the
// same kernel as a causal conv, with no im2col and no scratch.
struct CodecConv {
  int time = 0;      // output positions
  int out_channels = 0;
  int in_channels = 0;
  int phases = 1;    // >= 1; a position n belongs to phase n % phases and runs at input position n / phases
  int taps = 1;      // weight slices read per output, in the order they are summed
  int tap_step = 1;  // weight slice step between taps: 1 for a causal conv, phases for a transposed one
  int dilation = 1;  // input positions between taps (a transposed conv's are 1)
  // Which end of the weight a tap's shift starts from. PyTorch's Conv1d puts its first tap on the OLDEST input (the
  // reference's causal conv reads w[k] at position n - (K-1-k) x dilation); its ConvTranspose1d puts a phase's first
  // tap on the NEWEST (w[phase + j x stride] at input m - j). The taps are summed in weight order either way, so this
  // only says which input position a weight slice belongs to.
  bool taps_oldest_first = true;
  int ld_in = 0;     // row stride of the input (floats)
  int ld_out = 0;    // row stride of the output
  [[nodiscard]] int input_time() const { return time / phases; }
  // The weight slice tap j reads, and how far back in the input it reads.
  [[nodiscard]] int tap_slice(int phase, int j) const { return phase + j * tap_step; }
  [[nodiscard]] int tap_shift(int j) const { return (taps_oldest_first ? taps - 1 - j : j) * dilation; }
  [[nodiscard]] bool valid() const;
};

// out[n][o] = bias[o] + sum over the taps j ascending and the input channels i ascending of
//   tap[phase + j x tap_step][i][o] x in[n / phases - j x dilation][i],
// the input read as zero before position 0 (every op of the decoder is causal in time). `bias` may be null (zeros).
// Three forms with the same sum order, so the same bits: a thread holding 16 positions x 32 output channels in
// registers where the channels fill whole tiles (out % 32, in % 16) and every row starts on a 64-byte line; a thread
// holding 16 positions of a one-channel output under the same row rule; and one item per four positions x eight
// channels for any other shape.
sycl::event codec_conv(sycl::queue &q, const CodecConv &c, const float *w, const float *bias, const float *in, float *out);
void codec_conv_ref(const CodecConv &c, const float *w, const float *bias, const float *in, float *out);

// The ConvNeXt block's causal depthwise conv: out[t][c] = bias[c] + sum_k w[k x pitch(channels) + c] x in[t - k][c].
// `ld` is the row stride of in and out (the same block: the ConvNeXt conv is over the stage's own channels).
sycl::event codec_depthwise(sycl::queue &q, int time, int channels, int kernel, const float *w, const float *bias, int ld, const float *in,
                            float *out);
void codec_depthwise_ref(int time, int channels, int kernel, const float *w, const float *bias, int ld, const float *in, float *out);

// ---- the norms ----------------------------------------------------------------------------------------------------------
// A norm runs over one position's channels: kCodecNormItems items per position, item i holding channels
// [i x per, (i + 1) x per) in registers, per = codec_pitch(ceil(channels / kCodecNormItems)); the items' partials are
// added in item order, so the sum's order is fixed and equals the reference's. The reciprocal square root is the
// shared Newton sequence, so the bits do not depend on the card's approximate `/` or sqrt.
inline constexpr int kCodecNormItems = 64;
// RMSNorm: x / sqrt(mean(x^2) + eps) x weight.
sycl::event codec_rms_norm(sycl::queue &q, int time, int channels, const float *x, const float *w, float eps, int ld, float *out);
void codec_rms_norm_ref(int time, int channels, const float *x, const float *w, float eps, int ld, float *out);
// LayerNorm: (x - mean) / sqrt(var + eps) x weight + bias, in two passes (the mean, then the mean of the squared
// deviation from it), the form the reference uses.
sycl::event codec_layer_norm(sycl::queue &q, int time, int channels, const float *x, const float *w, const float *bias, float eps, int ld,
                             float *out);
void codec_layer_norm_ref(int time, int channels, const float *x, const float *w, const float *bias, float eps, int ld, float *out);

// ---- elementwise ---------------------------------------------------------------------------------------------------------
// out = a + scale x b, both time-major with the same ld, scale one pitch-wide table (the residual add, and with the
// transformer's layer scale its branch's add). scale null = 1, and then the sum is a plain add.
sycl::event codec_add(sycl::queue &q, int time, int channels, const float *a, const float *b, const float *scale, int ld, float *out);
void codec_add_ref(int time, int channels, const float *a, const float *b, const float *scale, int ld, float *out);

// SnakeBeta, the decoder's activation: out = x + sin(x e^alpha)^2 / (e^beta + 1e-9), per channel. The two per-channel
// constants come from codec_snake_params, so the kernel is one sin, two multiplies and an add.
sycl::event codec_snake(sycl::queue &q, int time, int channels, const float *x, const float *exp_alpha, const float *inv_exp_beta, int ld,
                        float *out);
void codec_snake_ref(int time, int channels, const float *x, const float *exp_alpha, const float *inv_exp_beta, int ld, float *out);

// exp(alpha) and 1 / (exp(beta) + 1e-9) for one layer's channels, in double on the host (the reference's own
// expressions) narrowed to the fp32 the card reads. Both tables are pitch-wide with the tail, one element per channel.
[[nodiscard]] std::pair<std::vector<float>, std::vector<float>> codec_snake_params(std::span<const float> alpha, std::span<const float> beta);

// The transformer's SwiGLU: out = silu(gate) x up for two [time][inter] blocks.
sycl::event codec_swiglu(sycl::queue &q, int time, int channels, const float *gate, const float *up, int ld, float *out);
void codec_swiglu_ref(int time, int channels, const float *gate, const float *up, int ld, float *out);

// The ConvNeXt block's exact GELU: 0.5 x x x (1 + erf(x / sqrt(2))), erf by the shared rational form.
sycl::event codec_gelu(sycl::queue &q, int time, int channels, const float *x, int ld, float *out);
void codec_gelu_ref(int time, int channels, const float *x, int ld, float *out);

// The waveform's final clamp to [-1, 1]: `time` positions of one channel, row stride ld.
sycl::event codec_clamp(sycl::queue &q, int time, const float *x, int ld, float *out);
void codec_clamp_ref(int time, const float *x, int ld, float *out);

// ---- the split residual vector quantizer ----------------------------------------------------------------------------------
// One position's codes for one codebook group summed over the group's codebooks:
// out[t][d] = sum over g ascending of books[g x book_stride + codes[t x quantizers + first + g] x code_dim + d].
// `books` is the group's entries (the reference's embedding_sum / max(cluster_usage, 1e-5)), `book_stride` the floats
// from one codebook's entries to the next, `count` the codebooks in the group. A code outside the book is refused by
// the caller, not here.
sycl::event codec_codebooks(sycl::queue &q, int time, int quantizers, int first, int count, int code_dim, int book_stride, const int32_t *codes,
                            const float *books, int ld, float *out);
void codec_codebooks_ref(int time, int quantizers, int first, int count, int code_dim, int book_stride, const int32_t *codes, const float *books,
                         int ld, float *out);

// ---- the transformer's rope and attention ----------------------------------------------------------------------------------
// The rope table: cos then sin of pos x theta^(-2j / head_dim) as fp32 (the reference's double values narrowed), one
// position's pair of [head_dim / 2] blocks after the other. Both the card and the reference read the table, so the
// rotation is bit-exact; only the table's construction carries an ulp against the reference's double cos / sin.
[[nodiscard]] std::vector<float> codec_rope_table(int positions, int head_dim, double theta);
// Rotate the heads of a [time][heads x head_dim] block IN PLACE (x and out are the same block: over a q | k | v row the
// caller passes 2 x heads heads, and the v columns stay where they are). Pair (j, j + head_dim / 2) uses the table at
// position pos0 + t, so a chunk of frames [f, f + time) is rotated at the positions the whole utterance gives them -
// which is what makes a chunked decode equal a whole one. The table must cover pos0 + time positions: the caller owns
// that bound (CodecDecoder checks it once per decode, against the rope table it sized at load).
sycl::event codec_rope(sycl::queue &q, int time, int heads, int head_dim, int pos0, const float *rope, int ld, const float *x, float *out);
void codec_rope_ref(int time, int heads, int head_dim, int pos0, const float *rope, int ld, const float *x, float *out);

// Causal attention over a sliding window: every position attends the last `window` positions (itself included),
// softmax(q k^T x inv_scale) v per head. `inv_scale` is the host's fp32 1 / sqrt(head_dim) (the same value on both
// sides of every gate, and the reference's own rounding). `qkv` is one block whose row holds the q heads, then the k
// heads, then the v heads ([time][3 x heads x head_dim], row stride ld_qkv): q at column h x head_dim, k at
// heads x head_dim + h x head_dim, v at 2 x heads x head_dim + h x head_dim. `out` is [time][heads x head_dim] with
// row stride ld_out. One work-group per (position, head), an item per head dimension: the scores, their max and their
// sum are taken in key order, so the op is bit-exact against the reference.
sycl::event codec_attn(sycl::queue &q, int time, int heads, int head_dim, int window, float inv_scale, int ld_qkv, const float *qkv, int ld_out,
                       float *out);
void codec_attn_ref(int time, int heads, int head_dim, int window, float inv_scale, int ld_qkv, const float *qkv, int ld_out, float *out);

}  // namespace xenithium::arch::qwen3_tts
