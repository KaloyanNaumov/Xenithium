// Xenithium · the Qwen3-TTS codec decoder's bf16 convolution (semantics in codec_conv_bf16.hpp).
#include "xenithium/arch/qwen3_tts/codec_conv_bf16.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::qwen3_tts {

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

// A thread's tile: 16 positions (two DPAS row blocks of 8) x 32 output channels (two DPAS results of 16).
constexpr int kRowsPerDpas = 8;      // the DPAS repeat count: positions one result holds
constexpr int kSystolicDepth = 8;    // the DPAS depth: 8 pairs of bf16 = kCodecBf16Inputs input channels
constexpr int kTilePositions = 16;   // positions a thread holds
constexpr int kRowBlocks = kTilePositions / kRowsPerDpas;
constexpr int kColBlocks = kCodecBf16Channels / kCodecBf16Block;
constexpr int kResult = kRowsPerDpas * kCodecBf16Block;          // floats one DPAS result holds
constexpr int kWeightBlock = kCodecBf16Inputs * kCodecBf16Block;  // bf16 of one 16 x 16 weight block
constexpr uintptr_t kRowAlign = 64;    // bytes: every activation row start (codec_ops.hpp)
constexpr uintptr_t kWeightAlign = 512;  // bytes: one weight block, so each block load is one aligned run
constexpr auto kWeightLoad = esimd::properties{esimd::alignment<16>};
static_assert(kSystolicDepth * 2 == kCodecBf16Inputs, "a DPAS step pairs bf16 input channels");
static_assert(kColBlocks * kCodecBf16Block == kCodecBf16Channels && kRowBlocks * kRowsPerDpas == kTilePositions);

[[nodiscard]] bool aligned(const void *p, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; }

// Where weight element (slice, input i, output o) lives: its 16 x 16 block, then the pairwise order inside the block
// (input channels 2k and 2k + 1 of output n side by side), the order the XMX reads its second operand in.
[[nodiscard]] size_t weight_index(int slice, int i, int o, int in_channels, int out_channels) {
  const size_t in_blocks = static_cast<size_t>(in_channels / kCodecBf16Inputs), out_blocks = static_cast<size_t>(out_channels / kCodecBf16Block);
  const size_t block = (static_cast<size_t>(slice) * in_blocks + static_cast<size_t>(i / kCodecBf16Inputs)) * out_blocks +
                       static_cast<size_t>(o / kCodecBf16Block);
  const int k = i % kCodecBf16Inputs, n = o % kCodecBf16Block;
  return block * kWeightBlock + static_cast<size_t>((k / 2 * kCodecBf16Block + n) * 2 + k % 2);
}

void check_fits(const CodecConv &c, const uint16_t *w, const float *bias, const float *in, const float *out) {
  if (!c.valid() || !codec_conv_bf16_fits(c))
    throw std::invalid_argument("codec bf16 conv: shape " + std::to_string(c.time) + " x " + std::to_string(c.out_channels) + " x " +
                                std::to_string(c.in_channels) + ", rows " + std::to_string(c.ld_in) + " / " + std::to_string(c.ld_out) +
                                ": needs input channels a multiple of 16, output channels of 32 and 64-byte rows");
  if (!aligned(w, kWeightAlign) || !aligned(in, kRowAlign) || !aligned(out, kRowAlign) || (bias && !aligned(bias, kRowAlign)))
    throw std::invalid_argument("codec bf16 conv: the weight must start on 512 bytes and the rows and bias on 64");
}

}  // namespace

bool codec_conv_bf16_fits(const CodecConv &c) {
  constexpr int kLineFloats = static_cast<int>(kRowAlign / sizeof(float));
  return c.in_channels % kCodecBf16Inputs == 0 && c.out_channels % kCodecBf16Channels == 0 && c.ld_in % kLineFloats == 0 &&
         c.ld_out % kLineFloats == 0;
}

size_t codec_conv_bf16_weight_elems(int taps, int in_channels, int out_channels) {
  return static_cast<size_t>(taps) * static_cast<size_t>(in_channels) * static_cast<size_t>(out_channels);
}

uint16_t codec_bf16_bits(float v) {
  const uint32_t u = std::bit_cast<uint32_t>(v);
  const uint32_t round = 0x7fffu + ((u >> 16) & 1u);  // nearest, a tie to the even upper half
  return static_cast<uint16_t>((u + round) >> 16);
}

float codec_bf16_value(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

std::vector<uint16_t> codec_repack_conv_bf16(std::span<const float> ckpt, int in_channels, int out_channels, int kernel, bool transposed) {
  if (in_channels <= 0 || out_channels <= 0 || kernel <= 0 || in_channels % kCodecBf16Inputs != 0 || out_channels % kCodecBf16Block != 0)
    throw std::invalid_argument("codec bf16 conv repack: shape " + std::to_string(in_channels) + " x " + std::to_string(out_channels) + " x " +
                                std::to_string(kernel) + ": channels must be whole blocks of 16");
  const size_t need = static_cast<size_t>(in_channels) * out_channels * kernel;
  if (ckpt.size() < need)
    throw std::invalid_argument("codec bf16 conv repack: " + std::to_string(ckpt.size()) + " floats for " + std::to_string(in_channels) +
                                " x " + std::to_string(out_channels) + " x " + std::to_string(kernel));
  std::vector<uint16_t> out(codec_conv_bf16_weight_elems(kernel, in_channels, out_channels));
  for (int k = 0; k < kernel; ++k)
    for (int i = 0; i < in_channels; ++i)
      for (int o = 0; o < out_channels; ++o) {
        const size_t src = transposed ? (static_cast<size_t>(i) * out_channels + o) * kernel + k
                                      : (static_cast<size_t>(o) * in_channels + i) * kernel + k;
        out[weight_index(k, i, o, in_channels, out_channels)] = codec_bf16_bits(ckpt[src]);
      }
  return out;
}

sycl::event codec_conv_bf16(sycl::queue &q, const CodecConv &c, const uint16_t *w, const float *bias, const float *in, float *out) {
  check_fits(c, w, bias, in, out);
  constexpr int P = kTilePositions, C = kCodecBf16Channels, KI = kCodecBf16Inputs;
  const int in_time = c.input_time();
  const int time_tiles = (in_time + P - 1) / P, chan_tiles = c.out_channels / C;
  const size_t tap_elems = static_cast<size_t>(c.in_channels) * c.out_channels;
  const size_t step_elems = static_cast<size_t>(c.out_channels) * KI;  // one 16-input row of blocks across the outputs
  const int reach = (c.taps - 1) * c.dilation;
  const size_t threads = static_cast<size_t>(time_tiles) * chan_tiles * c.phases;
  const bf16 *wb = reinterpret_cast<const bf16 *>(w);
  // positions fastest, so neighbouring threads read the same weight blocks
  return q.parallel_for(sycl::nd_range<1>(threads, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_global_id(0));
    const int m0 = (g % time_tiles) * P, o0 = (g / time_tiles % chan_tiles) * C, phase = g / time_tiles / chan_tiles;
    // acc: [row block][column block][8 positions][16 channels], the DPAS result layout
    esimd::simd<float, kRowBlocks * kColBlocks * kResult> acc;
#pragma unroll
    for (int nb = 0; nb < kColBlocks; ++nb) {
      const esimd::simd<float, kCodecBf16Block> b =
          bias ? esimd::block_load<float, kCodecBf16Block>(bias + o0 + nb * kCodecBf16Block) : esimd::simd<float, kCodecBf16Block>(0.f);
#pragma unroll
      for (int mb = 0; mb < kRowBlocks; ++mb)
#pragma unroll
        for (int r = 0; r < kRowsPerDpas; ++r) acc.template select<kCodecBf16Block, 1>((mb * kColBlocks + nb) * kResult + r * kCodecBf16Block) = b;
    }
    const bool interior = m0 >= reach && m0 + P <= in_time;  // as the fp32 tiled form: an edge tile zeroes rows it may not read
    for (int j = 0; j < c.taps; ++j) {
      const bf16 *wtap = wb + static_cast<size_t>(c.tap_slice(phase, j)) * tap_elems + static_cast<size_t>(o0) * KI;
      const int first = m0 - c.tap_shift(j);
      for (int i0 = 0; i0 < c.in_channels; i0 += KI) {
        esimd::simd<float, P * KI> x;  // [position][input channel]
#pragma unroll
        for (int p = 0; p < P; ++p) {
          if (interior || (first + p >= 0 && m0 + p < in_time))
            x.template select<KI, 1>(p * KI) = esimd::block_load<float, KI>(in + static_cast<size_t>(first + p) * c.ld_in + i0);
          else
            x.template select<KI, 1>(p * KI) = 0.f;
        }
        const bf16 *wstep = wtap + static_cast<size_t>(i0 / KI) * step_elems;
        esimd::simd<bf16, kColBlocks * kWeightBlock> wv;
#pragma unroll
        for (int nb = 0; nb < kColBlocks; ++nb)
          wv.template select<kWeightBlock, 1>(nb * kWeightBlock) = esimd::block_load<bf16, kWeightBlock>(wstep + nb * kWeightBlock, kWeightLoad);
        esimd::simd<bf16, P * KI> xb(x);
#pragma unroll
        for (int mb = 0; mb < kRowBlocks; ++mb) {
          const esimd::simd<bf16, kRowsPerDpas * KI> a = xb.template select<kRowsPerDpas * KI, 1>(mb * kRowsPerDpas * KI);
#pragma unroll
          for (int nb = 0; nb < kColBlocks; ++nb) {
            const int at = (mb * kColBlocks + nb) * kResult;
            const esimd::simd<bf16, kWeightBlock> b = wv.template select<kWeightBlock, 1>(nb * kWeightBlock);
            const esimd::simd<float, kResult> sum = acc.template select<kResult, 1>(at);
            acc.template select<kResult, 1>(at) = xmx::dpas<kSystolicDepth, kRowsPerDpas, float, float, bf16, bf16>(sum, b, a);
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int n = (m0 + p) * c.phases + phase, mb = p / kRowsPerDpas, r = p % kRowsPerDpas;
      if (m0 + p >= in_time || n >= c.time) continue;
#pragma unroll
      for (int nb = 0; nb < kColBlocks; ++nb)
        esimd::block_store<float, kCodecBf16Block>(out + static_cast<size_t>(n) * c.ld_out + o0 + nb * kCodecBf16Block,
                                                   acc.template select<kCodecBf16Block, 1>((mb * kColBlocks + nb) * kResult + r * kCodecBf16Block));
    }
  });
}

void codec_conv_bf16_ref(const CodecConv &c, const uint16_t *w, const float *bias, const float *in, float *out, float *magnitude) {
  const int in_time = c.input_time();
  for (int phase = 0; phase < c.phases; ++phase)
    for (int m = 0; m < in_time; ++m) {
      const int n = m * c.phases + phase;
      if (n >= c.time) continue;
      for (int o = 0; o < c.out_channels; ++o) {
        double acc = bias ? bias[o] : 0.0, mag = bias ? std::fabs(bias[o]) : 0.0;
        for (int j = 0; j < c.taps; ++j) {
          const int src = m - c.tap_shift(j);
          if (src < 0) continue;
          const int slice = c.tap_slice(phase, j);
          for (int i = 0; i < c.in_channels; ++i) {
            const double term = static_cast<double>(codec_bf16_value(w[weight_index(slice, i, o, c.in_channels, c.out_channels)])) *
                                codec_bf16_value(codec_bf16_bits(in[static_cast<size_t>(src) * c.ld_in + i]));
            acc += term;
            mag += std::fabs(term);
          }
        }
        out[static_cast<size_t>(n) * c.ld_out + o] = static_cast<float>(acc);
        if (magnitude) magnitude[static_cast<size_t>(n) * c.ld_out + o] = static_cast<float>(mag);
      }
    }
}

}  // namespace xenithium::arch::qwen3_tts
