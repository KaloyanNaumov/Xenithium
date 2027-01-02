// Xenithium · the Qwen3-TTS codec decoder's card ops and their host references (semantics in codec_ops.hpp). One
// translation unit so both sides compile under the same -fp-model=precise: no contraction and no reassociation on
// either side, and every fused multiply-add is the shared codec_math.hpp one, so an op's bits are its reference's.
#include "xenithium/arch/qwen3_tts/codec_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include <sycl/ext/intel/esimd.hpp>

// No contraction on either side: a plain `a * b + c` rounds twice on the card as on the host, and every fused one is
// spelled devmath::fma. Before codec_math.hpp, whose inline forms are compiled under it too.
#pragma clang fp contract(off)

#include "codec_math.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

using V8 = sycl::vec<float, 8>;

// A block's rows are codec_pitch wide and its base is at least 64-byte aligned, so a channel index that is a whole
// number of vectors is 32-byte aligned. Where a tile's tail reads past a row's channels, the buffer's slack holds it.
[[nodiscard]] inline V8 load8(const float *p) { return *reinterpret_cast<const V8 *>(p); }
inline void store8(float *p, const V8 &v) { *reinterpret_cast<V8 *>(p) = v; }
[[nodiscard]] inline V8 broadcast(float v) { return V8(v); }

// An elementwise op walks a whole block, so its row must at least cover the channels it is told about.
void check_rows(int time, int channels, int ld, std::string_view what) {
  if (time <= 0 || channels <= 0)
    throw std::invalid_argument("codec " + std::string(what) + ": " + std::to_string(time) + " positions x " + std::to_string(channels) +
                                " channels");
  if (ld < codec_pitch(channels) || ld % 8 != 0)
    throw std::invalid_argument("codec " + std::string(what) + ": row stride " + std::to_string(ld) + " does not cover " +
                                std::to_string(channels) + " channels as whole vectors");
}

}  // namespace

size_t codec_conv_weight_floats(int taps, int in_channels, int out_channels) {
  return static_cast<size_t>(taps) * in_channels * codec_pitch(out_channels);
}

size_t codec_channel_block_floats(int channels) { return static_cast<size_t>(codec_pitch(channels)) + kCodecSlack; }

std::vector<float> codec_repack_conv(std::span<const float> ckpt, int in_channels, int out_channels, int kernel, bool transposed) {
  if (in_channels <= 0 || out_channels <= 0 || kernel <= 0)
    throw std::invalid_argument("codec conv repack: shape " + std::to_string(in_channels) + " x " + std::to_string(out_channels) + " x " +
                                std::to_string(kernel));
  const size_t need = static_cast<size_t>(in_channels) * out_channels * kernel;
  if (ckpt.size() < need)
    throw std::invalid_argument("codec conv repack: " + std::to_string(ckpt.size()) + " floats for " + std::to_string(in_channels) + " x " +
                                std::to_string(out_channels) + " x " + std::to_string(kernel));
  const int pitch = codec_pitch(out_channels);
  std::vector<float> out(codec_conv_weight_floats(kernel, in_channels, out_channels) + kCodecSlack, 0.f);
  for (int k = 0; k < kernel; ++k)
    for (int i = 0; i < in_channels; ++i)
      for (int o = 0; o < out_channels; ++o) {
        // a plain conv is [out][in][k], a transposed one [in][out][k]; the card wants [k][in][out]
        const size_t src = transposed ? (static_cast<size_t>(i) * out_channels + o) * kernel + k
                                      : (static_cast<size_t>(o) * in_channels + i) * kernel + k;
        out[(static_cast<size_t>(k) * in_channels + i) * pitch + o] = ckpt[src];
      }
  return out;
}

std::vector<float> codec_repack_depthwise(std::span<const float> ckpt, int channels, int kernel) {
  if (channels <= 0 || kernel <= 0 || ckpt.size() != static_cast<size_t>(channels) * kernel)
    throw std::invalid_argument("codec depthwise repack: " + std::to_string(ckpt.size()) + " floats for " + std::to_string(channels) + " x " +
                                std::to_string(kernel));
  const int pitch = codec_pitch(channels);
  std::vector<float> out(static_cast<size_t>(kernel) * pitch + kCodecSlack, 0.f);
  for (int k = 0; k < kernel; ++k)
    for (int c = 0; c < channels; ++c) out[static_cast<size_t>(k) * pitch + c] = ckpt[static_cast<size_t>(c) * kernel + k];
  return out;
}

bool CodecConv::valid() const {
  return time > 0 && phases >= 1 && taps >= 1 && tap_step >= 1 && dilation >= 1 && out_channels > 0 && in_channels > 0 &&
         time % phases == 0 && ld_in >= codec_pitch(in_channels) && ld_out >= codec_pitch(out_channels);
}

// ---- the convolutions -------------------------------------------------------------------------------------------------
// Three forms of one op. All sum each output as bias, then taps in weight order, then input channels ascending, one
// fma a term, and skip a tap whose input lies before position 0; so their bits are equal and equal the reference's,
// and which form ran is not observable.

namespace {

// The general form: an item holds four positions x eight channels, sixteen by eight items per work-group. It takes
// any shape (one output channel, a width that does not fill a tile), and is the tiled form's fallback.
constexpr int kConvPosItem = 4, kConvChanItem = 8;
constexpr int kConvPosItems = 16, kConvChanItems = 8;

sycl::event conv_general(sycl::queue &q, const CodecConv &c, const float *w, const float *bias, const float *in, float *out) {
  const int in_time = c.input_time(), pitch = codec_pitch(c.out_channels);
  const size_t time_groups = (static_cast<size_t>(in_time) + kConvPosItem * kConvPosItems - 1) / (kConvPosItem * kConvPosItems);
  const size_t chan_groups = (static_cast<size_t>(c.out_channels) + kConvChanItem * kConvChanItems - 1) / (kConvChanItem * kConvChanItems);
  const sycl::nd_range<3> range(sycl::range<3>(time_groups * kConvPosItems, chan_groups * kConvChanItems, c.phases),
                                sycl::range<3>(kConvPosItems, kConvChanItems, 1));
  const int time = c.time, out_channels = c.out_channels, in_channels = c.in_channels, phases = c.phases, taps = c.taps,
          ld_in = c.ld_in, ld_out = c.ld_out;
  const size_t tap_floats = static_cast<size_t>(in_channels) * pitch;
  return q.parallel_for(range, [=](sycl::nd_item<3> it) {
    const int phase = static_cast<int>(it.get_group(2));
    const int m0 = static_cast<int>(it.get_group(0) * kConvPosItems + it.get_local_id(0)) * kConvPosItem;
    const int o0 = static_cast<int>(it.get_group(1) * kConvChanItems + it.get_local_id(1)) * kConvChanItem;
    if (m0 >= in_time) return;  // a time group's tail items
    const int live = std::min(kConvPosItem, in_time - m0);
    const V8 b = bias ? load8(bias + o0) : V8(0.f);
    V8 acc[kConvPosItem];
    for (int t = 0; t < kConvPosItem; ++t) acc[t] = b;
    for (int j = 0; j < taps; ++j) {  // the weight's own order, the shift its convention asks for
      const float *wtap = w + static_cast<size_t>(c.tap_slice(phase, j)) * tap_floats + o0;
      const int shift = c.tap_shift(j);
      for (int i = 0; i < in_channels; ++i) {
        const V8 wv = load8(wtap + static_cast<size_t>(i) * pitch);
        for (int t = 0; t < live; ++t) {
          const int src = m0 + t - shift;  // below 0 the causal input reads as zero
          if (src < 0) continue;
          acc[t] = sycl::fma(wv, broadcast(in[static_cast<size_t>(src) * ld_in + i]), acc[t]);
        }
      }
    }
    for (int t = 0; t < live; ++t) {
      const int n = (m0 + t) * phases + phase;
      if (n >= time) continue;
      float *dst = out + static_cast<size_t>(n) * ld_out;
      if (o0 + kConvChanItem <= out_channels) {  // a whole vector inside the row
        store8(dst + o0, acc[t]);
        continue;
      }
      for (int o = 0; o < kConvChanItem; ++o)  // the tile's tail: only the row's own channels, so no neighbour's lane is touched
        if (o0 + o < out_channels) dst[o0 + o] = acc[t][o];
    }
  });
}

// The tiled form: one hardware thread holds 16 positions x 32 output channels of one phase in registers (32 GRF of
// sums) and walks the input channels 16 at a time: 16 block loads of a position's channels and 16 of a weight row
// feed 512 vector fmas, the weight row's 32 channels against each position's value as a scalar operand. One tile
// shape: a wider channel tile won some of the decoder's shapes and lost others, and a narrower one (2 positions x 16
// channels, for the few-row latent convs of a short run) lost more on the convolutional blocks than it won there.
// Every block it loads or stores is a whole 64-byte-aligned run inside a row.
namespace esimd = sycl::ext::intel::esimd;
constexpr int kTilePositions = 16, kTileChannels = 32, kTileInputs = 16;
constexpr uintptr_t kTileAlign = 64;  // bytes: every row start, so every block of the tile is aligned too

template <int N>
[[nodiscard]] inline esimd::simd<float, N> tile_fma(esimd::simd<float, N> a, esimd::simd<float, N> b, esimd::simd<float, N> acc) {
  return esimd::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), acc.data()));
}

[[nodiscard]] bool aligned_rows(const float *p) { return reinterpret_cast<uintptr_t>(p) % kTileAlign == 0; }

// What both register forms need of the rows: input channels in whole 16-float blocks, every row starting on a 64-byte
// line (the strides and every pointer), so each block they load or store is one aligned run.
[[nodiscard]] bool rows_fit_blocks(const CodecConv &c, const float *w, const float *bias, const float *in, const float *out) {
  constexpr int kLineFloats = static_cast<int>(kTileAlign / sizeof(float));
  return c.in_channels % kTileInputs == 0 && c.ld_in % kLineFloats == 0 && c.ld_out % kLineFloats == 0 && aligned_rows(w) && aligned_rows(in) &&
         aligned_rows(out) && (!bias || aligned_rows(bias));
}

// The tiled form covers a shape whose output channels fill whole tiles.
[[nodiscard]] bool conv_fits_tile(const CodecConv &c, const float *w, const float *bias, const float *in, const float *out) {
  return c.out_channels % kTileChannels == 0 && rows_fit_blocks(c, w, bias, in, out);
}

sycl::event conv_tiled(sycl::queue &q, const CodecConv &c, const float *w, const float *bias, const float *in, float *out) {
  constexpr int P = kTilePositions, C = kTileChannels, KI = kTileInputs;
  const int in_time = c.input_time(), pitch = codec_pitch(c.out_channels);
  const int time_tiles = (in_time + P - 1) / P, chan_tiles = c.out_channels / C;
  const size_t tap_floats = static_cast<size_t>(c.in_channels) * pitch;
  const int reach = (c.taps - 1) * c.dilation;  // the largest shift any tap reads back
  const size_t threads = static_cast<size_t>(time_tiles) * chan_tiles * c.phases;
  // positions fastest, so neighbouring threads read the same weight rows
  return q.parallel_for(sycl::nd_range<1>(threads, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_global_id(0));
    const int m0 = (g % time_tiles) * P, o0 = (g / time_tiles % chan_tiles) * C, phase = g / time_tiles / chan_tiles;
    const esimd::simd<float, C> b = bias ? esimd::block_load<float, C>(bias + o0) : esimd::simd<float, C>(0.f);
    esimd::simd<float, P * C> acc;
#pragma unroll
    for (int p = 0; p < P; ++p) acc.template select<C, 1>(p * C) = b;
    // An interior tile reads only positions [0, in_time) for every tap; an edge tile checks each row, skipping a tap
    // before position 0 (as the reference does) and the rows past the input, which it does not store either.
    const bool interior = m0 >= reach && m0 + P <= in_time;
    for (int j = 0; j < c.taps; ++j) {
      const float *wtap = w + static_cast<size_t>(c.tap_slice(phase, j)) * tap_floats + o0;
      const int first = m0 - c.tap_shift(j);  // the input position row 0 of the tile reads for this tap
      for (int i0 = 0; i0 < c.in_channels; i0 += KI) {
        // Every load of the step is issued before its first fma, so their latencies overlap instead of each weight row
        // waiting for the fmas of the one before it.
        esimd::simd<float, P * KI> x;
#pragma unroll
        for (int p = 0; p < P; ++p) {
          if (interior || (first + p >= 0 && m0 + p < in_time))
            x.template select<KI, 1>(p * KI) = esimd::block_load<float, KI>(in + static_cast<size_t>(first + p) * c.ld_in + i0);
          else
            x.template select<KI, 1>(p * KI) = 0.f;
        }
        esimd::simd<float, KI * C> wrows;
#pragma unroll
        for (int ii = 0; ii < KI; ++ii)
          wrows.template select<C, 1>(ii * C) = esimd::block_load<float, C>(wtap + static_cast<size_t>(i0 + ii) * pitch);
#pragma unroll
        for (int ii = 0; ii < KI; ++ii) {
          const esimd::simd<float, C> wv = wrows.template select<C, 1>(ii * C);
#pragma unroll
          for (int p = 0; p < P; ++p)
            if (interior || first + p >= 0)
              acc.template select<C, 1>(p * C) = tile_fma<C>(wv, esimd::simd<float, C>(x[p * KI + ii]), acc.template select<C, 1>(p * C));
        }
      }
    }
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int n = (m0 + p) * c.phases + phase;
      if (m0 + p < in_time && n < c.time) esimd::block_store<float, C>(out + static_cast<size_t>(n) * c.ld_out + o0, acc.template select<C, 1>(p * C));
    }
  });
}

// The one-channel form (the decoder's last conv, 96 channels to the waveform): a thread's 16 lanes are 16 positions,
// each summing its own channels, so no lane idles the way the tiled and general forms' channel lanes would. A tap's
// 16-channel block of each position's row is loaded whole and read a column (one channel, 16 positions) at a time.
[[nodiscard]] bool conv_fits_one_channel(const CodecConv &c, const float *w, const float *bias, const float *in, const float *out) {
  return c.out_channels == 1 && rows_fit_blocks(c, w, bias, in, out);
}

sycl::event conv_one_channel(sycl::queue &q, const CodecConv &c, const float *w, const float *bias, const float *in, float *out) {
  constexpr int P = kTilePositions, KI = kTileInputs;
  static_assert(codec_pitch(1) == kCodecLane, "a one-channel row is one lane line: channel i's weight is at i x kCodecLane");
  const int in_time = c.input_time();
  const int time_tiles = (in_time + P - 1) / P;
  const size_t tap_floats = static_cast<size_t>(c.in_channels) * kCodecLane;
  const int reach = (c.taps - 1) * c.dilation;
  const size_t threads = static_cast<size_t>(time_tiles) * c.phases;
  return q.parallel_for(sycl::nd_range<1>(threads, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_global_id(0));
    const int m0 = (g % time_tiles) * P, phase = g / time_tiles;
    const esimd::simd<int, P> lane(0, 1);  // the tile's positions, one a lane
    esimd::simd<float, P> acc = 0.f;
    if (bias) {
      const esimd::simd<float, P> table = esimd::block_load<float, P>(bias);
      acc = table[0];
    }
    const bool interior = m0 >= reach && m0 + P <= in_time;
    for (int j = 0; j < c.taps; ++j) {
      const float *wtap = w + static_cast<size_t>(c.tap_slice(phase, j)) * tap_floats;
      const int first = m0 - c.tap_shift(j);
      const esimd::simd_mask<P> live = (lane + first >= 0) & (lane + m0 < in_time);
      for (int i0 = 0; i0 < c.in_channels; i0 += KI) {
        esimd::simd<float, P * KI> x;  // [position][channel]
#pragma unroll
        for (int p = 0; p < P; ++p) {
          if (interior || (first + p >= 0 && m0 + p < in_time))
            x.template select<KI, 1>(p * KI) = esimd::block_load<float, KI>(in + static_cast<size_t>(first + p) * c.ld_in + i0);
          else
            x.template select<KI, 1>(p * KI) = 0.f;
        }
        // channel i0 + ii's weight sits at the start of its pitch-wide row
        const esimd::simd<float, KI * kCodecLane> wrows = esimd::block_load<float, KI * kCodecLane>(wtap + static_cast<size_t>(i0) * kCodecLane);
#pragma unroll
        for (int ii = 0; ii < KI; ++ii) {
          const esimd::simd<float, P> sum = tile_fma<P>(esimd::simd<float, P>(wrows[ii * kCodecLane]), x.template select<P, KI>(ii), acc);
          if (interior)
            acc = sum;
          else
            acc.merge(sum, live);  // a position whose tap reads before position 0 skips it, as the reference does
        }
      }
    }
    const esimd::simd<uint32_t, P> rows = (esimd::simd<uint32_t, P>(lane) + m0) * c.phases + phase;
    const esimd::simd_mask<P> keep = (lane + m0 < in_time) & (rows < static_cast<uint32_t>(c.time));
    esimd::scatter<float, P>(out, rows * static_cast<uint32_t>(c.ld_out * sizeof(float)), acc, keep);
  });
}

}  // namespace

sycl::event codec_conv(sycl::queue &q, const CodecConv &c, const float *w, const float *bias, const float *in, float *out) {
  if (!c.valid()) throw std::invalid_argument("codec conv: shape " + std::to_string(c.time) + " x " + std::to_string(c.out_channels) + " x " +
                                              std::to_string(c.in_channels) + ", phases " + std::to_string(c.phases) + ", taps " +
                                              std::to_string(c.taps) + " step " + std::to_string(c.tap_step) + " dilation " +
                                              std::to_string(c.dilation) + ", rows " + std::to_string(c.ld_in) + " / " + std::to_string(c.ld_out));
  if (conv_fits_tile(c, w, bias, in, out)) return conv_tiled(q, c, w, bias, in, out);
  if (conv_fits_one_channel(c, w, bias, in, out)) return conv_one_channel(q, c, w, bias, in, out);
  return conv_general(q, c, w, bias, in, out);
}

void codec_conv_ref(const CodecConv &c, const float *w, const float *bias, const float *in, float *out) {
  const int in_time = c.input_time(), pitch = codec_pitch(c.out_channels);
  for (int phase = 0; phase < c.phases; ++phase)
    for (int m = 0; m < in_time; ++m) {
      const int n = m * c.phases + phase;
      if (n >= c.time) continue;
      for (int o = 0; o < c.out_channels; ++o) {
        float acc = bias ? bias[o] : 0.f;
        for (int j = 0; j < c.taps; ++j) {  // weight order ascending, exactly as the kernel
          const int src = m - c.tap_shift(j);
          if (src < 0) continue;
          const float *wtap = w + static_cast<size_t>(c.tap_slice(phase, j)) * static_cast<size_t>(c.in_channels) * pitch;
          for (int i = 0; i < c.in_channels; ++i)
            acc = devmath::fma(wtap[static_cast<size_t>(i) * pitch + o], in[static_cast<size_t>(src) * c.ld_in + i], acc);
        }
        out[static_cast<size_t>(n) * c.ld_out + o] = acc;
      }
    }
}

sycl::event codec_depthwise(sycl::queue &q, int time, int channels, int kernel, const float *w, const float *bias, int ld, const float *in,
                            float *out) {
  check_rows(time, channels, ld, "depthwise");
  if (kernel <= 0) throw std::invalid_argument("codec depthwise: kernel " + std::to_string(kernel));
  const int pitch = codec_pitch(channels);
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(time), static_cast<size_t>(pitch) / 8), [=](sycl::id<2> id) {
    const int t = static_cast<int>(id[0]), c0 = static_cast<int>(id[1]) * 8;
    V8 acc = bias ? load8(bias + c0) : V8(0.f);
    for (int k = 0; k < kernel; ++k) {  // weight order ascending; Conv1d's first tap reads the oldest input
      const int src = t - (kernel - 1 - k);
      if (src < 0) continue;
      acc = sycl::fma(load8(w + static_cast<size_t>(k) * pitch + c0), load8(in + static_cast<size_t>(src) * ld + c0), acc);
    }
    store8(out + static_cast<size_t>(t) * ld + c0, acc);
  });
}

void codec_depthwise_ref(int time, int channels, int kernel, const float *w, const float *bias, int ld, const float *in, float *out) {
  check_rows(time, channels, ld, "depthwise");
  const int pitch = codec_pitch(channels);
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < pitch; ++c) {  // the row's pad channels are computed (a vector's worth at a time) and never read back
      float acc = bias ? bias[c] : 0.f;
      for (int k = 0; k < kernel; ++k) {  // the same taps in the same order as the kernel
        const int src = t - (kernel - 1 - k);
        if (src < 0) continue;
        acc = devmath::fma(w[static_cast<size_t>(k) * pitch + c], in[static_cast<size_t>(src) * ld + c], acc);
      }
      out[static_cast<size_t>(t) * ld + c] = acc;
    }
}

// ---- the norms --------------------------------------------------------------------------------------------------------

namespace {

// One position's channels split over the group's items: item i holds [i x per, (i + 1) x per) ascending, truncated at
// the row's own channels so a narrow row is not summed past its end (an item past the end contributes an exact zero,
// which is why the order and the bits do not depend on the split). kNormMaxPer caps what an item holds in registers.
constexpr int kNormMaxPer = 32;  // channels per item: a norm of at most 64 x 32 = 2,048 channels

// The channels an item holds: the row split into kCodecNormItems slices, each a whole number of vectors. The slice
// may reach past the row's channels, which is why every item clamps itself with norm_own.
[[nodiscard]] constexpr bool norm_split(int channels, int &per) {
  const int raw = (channels + kCodecNormItems - 1) / kCodecNormItems;
  per = (raw + 7) / 8 * 8;
  return per > 0 && per <= kNormMaxPer;
}

// The channels item `i` of a split actually owns.
[[nodiscard]] constexpr int norm_own(int channels, int per, int i) { return std::max(0, std::min(per, channels - i * per)); }

[[noreturn]] void norm_shape_failed(int channels, std::string_view what) {
  throw std::invalid_argument("codec " + std::string(what) + ": " + std::to_string(channels) + " channels do not split over " +
                              std::to_string(kCodecNormItems) + " items of at most " + std::to_string(kNormMaxPer));
}

}  // namespace

sycl::event codec_rms_norm(sycl::queue &q, int time, int channels, const float *x, const float *w, float eps, int ld, float *out) {
  int per = 0;
  if (!norm_split(channels, per)) norm_shape_failed(channels, "rms_norm");
  check_rows(time, channels, ld, "rms_norm");
  const sycl::nd_range<1> range(sycl::range<1>(static_cast<size_t>(time) * kCodecNormItems), sycl::range<1>(kCodecNormItems));
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> partial(sycl::range<1>(kCodecNormItems), h);
    h.parallel_for(range, [=](sycl::nd_item<1> item) {
      const int t = static_cast<int>(item.get_group(0)), i = static_cast<int>(item.get_local_id(0));
      const float *row = x + static_cast<size_t>(t) * ld;
      float v[kNormMaxPer];
      const int own = norm_own(channels, per, i);
      float ss = 0.f;
      for (int k = 0; k < own; ++k) {
        v[k] = row[i * per + k];
        ss = devmath::fma(v[k], v[k], ss);
      }
      partial[i] = ss;
      sycl::group_barrier(item.get_group());
      float total = 0.f;
      for (int p = 0; p < kCodecNormItems; ++p) total += partial[p];  // the items' partials in item order
      const float inv = devmath::rsqrt(total / channels + eps);
      float *dst = out + static_cast<size_t>(t) * ld;
      for (int k = 0; k < own; ++k) dst[i * per + k] = w[i * per + k] * (v[k] * inv);
    });
  });
}

void codec_rms_norm_ref(int time, int channels, const float *x, const float *w, float eps, int ld, float *out) {
  int per = 0;
  if (!norm_split(channels, per)) norm_shape_failed(channels, "rms_norm");
  check_rows(time, channels, ld, "rms_norm");
  for (int t = 0; t < time; ++t) {
    const float *row = x + static_cast<size_t>(t) * ld;
    float total = 0.f;
    for (int i = 0; i < kCodecNormItems; ++i) {
      float ss = 0.f;
      for (int k = 0; k < norm_own(channels, per, i); ++k) ss = devmath::fma(row[i * per + k], row[i * per + k], ss);
      total += ss;
    }
    const float inv = devmath::rsqrt(total / channels + eps);
    for (int c = 0; c < channels; ++c) out[static_cast<size_t>(t) * ld + c] = w[c] * (row[c] * inv);
  }
}

sycl::event codec_layer_norm(sycl::queue &q, int time, int channels, const float *x, const float *w, const float *bias, float eps, int ld,
                             float *out) {
  int per = 0;
  if (!norm_split(channels, per)) norm_shape_failed(channels, "layer_norm");
  check_rows(time, channels, ld, "layer_norm");
  const sycl::nd_range<1> range(sycl::range<1>(static_cast<size_t>(time) * kCodecNormItems), sycl::range<1>(kCodecNormItems));
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> partial(sycl::range<1>(kCodecNormItems), h);
    h.parallel_for(range, [=](sycl::nd_item<1> item) {
      const int t = static_cast<int>(item.get_group(0)), i = static_cast<int>(item.get_local_id(0));
      const float *row = x + static_cast<size_t>(t) * ld;
      float v[kNormMaxPer];
      const int own = norm_own(channels, per, i);
      float sum = 0.f;
      for (int k = 0; k < own; ++k) {
        v[k] = row[i * per + k];
        sum += v[k];
      }
      partial[i] = sum;
      sycl::group_barrier(item.get_group());
      float total = 0.f;
      for (int p = 0; p < kCodecNormItems; ++p) total += partial[p];
      const float mean = total / channels;
      float var = 0.f;
      for (int k = 0; k < own; ++k) var = devmath::fma(v[k] - mean, v[k] - mean, var);
      sycl::group_barrier(item.get_group());  // this round's items still read the means above
      partial[i] = var;
      sycl::group_barrier(item.get_group());
      float squares = 0.f;
      for (int p = 0; p < kCodecNormItems; ++p) squares += partial[p];
      const float inv = devmath::rsqrt(squares / channels + eps);
      float *dst = out + static_cast<size_t>(t) * ld;
      for (int k = 0; k < own; ++k) {
        const int c = i * per + k;
        dst[c] = (v[k] - mean) * inv * w[c] + bias[c];
      }
    });
  });
}

void codec_layer_norm_ref(int time, int channels, const float *x, const float *w, const float *bias, float eps, int ld, float *out) {
  int per = 0;
  if (!norm_split(channels, per)) norm_shape_failed(channels, "layer_norm");
  check_rows(time, channels, ld, "layer_norm");
  for (int t = 0; t < time; ++t) {
    const float *row = x + static_cast<size_t>(t) * ld;
    float total = 0.f;
    for (int i = 0; i < kCodecNormItems; ++i) {
      float sum = 0.f;
      for (int k = 0; k < norm_own(channels, per, i); ++k) sum += row[i * per + k];
      total += sum;
    }
    const float mean = total / channels;
    float squares = 0.f;
    for (int i = 0; i < kCodecNormItems; ++i) {
      float var = 0.f;
      for (int k = 0; k < norm_own(channels, per, i); ++k) var = devmath::fma(row[i * per + k] - mean, row[i * per + k] - mean, var);
      squares += var;
    }
    const float inv = devmath::rsqrt(squares / channels + eps);
    for (int c = 0; c < channels; ++c) out[static_cast<size_t>(t) * ld + c] = (row[c] - mean) * inv * w[c] + bias[c];
  }
}

// ---- elementwise ------------------------------------------------------------------------------------------------------

namespace {

// One item per (position, vector of eight channels): the shape every elementwise op of the decoder takes. A whole row
// is walked, pad channels included, so an op never reads past its block's slack.
[[nodiscard]] inline sycl::range<2> elementwise_range(int time, int ld) {
  return sycl::range<2>(static_cast<size_t>(time), static_cast<size_t>(ld) / 8);
}

}  // namespace

sycl::event codec_add(sycl::queue &q, int time, int channels, const float *a, const float *b, const float *scale, int ld, float *out) {
  check_rows(time, channels, ld, "add");
  return q.parallel_for(elementwise_range(time, ld), [=](sycl::id<2> id) {
    const size_t at = static_cast<size_t>(id[0]) * ld + static_cast<size_t>(id[1]) * 8, ch = static_cast<size_t>(id[1]) * 8;
    const V8 add = load8(b + at);
    store8(out + at, scale ? sycl::fma(load8(scale + ch), add, load8(a + at)) : load8(a + at) + add);
  });
}

void codec_add_ref(int time, int channels, const float *a, const float *b, const float *scale, int ld, float *out) {
  check_rows(time, channels, ld, "add");
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < ld; ++c) {
      const size_t at = static_cast<size_t>(t) * ld + c;
      out[at] = scale ? devmath::fma(scale[c], b[at], a[at]) : a[at] + b[at];
    }
}

sycl::event codec_snake(sycl::queue &q, int time, int channels, const float *x, const float *exp_alpha, const float *inv_exp_beta, int ld,
                        float *out) {
  check_rows(time, channels, ld, "snake");
  return q.parallel_for(elementwise_range(time, ld), [=](sycl::id<2> id) {
    const size_t at = static_cast<size_t>(id[0]) * ld + static_cast<size_t>(id[1]) * 8, ch = static_cast<size_t>(id[1]) * 8;
    const V8 v = load8(x + at);
    const V8 s = sycl::sin(v * load8(exp_alpha + ch));
    store8(out + at, v + load8(inv_exp_beta + ch) * s * s);
  });
}

void codec_snake_ref(int time, int channels, const float *x, const float *exp_alpha, const float *inv_exp_beta, int ld, float *out) {
  check_rows(time, channels, ld, "snake");
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < ld; ++c) {
      const float v = x[static_cast<size_t>(t) * ld + c];
      const float s = std::sin(v * exp_alpha[c]);  // the card's sin is its own library's: bounded, identical run to run
      out[static_cast<size_t>(t) * ld + c] = v + inv_exp_beta[c] * s * s;
    }
}

std::pair<std::vector<float>, std::vector<float>> codec_snake_params(std::span<const float> alpha, std::span<const float> beta) {
  if (alpha.size() != beta.size() || alpha.empty())
    throw std::invalid_argument("codec snake: " + std::to_string(alpha.size()) + " alphas for " + std::to_string(beta.size()) + " betas");
  std::vector<float> a(codec_channel_block_floats(static_cast<int>(alpha.size())), 0.f), b(a.size(), 0.f);
  for (size_t c = 0; c < alpha.size(); ++c) {
    a[c] = static_cast<float>(std::exp(static_cast<double>(alpha[c])));
    b[c] = static_cast<float>(1.0 / (std::exp(static_cast<double>(beta[c])) + 1e-9));
  }
  return {std::move(a), std::move(b)};
}

sycl::event codec_swiglu(sycl::queue &q, int time, int channels, const float *gate, const float *up, int ld, float *out) {
  check_rows(time, channels, ld, "swiglu");
  return q.parallel_for(elementwise_range(time, ld), [=](sycl::id<2> id) {
    const size_t at = static_cast<size_t>(id[0]) * ld + static_cast<size_t>(id[1]) * 8;
    const V8 g = load8(gate + at), u = load8(up + at);
    V8 o;
    for (int k = 0; k < 8; ++k) o[k] = devmath::silu(g[k]) * u[k];
    store8(out + at, o);
  });
}

void codec_swiglu_ref(int time, int channels, const float *gate, const float *up, int ld, float *out) {
  check_rows(time, channels, ld, "swiglu");
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < ld; ++c) {
      const size_t at = static_cast<size_t>(t) * ld + c;
      out[at] = devmath::silu(gate[at]) * up[at];
    }
}

sycl::event codec_gelu(sycl::queue &q, int time, int channels, const float *x, int ld, float *out) {
  check_rows(time, channels, ld, "gelu");
  return q.parallel_for(elementwise_range(time, ld), [=](sycl::id<2> id) {
    const size_t at = static_cast<size_t>(id[0]) * ld + static_cast<size_t>(id[1]) * 8;
    const V8 v = load8(x + at);
    V8 o;
    for (int k = 0; k < 8; ++k) o[k] = devmath::gelu(v[k]);
    store8(out + at, o);
  });
}

void codec_gelu_ref(int time, int channels, const float *x, int ld, float *out) {
  check_rows(time, channels, ld, "gelu");
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < ld; ++c) {
      const size_t at = static_cast<size_t>(t) * ld + c;
      out[at] = devmath::gelu(x[at]);
    }
}

sycl::event codec_clamp(sycl::queue &q, int time, const float *x, int ld, float *out) {
  if (time <= 0 || ld < 8 || ld % 8 != 0)
    throw std::invalid_argument("codec clamp: " + std::to_string(time) + " positions, row stride " + std::to_string(ld));
  return q.parallel_for(sycl::range<1>(static_cast<size_t>(time) * ld / 8), [=](sycl::id<1> id) {
    const size_t at = static_cast<size_t>(id[0]) * 8;
    store8(out + at, sycl::clamp(load8(x + at), V8(-1.f), V8(1.f)));
  });
}

void codec_clamp_ref(int time, const float *x, int ld, float *out) {
  for (size_t i = 0; i < static_cast<size_t>(time) * ld; ++i) out[i] = std::clamp(x[i], -1.f, 1.f);
}

// ---- the split residual vector quantizer -------------------------------------------------------------------------------

sycl::event codec_codebooks(sycl::queue &q, int time, int quantizers, int first, int count, int code_dim, int book_stride, const int32_t *codes,
                            const float *books, int ld, float *out) {
  if (time <= 0 || quantizers <= 0 || first < 0 || count <= 0 || first + count > quantizers)
    throw std::invalid_argument("codec codebooks: " + std::to_string(count) + " of " + std::to_string(quantizers) + " codebooks from " +
                                std::to_string(first) + " over " + std::to_string(time) + " positions");
  if (code_dim <= 0 || code_dim % 8 != 0 || book_stride % 8 != 0 || ld < codec_pitch(code_dim))
    throw std::invalid_argument("codec codebooks: code dim " + std::to_string(code_dim) + ", book stride " + std::to_string(book_stride) +
                                ", row stride " + std::to_string(ld));
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(time), static_cast<size_t>(codec_pitch(code_dim)) / 8), [=](sycl::id<2> id) {
    const int t = static_cast<int>(id[0]), d0 = static_cast<int>(id[1]) * 8;
    V8 acc(0.f);
    for (int g = 0; g < count; ++g) {  // the group's codebooks in order
      const int32_t code = codes[static_cast<size_t>(t) * quantizers + first + g];
      acc += load8(books + static_cast<size_t>(g) * book_stride + static_cast<size_t>(code) * code_dim + d0);
    }
    store8(out + static_cast<size_t>(t) * ld + d0, acc);
  });
}

void codec_codebooks_ref(int time, int quantizers, int first, int count, int code_dim, int book_stride, const int32_t *codes, const float *books,
                         int ld, float *out) {
  for (int t = 0; t < time; ++t)
    for (int d = 0; d < codec_pitch(code_dim); ++d) {
      float acc = 0.f;
      for (int g = 0; g < count; ++g) {
        const int32_t code = codes[static_cast<size_t>(t) * quantizers + first + g];
        acc += books[static_cast<size_t>(g) * book_stride + static_cast<size_t>(code) * code_dim + d];
      }
      out[static_cast<size_t>(t) * ld + d] = acc;
    }
}

// ---- the transformer's rope and attention ------------------------------------------------------------------------------

std::vector<float> codec_rope_table(int positions, int head_dim, double theta) {
  if (positions <= 0 || head_dim < 16 || head_dim % 16 != 0)
    throw std::invalid_argument("codec rope: " + std::to_string(positions) + " positions x head dim " + std::to_string(head_dim) +
                                " (want a whole number of 16-float lines)");
  const int half = head_dim / 2;
  std::vector<float> t(2ull * positions * half);
  for (int pos = 0; pos < positions; ++pos)
    for (int j = 0; j < half; ++j) {
      const double angle = static_cast<double>(pos) / std::pow(theta, (2.0 * j) / head_dim);
      t[(2ull * pos + 0) * half + j] = static_cast<float>(std::cos(angle));
      t[(2ull * pos + 1) * half + j] = static_cast<float>(std::sin(angle));
    }
  return t;
}

sycl::event codec_rope(sycl::queue &q, int time, int heads, int head_dim, int pos0, const float *rope, int ld, const float *x, float *out) {
  check_rows(time, heads * head_dim, ld, "rope");
  if (x != out)
    throw std::invalid_argument("codec rope: rotates its rows in place; x and out are the same block, not two (the rope of a q | k | v row "
                                "leaves the v columns where they are)");
  const int half = head_dim / 2;
  if (pos0 < 0) throw std::invalid_argument("codec rope: first position " + std::to_string(pos0));
  return q.parallel_for(sycl::range<3>(static_cast<size_t>(time), static_cast<size_t>(heads), static_cast<size_t>(half) / 8),
                        [=](sycl::id<3> id) {
                          const int t = static_cast<int>(id[0]), h = static_cast<int>(id[1]), j0 = static_cast<int>(id[2]) * 8;
                          const size_t row = static_cast<size_t>(t) * ld + static_cast<size_t>(h) * head_dim;
                          const size_t tab = (2ull * (pos0 + t)) * half + j0;  // this position's (cos, sin) pair
                          const V8 a = load8(x + row + j0), b = load8(x + row + j0 + half);
                          store8(out + row + j0, load8(rope + tab) * a - load8(rope + tab + half) * b);
                          store8(out + row + j0 + half, load8(rope + tab) * b + load8(rope + tab + half) * a);
                        });
}

void codec_rope_ref(int time, int heads, int head_dim, int pos0, const float *rope, int ld, const float *x, float *out) {
  check_rows(time, heads * head_dim, ld, "rope");
  const int half = head_dim / 2;
  for (int t = 0; t < time; ++t) {
    const size_t tab = (2ull * (pos0 + t)) * half;
    for (int h = 0; h < heads; ++h) {
      const size_t row = static_cast<size_t>(t) * ld + static_cast<size_t>(h) * head_dim;
      for (int j = 0; j < half; ++j) {
        const float c = rope[tab + j], s = rope[tab + half + j];
        const float a = x[row + j], b = x[row + j + half];
        out[row + j] = c * a - s * b;
        out[row + j + half] = c * b + s * a;
      }
    }
  }
}

sycl::event codec_attn(sycl::queue &q, int time, int heads, int head_dim, int window, float inv_scale, int ld_qkv, const float *qkv, int ld_out,
                       float *out) {
  if (time <= 0 || heads <= 0 || head_dim < 16 || head_dim % 8 != 0 || window <= 0)
    throw std::invalid_argument("codec attention: " + std::to_string(time) + " positions x " + std::to_string(heads) + " heads x " +
                                std::to_string(head_dim) + ", window " + std::to_string(window));
  if (ld_qkv < codec_pitch(3 * heads * head_dim) || ld_out < codec_pitch(heads * head_dim))
    throw std::invalid_argument("codec attention: row strides " + std::to_string(ld_qkv) + " / " + std::to_string(ld_out) + " too small");
  const int kv = heads * head_dim;
  const sycl::nd_range<1> range(sycl::range<1>(static_cast<size_t>(time) * heads * head_dim), sycl::range<1>(head_dim));
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> score(sycl::range<1>(static_cast<size_t>(window)), h);
    sycl::local_accessor<float, 1> weight(sycl::range<1>(static_cast<size_t>(window)), h);
    h.parallel_for(range, [=](sycl::nd_item<1> item) {
      const int t = static_cast<int>(item.get_group(0)), d = static_cast<int>(item.get_local_id(0));
      const int head = t % heads, position = t / heads;  // group id = position x heads + head, so the head is the fast one
      const int n = std::min(window, position + 1), first = position - n + 1;
      const float *qrow = qkv + static_cast<size_t>(position) * ld_qkv + head * head_dim;
      const float *krow = qkv + static_cast<size_t>(first) * ld_qkv + kv + head * head_dim;
      const float *vrow = qkv + static_cast<size_t>(first) * ld_qkv + 2 * kv + head * head_dim;
      for (int j = d; j < n; j += head_dim) {  // the keys this item owns: q . k in head-dim order
        float dot = 0.f;
        const float *k = krow + static_cast<size_t>(j) * ld_qkv;
        for (int e = 0; e < head_dim; ++e) dot = devmath::fma(qrow[e], k[e], dot);
        score[j] = dot * inv_scale;
      }
      sycl::group_barrier(item.get_group());
      float top = -INFINITY;
      for (int j = 0; j < n; ++j) top = std::max(top, score[j]);  // a max is exact in any order
      for (int j = d; j < n; j += head_dim) weight[j] = devmath::exp(score[j] - top);
      sycl::group_barrier(item.get_group());
      float total = 0.f, acc = 0.f;
      for (int j = 0; j < n; ++j) {  // key order, as the reference
        total += weight[j];
        acc = devmath::fma(weight[j], vrow[static_cast<size_t>(j) * ld_qkv + d], acc);
      }
      out[static_cast<size_t>(position) * ld_out + head * head_dim + d] = acc * devmath::recip(total);
    });
  });
}

void codec_attn_ref(int time, int heads, int head_dim, int window, float inv_scale, int ld_qkv, const float *qkv, int ld_out, float *out) {
  const int kv = heads * head_dim;
  for (int position = 0; position < time; ++position) {
    const int n = std::min(window, position + 1), first = position - n + 1;
    const float *qrow = qkv + static_cast<size_t>(position) * ld_qkv;
    const float *krow = qkv + static_cast<size_t>(first) * ld_qkv + kv;
    const float *vrow = qkv + static_cast<size_t>(first) * ld_qkv + 2 * kv;
    for (int head = 0; head < heads; ++head) {
      std::vector<float> weight(static_cast<size_t>(window));
      float top = -INFINITY;
      for (int j = 0; j < n; ++j) {
        float dot = 0.f;
        for (int e = 0; e < head_dim; ++e)
          dot = devmath::fma(qrow[head * head_dim + e], krow[static_cast<size_t>(j) * ld_qkv + head * head_dim + e], dot);
        weight[j] = dot * inv_scale;
        top = std::max(top, weight[j]);
      }
      float total = 0.f;
      for (int j = 0; j < n; ++j) {
        weight[j] = devmath::exp(weight[j] - top);
        total += weight[j];
      }
      const float inv_total = devmath::recip(total);
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.f;
        for (int j = 0; j < n; ++j) acc = devmath::fma(weight[j], vrow[static_cast<size_t>(j) * ld_qkv + head * head_dim + d], acc);
        out[static_cast<size_t>(position) * ld_out + head * head_dim + d] = acc * inv_total;
      }
    }
  }
}

}  // namespace xenithium::arch::qwen3_tts
