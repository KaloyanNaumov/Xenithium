// GPU gate of the Qwen3-TTS codec decoder on the card (arch qwen3_tts): its ops (codec_ops.hpp) and its runtime
// (codec.hpp).
//   ops: every op against its host reference on the shapes the decoder uses - a 1x1 projection, a causal conv of
//        kernel 3 and 7 and one at dilation 9, both transposed convs (kernel = stride, and kernel 2 x stride), a conv
//        to one channel, a depthwise conv, the two norms, the plain and layer-scaled adds, SwiGLU, GELU, the clamp,
//        the codebook sums, the rope at a position offset and the windowed attention - bit for bit, outputs poisoned
//        first, with an all-zero-weight case and a shape whose channels do not fill a work-group tile (the masked
//        tail). SnakeBeta's sin is the one expression the shared math does not carry: bounded, and identical run to
//        run. GELU's erf is bounded against the exact form it approximates.
//   runtime: the golden's 89 frames (tests/data/qwen3_tts_codec_golden.json: the reference package's float32 CPU
//        decode of two utterances' codes, stage by stage) decoded on the card in one pass, every stage and the
//        waveform within the host gate's share of the stage's RMS; the same stages against the host reference on the
//        same checkpoint (the fp32 sums' own drift); and the same codes in short passes and sub-chunks giving bit for
//        bit the samples of the whole decode - left context, not tolerance.
//   bound: ms per frame and per audio second, with the FLOPs the ops walk for one frame.
//   bf16 (CodecOptions::conv): the bf16 conv against its double reference on the same bf16 operands (bounded, and
//        repeating bit for bit), the rounding of its inputs; the decode's waveform against the fp32 one by signal to
//        noise; its chunked and streamed decodes bit for bit; its bound. [TIME] lines: one sub-chunk's convs, fp32 vs bf16.
// Skipped without the checkpoint (XEN_TEST_MODEL_QWEN3_TTS overrides the folder).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/codec.hpp"
#include "xenithium/arch/qwen3_tts/codec_conv_bf16.hpp"
#include "xenithium/arch/qwen3_tts/codec_ops.hpp"
#include "xenithium/arch/qwen3_tts/codec_ref.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace tts = xenithium::arch::qwen3_tts;
namespace json = xenithium::json;

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

// FNV-1a over a decode's sample bytes: two builds whose lines print the same hash gave the same waveform bit for bit.
uint64_t samples_hash(const std::vector<float> &samples) {
  constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ull, kFnvPrime = 0x100000001b3ull;
  uint64_t h = kFnvOffset;
  const auto *bytes = reinterpret_cast<const unsigned char *>(samples.data());
  for (size_t i = 0; i < samples.size() * sizeof(float); ++i) h = (h ^ bytes[i]) * kFnvPrime;
  return h;
}

const float kPoison = -777.5f;  // a lane the op never stored reads as this, so an unread output is never accidentally right
constexpr int kStreamFirstRun = 16, kStreamLastRun = 64;  // the stream case's runs of frames (a server's pattern)

// A device block a codec op can run over: at least 64-byte aligned, with the slack the ops' tile tails read.
class Dev {
 public:
  Dev(sycl::queue &q, size_t floats) : q_(q), n_(floats + 32) {
    raw_ = static_cast<float *>(sycl::malloc_device(n_ * sizeof(float), q_));
    const uintptr_t bits = reinterpret_cast<uintptr_t>(raw_);
    p_ = bits % 64 == 0 ? raw_ : reinterpret_cast<float *>(reinterpret_cast<char *>(raw_) + (64 - bits % 64));
    poison();
  }
  ~Dev() { sycl::free(raw_, q_); }
  Dev(const Dev &) = delete;
  Dev &operator=(const Dev &) = delete;
  void poison() {
    const std::vector<float> v(n_, kPoison);
    q_.memcpy(p_, v.data(), v.size() * sizeof(float)).wait();
  }
  void write(const std::vector<float> &v) { q_.memcpy(p_, v.data(), v.size() * sizeof(float)).wait(); }
  std::vector<float> read(size_t floats) const {
    std::vector<float> v(floats);
    q_.memcpy(v.data(), p_, floats * sizeof(float)).wait();
    return v;
  }
  template <class T>
  [[nodiscard]] T *as() const {
    return reinterpret_cast<T *>(p_);
  }
  [[nodiscard]] float *ptr() const { return p_; }

 private:
  sycl::queue &q_;
  size_t n_;
  float *raw_ = nullptr, *p_ = nullptr;
};

std::vector<float> randoms(size_t n, std::mt19937 &rng, float scale = 1.f) {
  std::uniform_real_distribution<float> u(-scale, scale);
  std::vector<float> v(n);
  for (float &x : v) x = u(rng);
  return v;
}

// Every real channel of every position, bit for bit (a pad lane is the op's own business).
bool equal_bits(const std::vector<float> &got, const std::vector<float> &want, int time, int channels, int ld) {
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < channels; ++c)
      if (std::memcmp(&got[static_cast<size_t>(t) * ld + c], &want[static_cast<size_t>(t) * ld + c], sizeof(float)) != 0) return false;
  return true;
}

double worst_gap(const std::vector<float> &got, const std::vector<float> &want, int time, int channels, int ld) {
  double worst = 0;
  for (int t = 0; t < time; ++t)
    for (int c = 0; c < channels; ++c)
      worst = std::max(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * ld + c]) - want[static_cast<size_t>(t) * ld + c]));
  return worst;
}

// What one frame of the decoder costs, from the shapes the ops walk: the bound's FLOP row.
double codec_flops_per_frame(const tts::CodecDecoderConfig &c) {
  auto mac = [](int64_t a, int64_t b) { return 2.0 * static_cast<double>(a) * b; };  // one output position
  double f = 0;
  for (int g = 0; g < 2; ++g) f += mac(c.vq_dim(), c.codebook_dim);  // the two groups' 1x1 projections
  f += mac(c.codebook_dim, c.latent_dim) * tts::kPreConvKernel;
  f += mac(c.latent_dim, c.hidden) + mac(c.hidden, c.latent_dim);
  const int qkv = c.heads * c.head_dim;
  f += c.layers * (3 * mac(c.hidden, qkv) + mac(qkv, c.hidden) + 2 * mac(c.hidden, c.inter) + mac(c.inter, c.hidden) +
                   2 * 2.0 * c.sliding_window * c.head_dim * c.heads);  // scores and values over the window
  const int wide = tts::kConvNextExpand * c.latent_dim;
  int rate = 1;
  for (int r : c.upsampling_ratios) {
    rate *= r;
    f += rate * (mac(c.latent_dim, c.latent_dim) + mac(c.latent_dim, wide) + mac(wide, c.latent_dim) + 2.0 * c.latent_dim * tts::kConvNextKernel);
  }
  f += rate * mac(c.latent_dim, c.decoder_dim) * tts::kWaveConvKernel;
  for (size_t b = 0; b < c.upsample_rates.size(); ++b) {
    const int in = c.decoder_dim >> b, out = c.block_out(static_cast<int>(b));
    rate *= c.upsample_rates[b];
    const int taps = (tts::kBlockKernelPerStride * c.upsample_rates[b] - 1) / c.upsample_rates[b] + 1;  // 2: the taps one phase reads
    f += rate * taps * 2.0 * in * out;  // its transposed conv, per output position
    f += 3 * rate * (mac(out, out) * (tts::kWaveConvKernel + 1));  // three residual units: a k7 conv and a 1x1
  }
  f += rate * mac(c.block_out(static_cast<int>(c.upsample_rates.size()) - 1), 1) * tts::kWaveConvKernel;
  return f;
}

// ---- the ops ----------------------------------------------------------------------------------------------------------------

struct ConvCase {
  int time = 0, out = 0, in = 0;
  int phases = 1, taps = 1, tap_step = 1, dilation = 1;
  bool oldest_first = true;  // a transposed conv's taps run the other way (codec_ops.hpp)
  const char *what = "";
};

void test_conv(sycl::queue &q) {
  std::mt19937 rng(11);
  const ConvCase cases[] = {
      {.time = 40, .out = 512, .in = 256, .what = "a 1x1 projection (the quantizer's)"},
      {.time = 40, .out = 1024, .in = 512, .taps = 3, .what = "causal conv, kernel 3 (the pre-convolution)"},
      {.time = 32, .out = 1536, .in = 1024, .taps = 7, .what = "causal conv, kernel 7 (the first decoder conv)"},
      {.time = 64, .out = 1024, .in = 1024, .phases = 2, .tap_step = 2, .oldest_first = false,
       .what = "transposed conv, kernel = stride = 2 (an upsampling stage)"},
      {.time = 96, .out = 768, .in = 1536, .phases = 8, .taps = 2, .tap_step = 8, .oldest_first = false,
       .what = "transposed conv, kernel 16 stride 8 (a block's)"},
      {.time = 45, .out = 96, .in = 192, .phases = 3, .taps = 2, .tap_step = 3, .oldest_first = false,
       .what = "transposed conv, kernel 6 stride 3 (the last block's, 96 channels)"},
      {.time = 24, .out = 768, .in = 768, .taps = 7, .dilation = 9, .what = "causal conv, kernel 7 dilation 9 (a residual unit)"},
      {.time = 70, .out = 1, .in = 96, .taps = 7, .what = "causal conv to one channel (the last; edge and interior tiles)"},
      {.time = 16, .out = 100, .in = 64, .what = "channels that do not fill a tile (the masked tail)"},
      {.time = 16, .out = 64, .in = 64, .what = "all-zero weights (the degenerate input)"},
  };
  constexpr int kConvCases = static_cast<int>(std::size(cases));
  int exact = 0;
  for (const ConvCase &k : cases) {
    const tts::CodecConv c{.time = k.time,
                           .out_channels = k.out,
                           .in_channels = k.in,
                           .phases = k.phases,
                           .taps = k.taps,
                           .tap_step = k.tap_step,
                           .dilation = k.dilation,
                           .taps_oldest_first = k.oldest_first,
                           .ld_in = tts::codec_pitch(k.in),
                           .ld_out = tts::codec_pitch(k.out)};
    const int slices = (k.phases - 1) + (k.taps - 1) * k.tap_step + 1;  // every tap slice the phases can reach
    const bool zeros = std::strstr(k.what, "all-zero") != nullptr;
    const std::vector<float> w = zeros ? std::vector<float>(tts::codec_conv_weight_floats(slices, k.in, k.out), 0.f)
                                       : randoms(tts::codec_conv_weight_floats(slices, k.in, k.out), rng, 0.2f);
    const std::vector<float> bias = randoms(tts::codec_channel_block_floats(k.out), rng, 0.5f);
    const std::vector<float> in = randoms(static_cast<size_t>(c.input_time()) * c.ld_in, rng);
    Dev dw(q, w.size()), db(q, bias.size()), din(q, in.size()), dout(q, tts::codec_block_floats(k.time, k.out));
    dw.write(w);
    db.write(bias);
    din.write(in);
    tts::codec_conv(q, c, dw.ptr(), db.ptr(), din.ptr(), dout.ptr());
    std::vector<float> want(static_cast<size_t>(k.time) * c.ld_out, 0.f);
    tts::codec_conv_ref(c, w.data(), bias.data(), in.data(), want.data());
    const bool same = equal_bits(dout.read(want.size()), want, k.time, k.out, c.ld_out);
    if (!same) std::printf("       conv %s: bits differ\n", k.what);
    same ? ++exact : ++g_fail;
  }
  expect(exact == kConvCases, "conv: all " + std::to_string(kConvCases) +
                                  " shapes bit-exact vs the host reference (projections, k3, k7, dilation 9, three transposed forms, one "
                                  "channel, masked tail, zero weights)");
  const tts::CodecConv c{.time = 8, .out_channels = 64, .in_channels = 32, .phases = 1, .taps = 2, .tap_step = 1, .dilation = 2,
                         .ld_in = tts::codec_pitch(32), .ld_out = tts::codec_pitch(64)};
  const std::vector<float> w = randoms(tts::codec_conv_weight_floats(2, 32, 64), rng), in = randoms(8 * c.ld_in, rng);
  Dev dw(q, w.size()), din(q, in.size()), dout(q, tts::codec_block_floats(8, 64));
  dw.write(w);
  din.write(in);
  tts::codec_conv(q, c, dw.ptr(), nullptr, din.ptr(), dout.ptr());
  std::vector<float> want(8 * c.ld_out, 0.f);
  tts::codec_conv_ref(c, w.data(), nullptr, in.data(), want.data());
  expect(equal_bits(dout.read(want.size()), want, 8, 64, c.ld_out), "conv: no bias == the reference's zeros");
}

// The bf16 conv (codec_conv_bf16.hpp) against its double reference on the same bf16 operands: every output within
// kBf16SumShare of its magnitude (|bias| + sum |w x|), the fp32 sums' rounding; an identity weight gives the input's
// bf16 rounding exactly (the card rounds to nearest even, as the reference); a second run repeats the bits.
constexpr double kBf16SumShare = 1.0 / (1 << 18);

[[nodiscard]] tts::CodecConv conv_shape(const ConvCase &k) {
  return tts::CodecConv{.time = k.time,
                        .out_channels = k.out,
                        .in_channels = k.in,
                        .phases = k.phases,
                        .taps = k.taps,
                        .tap_step = k.tap_step,
                        .dilation = k.dilation,
                        .taps_oldest_first = k.oldest_first,
                        .ld_in = tts::codec_pitch(k.in),
                        .ld_out = tts::codec_pitch(k.out)};
}

// A device block of bf16 weights, 512-byte aligned (the bf16 form's rule).
class DevBf16 {
 public:
  DevBf16(sycl::queue &q, const std::vector<uint16_t> &v) : q_(q) {
    p_ = static_cast<uint16_t *>(sycl::aligned_alloc_device(kAlign, std::max<size_t>(v.size(), 1) * sizeof(uint16_t), q_));
    q_.memcpy(p_, v.data(), v.size() * sizeof(uint16_t)).wait();
  }
  ~DevBf16() { sycl::free(p_, q_); }
  DevBf16(const DevBf16 &) = delete;
  DevBf16 &operator=(const DevBf16 &) = delete;
  [[nodiscard]] const uint16_t *ptr() const { return p_; }

 private:
  static constexpr size_t kAlign = 4096;
  sycl::queue &q_;
  uint16_t *p_ = nullptr;
};

void test_conv_bf16(sycl::queue &q) {
  std::mt19937 rng(13);
  const ConvCase cases[] = {
      {.time = 40, .out = 512, .in = 256, .what = "a 1x1 projection"},
      {.time = 32, .out = 1536, .in = 1024, .taps = 7, .what = "causal conv, kernel 7 (the first decoder conv)"},
      {.time = 96, .out = 768, .in = 1536, .phases = 8, .taps = 2, .tap_step = 8, .oldest_first = false,
       .what = "transposed conv, kernel 16 stride 8 (a block's)"},
      {.time = 45, .out = 96, .in = 192, .phases = 3, .taps = 2, .tap_step = 3, .oldest_first = false,
       .what = "transposed conv, kernel 6 stride 3 (the last block's, 96 channels)"},
      {.time = 37, .out = 768, .in = 768, .taps = 7, .dilation = 9, .what = "causal conv, kernel 7 dilation 9 (edge and interior tiles)"},
      {.time = 70, .out = 96, .in = 96, .taps = 7, .dilation = 3, .what = "causal conv, 96 channels (the last block's units)"},
  };
  int within = 0;
  double worst_share = 0;
  for (const ConvCase &k : cases) {
    const tts::CodecConv c = conv_shape(k);
    const int slices = (k.phases - 1) + (k.taps - 1) * k.tap_step + 1;
    const std::vector<float> ckpt = randoms(static_cast<size_t>(slices) * k.in * k.out, rng, 0.2f);
    const std::vector<uint16_t> w = tts::codec_repack_conv_bf16(ckpt, k.in, k.out, slices, false);
    const std::vector<float> bias = randoms(tts::codec_channel_block_floats(k.out), rng, 0.5f);
    const std::vector<float> in = randoms(static_cast<size_t>(c.input_time()) * c.ld_in, rng);
    DevBf16 dw(q, w);
    Dev db(q, bias.size()), din(q, in.size()), dout(q, tts::codec_block_floats(k.time, k.out));
    db.write(bias);
    din.write(in);
    tts::codec_conv_bf16(q, c, dw.ptr(), db.ptr(), din.ptr(), dout.ptr()).wait();
    const std::vector<float> got = dout.read(static_cast<size_t>(k.time) * c.ld_out);
    std::vector<float> want(got.size(), 0.f), mag(got.size(), 0.f);
    tts::codec_conv_bf16_ref(c, w.data(), bias.data(), in.data(), want.data(), mag.data());
    double share = 0;
    for (int t = 0; t < k.time; ++t)
      for (int o = 0; o < k.out; ++o) {
        const size_t at = static_cast<size_t>(t) * c.ld_out + o;
        share = std::max(share, std::fabs(static_cast<double>(got[at]) - want[at]) / std::max(static_cast<double>(mag[at]), 1e-30));
      }
    worst_share = std::max(worst_share, share);
    dout.poison();
    tts::codec_conv_bf16(q, c, dw.ptr(), db.ptr(), din.ptr(), dout.ptr()).wait();
    const bool repeats = equal_bits(dout.read(got.size()), got, k.time, k.out, c.ld_out);
    if (share > kBf16SumShare || !repeats) std::printf("       bf16 conv %s: share %.3g, repeats %d\n", k.what, share, repeats ? 1 : 0);
    share <= kBf16SumShare && repeats ? ++within : ++g_fail;
  }
  char worst[32];
  std::snprintf(worst, sizeof worst, "%.2g", worst_share);
  expect(within == static_cast<int>(std::size(cases)),
         "conv bf16: " + std::to_string(std::size(cases)) + " shapes within 2^-18 of the magnitude of the double sums of the same bf16 operands, " +
             "and bit for bit run to run (worst " + worst + ")");
  {  // identity: out[t][o] = bf16(in[t][o]), so the card's rounding is the reference's nearest-even
    constexpr int kCh = 64, kTime = 24;
    const tts::CodecConv c = conv_shape({.time = kTime, .out = kCh, .in = kCh});
    std::vector<float> eye(static_cast<size_t>(kCh) * kCh, 0.f);
    for (int i = 0; i < kCh; ++i) eye[static_cast<size_t>(i) * kCh + i] = 1.f;
    std::vector<float> in = randoms(static_cast<size_t>(kTime) * c.ld_in, rng);
    in[0] = std::bit_cast<float>(0x3f808000u);  // exactly halfway between two bf16 values: the even one is 0x3f80
    in[1] = std::bit_cast<float>(0x3f818000u);  // halfway again: the even one is 0x3f82
    DevBf16 dw(q, tts::codec_repack_conv_bf16(eye, kCh, kCh, 1, false));
    Dev din(q, in.size()), dout(q, tts::codec_block_floats(kTime, kCh));
    din.write(in);
    tts::codec_conv_bf16(q, c, dw.ptr(), nullptr, din.ptr(), dout.ptr()).wait();
    const std::vector<float> got = dout.read(static_cast<size_t>(kTime) * c.ld_out);
    std::vector<float> want(got.size(), 0.f);
    for (int t = 0; t < kTime; ++t)
      for (int o = 0; o < kCh; ++o) {
        const size_t at = static_cast<size_t>(t) * c.ld_out + o;
        want[at] = tts::codec_bf16_value(tts::codec_bf16_bits(in[at]));
      }
    expect(equal_bits(got, want, kTime, kCh, c.ld_out), "conv bf16: an identity weight gives the input rounded to bf16, ties to even");
  }
}

// One sub-chunk's dilated convs, fp32 tiled vs bf16 (best of five, ms): prints only, the forms' price beside the gate.
void time_conv_bf16(sycl::queue &q) {
  std::mt19937 rng(14);
  struct Shape {
    int time, ch;
  };
  for (const Shape s : {Shape{64 * 32, 768}, Shape{64 * 160, 384}, Shape{64 * 640, 192}, Shape{64 * 1920, 96}, Shape{16 * 160, 384}}) {
    const tts::CodecConv c = conv_shape({.time = s.time, .out = s.ch, .in = s.ch, .taps = 7, .dilation = 3});
    const std::vector<float> ckpt = randoms(static_cast<size_t>(7) * s.ch * s.ch, rng, 0.2f);
    const std::vector<float> wf = tts::codec_repack_conv(ckpt, s.ch, s.ch, 7, false);
    DevBf16 dwb(q, tts::codec_repack_conv_bf16(ckpt, s.ch, s.ch, 7, false));
    Dev dw(q, wf.size()), din(q, static_cast<size_t>(s.time) * c.ld_in), dout(q, tts::codec_block_floats(s.time, s.ch));
    dw.write(wf);
    din.write(randoms(static_cast<size_t>(s.time) * c.ld_in, rng));
    const auto best = [&](auto run) {
      double ms = 1e30;
      for (int r = 0; r < 6; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        run().wait();
        if (r) ms = std::min(ms, 1e3 * seconds_since(t0));
      }
      return ms;
    };
    const double f32 = best([&] { return tts::codec_conv(q, c, dw.ptr(), nullptr, din.ptr(), dout.ptr()); });
    const double b16 = best([&] { return tts::codec_conv_bf16(q, c, dwb.ptr(), nullptr, din.ptr(), dout.ptr()); });
    const double gflop = 2.0 * 7 * s.ch * s.ch * s.time / 1e9;
    std::printf("[TIME] k7 conv %6d x %4d: fp32 %.3f ms (%.1f TFLOP/s), bf16 %.3f ms (%.1f TFLOP/s)\n", s.time, s.ch, f32, gflop / f32, b16,
                gflop / b16);
  }
}

void test_elementwise(sycl::queue &q) {
  std::mt19937 rng(12);
  {  // the ConvNeXt block's depthwise conv, on the card's channel-innermost weight
    constexpr int kTime = 20, kChannels = 1024, kKernel = 7;
    const int ld = tts::codec_pitch(kChannels);
    std::vector<float> ckpt(static_cast<size_t>(kChannels) * kKernel);
    std::mt19937 wr(5);
    for (float &v : ckpt) v = static_cast<float>(wr() % 2000 - 1000) / 3000.f;
    const std::vector<float> w = tts::codec_repack_depthwise(ckpt, kChannels, kKernel);
    const std::vector<float> bias = randoms(tts::codec_channel_block_floats(kChannels), rng), in = randoms(static_cast<size_t>(kTime) * ld, rng);
    Dev dw(q, w.size()), db(q, bias.size()), din(q, in.size()), dout(q, tts::codec_block_floats(kTime, kChannels));
    dw.write(w);
    db.write(bias);
    din.write(in);
    tts::codec_depthwise(q, kTime, kChannels, kKernel, dw.ptr(), db.ptr(), ld, din.ptr(), dout.ptr());
    std::vector<float> want(static_cast<size_t>(kTime) * ld, 0.f);
    tts::codec_depthwise_ref(kTime, kChannels, kKernel, w.data(), bias.data(), ld, in.data(), want.data());
    expect(equal_bits(dout.read(want.size()), want, kTime, kChannels, ld), "depthwise conv (k7 over 1,024 channels) == host, bit for bit");
  }
  {  // the two norms, on the widths the transformer and the ConvNeXt block use
    constexpr int kTime = 9;
    for (const int channels : {512, 1024}) {
      const int ld = tts::codec_pitch(channels);
      const std::vector<float> w = randoms(tts::codec_channel_block_floats(channels), rng, 2.f),
                                b = randoms(tts::codec_channel_block_floats(channels), rng), in = randoms(static_cast<size_t>(kTime) * ld, rng, 4.f);
      Dev dw(q, w.size()), db(q, b.size()), din(q, in.size()), dout(q, tts::codec_block_floats(kTime, channels));
      dw.write(w);
      db.write(b);
      din.write(in);
      std::vector<float> want(static_cast<size_t>(kTime) * ld, 0.f);
      tts::codec_rms_norm(q, kTime, channels, din.ptr(), dw.ptr(), 1e-5f, ld, dout.ptr());
      tts::codec_rms_norm_ref(kTime, channels, in.data(), w.data(), 1e-5f, ld, want.data());
      expect(equal_bits(dout.read(want.size()), want, kTime, channels, ld),
             "rms_norm (" + std::to_string(channels) + " channels) == host, bit for bit");
      dout.poison();
      tts::codec_layer_norm(q, kTime, channels, din.ptr(), dw.ptr(), db.ptr(), 1e-6f, ld, dout.ptr());
      tts::codec_layer_norm_ref(kTime, channels, in.data(), w.data(), b.data(), 1e-6f, ld, want.data());
      expect(equal_bits(dout.read(want.size()), want, kTime, channels, ld),
             "layer_norm (" + std::to_string(channels) + " channels) == host, bit for bit");
    }
  }
  {  // the residual add, plain and layer-scaled
    constexpr int kTime = 7, kChannels = 512;
    const int ld = tts::codec_pitch(kChannels);
    const std::vector<float> a = randoms(static_cast<size_t>(kTime) * ld, rng, 3.f), b = randoms(static_cast<size_t>(kTime) * ld, rng, 3.f),
                              s = randoms(tts::codec_channel_block_floats(kChannels), rng, 0.02f);
    Dev da(q, a.size()), db(q, b.size()), ds(q, s.size()), dout(q, tts::codec_block_floats(kTime, kChannels));
    da.write(a);
    db.write(b);
    ds.write(s);
    std::vector<float> want(static_cast<size_t>(kTime) * ld, 0.f);
    for (const bool scaled : {false, true}) {
      dout.poison();
      tts::codec_add(q, kTime, kChannels, da.ptr(), db.ptr(), scaled ? ds.ptr() : nullptr, ld, dout.ptr());
      tts::codec_add_ref(kTime, kChannels, a.data(), b.data(), scaled ? s.data() : nullptr, ld, want.data());
      expect(equal_bits(dout.read(want.size()), want, kTime, kChannels, ld),
             scaled ? "add with a layer scale == host, bit for bit" : "add (the residual) == host, bit for bit");
    }
  }
  {  // SwiGLU, GELU and the clamp
    constexpr int kTime = 7, kChannels = 1024;
    const int ld = tts::codec_pitch(kChannels);
    const std::vector<float> g = randoms(static_cast<size_t>(kTime) * ld, rng, 8.f), u = randoms(static_cast<size_t>(kTime) * ld, rng, 8.f);
    Dev dg(q, g.size()), du(q, u.size()), dout(q, tts::codec_block_floats(kTime, kChannels));
    dg.write(g);
    du.write(u);
    std::vector<float> want(static_cast<size_t>(kTime) * ld, 0.f);
    tts::codec_swiglu(q, kTime, kChannels, dg.ptr(), du.ptr(), ld, dout.ptr());
    tts::codec_swiglu_ref(kTime, kChannels, g.data(), u.data(), ld, want.data());
    expect(equal_bits(dout.read(want.size()), want, kTime, kChannels, ld), "swiglu (silu x up, 1,024 channels) == host, bit for bit");
    dout.poison();
    tts::codec_gelu(q, kTime, kChannels, dg.ptr(), ld, dout.ptr());
    tts::codec_gelu_ref(kTime, kChannels, g.data(), ld, want.data());
    expect(equal_bits(dout.read(want.size()), want, kTime, kChannels, ld), "gelu (the shared erf form) == host, bit for bit");
    double worst = 0;  // the approximation's own error against the exact erf the host reference uses
    for (size_t i = 0; i < g.size(); ++i)
      worst = std::max(worst, std::fabs(0.5 * static_cast<double>(g[i]) * (1.0 + std::erf(static_cast<double>(g[i]) / std::sqrt(2.0))) - want[i]));
    expect(worst < 2e-6, "gelu: within 2e-6 of the exact erf (max " + std::to_string(worst) + ", the shared form states 1.5e-7)");
    dout.poison();
    tts::codec_clamp(q, kTime, dg.ptr(), ld, dout.ptr());
    tts::codec_clamp_ref(kTime, g.data(), ld, want.data());
    expect(equal_bits(dout.read(want.size()), want, kTime, kChannels, ld), "clamp to [-1, 1] == host, bit for bit");
  }
  {  // SnakeBeta: the one op whose transcendental the shared math does not carry
    constexpr int kTime = 7, kChannels = 96;
    const int ld = tts::codec_pitch(kChannels);
    const std::vector<float> alpha = randoms(tts::codec_channel_block_floats(kChannels), rng, 3.f),
                              beta = randoms(tts::codec_channel_block_floats(kChannels), rng, 3.f),
                              x = randoms(static_cast<size_t>(kTime) * ld, rng, 5.f);
    const auto [ea, ib] =
        tts::codec_snake_params(std::span<const float>(alpha.data(), kChannels), std::span<const float>(beta.data(), kChannels));
    Dev dea(q, ea.size()), dib(q, ib.size()), dx(q, x.size()), dout(q, tts::codec_block_floats(kTime, kChannels));
    dea.write(ea);
    dib.write(ib);
    dx.write(x);
    tts::codec_snake(q, kTime, kChannels, dx.ptr(), dea.ptr(), dib.ptr(), ld, dout.ptr());
    const std::vector<float> once = dout.read(static_cast<size_t>(kTime) * ld);
    dout.poison();
    tts::codec_snake(q, kTime, kChannels, dx.ptr(), dea.ptr(), dib.ptr(), ld, dout.ptr());
    const std::vector<float> twice = dout.read(static_cast<size_t>(kTime) * ld);
    std::vector<float> want(static_cast<size_t>(kTime) * ld, 0.f);
    tts::codec_snake_ref(kTime, kChannels, x.data(), ea.data(), ib.data(), ld, want.data());
    const double gap = worst_gap(once, want, kTime, kChannels, ld);
    expect(gap < 1e-5, "snake: within 1e-5 of the host (the card's own sin, max gap " + std::to_string(gap) + ")");
    expect(once == twice, "snake: the same bits twice in a row");
  }
}

void test_quantizer_and_attention(sycl::queue &q) {
  std::mt19937 rng(13);
  {  // the codebook sums over part of a frame's codebooks
    constexpr int kTime = 6, kQuantizers = 4, kFirst = 1, kCount = 3, kDim = 256, kEntries = 8;
    const int book = kEntries * kDim, ld = tts::codec_pitch(kDim);
    const std::vector<float> books = randoms(static_cast<size_t>(kCount) * book, rng, 2.f);
    std::vector<int32_t> codes(static_cast<size_t>(kTime) * kQuantizers);
    for (int32_t &v : codes) v = static_cast<int32_t>(rng() % kEntries);
    Dev dbooks(q, books.size()), dcodes(q, codes.size()), dout(q, tts::codec_block_floats(kTime, kDim));
    dbooks.write(books);
    q.memcpy(dcodes.as<int32_t>(), codes.data(), codes.size() * sizeof(int32_t)).wait();
    tts::codec_codebooks(q, kTime, kQuantizers, kFirst, kCount, kDim, book, dcodes.as<int32_t>(), dbooks.ptr(), ld, dout.ptr());
    std::vector<float> want(static_cast<size_t>(kTime) * ld, 0.f);
    tts::codec_codebooks_ref(kTime, kQuantizers, kFirst, kCount, kDim, book, codes.data(), books.data(), ld, want.data());
    expect(equal_bits(dout.read(want.size()), want, kTime, kDim, ld), "codebook sums (3 of 4 books, 256 dims) == host, bit for bit");
  }
  {  // the rope, at a position offset (a chunk keeps its frames' own positions)
    constexpr int kTime = 5, kHeads = 4, kDim = 64, kPos0 = 7;
    const int ld = tts::codec_pitch(kHeads * kDim);
    const std::vector<float> table = tts::codec_rope_table(kPos0 + kTime + 1, kDim, 10000.0);
    std::vector<float> x = randoms(static_cast<size_t>(kTime) * ld, rng, 3.f);
    Dev dtab(q, table.size()), dx(q, x.size());
    dtab.write(table);
    dx.write(x);
    tts::codec_rope(q, kTime, kHeads, kDim, kPos0, dtab.ptr(), ld, dx.ptr(), dx.ptr());
    std::vector<float> want = x;
    tts::codec_rope_ref(kTime, kHeads, kDim, kPos0, table.data(), ld, x.data(), want.data());
    expect(dx.read(static_cast<size_t>(kTime) * ld) == want, "rope at position 7 == host, bit for bit");
  }
  {  // the windowed attention, with the window shorter than the run
    constexpr int kTime = 9, kHeads = 4, kDim = 64, kWindow = 4;
    const int ld_qkv = tts::codec_pitch(3 * kHeads * kDim), ld_out = tts::codec_pitch(kHeads * kDim);
    const std::vector<float> qkv = randoms(static_cast<size_t>(kTime) * ld_qkv, rng, 2.f);
    const float inv_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kDim)));
    Dev dqkv(q, qkv.size()), dout(q, tts::codec_block_floats(kTime, kHeads * kDim));
    dqkv.write(qkv);
    tts::codec_attn(q, kTime, kHeads, kDim, kWindow, inv_scale, ld_qkv, dqkv.ptr(), ld_out, dout.ptr());
    std::vector<float> want(static_cast<size_t>(kTime) * ld_out, 0.f);
    tts::codec_attn_ref(kTime, kHeads, kDim, kWindow, inv_scale, ld_qkv, qkv.data(), ld_out, want.data());
    expect(equal_bits(dout.read(want.size()), want, kTime, kHeads * kDim, ld_out),
           "windowed attention (window " + std::to_string(kWindow) + " of " + std::to_string(kTime) + " positions) == host, bit for bit");
  }
}

// ---- the runtime -------------------------------------------------------------------------------------------------------------

struct StageRow {
  std::string name;
  int channels = 0, time = 0;
  std::vector<float> values;  // channel-major
};

struct Golden {
  int frames = 0;
  std::vector<int32_t> codes;  // [frames][quantizers]
  struct Stage {
    std::string name;
    int channels = 0, time = 0;
    double rms = 0;
    size_t stride = 1;
    std::vector<double> values;  // the strided sample, in the golden's order
  };
  std::vector<Stage> stages;
};

bool load_golden(Golden &g, std::string &err) {
  std::ifstream f(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen3_tts_codec_golden.json");
  std::stringstream ss;
  ss << f.rdbuf();
  json::Value root;
  if (!json::parse(ss.str(), root, &err)) return false;
  g.frames = static_cast<int>(root.get("frames")->num);
  for (const json::Value &frame : root.get_array("codes")->arr)
    for (const json::Value &code : frame.arr) g.codes.push_back(static_cast<int32_t>(code.num));
  for (const json::Value &st : root.get_array("stages")->arr) {
    Golden::Stage s;
    s.name = *st.get_string("name");
    const json::Value &shape = *st.get_array("shape");
    s.channels = static_cast<int>(shape.arr[0].num);
    s.time = static_cast<int>(shape.arr[1].num);
    s.rms = st.get("rms")->num;
    s.stride = static_cast<size_t>(st.get("stride")->num);
    for (const json::Value &v : st.get_array("values")->arr) s.values.push_back(v.num);
    g.stages.push_back(std::move(s));
  }
  return true;
}

// The host gate's reading: every strided sample within this share of the stage's RMS (the reference's own float32
// decode sits 3.7e-5 under it against the double-sum host reference).
constexpr double kStageTolerance = 1e-4;

void check_stages(const Golden &gold, const std::vector<StageRow> &got, const char *what) {
  for (const Golden::Stage &want : gold.stages) {
    const auto it = std::find_if(got.begin(), got.end(), [&](const StageRow &r) { return r.name == want.name; });
    if (it == got.end()) {
      expect(false, std::string(what) + ": the card produced stage " + want.name);
      continue;
    }
    const bool shape_ok = it->channels == want.channels && it->time == want.time;
    double worst = 0;
    if (shape_ok)
      for (size_t i = 0, at = 0; i < want.values.size(); ++i, at += want.stride)
        if (at < it->values.size()) worst = std::max(worst, std::fabs(static_cast<double>(it->values[at]) - want.values[i]));
    char line[256];
    std::snprintf(line, sizeof line, "%s stage %-16s [%d x %d]: max |card - reference| %.3g = %.3g of its RMS %.4g", what, it->name.c_str(),
                  it->channels, it->time, worst, want.rms > 0 ? worst / want.rms : 0.0, want.rms);
    expect(shape_ok && worst <= kStageTolerance * std::max(want.rms, 1e-12), line);
  }
}

void print_bound(tts::CodecDecoder &codec, const tts::CodecDecoderConfig &c, const char *numerics);
void test_runtime_bf16(xenithium::Fabric &fab, const tts::Config &cfg, const Golden &gold, const std::vector<float> &gold_wav,
                       const std::vector<int32_t> &long_codes, const std::vector<float> &long_wav);

void test_runtime(xenithium::Fabric &fab, const std::string &dir, const Golden &gold) {
  const tts::Config cfg = tts::Config::parse(xenithium::model::ModelConfig::load(dir));
  const tts::CodecDecoderConfig &c = cfg.codec_decoder;
  const auto t0 = std::chrono::steady_clock::now();
  // chunk_frames above the longest decode the gate runs, so "one pass" is one pass; sub_chunk_frames above the
  // golden's 89 frames, so a stage report (which needs one sub-chunk) covers it.
  const tts::CodecOptions opt{.chunk_frames = 800, .sub_chunk_frames = 96, .threads = 8, .max_positions = 8000};
  tts::CodecDecoder codec(fab, fab.compute(0), cfg.codec_dir, c, opt);
  std::printf("codec decoder loaded in %.1f s (left context %d frames, deep context %d)\n", seconds_since(t0),
              tts::codec_left_context(c), tts::codec_deep_context(c));

  std::vector<StageRow> stages;
  const auto collect = [&](std::string_view name, int channels, int time, std::span<const float> values) {
    stages.push_back({std::string(name), channels, time, std::vector<float>(values.begin(), values.end())});
  };
  const std::vector<float> wav = codec.decode(gold.codes, gold.frames, gold.frames, gold.frames, collect);
  check_stages(gold, stages, "card");
  expect(wav.size() == static_cast<size_t>(gold.frames) * c.samples_per_frame,
         "card: " + std::to_string(gold.frames) + " frames give " + std::to_string(wav.size()) + " samples");

  // The same stages against the host reference on the same checkpoint (double sums): the card's fp32 drift, held to
  // the bound the host gate grants the reference's own float32 decode against the same host reference
  // (kStageTolerance of the stage's RMS) on the golden's samples, beside that decode's own gap there. The largest gap
  // over every value is printed too: in the convolutional blocks it is the largest of millions of values (wide fp32
  // sums, SnakeBeta's sin of large arguments) and runs 20-30x the sampled gap; the waveform check below bounds it in
  // the listener's unit.
  const tts::CodecDecoderRef ref(c, xenithium::model::Checkpoint::open(cfg.codec_dir));
  std::map<std::string, StageRow> ours;
  for (const StageRow &r : stages) ours[r.name] = r;
  int checked = 0;
  double worst_share = 0;
  std::string worst_name;
  const std::vector<float> host_wav = ref.decode(gold.codes, gold.frames, 8, [&](std::string_view name, int channels, int time,
                                                                                 std::span<const float> values) {
    const auto it = ours.find(std::string(name));
    const auto g = std::find_if(gold.stages.begin(), gold.stages.end(), [&](const Golden::Stage &s) { return s.name == name; });
    if (it == ours.end() || g == gold.stages.end() || static_cast<int>(it->second.values.size()) != channels * time || it->second.time != time)
      return;
    double card_gap = 0, gold_gap = 0, all_gap = 0;
    for (size_t i = 0, at = 0; i < g->values.size() && at < values.size(); ++i, at += g->stride) {
      card_gap = std::max(card_gap, std::fabs(static_cast<double>(it->second.values[at]) - values[at]));
      gold_gap = std::max(gold_gap, std::fabs(g->values[i] - values[at]));
    }
    for (size_t i = 0; i < values.size(); ++i) all_gap = std::max(all_gap, std::fabs(static_cast<double>(it->second.values[i]) - values[i]));
    const double rms = std::max(g->rms, 1e-12), share = card_gap / rms;
    std::printf("       card vs host stage %-16s on the golden's samples %.3g of its RMS (the reference's float32 decode %.3g); over every value %.3g\n",
                std::string(name).c_str(), share, gold_gap / rms, all_gap / rms);
    if (share > worst_share) {
      worst_share = share;
      worst_name = std::string(name);
    }
    ++checked;
  });
  expect(checked >= 14, "card vs host reference: " + std::to_string(checked) + " stages compared");
  expect(worst_share <= kStageTolerance, "card vs host reference: worst stage gap " + std::to_string(worst_share) + " of its RMS (" + worst_name +
                                             ") on the golden's samples, the reference's float32 decode's bound");
  // The waveform itself, in the unit the listener gets: one 16-bit step is 2 / 65,536.
  double wav_gap = 0;
  for (size_t i = 0; i < host_wav.size() && i < wav.size(); ++i)
    wav_gap = std::max(wav_gap, static_cast<double>(std::fabs(host_wav[i] - wav[i])));
  expect(host_wav.size() == wav.size() && wav_gap <= 2.0 / 65536.0,
         "card vs host reference: every sample within one 16-bit step (max " + std::to_string(wav_gap / (2.0 / 65536.0)) + " steps)");

  // The chunked decode equals the whole one bit for bit: the tails, not a tolerance, are what make them agree.
  const std::vector<float> stream = codec.decode(gold.codes, gold.frames, 25, 9);
  expect(stream == wav, "card: " + std::to_string(gold.frames) + " frames in passes of 25 and sub-chunks of 9 == one pass, bit for bit");
  const std::vector<float> mid = codec.decode(gold.codes, gold.frames, 47, 31);
  expect(mid == wav, "card: passes of 47 and sub-chunks of 31 == one pass, bit for bit");

  // An utterance longer than the whole chain's reach, decoded twice: once in one pass (every sample has its full
  // history) and once in short passes (each of which must get that history from the tails). This is the tight check
  // on every tail's length: one position short and the later passes' first samples come out different, however well
  // the ops agree with the reference.
  const int long_frames = tts::codec_left_context(c) + 120;
  std::mt19937 lrng(9);
  std::vector<int32_t> long_codes(static_cast<size_t>(long_frames) * c.quantizers);
  for (int32_t &v : long_codes) v = static_cast<int32_t>(lrng() % c.codebook_size);
  const std::vector<float> whole = codec.decode(long_codes, long_frames, long_frames);
  const std::vector<float> cut = codec.decode(long_codes, long_frames, 96, 40);
  expect(whole.size() == cut.size() && cut == whole,
         "card: " + std::to_string(long_frames) + " frames in passes of 96 == the same in one pass, bit for bit (the tails reach far enough)");
  const std::vector<float> short_cut = codec.decode(long_codes, long_frames, 96, 40);
  expect(short_cut == cut, "card: the same chunked decode twice in a row gives the same samples");

  // A stream: the frames arrive in growing runs (a server's 16, 32, 64, 64, ...) and each run is decoded from its own
  // frames' codes on the utterance's stream: the runs' samples put together are the whole decode's.
  const auto codes_of = [&](const std::vector<int32_t> &all, int from, int count) {
    return std::span<const int32_t>(all).subspan(static_cast<size_t>(from) * c.quantizers, static_cast<size_t>(count) * c.quantizers);
  };
  std::vector<float> streamed;
  {
    tts::CodecStream s = codec.open_stream();
    for (int run = kStreamFirstRun; s.frames() < long_frames; run = std::min(2 * run, kStreamLastRun)) {
      const int count = std::min(run, long_frames - s.frames());
      const std::vector<float> part = codec.decode_next(s, codes_of(long_codes, s.frames(), count), count);
      streamed.insert(streamed.end(), part.begin(), part.end());
    }
  }
  expect(streamed == whole, "card: " + std::to_string(long_frames) + " frames streamed in runs of " + std::to_string(kStreamFirstRun) + " doubling to " +
                                std::to_string(kStreamLastRun) + ", each run on the stream's tails == the whole decode, bit for bit");

  // Two utterances streamed at once, their runs interleaved (a server's decoder thread over two requests), each in
  // runs of a different length: each one's samples are its own whole decode's, so no tail leaks into the other.
  {
    const int other_frames = 150;
    std::vector<int32_t> other_codes(static_cast<size_t>(other_frames) * c.quantizers);
    for (int32_t &v : other_codes) v = static_cast<int32_t>(lrng() % c.codebook_size);
    const std::vector<float> other_whole = codec.decode(other_codes, other_frames, other_frames);
    tts::CodecStream a = codec.open_stream(), b = codec.open_stream();
    std::vector<float> got_a, got_b;
    constexpr int kRunA = 24, kRunB = 17;
    while (a.frames() < long_frames || b.frames() < other_frames) {
      if (a.frames() < long_frames) {
        const int count = std::min(kRunA, long_frames - a.frames());
        const std::vector<float> part = codec.decode_next(a, codes_of(long_codes, a.frames(), count), count);
        got_a.insert(got_a.end(), part.begin(), part.end());
      }
      if (b.frames() < other_frames) {
        const int count = std::min(kRunB, other_frames - b.frames());
        const std::vector<float> part = codec.decode_next(b, codes_of(other_codes, b.frames(), count), count);
        got_b.insert(got_b.end(), part.begin(), part.end());
      }
    }
    expect(got_a == whole && got_b == other_whole, "card: two utterances (" + std::to_string(long_frames) + " and " + std::to_string(other_frames) +
                                                       " frames) streamed in interleaved runs of " + std::to_string(kRunA) + " and " +
                                                       std::to_string(kRunB) + " == each one's whole decode, bit for bit");
  }
  std::printf("card: samples hash %016llx (the golden's %d frames), %016llx (%d random frames); %.2f MiB of tails a stream\n",
              static_cast<unsigned long long>(samples_hash(wav)), gold.frames, static_cast<unsigned long long>(samples_hash(whole)), long_frames,
              static_cast<double>(codec.stream_state_bytes()) / (1 << 20));
  print_bound(codec, c, "fp32");
  test_runtime_bf16(fab, cfg, gold, wav, long_codes, whole);
}

// The bound, three ways: one pass (the pure per-frame cost), passes of 300, and streams in runs of fixed lengths and
// in the server's growing runs (each run pays its launches and tail copies). The FLOPs are the ops' own walk.
void print_bound(tts::CodecDecoder &codec, const tts::CodecDecoderConfig &c, const char *numerics) {
  const auto codes_of = [&](const std::vector<int32_t> &all, int from, int count) {
    return std::span<const int32_t>(all).subspan(static_cast<size_t>(from) * c.quantizers, static_cast<size_t>(count) * c.quantizers);
  };
  std::mt19937 rng(4);
  constexpr int kFrames = 400;
  std::vector<int32_t> codes(static_cast<size_t>(kFrames) * c.quantizers);
  for (int32_t &v : codes) v = static_cast<int32_t>(rng() % c.codebook_size);
  constexpr int kWarmFrames = 8;  // one short decode first: the launches are then warm
  const std::vector<float> warm =
      codec.decode(std::span<const int32_t>(codes).first(static_cast<size_t>(kWarmFrames) * c.quantizers), kWarmFrames, kWarmFrames, kWarmFrames);
  expect(warm.size() == static_cast<size_t>(kWarmFrames) * c.samples_per_frame, "bound: the warm-up decode of " + std::to_string(kWarmFrames) + " frames");
  const double flops = codec_flops_per_frame(c);
  for (const int chunk : {kFrames, 300}) {
    const auto t1 = std::chrono::steady_clock::now();
    const std::vector<float> timed = codec.decode(codes, kFrames, chunk, 0);
    const double ms = seconds_since(t1) * 1e3;
    const double audio_s = static_cast<double>(kFrames) * c.samples_per_frame / c.sample_rate;
    std::printf("codec bound (%s), %d frames in passes of %d: %.2f ms per frame, %.1f ms per audio second (%.1fx real time), %.2f GFLOP a "
                "frame -> %.2f TFLOP/s\n",
                numerics, kFrames, chunk, ms / kFrames, ms / audio_s, audio_s * 1e3 / ms, flops * 1e-9, flops / (ms / kFrames * 1e-3) / 1e12);
    expect(timed.size() == static_cast<size_t>(kFrames) * c.samples_per_frame, "bound: " + std::to_string(kFrames) + " frames decoded in passes of " + std::to_string(chunk));
  }
  constexpr int kGrowingRuns = 0;  // the server's runs: kStreamFirstRun doubling to kStreamLastRun
  for (const int fixed : {16, 32, 64, 128, kGrowingRuns}) {
    const auto t1 = std::chrono::steady_clock::now();
    double longest_run_ms = 0;
    size_t samples = 0;
    tts::CodecStream s = codec.open_stream();
    for (int run = fixed ? fixed : kStreamFirstRun; s.frames() < kFrames; run = fixed ? fixed : std::min(2 * run, kStreamLastRun)) {
      const int count = std::min(run, kFrames - s.frames());
      const auto r0 = std::chrono::steady_clock::now();
      samples += codec.decode_next(s, codes_of(codes, s.frames(), count), count).size();
      longest_run_ms = std::max(longest_run_ms, seconds_since(r0) * 1e3);
    }
    const double ms = seconds_since(t1) * 1e3;
    const std::string runs =
        fixed ? std::to_string(fixed) : std::to_string(kStreamFirstRun) + " doubling to " + std::to_string(kStreamLastRun);
    std::printf("codec streamed (%s), %d frames in runs of %s: %.2f ms per frame, longest run %.1f ms\n", numerics, kFrames, runs.c_str(),
                ms / kFrames, longest_run_ms);
    expect(samples == static_cast<size_t>(kFrames) * c.samples_per_frame, "bound: " + std::to_string(kFrames) + " frames streamed in runs of " + runs);
  }
}

// Signal to noise of `got` against `want`, in dB (the waveform's energy over the gap's).
[[nodiscard]] double snr_db(const std::vector<float> &want, const std::vector<float> &got) {
  double signal = 0, noise = 0;
  for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
    signal += static_cast<double>(want[i]) * want[i];
    noise += (static_cast<double>(want[i]) - got[i]) * (static_cast<double>(want[i]) - got[i]);
  }
  return 10.0 * std::log10(signal / std::max(noise, 1e-30));
}

// The bf16 convolutional blocks (CodecOptions::conv): the same codes against the fp32 decode, bounded by signal to noise
// (a numerics change, so the speech recognition round trip of served speech is its listening gate; this one catches a
// broken kernel or layout, which gives noise near 0 dB). Chunked and streamed decodes equal the whole one bit for bit,
// as in fp32: the bf16 op's rows are independent of their tile.
constexpr double kBf16MinSnrDb = 30.0;

void test_runtime_bf16(xenithium::Fabric &fab, const tts::Config &cfg, const Golden &gold, const std::vector<float> &gold_wav,
                       const std::vector<int32_t> &long_codes, const std::vector<float> &long_wav) {
  const tts::CodecDecoderConfig &c = cfg.codec_decoder;
  const tts::CodecOptions opt{.chunk_frames = 800, .sub_chunk_frames = 96, .threads = 8, .max_positions = 8000, .conv = tts::CodecConvNumerics::bf16};
  tts::CodecDecoder codec(fab, fab.compute(0), cfg.codec_dir, c, opt);
  const int long_frames = static_cast<int>(long_codes.size() / c.quantizers);
  const std::vector<float> wav = codec.decode(gold.codes, gold.frames, gold.frames, gold.frames);
  const std::vector<float> whole = codec.decode(long_codes, long_frames, long_frames);
  double gap = 0;
  for (size_t i = 0; i < wav.size() && i < gold_wav.size(); ++i) gap = std::max(gap, static_cast<double>(std::fabs(wav[i] - gold_wav[i])));
  const double gold_snr = snr_db(gold_wav, wav), long_snr = snr_db(long_wav, whole);
  std::printf("       bf16 vs fp32: the golden's %d frames %.1f dB (largest gap %.0f 16-bit steps), %d random frames %.1f dB\n", gold.frames,
              gold_snr, gap / (2.0 / 65536.0), long_frames, long_snr);
  expect(wav.size() == gold_wav.size() && gold_snr >= kBf16MinSnrDb && long_snr >= kBf16MinSnrDb,
         "bf16: the golden's and the random frames' waveforms within " + std::to_string(static_cast<int>(kBf16MinSnrDb)) +
             " dB of the fp32 decode's (" + std::to_string(gold_snr) + ", " + std::to_string(long_snr) + ")");
  const std::vector<float> cut = codec.decode(long_codes, long_frames, 96, 40);
  std::vector<float> streamed;
  {
    tts::CodecStream s = codec.open_stream();
    for (int run = kStreamFirstRun; s.frames() < long_frames; run = std::min(2 * run, kStreamLastRun)) {
      const int count = std::min(run, long_frames - s.frames());
      const auto part = codec.decode_next(
          s, std::span<const int32_t>(long_codes).subspan(static_cast<size_t>(s.frames()) * c.quantizers, static_cast<size_t>(count) * c.quantizers),
          count);
      streamed.insert(streamed.end(), part.begin(), part.end());
    }
  }
  expect(cut == whole && streamed == whole, "bf16: " + std::to_string(long_frames) +
                                                " frames in passes of 96 and streamed in the server's runs == the whole decode, bit for bit");
  std::printf("bf16: samples hash %016llx (the golden's %d frames), %016llx (%d random frames)\n", static_cast<unsigned long long>(samples_hash(wav)),
              gold.frames, static_cast<unsigned long long>(samples_hash(whole)), long_frames);
  print_bound(codec, c, "bf16");
}

}  // namespace

int main() {
  const char *env = std::getenv("XEN_TEST_MODEL_QWEN3_TTS");
  const char *home = std::getenv("HOME");
  const std::string dir = env ? env : std::string(home ? home : "") + "/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign";
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric fab(loader, std::vector<size_t>{0});
    test_conv(fab.compute(0));
    test_conv_bf16(fab.compute(0));
    time_conv_bf16(fab.compute(0));
    test_elementwise(fab.compute(0));
    test_quantizer_and_attention(fab.compute(0));
    if (!fs::exists(dir + "/config.json")) {
      std::printf("[SKIP] qwen3_tts codec on the card: %s not present\n", dir.c_str());
      std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
      return g_fail ? 1 : 0;
    }
    Golden gold;
    std::string err;
    if (!load_golden(gold, err)) {
      std::printf("[FAIL] golden: %s\n", err.c_str());
      return 1;
    }
    test_runtime(fab, dir, gold);
  } catch (const std::exception &e) {
    std::printf("[FAIL] uncaught: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
