// Xenithium · the Qwen3-TTS codec decoder on the card (semantics in codec.hpp). Every stage is an op of
// codec_ops.hpp; the weights are the checkpoint's F32, read through the host reference and repacked once at load.
#include "xenithium/arch/qwen3_tts/codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "xenithium/arch/qwen3_tts/codec_conv_bf16.hpp"
#include "xenithium/arch/qwen3_tts/codec_ops.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

constexpr double kConvNextNormEps = 1e-6;  // the ConvNeXt block's LayerNorm (the reference's own constant)

// A per-channel table (a bias, a norm's weight, a layer scale) as the ops read it: a pitch-wide row and the tail.
[[nodiscard]] std::vector<float> channel_table(std::span<const float> values) {
  std::vector<float> t(codec_channel_block_floats(static_cast<int>(values.size())), 0.f);
  std::copy(values.begin(), values.end(), t.begin());
  return t;
}

// The product of a range of ints (the decoder's rates: positions per frame at each stage).
[[nodiscard]] int product(std::span<const int> v) {
  int p = 1;
  for (int x : v) p *= x;
  return p;
}

}  // namespace

struct CodecDecoder::Impl {
  Fabric &fab;
  sycl::queue &q;
  CodecDecoderConfig c;
  CodecOptions opt;
  std::unique_ptr<CodecDecoderRef> host;  // one reading of the checkpoint: its tensors and its codebooks

  // The weights, in the ops' layouts: conv taps outermost with the output channel inner, biases and per-channel
  // tables a pitch-wide row. Every one is the checkpoint's fp32 value, possibly rescaled (gamma) before the upload.
  struct TrLayer {
    const float *in_norm, *post_norm, *q, *k, *v, *o, *scale_attn, *gate, *up, *down, *scale_mlp;
  };
  struct UpStage {  // the transposed conv (kernel = stride = the ratio), then the ConvNeXt block
    const float *conv_t, *conv_t_bias, *dw, *dw_bias, *norm_w, *norm_b, *pw1, *pw1_bias, *pw2, *pw2_bias;
  };
  struct Snake {  // e^alpha and 1 / (e^beta + 1e-9), one element per channel
    const float *exp_alpha, *inv_exp_beta;
  };
  // A convolutional block's conv weight: one of the two layouts, by CodecOptions::conv.
  struct DeepConv {
    const float *fp32 = nullptr;     // codec_repack_conv's layout
    const uint16_t *bf16 = nullptr;  // codec_repack_conv_bf16's layout
  };
  struct Unit {
    Snake act1, act2;
    DeepConv conv1, conv2;
    const float *conv1_bias, *conv2_bias;
  };
  struct Block {
    Snake snake;  // before the transposed conv, on the block's input channels
    DeepConv conv_t;
    const float *conv_t_bias;
    Unit units[kResidualDilations.size()];
  };
  const float *book_first = nullptr, *book_rest = nullptr;  // the codebook groups' entries, one after another
  const float *proj_first = nullptr, *proj_rest = nullptr, *pre_conv = nullptr, *pre_conv_bias = nullptr;
  const float *tr_in = nullptr, *tr_in_bias = nullptr, *tr_out = nullptr, *tr_out_bias = nullptr, *tr_norm = nullptr;
  std::vector<TrLayer> tr_layers;
  std::vector<UpStage> ups;
  std::vector<Block> blocks;
  DeepConv dec0;
  const float *dec0_bias = nullptr;
  Snake final_snake;
  const float *last_conv = nullptr, *last_conv_bias = nullptr;
  float *rope = nullptr;  // [positions][2][head_dim / 2]

  // The decode's geometry: the latent-rate positions per frame after each upsampling stage, and the convolutional
  // stages' (rate, channels) - decoder.0, one entry per block.
  std::vector<int> up_rates;
  std::vector<int> deep_rates, deep_channels;

  // A tail: the last input positions of one op that reads earlier positions, kept in a stream's state block between
  // passes and sub-chunks. Rows are whole input rows (the block's own stride), so a tail moves with one copy each way;
  // the newest row is the tail's last, and a stream younger than the tail fills only its end.
  struct Tail {
    size_t offset = 0;  // floats into the state block
    int rows = 0;       // input positions the op reads back: (taps - 1) x dilation, or the window - 1
    int ld = 0;         // the input block's row stride
    int rate = 1;       // the input's positions per frame
  };
  size_t state_floats = 0;
  Tail pre_conv_tail;
  std::vector<Tail> attn_tails;  // per transformer layer: whole q | k | v rows (the window's keys and values)
  std::vector<Tail> dw_tails;    // per upsampling stage: the ConvNeXt depthwise conv's input
  Tail dec0_tail;
  std::vector<Tail> conv_t_tails;                                       // per block: its transposed conv's input
  std::vector<std::array<Tail, kResidualDilations.size()>> unit_tails;  // per block and unit: the dilated conv's input
  Tail last_tail;
  // Rows in front of a pass's new positions in every block of a rate: room for the longest tail read at that rate,
  // and for the positions an op run over a tail writes in front of its new outputs (read by nothing).
  int lat_front = 0, up_front = 0, deep_front = 0, wav_front = 0;
  std::vector<float *> free_states;  // stream states given back, reused before a new one is allocated

  // Buffers. Latent-rate blocks hold a pass's frames; a convolutional stage holds a sub-chunk's frames. Three per
  // stage: [0] the residual carrier, [1] and [2] the scratches its units alternate on.
  int32_t *b_codes = nullptr;
  float *b_q0 = nullptr, *b_q1 = nullptr, *b_cb = nullptr, *b_lat = nullptr;
  float *b_h = nullptr, *b_norm = nullptr, *b_qkv = nullptr, *b_att = nullptr, *b_br = nullptr;
  float *b_gate = nullptr, *b_up = nullptr, *b_act = nullptr;
  std::vector<std::array<float *, 3>> up_blocks;
  std::vector<float *> up_wide;
  std::vector<std::array<float *, 3>> deep_blocks;
  float *b_wav = nullptr;
  std::vector<std::tuple<std::string, int, int, std::vector<float>>> stage_log;  // the gate's stage report

  Impl(Fabric &f, sycl::queue &queue, const std::string &dir, const CodecDecoderConfig &cfg, const CodecOptions &o)
      : fab(f), q(queue), c(cfg), opt(o) {
    if (fab.size() != 1) throw std::invalid_argument("codec decoder: one card (" + std::to_string(fab.size()) + " given)");
    if (opt.chunk_frames < 1 || opt.sub_chunk_frames < 1 || opt.max_positions < 1)
      throw std::invalid_argument("codec decoder: a chunk of " + std::to_string(opt.chunk_frames) + ", a sub-chunk of " +
                                  std::to_string(opt.sub_chunk_frames) + " and a rope table of " + std::to_string(opt.max_positions) +
                                  " frames: each must be at least 1");
    if (c.samples_per_frame != product(c.upsampling_ratios) * product(c.upsample_rates))
      throw std::invalid_argument("codec decoder: " + std::to_string(c.samples_per_frame) + " samples a frame is not the product of the rates");
    geometry();
    plan_tails();
    host = std::make_unique<CodecDecoderRef>(c, model::Checkpoint::open(dir));
    load_weights();
    allocate();
  }

  void geometry() {
    up_rates.clear();
    for (size_t s = 0; s < c.upsampling_ratios.size(); ++s)
      up_rates.push_back(product({c.upsampling_ratios.data(), s + 1}));  // latent positions per frame after stage s
    deep_rates.clear();
    deep_channels.clear();
    deep_rates.push_back(up_rates.empty() ? 1 : up_rates.back());
    deep_channels.push_back(c.decoder_dim);  // decoder.0
    for (size_t b = 0; b < c.upsample_rates.size(); ++b) {
      deep_rates.push_back(deep_rates.back() * c.upsample_rates[b]);
      deep_channels.push_back(c.block_out(static_cast<int>(b)));
    }
  }

  // ---- the stream state ---------------------------------------------------------------------------------------------
  [[nodiscard]] Tail add_tail(int rows, int channels, int rate) {
    const Tail t{.offset = state_floats, .rows = rows, .ld = codec_pitch(channels), .rate = rate};
    state_floats += static_cast<size_t>(rows) * t.ld;
    return t;
  }

  // Every op that reads earlier positions gets a tail as long as its reach, and every rate's blocks get room in front
  // of the new positions for the tails read there and for what an op run over a tail writes ahead of its outputs.
  void plan_tails() {
    const int qkv = c.heads * c.head_dim;
    pre_conv_tail = add_tail(kPreConvKernel - 1, c.codebook_dim, 1);
    attn_tails.clear();
    for (int l = 0; l < c.layers; ++l) attn_tails.push_back(add_tail(c.sliding_window - 1, 3 * qkv, 1));
    // pre_conv writes its outputs over its tail too, into b_lat's front
    lat_front = std::max(pre_conv_tail.rows, c.sliding_window - 1);

    dw_tails.clear();
    for (const int rate : up_rates) dw_tails.push_back(add_tail(kConvNextKernel - 1, c.latent_dim, rate));
    dec0_tail = add_tail(kWaveConvKernel - 1, c.latent_dim, deep_rates.front());  // reads the last stage's block
    up_front = std::max(kConvNextKernel - 1, dec0_tail.rows);

    deep_front = dec0_tail.rows;  // decoder.0 writes over its tail into stage 0
    conv_t_tails.clear();
    unit_tails.clear();
    for (size_t b = 0; b < c.upsample_rates.size(); ++b) {
      const int stride = c.upsample_rates[b];
      const Tail t = add_tail(taps_of(kBlockKernelPerStride * stride, stride) - 1, deep_channels[b], deep_rates[b]);
      conv_t_tails.push_back(t);
      deep_front = std::max({deep_front, t.rows, t.rows * stride});  // its input's tail; its outputs over that tail
      std::array<Tail, kResidualDilations.size()> units{};
      for (size_t u = 0; u < kResidualDilations.size(); ++u) {
        units[u] = add_tail((kWaveConvKernel - 1) * kResidualDilations[u], deep_channels[b + 1], deep_rates[b + 1]);
        deep_front = std::max(deep_front, units[u].rows);
      }
      unit_tails.push_back(units);
    }
    last_tail = add_tail(kWaveConvKernel - 1, deep_channels.back(), deep_rates.back());
    deep_front = std::max(deep_front, last_tail.rows);
    wav_front = last_tail.rows;  // the last conv writes over its tail into the waveform's front
  }

  [[nodiscard]] float *take_state() {
    if (free_states.empty()) return alloc<float>(state_floats);
    float *s = free_states.back();
    free_states.pop_back();
    return s;
  }

  // Puts the stream's tail of an op in front of the op's new input rows and returns how many rows it put: the whole
  // tail, or the rows the frames before this run hold when there are fewer.
  [[nodiscard]] int restore_tail(float *state, const Tail &t, float *new_rows, int frames_before) {
    const int h = static_cast<int>(std::min<int64_t>(t.rows, static_cast<int64_t>(frames_before) * t.rate));
    if (h > 0)
      q.memcpy(new_rows - static_cast<size_t>(h) * t.ld, state + t.offset + static_cast<size_t>(t.rows - h) * t.ld,
               static_cast<size_t>(h) * t.ld * sizeof(float));
    return h;
  }
  // Keeps the last rows of [the tail put in front + the new rows] as the op's tail for the stream's next run.
  void keep_tail(float *state, const Tail &t, const float *new_rows, int restored, int new_count) {
    const int m = std::min(t.rows, restored + new_count);
    if (m > 0)
      q.memcpy(state + t.offset + static_cast<size_t>(t.rows - m) * t.ld, new_rows + static_cast<ptrdiff_t>(new_count - m) * t.ld,
               static_cast<size_t>(m) * t.ld * sizeof(float));
  }
  // Runs `op(h)` over an op's input with its tail of h rows in front of the `new_count` new rows (the op starts h rows
  // before new_rows and writes h positions of no use in front of its new outputs), then keeps the next tail.
  template <class Op>
  void with_tail(float *state, const Tail &t, float *new_rows, int frames_before, int new_count, Op &&op) {
    const int h = restore_tail(state, t, new_rows, frames_before);
    op(h);
    keep_tail(state, t, new_rows, h, new_count);
  }

  // ---- the weights -----------------------------------------------------------------------------------------------------
  template <class T>
  [[nodiscard]] T *alloc(size_t count) {
    return static_cast<T *>(fab.alloc(0, std::max<size_t>(count, 16) * sizeof(T)));
  }
  template <class T>
  [[nodiscard]] T *upload(std::vector<T> &&v) {
    T *p = alloc<T>(v.size());
    q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
    return p;
  }
  [[nodiscard]] std::span<const float> tensor(const std::string &name) const { return host->weight(name); }

  [[nodiscard]] float *conv_weight(const std::string &name, int in_ch, int out_ch, int kernel, bool transposed) {
    return upload(codec_repack_conv(tensor(name), in_ch, out_ch, kernel, transposed));
  }
  // A convolutional block's conv, in the layout CodecOptions::conv runs (only that one is kept on the card).
  [[nodiscard]] DeepConv deep_conv_weight(const std::string &name, int in_ch, int out_ch, int kernel, bool transposed) {
    if (opt.conv == CodecConvNumerics::bf16) return DeepConv{.bf16 = upload(codec_repack_conv_bf16(tensor(name), in_ch, out_ch, kernel, transposed))};
    return DeepConv{.fp32 = conv_weight(name, in_ch, out_ch, kernel, transposed)};
  }
  // A convolutional block's conv over shape `s`, in its weight's form.
  void deep_conv(const CodecConv &s, const DeepConv &w, const float *bias, const float *in, float *out) {
    if (w.bf16)
      codec_conv_bf16(q, s, w.bf16, bias, in, out);
    else
      codec_conv(q, s, w.fp32, bias, in, out);
  }
  [[nodiscard]] float *table(const std::string &name) { return upload(channel_table(tensor(name))); }
  // SnakeBeta's two per-channel constants, in the ops' pitch-wide form.
  [[nodiscard]] Snake snake_params(std::span<const float> alpha, std::span<const float> beta) {
    auto [a, i] = codec_snake_params(alpha, beta);
    return Snake{.exp_alpha = upload(std::move(a)), .inv_exp_beta = upload(std::move(i))};
  }
  // The group's codebook entries one after another (the reference has them per quantizer, in code order).
  [[nodiscard]] std::vector<float> books(int first, int count) const {
    const size_t stride = static_cast<size_t>(c.codebook_size) * c.vq_dim();
    std::vector<float> out(static_cast<size_t>(count) * stride);
    for (int g = 0; g < count; ++g) {
      const std::vector<float> &e = host->codebooks()[static_cast<size_t>(first + g)];
      std::copy_n(e.begin(), static_cast<std::vector<float>::difference_type>(stride),
                  out.begin() + static_cast<std::vector<float>::difference_type>(g * stride));
    }
    return out;
  }

  void load_weights() {
    const std::string tr = "decoder.pre_transformer.";
    book_first = upload(books(0, c.semantic_quantizers));
    book_rest = upload(books(c.semantic_quantizers, c.quantizers - c.semantic_quantizers));
    proj_first = conv_weight("decoder.quantizer.rvq_first.output_proj.weight", c.vq_dim(), c.codebook_dim, 1, false);
    proj_rest = conv_weight("decoder.quantizer.rvq_rest.output_proj.weight", c.vq_dim(), c.codebook_dim, 1, false);
    pre_conv = conv_weight("decoder.pre_conv.conv.weight", c.codebook_dim, c.latent_dim, kPreConvKernel, false);
    pre_conv_bias = table("decoder.pre_conv.conv.bias");
    tr_in = conv_weight(tr + "input_proj.weight", c.latent_dim, c.hidden, 1, false);
    tr_in_bias = table(tr + "input_proj.bias");
    tr_out = conv_weight(tr + "output_proj.weight", c.hidden, c.latent_dim, 1, false);
    tr_out_bias = table(tr + "output_proj.bias");
    tr_norm = table(tr + "norm.weight");
    const int qkv = c.heads * c.head_dim;
    for (int l = 0; l < c.layers; ++l) {
      const std::string L = tr + "layers." + std::to_string(l) + ".";
      tr_layers.push_back({.in_norm = table(L + "input_layernorm.weight"),
                           .post_norm = table(L + "post_attention_layernorm.weight"),
                           .q = conv_weight(L + "self_attn.q_proj.weight", c.hidden, qkv, 1, false),
                           .k = conv_weight(L + "self_attn.k_proj.weight", c.hidden, qkv, 1, false),
                           .v = conv_weight(L + "self_attn.v_proj.weight", c.hidden, qkv, 1, false),
                           .o = conv_weight(L + "self_attn.o_proj.weight", qkv, c.hidden, 1, false),
                           .scale_attn = table(L + "self_attn_layer_scale.scale"),
                           .gate = conv_weight(L + "mlp.gate_proj.weight", c.hidden, c.inter, 1, false),
                           .up = conv_weight(L + "mlp.up_proj.weight", c.hidden, c.inter, 1, false),
                           .down = conv_weight(L + "mlp.down_proj.weight", c.inter, c.hidden, 1, false),
                           .scale_mlp = table(L + "mlp_layer_scale.scale")});
    }
    const int lat = c.latent_dim, expanded = kConvNextExpand * lat;
    for (size_t s = 0; s < c.upsampling_ratios.size(); ++s) {
      const std::string U = "decoder.upsample." + std::to_string(s) + ".";
      const int ratio = c.upsampling_ratios[s];
      // The ConvNeXt block scales its branch by gamma afterwards; folding gamma into the branch's last pointwise
      // conv's rows and bias is the same fp32 product per channel, applied once, so the branch is unchanged.
      const std::span<const float> gamma = tensor(U + "1.gamma");
      auto pw2 = codec_repack_conv(tensor(U + "1.pwconv2.weight"), expanded, lat, 1, false);
      const int pitch = codec_pitch(lat);
      std::vector<float> pw2_bias(static_cast<size_t>(lat));
      for (int o = 0; o < lat; ++o) {
        pw2_bias[static_cast<size_t>(o)] = tensor(U + "1.pwconv2.bias")[o] * gamma[o];
        for (int i = 0; i < expanded; ++i) pw2[static_cast<size_t>(i) * pitch + o] *= gamma[o];
      }
      ups.push_back({.conv_t = conv_weight(U + "0.conv.weight", lat, lat, ratio, true),
                     .conv_t_bias = table(U + "0.conv.bias"),
                     .dw = upload(codec_repack_depthwise(tensor(U + "1.dwconv.conv.weight"), lat, kConvNextKernel)),
                     .dw_bias = table(U + "1.dwconv.conv.bias"),
                     .norm_w = table(U + "1.norm.weight"),
                     .norm_b = table(U + "1.norm.bias"),
                     .pw1 = conv_weight(U + "1.pwconv1.weight", lat, expanded, 1, false),
                     .pw1_bias = table(U + "1.pwconv1.bias"),
                     .pw2 = upload(std::move(pw2)),
                     .pw2_bias = upload(channel_table(pw2_bias))});
    }
    dec0 = deep_conv_weight("decoder.decoder.0.conv.weight", c.latent_dim, c.decoder_dim, kWaveConvKernel, false);
    dec0_bias = table("decoder.decoder.0.conv.bias");
    for (size_t b = 0; b < c.upsample_rates.size(); ++b) {
      const std::string B = "decoder.decoder." + std::to_string(b + 1) + ".block.";
      const int in_ch = c.decoder_dim >> b, out_ch = c.block_out(static_cast<int>(b)), stride = c.upsample_rates[b];
      Block blk;
      blk.snake = snake_params(tensor(B + "0.alpha"), tensor(B + "0.beta"));
      blk.conv_t = deep_conv_weight(B + "1.conv.weight", in_ch, out_ch, kBlockKernelPerStride * stride, true);
      blk.conv_t_bias = table(B + "1.conv.bias");
      for (size_t u = 0; u < kResidualDilations.size(); ++u) {
        const std::string R = B + std::to_string(u + 2) + ".";
        blk.units[u] = Unit{.act1 = snake_params(tensor(R + "act1.alpha"), tensor(R + "act1.beta")),
                            .act2 = snake_params(tensor(R + "act2.alpha"), tensor(R + "act2.beta")),
                            .conv1 = deep_conv_weight(R + "conv1.conv.weight", out_ch, out_ch, kWaveConvKernel, false),
                            .conv2 = deep_conv_weight(R + "conv2.conv.weight", out_ch, out_ch, 1, false),
                            .conv1_bias = table(R + "conv1.conv.bias"),
                            .conv2_bias = table(R + "conv2.conv.bias")};
      }
      blocks.push_back(blk);
    }
    const std::string S = "decoder.decoder." + std::to_string(c.upsample_rates.size() + 1) + ".";
    final_snake = snake_params(tensor(S + "alpha"), tensor(S + "beta"));
    const std::string O = "decoder.decoder." + std::to_string(c.upsample_rates.size() + 2) + ".";
    last_conv = conv_weight(O + "conv.weight", deep_channels.back(), 1, kWaveConvKernel, false);
    last_conv_bias = table(O + "conv.bias");
    rope = upload(codec_rope_table(opt.max_positions, c.head_dim, c.rope_theta));
  }

  // ---- the buffers -----------------------------------------------------------------------------------------------------
  void allocate() {
    const int latent = lat_front + opt.chunk_frames;  // a pass's frames and the front
    auto hold = [&](float *&p, int time, int channels) { p = alloc<float>(codec_block_floats(time, channels)); };
    hold(b_q0, latent, c.vq_dim());
    hold(b_q1, latent, c.vq_dim());
    hold(b_cb, latent, c.codebook_dim);
    hold(b_lat, latent, c.latent_dim);
    hold(b_h, latent, c.hidden);
    hold(b_norm, latent, c.hidden);
    hold(b_qkv, latent, 3 * c.heads * c.head_dim);
    hold(b_att, latent, c.heads * c.head_dim);
    const int wide = std::max({c.hidden, c.heads * c.head_dim, c.inter, c.latent_dim, c.codebook_dim});
    hold(b_br, latent, wide);
    hold(b_gate, latent, c.inter);
    hold(b_up, latent, c.inter);
    hold(b_act, latent, c.inter);
    b_codes = alloc<int32_t>(static_cast<size_t>(opt.chunk_frames) * c.quantizers + 16);
    up_blocks.assign(c.upsampling_ratios.size(), {});
    up_wide.assign(c.upsampling_ratios.size(), nullptr);
    for (size_t s = 0; s < up_rates.size(); ++s) {
      const int time = up_front + opt.chunk_frames * up_rates[s];
      for (float *&p : up_blocks[s]) hold(p, time, c.latent_dim);
      hold(up_wide[s], time, kConvNextExpand * c.latent_dim);
    }
    deep_blocks.assign(deep_rates.size(), {});
    for (size_t st = 0; st < deep_rates.size(); ++st)
      for (float *&p : deep_blocks[st]) hold(p, deep_front + opt.sub_chunk_frames * deep_rates[st], deep_channels[st]);
    hold(b_wav, wav_front + opt.sub_chunk_frames * c.samples_per_frame, 1);
  }

  // A block's first new row: past the front of its rate, in the block's row stride for `channels`.
  [[nodiscard]] float *lat_rows(float *block, int channels) const { return block + static_cast<size_t>(lat_front) * codec_pitch(channels); }
  [[nodiscard]] float *up_rows(float *block, int channels) const { return block + static_cast<size_t>(up_front) * codec_pitch(channels); }
  [[nodiscard]] float *deep_rows(float *block, int channels) const { return block + static_cast<size_t>(deep_front) * codec_pitch(channels); }
  [[nodiscard]] static float *rows_back(float *p, int rows, int ld) { return p - static_cast<ptrdiff_t>(rows) * ld; }

  // ---- the passes --------------------------------------------------------------------------------------------------------
  // A conv over a window of `time` output positions (codec_ops.hpp's shape, filled for one stage). A stage whose
  // output is one column block of a wider row passes that row's stride; 0 means the block's own pitch.
  [[nodiscard]] CodecConv shape(int time, int in_ch, int out_ch, int phases = 1, int taps = 1, int tap_step = 1, int dilation = 1,
                                int ld_in = 0, int ld_out = 0, bool taps_oldest_first = true) const {
    return CodecConv{.time = time,
                     .out_channels = out_ch,
                     .in_channels = in_ch,
                     .phases = phases,
                     .taps = taps,
                     .tap_step = tap_step,
                     .dilation = dilation,
                     .taps_oldest_first = taps_oldest_first,
                     .ld_in = ld_in ? ld_in : codec_pitch(in_ch),
                     .ld_out = ld_out ? ld_out : codec_pitch(out_ch)};
  }
  // The taps a transposed conv of this kernel and stride reads per output phase (codec_ops.hpp's law).
  [[nodiscard]] static int taps_of(int kernel, int phases) { return (kernel - 1) / phases + 1; }
  [[nodiscard]] float inv_scale() const { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.head_dim))); }
  // Read one block back for the gate and give it the reference's channel-major form.
  void report(const std::string &name, int channels, int time, const float *dev) {
    std::vector<float> block(static_cast<size_t>(time) * codec_pitch(channels));
    q.memcpy(block.data(), dev, block.size() * sizeof(float)).wait();
    std::vector<float> planes(static_cast<size_t>(channels) * time);
    const int pitch = codec_pitch(channels);
    for (int ch = 0; ch < channels; ++ch)
      for (int t = 0; t < time; ++t) planes[static_cast<size_t>(ch) * time + t] = block[static_cast<size_t>(t) * pitch + ch];
    if (stage_cb) stage_cb(name, channels, time, planes);
    stage_log.emplace_back(name, channels, time, std::move(planes));
  }
  CodecDecoderRef::StageFn stage_cb;  // the caller's stage callback, set for the decode that asked for one
  void report_if(const std::string &name, int channels, int time, const float *dev) {
    if (stage_cb) report(name, channels, time, dev);
  }

  // The split quantizer and the pre-convolution over the pass's `n` new frames (their codes are in b_codes), the
  // utterance holding `before` frames ahead of them.
  void quantize(float *state, int n, int before) {
    const int vq = c.vq_dim(), book = c.codebook_size * vq, cb = c.codebook_dim, ld_cb = codec_pitch(cb), ld_lat = codec_pitch(c.latent_dim);
    float *q0 = lat_rows(b_q0, vq), *q1 = lat_rows(b_q1, vq), *sum = lat_rows(b_cb, cb), *rest = lat_rows(b_br, cb);
    codec_codebooks(q, n, c.quantizers, 0, c.semantic_quantizers, vq, book, b_codes, book_first, codec_pitch(vq), q0);
    codec_codebooks(q, n, c.quantizers, c.semantic_quantizers, c.quantizers - c.semantic_quantizers, vq, book, b_codes, book_rest,
                    codec_pitch(vq), q1);
    codec_conv(q, shape(n, vq, cb), proj_first, nullptr, q0, sum);
    codec_conv(q, shape(n, vq, cb), proj_rest, nullptr, q1, rest);
    codec_add(q, n, cb, sum, rest, nullptr, ld_cb, sum);
    float *lat = lat_rows(b_lat, c.latent_dim);
    with_tail(state, pre_conv_tail, sum, before, n, [&](int h) {
      codec_conv(q, shape(h + n, cb, c.latent_dim, 1, kPreConvKernel), pre_conv, pre_conv_bias, rows_back(sum, h, ld_cb), rows_back(lat, h, ld_lat));
    });
  }

  // The sliding-window transformer over the pass's `n` new frames, the utterance holding `before` frames ahead of
  // them (their absolute positions, the rope's table, start there).
  void transformer(float *state, int n, int before) {
    const int H = c.hidden, qkv = c.heads * c.head_dim, ld = codec_pitch(H), ld3 = codec_pitch(3 * qkv), ld_att = codec_pitch(qkv);
    float *h_rows = lat_rows(b_h, H), *norm = lat_rows(b_norm, H), *qkv_rows = lat_rows(b_qkv, 3 * qkv), *att = lat_rows(b_att, qkv);
    float *br = lat_rows(b_br, H), *gate = lat_rows(b_gate, c.inter), *up = lat_rows(b_up, c.inter), *act = lat_rows(b_act, c.inter);
    float *lat = lat_rows(b_lat, c.latent_dim);
    codec_conv(q, shape(n, c.latent_dim, H), tr_in, tr_in_bias, lat, h_rows);
    for (size_t l = 0; l < tr_layers.size(); ++l) {
      const TrLayer &w = tr_layers[l];
      codec_rms_norm(q, n, H, h_rows, w.in_norm, static_cast<float>(c.rms_eps), ld, norm);
      codec_conv(q, shape(n, H, qkv, 1, 1, 1, 1, 0, ld3), w.q, nullptr, norm, qkv_rows);
      codec_conv(q, shape(n, H, qkv, 1, 1, 1, 1, 0, ld3), w.k, nullptr, norm, qkv_rows + qkv);
      codec_conv(q, shape(n, H, qkv, 1, 1, 1, 1, 0, ld3), w.v, nullptr, norm, qkv_rows + 2 * qkv);
      codec_rope(q, n, 2 * c.heads, c.head_dim, before, rope, ld3, qkv_rows, qkv_rows);  // q and k; v stays where it is
      with_tail(state, attn_tails[l], qkv_rows, before, n, [&](int h) {
        codec_attn(q, h + n, c.heads, c.head_dim, c.sliding_window, inv_scale(), ld3, rows_back(qkv_rows, h, ld3), ld_att,
                   rows_back(att, h, ld_att));
      });
      codec_conv(q, shape(n, qkv, H), w.o, nullptr, att, br);
      codec_add(q, n, H, h_rows, br, w.scale_attn, ld, h_rows);
      codec_rms_norm(q, n, H, h_rows, w.post_norm, static_cast<float>(c.rms_eps), ld, norm);
      codec_conv(q, shape(n, H, c.inter), w.gate, nullptr, norm, gate);
      codec_conv(q, shape(n, H, c.inter), w.up, nullptr, norm, up);
      codec_swiglu(q, n, c.inter, gate, up, codec_pitch(c.inter), act);
      codec_conv(q, shape(n, c.inter, H), w.down, nullptr, act, br);
      codec_add(q, n, H, h_rows, br, w.scale_mlp, ld, h_rows);
    }
    codec_rms_norm(q, n, H, h_rows, tr_norm, static_cast<float>(c.rms_eps), ld, norm);
    codec_conv(q, shape(n, H, c.latent_dim), tr_out, tr_out_bias, norm, lat);
  }

  // The upsampling stages over the pass's `n` new frames: transposed conv (kernel = stride = the ratio, so it reads
  // no earlier position) then the ConvNeXt block. The last stage's result is up_blocks.back()[0]'s new rows,
  // `n x up_rates.back()` positions.
  void upsample(float *state, int n, int before) {
    const int lat = c.latent_dim, ld = codec_pitch(lat), expanded = kConvNextExpand * lat, lde = codec_pitch(expanded);
    for (size_t s = 0; s < ups.size(); ++s) {
      const int time = n * up_rates[s];
      const float *in = s == 0 ? lat_rows(b_lat, lat) : up_rows(up_blocks[s - 1][0], lat);
      float *a = up_rows(up_blocks[s][0], lat), *b = up_rows(up_blocks[s][1], lat), *cc = up_rows(up_blocks[s][2], lat);
      float *wide = up_rows(up_wide[s], expanded);
      const UpStage &w = ups[s];
      const int ratio = c.upsampling_ratios[s];
      codec_conv(q, shape(time, lat, lat, ratio, taps_of(ratio, ratio), ratio, 1, 0, 0, false), w.conv_t, w.conv_t_bias, in, a);
      report_if("upsample" + std::to_string(s) + ".0", lat, time, a);
      with_tail(state, dw_tails[s], a, before, time, [&](int h) {
        codec_depthwise(q, h + time, lat, kConvNextKernel, w.dw, w.dw_bias, ld, rows_back(a, h, ld), rows_back(b, h, ld));
      });
      codec_layer_norm(q, time, lat, b, w.norm_w, w.norm_b, static_cast<float>(kConvNextNormEps), ld, b);
      codec_conv(q, shape(time, lat, expanded), w.pw1, w.pw1_bias, b, wide);
      codec_gelu(q, time, expanded, wide, lde, wide);
      codec_conv(q, shape(time, expanded, lat), w.pw2, w.pw2_bias, wide, cc);
      codec_add(q, time, lat, a, cc, nullptr, ld, a);
      report_if("upsample" + std::to_string(s) + ".1", lat, time, a);
    }
  }

  // One convolutional block's transposed conv and residual units over a sub-chunk's `count` frames: `prev` holds the
  // previous stage's new rows (`prev_ch` channels); the result is deep_blocks[st][0]'s new rows.
  void deep_block(float *state, size_t st, const float *prev, int prev_ch, int count, int before) {
    const Block &blk = blocks[st - 1];
    const int ch = deep_channels[st], ld_out = codec_pitch(ch), ld_in = codec_pitch(prev_ch);
    const int stride = c.upsample_rates[st - 1], time = count * deep_rates[st], in_time = count * deep_rates[st - 1];
    float *a = deep_rows(deep_blocks[st][0], ch), *b = deep_rows(deep_blocks[st][1], ch), *cc = deep_rows(deep_blocks[st][2], ch);
    float *pin = deep_rows(deep_blocks[st - 1][1], prev_ch);  // the block's activation runs at the previous stage's geometry
    codec_snake(q, in_time, prev_ch, prev, blk.snake.exp_alpha, blk.snake.inv_exp_beta, ld_in, pin);
    const int taps = taps_of(kBlockKernelPerStride * stride, stride);
    with_tail(state, conv_t_tails[st - 1], pin, before, in_time, [&](int h) {
      deep_conv(shape((h + in_time) * stride, prev_ch, ch, stride, taps, stride, 1, 0, 0, false), blk.conv_t, blk.conv_t_bias,
                rows_back(pin, h, ld_in), rows_back(a, h * stride, ld_out));
    });
    for (size_t u = 0; u < kResidualDilations.size(); ++u) {
      const Unit &unit = blk.units[u];
      codec_snake(q, time, ch, a, unit.act1.exp_alpha, unit.act1.inv_exp_beta, ld_out, b);
      with_tail(state, unit_tails[st - 1][u], b, before, time, [&](int h) {
        deep_conv(shape(h + time, ch, ch, 1, kWaveConvKernel, 1, kResidualDilations[u]), unit.conv1, unit.conv1_bias, rows_back(b, h, ld_out),
                  rows_back(cc, h, ld_out));
      });
      codec_snake(q, time, ch, cc, unit.act2.exp_alpha, unit.act2.inv_exp_beta, ld_out, b);
      deep_conv(shape(time, ch, ch), unit.conv2, unit.conv2_bias, b, cc);
      codec_add(q, time, ch, a, cc, nullptr, ld_out, a);
    }
    report_if("decoder" + std::to_string(st), ch, time, a);
  }

  // The convolutional part for the pass's frames [g, g + count), the utterance holding `before` frames ahead of
  // them. Leaves the samples at the waveform block's new rows.
  void convolutional(float *state, int g, int count, int before) {
    const int ld_lat = codec_pitch(c.latent_dim), ch0 = deep_channels.front(), time0 = count * deep_rates.front();
    float *lat = up_rows(up_blocks.back()[0], c.latent_dim) + static_cast<size_t>(g) * deep_rates.front() * ld_lat;  // the sub-chunk's
    float *a0 = deep_rows(deep_blocks[0][0], ch0);
    with_tail(state, dec0_tail, lat, before, time0, [&](int h) {
      deep_conv(shape(h + time0, c.latent_dim, ch0, 1, kWaveConvKernel), dec0, dec0_bias, rows_back(lat, h, ld_lat),
                rows_back(a0, h, codec_pitch(ch0)));
    });
    report_if("decoder0", ch0, time0, a0);
    for (size_t st = 1; st < deep_rates.size(); ++st)
      deep_block(state, st, deep_rows(deep_blocks[st - 1][0], deep_channels[st - 1]), deep_channels[st - 1], count, before);
    // the last activation, the conv to one channel, the clamp: samples for every frame of the sub-chunk
    const int ch = deep_channels.back(), ld = codec_pitch(ch), ld_wav = codec_pitch(1), time = count * deep_rates.back();
    float *prev = deep_rows(deep_blocks.back()[0], ch), *b = deep_rows(deep_blocks.back()[1], ch);
    float *wav = b_wav + static_cast<size_t>(wav_front) * ld_wav;
    codec_snake(q, time, ch, prev, final_snake.exp_alpha, final_snake.inv_exp_beta, ld, b);
    with_tail(state, last_tail, b, before, time, [&](int h) {
      codec_conv(q, shape(h + time, ch, 1, 1, kWaveConvKernel), last_conv, last_conv_bias, rows_back(b, h, ld), rows_back(wav, h, ld_wav));
    });
    report_if("decoder" + std::to_string(deep_rates.size()), ch, time, b);
    report_if("decoder" + std::to_string(deep_rates.size() + 1), 1, time, wav);
    codec_clamp(q, time, wav, ld_wav, wav);
    report_if("wav", 1, time, wav);  // the clamped samples, the reference's last stage
  }

  // The stream's next `frames` frames: one pass per chunk of frames, each pass the convolutional part in sub-chunks.
  std::vector<float> decode_next(CodecStream &s, float *state, std::span<const int32_t> codes, int frames, int chunk_frames, int sub_frames,
                                 const CodecDecoderRef::StageFn &on_stage) {
    if (frames <= 0) throw std::invalid_argument("codec decoder: " + std::to_string(frames) + " frames");
    if (codes.size() != static_cast<size_t>(frames) * c.quantizers)
      throw std::invalid_argument("codec decoder: " + std::to_string(codes.size()) + " codes for " + std::to_string(frames) + " frames of " +
                                  std::to_string(c.quantizers) + " codebooks");
    const int chunk = chunk_frames > 0 ? chunk_frames : opt.chunk_frames;
    const int sub = sub_frames > 0 ? sub_frames : opt.sub_chunk_frames;
    if (s.frames() + frames > opt.max_positions)
      throw std::invalid_argument("codec decoder: frames up to " + std::to_string(s.frames() + frames) + " of an utterance past a rope table of " +
                                  std::to_string(opt.max_positions) + " positions");
    if (chunk > opt.chunk_frames)
      throw std::invalid_argument("codec decoder: a pass of " + std::to_string(chunk) + " frames needs a bigger buffer than " +
                                  std::to_string(opt.chunk_frames));
    if (sub > opt.sub_chunk_frames)
      throw std::invalid_argument("codec decoder: a sub-chunk of " + std::to_string(sub) + " frames does not fit the " +
                                  std::to_string(opt.sub_chunk_frames) + " the buffers were sized for");
    stage_cb = on_stage;  // report() consults it: one source of truth for whether this decode reports stages
    stage_log.clear();
    if (stage_cb && (s.frames() != 0 || chunk < frames || sub < frames))
      throw std::invalid_argument("codec decoder: a stage report needs one pass and one sub-chunk from frame 0 (" + std::to_string(frames) +
                                  " frames from " + std::to_string(s.frames()) + ", pass " + std::to_string(chunk) + ", sub-chunk " +
                                  std::to_string(sub) + ")");
    std::vector<float> out(static_cast<size_t>(frames) * c.samples_per_frame, 0.f);
    const int ld_wav = codec_pitch(1);
    const float *wav = b_wav + static_cast<size_t>(wav_front) * ld_wav;
    for (int p0 = 0; p0 < frames; p0 += chunk) {
      const int count = std::min(chunk, frames - p0);
      const int before = s.frames() + p0;  // the utterance's frames ahead of this pass
      q.memcpy(b_codes, codes.data() + static_cast<size_t>(p0) * c.quantizers, static_cast<size_t>(count) * c.quantizers * sizeof(int32_t))
          .wait();
      quantize(state, count, before);
      report_if("quantized", c.codebook_dim, count, lat_rows(b_cb, c.codebook_dim));
      report_if("pre_conv", c.latent_dim, count, lat_rows(b_lat, c.latent_dim));  // before the transformer overwrites the block
      transformer(state, count, before);
      report_if("pre_transformer", c.latent_dim, count, lat_rows(b_lat, c.latent_dim));
      upsample(state, count, before);
      for (int g = 0; g < count; g += sub) {
        const int s_count = std::min(sub, count - g);
        convolutional(state, g, s_count, before + g);
        std::vector<float> samples(static_cast<size_t>(s_count) * c.samples_per_frame * ld_wav);
        q.memcpy(samples.data(), wav, samples.size() * sizeof(float)).wait();  // after the tails' copies: one in-order queue
        for (int t = 0; t < s_count * c.samples_per_frame; ++t)
          out[static_cast<size_t>(p0 + g) * c.samples_per_frame + t] = samples[static_cast<size_t>(t) * ld_wav];
      }
    }
    stage_cb = nullptr;
    return out;
  }
};

CodecStream::CodecStream(CodecStream &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), state_(std::exchange(other.state_, nullptr)), frames_(std::exchange(other.frames_, 0)) {}
CodecStream &CodecStream::operator=(CodecStream &&other) noexcept {
  if (this != &other) {
    close();
    owner_ = std::exchange(other.owner_, nullptr);
    state_ = std::exchange(other.state_, nullptr);
    frames_ = std::exchange(other.frames_, 0);
  }
  return *this;
}
CodecStream::~CodecStream() { close(); }
void CodecStream::close() {
  if (owner_) owner_->give_back(state_);
  owner_ = nullptr;
  state_ = nullptr;
  frames_ = 0;
}

CodecDecoder::CodecDecoder(Fabric &fab, sycl::queue &q, const std::string &dir, const CodecDecoderConfig &c, const CodecOptions &opt)
    : impl_(std::make_unique<Impl>(fab, q, dir, c, opt)) {}
CodecDecoder::~CodecDecoder() = default;
const CodecDecoderConfig &CodecDecoder::config() const { return impl_->c; }
const CodecOptions &CodecDecoder::options() const { return impl_->opt; }
size_t CodecDecoder::stream_state_bytes() const { return impl_->state_floats * sizeof(float); }

CodecStream CodecDecoder::open_stream() {
  CodecStream s;
  s.state_ = impl_->take_state();
  s.owner_ = this;
  return s;
}
void CodecDecoder::give_back(float *state) { impl_->free_states.push_back(state); }

std::vector<float> CodecDecoder::decode_next(CodecStream &s, std::span<const int32_t> codes, int frames, int chunk_frames, int sub_chunk_frames) {
  if (s.owner_ != this) throw std::invalid_argument("codec decoder: a stream this decoder did not open");
  std::vector<float> samples = impl_->decode_next(s, s.state_, codes, frames, chunk_frames, sub_chunk_frames, {});
  s.frames_ += frames;
  return samples;
}
std::vector<float> CodecDecoder::decode(std::span<const int32_t> codes, int frames, int chunk_frames, int sub_chunk_frames,
                                        const CodecDecoderRef::StageFn &on_stage) {
  CodecStream s = open_stream();
  return impl_->decode_next(s, s.state_, codes, frames, chunk_frames, sub_chunk_frames, on_stage);
}
const std::vector<std::tuple<std::string, int, int, std::vector<float>>> &CodecDecoder::stages() const { return impl_->stage_log; }

}  // namespace xenithium::arch::qwen3_tts
