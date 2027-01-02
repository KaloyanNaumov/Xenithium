// Xenithium · the Qwen3-TTS codec decoder on the host (semantics in codec_ref.hpp), in the shared host math
// (host_ops.hpp): the result does not depend on the thread count.
#include "xenithium/arch/qwen3_tts/codec_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <tuple>

#include "host_ops.hpp"
#include "xenithium/model/bulk_read.hpp"
#include "xenithium/util/workers.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

constexpr double kUsageFloor = 1e-5;        // a codebook entry's usage is clamped to at least this (the codebook's epsilon)
constexpr double kSnakeFloor = 1e-9;        // SnakeBeta's guard against a zero magnitude
constexpr double kConvNextNormEps = 1e-6;   // the ConvNeXt block's LayerNorm

// Channel-major activations [channels][time].
struct Planes {
  int channels = 0, time = 0;
  std::vector<float> v;
  Planes() = default;
  Planes(int c, int t) : channels(c), time(t), v(static_cast<size_t>(c) * t, 0.f) {}
  float *row(int c) { return v.data() + static_cast<size_t>(c) * time; }
  const float *row(int c) const { return v.data() + static_cast<size_t>(c) * time; }
};

using host::Rows;

void for_channels(util::Workers &wk, int n, const std::function<void(int)> &fn) { host::for_each_index(wk, n, fn); }

// Causal conv over time: out[o][t] = bias[o] + sum over the group's inputs i and taps k of
// w[o][i - group start][k] x[i][t - (K - 1 - k) dilation], x = 0 before time 0. Weight [c_out][c_in / groups][K].
Planes causal_conv(util::Workers &wk, const Planes &x, const std::vector<float> &w, const std::vector<float> *bias, int c_out, int kernel, int dilation, int groups) {
  const int per_group_in = x.channels / groups, per_group_out = c_out / groups, T = x.time;
  Planes out(c_out, T);
  for_channels(wk, c_out, [&](int o) {
    std::vector<double> acc(static_cast<size_t>(T), bias ? (*bias)[static_cast<size_t>(o)] : 0.0);
    const int g = o / per_group_out;
    for (int ii = 0; ii < per_group_in; ++ii) {
      const float *xi = x.row(g * per_group_in + ii);
      for (int k = 0; k < kernel; ++k) {
        const double wv = w[(static_cast<size_t>(o) * per_group_in + ii) * kernel + k];
        const int shift = (kernel - 1 - k) * dilation;
        for (int t = shift; t < T; ++t) acc[static_cast<size_t>(t)] += wv * xi[t - shift];
      }
    }
    float *dst = out.row(o);
    for (int t = 0; t < T; ++t) dst[t] = static_cast<float>(acc[static_cast<size_t>(t)]);
  });
  return out;
}

// Transposed conv over time, the causal trim: the full output (T - 1) stride + K cut to T x stride:
// out[o][t stride + k] += x[i][t] w[i][o][k] (+ bias). Weight [c_in][c_out][K].
Planes causal_conv_transpose(util::Workers &wk, const Planes &x, const std::vector<float> &w, const std::vector<float> &bias, int c_out, int kernel, int stride) {
  const int T = x.time, T_out = T * stride;
  Planes out(c_out, T_out);
  for_channels(wk, c_out, [&](int o) {
    std::vector<double> acc(static_cast<size_t>(T_out), bias[static_cast<size_t>(o)]);
    for (int i = 0; i < x.channels; ++i) {
      const float *xi = x.row(i);
      const float *wi = w.data() + (static_cast<size_t>(i) * c_out + o) * kernel;
      for (int t = 0; t < T; ++t)
        for (int k = 0; k < kernel && t * stride + k < T_out; ++k) acc[static_cast<size_t>(t * stride + k)] += static_cast<double>(xi[t]) * wi[k];
    }
    float *dst = out.row(o);
    for (int t = 0; t < T_out; ++t) dst[t] = static_cast<float>(acc[static_cast<size_t>(t)]);
  });
  return out;
}

void snake_beta(util::Workers &wk, Planes &x, const std::vector<float> &alpha, const std::vector<float> &beta) {
  for_channels(wk, x.channels, [&](int c) {
    const double a = std::exp(static_cast<double>(alpha[static_cast<size_t>(c)]));
    const double inv_b = 1.0 / (std::exp(static_cast<double>(beta[static_cast<size_t>(c)])) + kSnakeFloor);
    float *r = x.row(c);
    for (int t = 0; t < x.time; ++t) {
      const double s = std::sin(r[t] * a);
      r[t] = static_cast<float>(r[t] + inv_b * s * s);
    }
  });
}

void add_into(Planes &dst, const Planes &src) {
  for (size_t i = 0; i < dst.v.size(); ++i) dst.v[i] += src.v[i];
}

Rows to_rows(const Planes &p) {
  Rows r(p.time, p.channels);
  for (int c = 0; c < p.channels; ++c)
    for (int t = 0; t < p.time; ++t) r.row(t)[c] = p.row(c)[t];
  return r;
}

Planes to_planes(const Rows &r) {
  Planes p(r.width, r.time);
  for (int t = 0; t < r.time; ++t)
    for (int c = 0; c < r.width; ++c) p.row(c)[t] = r.row(t)[c];
  return p;
}

Rows linear(util::Workers &wk, const Rows &x, const std::vector<float> &w, const std::vector<float> *bias, int out_width) {
  return host::linear<float>(wk, x, w, bias ? bias->data() : nullptr, out_width);
}

Rows rms_norm(const Rows &x, const std::vector<float> &weight, double eps) { return host::rms_norm<float>(x, weight, eps); }

Rows layer_norm(const Rows &x, const std::vector<float> &weight, const std::vector<float> &bias, double eps) {
  Rows y(x.time, x.width);
  for (int t = 0; t < x.time; ++t) {
    double mean = 0, var = 0;
    for (int i = 0; i < x.width; ++i) mean += x.row(t)[i];
    mean /= x.width;
    for (int i = 0; i < x.width; ++i) var += (x.row(t)[i] - mean) * (x.row(t)[i] - mean);
    const double inv = 1.0 / std::sqrt(var / x.width + eps);
    for (int i = 0; i < x.width; ++i) y.row(t)[i] = static_cast<float>((x.row(t)[i] - mean) * inv * weight[static_cast<size_t>(i)] + bias[static_cast<size_t>(i)]);
  }
  return y;
}

using host::gelu;
using host::silu;

void rope(float *head, int dim, int pos, double theta) { host::rope_half(head, dim, pos, theta); }

// What one decode needs besides its activations: the config, the weights by name, the codebooks, the threads, the
// stage callback.
struct Pass {
  const CodecDecoderConfig &c;
  std::function<const std::vector<float> &(const std::string &)> weight;
  const std::vector<std::vector<float>> &codebooks;
  util::Workers &wk;
  const CodecDecoderRef::StageFn &on_stage;

  [[nodiscard]] const std::vector<float> &w(const std::string &name) const { return weight(name); }
  void report(std::string_view stage, const Planes &p) const {
    if (on_stage) on_stage(stage, p.channels, p.time, p.v);
  }
};

// Split RVQ: per group (the semantic codebooks, then the acoustic ones) the entries of its codes summed, through the
// group's 1x1 output projection; the groups added. codes [frames][quantizers].
Planes quantize(const Pass &p, std::span<const int32_t> codes, int frames) {
  const CodecDecoderConfig &c = p.c;
  Planes quantized(c.codebook_dim, frames);
  for (const auto &[group, first, count] : {std::tuple{"rvq_first", 0, c.semantic_quantizers},
                                            std::tuple{"rvq_rest", c.semantic_quantizers, c.quantizers - c.semantic_quantizers}}) {
    Planes sum(c.vq_dim(), frames);
    for (int t = 0; t < frames; ++t)
      for (int q = first; q < first + count; ++q) {
        const size_t code = static_cast<size_t>(codes[static_cast<size_t>(t) * c.quantizers + q]);
        const float *entry = p.codebooks[static_cast<size_t>(q)].data() + code * c.vq_dim();
        for (int d = 0; d < c.vq_dim(); ++d) sum.row(d)[t] += entry[d];
      }
    add_into(quantized, causal_conv(p.wk, sum, p.w(std::string("decoder.quantizer.") + group + ".output_proj.weight"), nullptr, c.codebook_dim, 1, 1, 1));
  }
  return quantized;
}

// Causal attention of every head over the last `window` positions (itself included): softmax(q k^T / sqrt(hd)) v.
Rows windowed_attention(const Pass &p, const Rows &q, const Rows &k, const Rows &v) {
  const int heads = p.c.heads, hd = p.c.head_dim, window = p.c.sliding_window;
  Rows out(q.time, q.width);
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for_channels(p.wk, q.time * heads, [&](int th) {
    const int t = th / heads, h = th % heads, first = std::max(0, t - window + 1);
    std::vector<double> score(static_cast<size_t>(t - first + 1));
    double top = -INFINITY;
    for (int j = first; j <= t; ++j) {
      double s = 0;
      for (int d = 0; d < hd; ++d) s += static_cast<double>(q.row(t)[h * hd + d]) * k.row(j)[h * hd + d];
      score[static_cast<size_t>(j - first)] = s * scale;
      top = std::max(top, s * scale);
    }
    double total = 0;
    for (double &s : score) total += (s = std::exp(s - top));
    for (int d = 0; d < hd; ++d) {
      double o = 0;
      for (int j = first; j <= t; ++j) o += score[static_cast<size_t>(j - first)] * v.row(j)[h * hd + d];
      out.row(t)[h * hd + d] = static_cast<float>(o / total);
    }
  });
  return out;
}

// h += scale x branch, per channel (the transformer's layer scale on a residual branch).
void add_scaled(Rows &h, const std::vector<float> &scale, const Rows &branch) {
  for (int t = 0; t < h.time; ++t)
    for (int i = 0; i < h.width; ++i) h.row(t)[i] += scale[static_cast<size_t>(i)] * branch.row(t)[i];
}

// One transformer layer in place: the attention branch and the SwiGLU branch, each pre-normed and layer-scaled.
void transformer_layer(const Pass &p, Rows &h, int layer) {
  const CodecDecoderConfig &c = p.c;
  const std::string L = "decoder.pre_transformer.layers." + std::to_string(layer) + ".";
  const int qkv = c.heads * c.head_dim;
  const Rows n = rms_norm(h, p.w(L + "input_layernorm.weight"), c.rms_eps);
  Rows q = linear(p.wk, n, p.w(L + "self_attn.q_proj.weight"), nullptr, qkv), k = linear(p.wk, n, p.w(L + "self_attn.k_proj.weight"), nullptr, qkv);
  const Rows v = linear(p.wk, n, p.w(L + "self_attn.v_proj.weight"), nullptr, qkv);
  for (int t = 0; t < h.time; ++t)
    for (int head = 0; head < c.heads; ++head) {
      rope(q.row(t) + head * c.head_dim, c.head_dim, t, c.rope_theta);
      rope(k.row(t) + head * c.head_dim, c.head_dim, t, c.rope_theta);
    }
  add_scaled(h, p.w(L + "self_attn_layer_scale.scale"), linear(p.wk, windowed_attention(p, q, k, v), p.w(L + "self_attn.o_proj.weight"), nullptr, c.hidden));
  const Rows n2 = rms_norm(h, p.w(L + "post_attention_layernorm.weight"), c.rms_eps);
  Rows gate = linear(p.wk, n2, p.w(L + "mlp.gate_proj.weight"), nullptr, c.inter);
  const Rows up = linear(p.wk, n2, p.w(L + "mlp.up_proj.weight"), nullptr, c.inter);
  for (size_t i = 0; i < gate.v.size(); ++i) gate.v[i] = static_cast<float>(silu(gate.v[i]) * up.v[i]);
  add_scaled(h, p.w(L + "mlp_layer_scale.scale"), linear(p.wk, gate, p.w(L + "mlp.down_proj.weight"), nullptr, c.hidden));
}

// The transformer over time: input projection, the layers, the final norm, output projection.
Planes transformer(const Pass &p, const Planes &x) {
  const std::string tr = "decoder.pre_transformer.";
  Rows h = linear(p.wk, to_rows(x), p.w(tr + "input_proj.weight"), &p.w(tr + "input_proj.bias"), p.c.hidden);
  for (int l = 0; l < p.c.layers; ++l) transformer_layer(p, h, l);
  return to_planes(linear(p.wk, rms_norm(h, p.w(tr + "norm.weight"), p.c.rms_eps), p.w(tr + "output_proj.weight"), &p.w(tr + "output_proj.bias"), p.c.latent_dim));
}

// Upsampling stage s: the transposed conv (kernel = stride = the ratio), then the ConvNeXt block with its residual.
Planes upsample_stage(const Pass &p, Planes x, size_t s) {
  const std::string U = "decoder.upsample." + std::to_string(s) + ".";
  const int ratio = p.c.upsampling_ratios[s], lat = p.c.latent_dim;
  x = causal_conv_transpose(p.wk, x, p.w(U + "0.conv.weight"), p.w(U + "0.conv.bias"), lat, ratio, ratio);
  p.report("upsample" + std::to_string(s) + ".0", x);
  const Planes dw = causal_conv(p.wk, x, p.w(U + "1.dwconv.conv.weight"), &p.w(U + "1.dwconv.conv.bias"), lat, kConvNextKernel, 1, lat);
  Rows y = linear(p.wk, layer_norm(to_rows(dw), p.w(U + "1.norm.weight"), p.w(U + "1.norm.bias"), kConvNextNormEps), p.w(U + "1.pwconv1.weight"),
                  &p.w(U + "1.pwconv1.bias"), kConvNextExpand * lat);
  for (float &v : y.v) v = static_cast<float>(gelu(v));
  Rows z = linear(p.wk, y, p.w(U + "1.pwconv2.weight"), &p.w(U + "1.pwconv2.bias"), lat);
  const std::vector<float> &gamma = p.w(U + "1.gamma");
  for (int t = 0; t < z.time; ++t)
    for (int i = 0; i < z.width; ++i) z.row(t)[i] *= gamma[static_cast<size_t>(i)];
  add_into(x, to_planes(z));
  p.report("upsample" + std::to_string(s) + ".1", x);
  return x;
}

// A residual unit of a decoder block (prefix R): x += conv1x1(snake(conv_k7_dilated(snake(x)))).
void residual_unit(const Pass &p, Planes &x, const std::string &R, int dilation) {
  Planes y = x;
  snake_beta(p.wk, y, p.w(R + "act1.alpha"), p.w(R + "act1.beta"));
  y = causal_conv(p.wk, y, p.w(R + "conv1.conv.weight"), &p.w(R + "conv1.conv.bias"), x.channels, kWaveConvKernel, dilation, 1);
  snake_beta(p.wk, y, p.w(R + "act2.alpha"), p.w(R + "act2.beta"));
  y = causal_conv(p.wk, y, p.w(R + "conv2.conv.weight"), &p.w(R + "conv2.conv.bias"), x.channels, 1, 1, 1);
  add_into(x, y);
}

// The convolutional decoder: conv to decoder_dim, the upsampling blocks, SnakeBeta, conv to one channel.
Planes wave_decoder(const Pass &p, Planes x) {
  const CodecDecoderConfig &c = p.c;
  x = causal_conv(p.wk, x, p.w("decoder.decoder.0.conv.weight"), &p.w("decoder.decoder.0.conv.bias"), c.decoder_dim, kWaveConvKernel, 1, 1);
  p.report("decoder0", x);
  const int blocks = static_cast<int>(c.upsample_rates.size());
  for (int b = 0; b < blocks; ++b) {
    const std::string B = "decoder.decoder." + std::to_string(b + 1) + ".block.";
    const int stride = c.upsample_rates[static_cast<size_t>(b)];
    snake_beta(p.wk, x, p.w(B + "0.alpha"), p.w(B + "0.beta"));
    x = causal_conv_transpose(p.wk, x, p.w(B + "1.conv.weight"), p.w(B + "1.conv.bias"), c.block_out(b), kBlockKernelPerStride * stride, stride);
    for (size_t u = 0; u < kResidualDilations.size(); ++u) residual_unit(p, x, B + std::to_string(u + 2) + ".", kResidualDilations[u]);  // [0] act, [1] conv
    p.report("decoder" + std::to_string(b + 1), x);
  }
  const std::string snake = "decoder.decoder." + std::to_string(blocks + 1), out = "decoder.decoder." + std::to_string(blocks + 2);
  snake_beta(p.wk, x, p.w(snake + ".alpha"), p.w(snake + ".beta"));
  p.report("decoder" + std::to_string(blocks + 1), x);
  x = causal_conv(p.wk, x, p.w(out + ".conv.weight"), &p.w(out + ".conv.bias"), 1, kWaveConvKernel, 1, 1);
  p.report("decoder" + std::to_string(blocks + 2), x);
  return x;
}

}  // namespace

CodecDecoderRef::CodecDecoderRef(const CodecDecoderConfig &c, const model::Checkpoint &ck) : c_(c) {
  std::vector<const model::TensorInfo *> infos;
  const std::vector<CodecTensor> wanted = codec_decoder_tensors(c);
  for (const CodecTensor &t : wanted) {
    const model::TensorInfo &info = ck.at(t.name);
    if (info.dtype != model::DType::f32 || info.shape != t.shape) throw std::runtime_error("codec decoder: " + t.name + " is not F32 of the expected shape");
    infos.push_back(&info);
  }
  const model::BulkBuffer buf = model::bulk_read(ck, infos);
  for (const model::TensorInfo *info : infos) {
    Tensor t{std::vector<float>(static_cast<size_t>(info->numel())), info->shape};
    std::memcpy(t.v.data(), buf.data(*info), info->bytes);
    tensors_.emplace_back(info->name, std::move(t));
  }
  std::ranges::sort(tensors_, {}, &std::pair<std::string, Tensor>::first);
  // codebook entries: embedding_sum / max(cluster_usage, floor), per quantizer in code order (semantic first)
  for (int q = 0; q < c_.quantizers; ++q) {
    const bool semantic = q < c_.semantic_quantizers;
    const std::string book = std::string("decoder.quantizer.") + (semantic ? "rvq_first" : "rvq_rest") + ".vq.layers." +
                             std::to_string(semantic ? q : q - c_.semantic_quantizers) + "._codebook.";
    const std::vector<float> &sum = at(book + "embedding_sum").v, &usage = at(book + "cluster_usage").v;
    std::vector<float> entries(sum.size());
    for (int e = 0; e < c_.codebook_size; ++e)
      for (int d = 0; d < c_.vq_dim(); ++d) {
        const size_t i = static_cast<size_t>(e) * c_.vq_dim() + d;
        entries[i] = static_cast<float>(sum[i] / std::max(static_cast<double>(usage[static_cast<size_t>(e)]), kUsageFloor));
      }
    codebooks_.push_back(std::move(entries));
  }
}

const CodecDecoderRef::Tensor &CodecDecoderRef::at(const std::string &name) const {
  const auto it = std::ranges::lower_bound(tensors_, name, {}, &std::pair<std::string, Tensor>::first);
  if (it == tensors_.end() || it->first != name) throw std::runtime_error("codec decoder: no tensor " + name);
  return it->second;
}

std::vector<float> CodecDecoderRef::decode(std::span<const int32_t> codes, int frames, int threads, const StageFn &on_stage) const {
  if (frames <= 0 || codes.size() != static_cast<size_t>(frames) * c_.quantizers)
    throw std::invalid_argument("codec decoder: " + std::to_string(codes.size()) + " codes for " + std::to_string(frames) + " frames of " + std::to_string(c_.quantizers));
  for (const int32_t code : codes)
    if (code < 0 || code >= c_.codebook_size) throw std::invalid_argument("codec decoder: code " + std::to_string(code) + " outside the codebook");
  util::Workers wk(std::max(1, threads));
  const Pass pass{.c = c_, .weight = [this](const std::string &name) -> const std::vector<float> & { return at(name).v; }, .codebooks = codebooks_, .wk = wk,
                  .on_stage = on_stage};
  Planes x = quantize(pass, codes, frames);
  pass.report("quantized", x);
  x = causal_conv(wk, x, pass.w("decoder.pre_conv.conv.weight"), &pass.w("decoder.pre_conv.conv.bias"), c_.latent_dim, kPreConvKernel, 1, 1);
  pass.report("pre_conv", x);
  x = transformer(pass, x);
  pass.report("pre_transformer", x);
  for (size_t s = 0; s < c_.upsampling_ratios.size(); ++s) x = upsample_stage(pass, std::move(x), s);
  x = wave_decoder(pass, std::move(x));
  for (float &v : x.v) v = std::clamp(v, -1.f, 1.f);
  pass.report("wav", x);
  return std::move(x.v);
}

}  // namespace xenithium::arch::qwen3_tts
