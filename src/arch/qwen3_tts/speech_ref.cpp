// Xenithium · the Qwen3-TTS talker and code predictor on the host (semantics in speech_ref.hpp), in the shared host
// math (host_ops.hpp): the result does not depend on the thread count.
#include "xenithium/arch/qwen3_tts/speech_ref.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "host_ops.hpp"
#include "xenithium/arch/qwen3_tts/sampling.hpp"
#include "xenithium/model/bulk_read.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

using host::Bf16;
using host::Rows;
using Weight = std::span<const Bf16>;

// One layer's weights of a Qwen3 decoder stack.
struct Layer {
  Weight in_norm, q, k, v, o, q_norm, k_norm, post_norm, gate, up, down;
};

// A layer's keys and values, [position][kv_heads x head_dim] each, after the k norm and the rope.
struct LayerKv {
  std::vector<float> k, v;
};

// A Qwen3 decoder stack (the talker's or the code predictor's): pre-norm GQA with per-head q / k RMS norms and the
// rotate-half rope, SwiGLU MLP, the final norm.
struct Stack {
  DecoderConfig d;
  std::vector<Layer> layers;
  Weight norm;

  // Runs `x` [rows][hidden] at the positions after those in `kv` (appending to it); returns the normed hiddens.
  Rows forward(util::Workers &wk, Rows x, std::vector<LayerKv> &kv) const {
    if (kv.empty()) kv.resize(layers.size());
    for (size_t l = 0; l < layers.size(); ++l) layer_forward(wk, layers[l], x, kv[l]);
    return host::rms_norm(x, norm, d.rms_eps);
  }

  void layer_forward(util::Workers &wk, const Layer &w, Rows &h, LayerKv &kv) const {
    const int hd = d.head_dim, qh = d.q_heads, kvh = d.kv_heads, kv_rows = kvh * hd;
    const int64_t first = static_cast<int64_t>(kv.k.size()) / kv_rows;
    const Rows n = host::rms_norm(h, w.in_norm, d.rms_eps);
    Rows q = host::linear(wk, n, w.q, nullptr, qh * hd), k = host::linear(wk, n, w.k, nullptr, kv_rows);
    const Rows v = host::linear(wk, n, w.v, nullptr, kv_rows);
    for (int t = 0; t < h.time; ++t) {
      for (int head = 0; head < qh; ++head) {
        host::rms_norm_span(q.row(t) + head * hd, hd, w.q_norm, d.rms_eps);
        host::rope_half(q.row(t) + head * hd, hd, first + t, d.rope_theta);
      }
      for (int head = 0; head < kvh; ++head) {
        host::rms_norm_span(k.row(t) + head * hd, hd, w.k_norm, d.rms_eps);
        host::rope_half(k.row(t) + head * hd, hd, first + t, d.rope_theta);
      }
    }
    kv.k.insert(kv.k.end(), k.v.begin(), k.v.end());
    kv.v.insert(kv.v.end(), v.v.begin(), v.v.end());
    const Rows attn = causal_attention(wk, q, kv, first);
    const Rows o = host::linear(wk, attn, w.o, nullptr, d.hidden);
    for (size_t i = 0; i < h.v.size(); ++i) h.v[i] += o.v[i];
    const Rows n2 = host::rms_norm(h, w.post_norm, d.rms_eps);
    Rows gate = host::linear(wk, n2, w.gate, nullptr, d.inter);
    const Rows up = host::linear(wk, n2, w.up, nullptr, d.inter);
    for (size_t i = 0; i < gate.v.size(); ++i) gate.v[i] = static_cast<float>(host::silu(gate.v[i]) * up.v[i]);
    const Rows down = host::linear(wk, gate, w.down, nullptr, d.hidden);
    for (size_t i = 0; i < h.v.size(); ++i) h.v[i] += down.v[i];
  }

  // softmax(q k^T / sqrt(head_dim)) v per q head over its kv head's positions up to its own (query row t sits at
  // position first + t).
  Rows causal_attention(util::Workers &wk, const Rows &q, const LayerKv &kv, int64_t first) const {
    const int hd = d.head_dim, qh = d.q_heads, kv_rows = d.kv_heads * hd, group = qh / d.kv_heads;
    Rows out(q.time, qh * hd);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    host::for_each_index(wk, q.time * qh, [&](int th) {
      const int t = th / qh, head = th % qh, kvo = (head / group) * hd;
      const int64_t last = first + t;
      std::vector<double> score(static_cast<size_t>(last + 1));
      double top = -std::numeric_limits<double>::infinity();
      for (int64_t j = 0; j <= last; ++j) {
        double s = 0;
        const float *kj = kv.k.data() + j * kv_rows + kvo;
        for (int e = 0; e < hd; ++e) s += static_cast<double>(q.row(t)[head * hd + e]) * kj[e];
        score[static_cast<size_t>(j)] = s * scale;
        top = std::max(top, s * scale);
      }
      double total = 0;
      for (double &s : score) total += (s = std::exp(s - top));
      for (int e = 0; e < hd; ++e) {
        double acc = 0;
        for (int64_t j = 0; j <= last; ++j) acc += score[static_cast<size_t>(j)] * kv.v[static_cast<size_t>(j * kv_rows + kvo + e)];
        out.row(t)[head * hd + e] = static_cast<float>(acc / total);
      }
    });
    return out;
  }
};

std::vector<float> widened(Weight w) {
  std::vector<float> out(w.size());
  for (size_t i = 0; i < w.size(); ++i) out[i] = host::widen(w[i]);
  return out;
}

// The `width` values of row `id` of an embedding table, as one activation row appended to `rows` at `t`.
void add_embedding(Rows &rows, int t, Weight table, int64_t id) {
  const Bf16 *src = table.data() + id * rows.width;
  for (int i = 0; i < rows.width; ++i) rows.row(t)[i] += host::widen(src[i]);
}

}  // namespace

struct SpeechRef::Impl {
  Config c;
  model::BulkBuffer buf;
  util::Workers wk;
  Stack talker, predictor;
  Weight text_embedding, codec_embedding, codec_head, fc1, fc2, to_predictor;
  std::vector<float> fc1_bias, fc2_bias, to_predictor_bias;
  std::vector<Weight> predictor_embedding, predictor_head;  // [code_groups - 1]
  std::vector<float> tts_pad_row;                           // text_projection(text_embedding[tts_pad])

  std::vector<LayerKv> talker_kv;
  std::vector<float> last_hidden;  // the talker's last normed hidden

  Impl(const Config &cfg, const model::Checkpoint &ck, int threads) : c(cfg), wk(std::max(1, threads)) {
    std::vector<std::pair<const model::TensorInfo *, std::vector<int64_t>>> wanted;
    auto want = [&](const std::string &name, std::vector<int64_t> shape) { wanted.emplace_back(&ck.at(name), std::move(shape)); };
    auto want_stack = [&](const std::string &prefix, const DecoderConfig &d) {
      const int64_t H = d.hidden;
      for (int l = 0; l < d.layers; ++l) {
        const std::string L = prefix + "layers." + std::to_string(l) + ".";
        want(L + "input_layernorm.weight", {H});
        want(L + "post_attention_layernorm.weight", {H});
        want(L + "self_attn.q_proj.weight", {d.q_rows(), H});
        want(L + "self_attn.k_proj.weight", {d.kv_rows(), H});
        want(L + "self_attn.v_proj.weight", {d.kv_rows(), H});
        want(L + "self_attn.o_proj.weight", {H, d.q_rows()});
        want(L + "self_attn.q_norm.weight", {d.head_dim});
        want(L + "self_attn.k_norm.weight", {d.head_dim});
        want(L + "mlp.gate_proj.weight", {d.inter, H});
        want(L + "mlp.up_proj.weight", {d.inter, H});
        want(L + "mlp.down_proj.weight", {H, d.inter});
      }
      want(prefix + "norm.weight", {H});
    };
    const std::string T = kTalker, P = kPredictor;
    const int64_t H = c.talker.hidden, PH = c.predictor.hidden, TH = c.text_hidden;
    want_stack(T + "model.", c.talker);
    want_stack(P + "model.", c.predictor);
    want(T + "model.text_embedding.weight", {c.text_vocab, TH});
    want(T + "model.codec_embedding.weight", {c.talker.vocab, H});
    want(T + "codec_head.weight", {c.talker.vocab, H});
    want(T + "text_projection.linear_fc1.weight", {TH, TH});
    want(T + "text_projection.linear_fc1.bias", {TH});
    want(T + "text_projection.linear_fc2.weight", {H, TH});
    want(T + "text_projection.linear_fc2.bias", {H});
    want(P + "small_to_mtp_projection.weight", {PH, H});
    want(P + "small_to_mtp_projection.bias", {PH});
    for (int g = 0; g + 1 < c.code_groups; ++g) {
      want(P + "model.codec_embedding." + std::to_string(g) + ".weight", {c.predictor.vocab, H});
      want(P + "lm_head." + std::to_string(g) + ".weight", {c.predictor.vocab, PH});
    }
    std::vector<const model::TensorInfo *> infos;
    for (const auto &[info, shape] : wanted) {
      if (info->dtype != model::DType::bf16 || info->shape != shape) throw std::runtime_error("speech reference: " + info->name + " is not BF16 of the expected shape");
      infos.push_back(info);
    }
    buf = model::bulk_read(ck, infos);
    auto W = [&](const std::string &name) {
      const model::TensorInfo &info = ck.at(name);
      return Weight(reinterpret_cast<const Bf16 *>(buf.data(info)), static_cast<size_t>(info.numel()));
    };
    auto stack = [&](const std::string &prefix, const DecoderConfig &d) {
      Stack s{.d = d, .layers = {}, .norm = W(prefix + "norm.weight")};
      for (int l = 0; l < d.layers; ++l) {
        const std::string L = prefix + "layers." + std::to_string(l) + ".";
        s.layers.push_back({.in_norm = W(L + "input_layernorm.weight"), .q = W(L + "self_attn.q_proj.weight"), .k = W(L + "self_attn.k_proj.weight"),
                            .v = W(L + "self_attn.v_proj.weight"), .o = W(L + "self_attn.o_proj.weight"), .q_norm = W(L + "self_attn.q_norm.weight"),
                            .k_norm = W(L + "self_attn.k_norm.weight"), .post_norm = W(L + "post_attention_layernorm.weight"),
                            .gate = W(L + "mlp.gate_proj.weight"), .up = W(L + "mlp.up_proj.weight"), .down = W(L + "mlp.down_proj.weight")});
      }
      return s;
    };
    talker = stack(T + "model.", c.talker);
    predictor = stack(P + "model.", c.predictor);
    text_embedding = W(T + "model.text_embedding.weight");
    codec_embedding = W(T + "model.codec_embedding.weight");
    codec_head = W(T + "codec_head.weight");
    fc1 = W(T + "text_projection.linear_fc1.weight");
    fc2 = W(T + "text_projection.linear_fc2.weight");
    fc1_bias = widened(W(T + "text_projection.linear_fc1.bias"));
    fc2_bias = widened(W(T + "text_projection.linear_fc2.bias"));
    to_predictor = W(P + "small_to_mtp_projection.weight");
    to_predictor_bias = widened(W(P + "small_to_mtp_projection.bias"));
    for (int g = 0; g + 1 < c.code_groups; ++g) {
      predictor_embedding.push_back(W(P + "model.codec_embedding." + std::to_string(g) + ".weight"));
      predictor_head.push_back(W(P + "lm_head." + std::to_string(g) + ".weight"));
    }
    const std::vector<int32_t> pad = {static_cast<int32_t>(c.tts_pad)};
    tts_pad_row = text_rows(pad).v;
  }

  // text_projection(text_embedding[id]) per id: fc2(silu(fc1(x))), both with biases.
  Rows text_rows(std::span<const int32_t> ids) {
    Rows x(static_cast<int>(ids.size()), c.text_hidden);
    for (size_t t = 0; t < ids.size(); ++t) add_embedding(x, static_cast<int>(t), text_embedding, ids[t]);
    Rows h = host::linear(wk, x, fc1, fc1_bias.data(), c.text_hidden);
    for (float &v : h.v) v = static_cast<float>(host::silu(v));
    return host::linear(wk, h, fc2, fc2_bias.data(), c.talker.hidden);
  }

  std::vector<float> talker_logits(const Rows &hidden) {
    Rows last(1, hidden.width);
    std::copy_n(hidden.row(hidden.time - 1), hidden.width, last.row(0));
    last_hidden = last.v;
    return host::linear(wk, last, codec_head, nullptr, static_cast<int>(c.talker.vocab)).v;
  }

  std::vector<float> prefill(std::span<const PromptRow> prompt) {
    if (prompt.empty()) throw std::invalid_argument("speech reference: an empty prompt");
    talker_kv.clear();
    std::vector<int32_t> text_ids;
    for (const PromptRow &r : prompt)
      if (r.text) text_ids.push_back(*r.text);
    const Rows text = text_rows(text_ids);
    Rows x(static_cast<int>(prompt.size()), c.talker.hidden);
    int next_text = 0;
    for (size_t t = 0; t < prompt.size(); ++t) {
      if (prompt[t].text) {
        const float *src = text.row(next_text++);
        for (int i = 0; i < x.width; ++i) x.row(static_cast<int>(t))[i] += src[i];
      }
      if (prompt[t].codec) add_embedding(x, static_cast<int>(t), codec_embedding, *prompt[t].codec);
    }
    return talker_logits(talker.forward(wk, std::move(x), talker_kv));
  }

  // Codes 1 .. code_groups - 1 of the frame whose code 0 is `code0`.
  std::vector<int32_t> predict_codes(int32_t code0, const CodePick &pick) {
    std::vector<LayerKv> kv;
    Rows in(2, c.talker.hidden);
    std::copy(last_hidden.begin(), last_hidden.end(), in.row(0));
    add_embedding(in, 1, codec_embedding, code0);
    std::vector<int32_t> codes;
    for (int g = 0; g + 1 < c.code_groups; ++g) {
      const Rows h = predictor.forward(wk, host::linear(wk, in, to_predictor, to_predictor_bias.data(), c.predictor.hidden), kv);
      Rows last(1, h.width);
      std::copy_n(h.row(h.time - 1), h.width, last.row(0));
      const Rows logits = host::linear(wk, last, predictor_head[static_cast<size_t>(g)], nullptr, static_cast<int>(c.predictor.vocab));
      const int32_t code = pick(g + 1, logits.v);
      if (code < 0 || code >= c.predictor.vocab) throw std::invalid_argument("speech reference: code " + std::to_string(code) + " outside the codebook");
      codes.push_back(code);
      in = Rows(1, c.talker.hidden);
      add_embedding(in, 0, predictor_embedding[static_cast<size_t>(g)], code);
    }
    return codes;
  }

  Frame step(int32_t code0, const CodePick &pick) {
    if (last_hidden.empty()) throw std::logic_error("speech reference: step before prefill");
    if (code0 < 0 || code0 >= c.predictor.vocab) throw std::invalid_argument("speech reference: code 0 " + std::to_string(code0) + " is not a codebook entry");
    Frame f;
    f.codes.push_back(code0);
    for (const int32_t code : predict_codes(code0, pick)) f.codes.push_back(code);
    // the frame's input: its codes' embeddings summed in code order, then the text track's pad
    Rows x(1, c.talker.hidden);
    std::vector<double> sum(static_cast<size_t>(x.width), 0.0);
    auto add = [&](Weight table, int32_t id) {
      const Bf16 *src = table.data() + static_cast<int64_t>(id) * x.width;
      for (int i = 0; i < x.width; ++i) sum[static_cast<size_t>(i)] += host::widen(src[i]);
    };
    add(codec_embedding, code0);
    for (int g = 0; g + 1 < c.code_groups; ++g) add(predictor_embedding[static_cast<size_t>(g)], f.codes[static_cast<size_t>(g + 1)]);
    for (int i = 0; i < x.width; ++i) x.row(0)[i] = static_cast<float>(sum[static_cast<size_t>(i)] + tts_pad_row[static_cast<size_t>(i)]);
    f.next_logits = talker_logits(talker.forward(wk, std::move(x), talker_kv));
    return f;
  }
};

SpeechRef::SpeechRef(const Config &c, const model::Checkpoint &ck, int threads) : impl_(std::make_unique<Impl>(c, ck, threads)) {}
SpeechRef::~SpeechRef() = default;

std::vector<float> SpeechRef::prefill(std::span<const PromptRow> prompt) { return impl_->prefill(prompt); }
SpeechRef::Frame SpeechRef::step(int32_t code0, const CodePick &pick) { return impl_->step(code0, pick); }
int64_t SpeechRef::positions() const {
  return impl_->talker_kv.empty() ? 0 : static_cast<int64_t>(impl_->talker_kv[0].k.size()) / impl_->talker.d.kv_rows();
}

int32_t argmax(std::span<const float> v) {
  if (v.empty()) throw std::invalid_argument("argmax of no values");
  return static_cast<int32_t>(std::ranges::max_element(v, std::ranges::less{}) - v.begin());
}

int32_t greedy_code0(const Config &c, std::span<const float> logits, std::span<const int32_t> generated, const Code0Rules &rules) {
  std::vector<float> l(logits.begin(), logits.end());
  std::vector<bool> seen(l.size(), false);
  for (const int32_t id : generated) seen.at(static_cast<size_t>(id)) = true;
  for (size_t i = 0; i < l.size(); ++i)
    if (seen[i]) l[i] = l[i] < 0 ? static_cast<float>(l[i] * rules.repetition_penalty) : static_cast<float>(l[i] / rules.repetition_penalty);
  refuse_code0(c, l, static_cast<int64_t>(generated.size()), rules.min_frames);
  return argmax(l);
}

}  // namespace xenithium::arch::qwen3_tts
