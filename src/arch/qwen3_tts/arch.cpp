// Xenithium · arch module "qwen3_tts": classification, validation, byte budget and dense plan of the Qwen3-TTS
// talker + code predictor (model.safetensors) and the check of its codec decoder (speech_tokenizer/).
#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/settings.hpp"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

namespace xenithium::arch::qwen3_tts {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

bool eat(std::string_view &s, std::string_view p) {
  if (!s.starts_with(p)) return false;
  s.remove_prefix(p.size());
  return true;
}

int eat_int(std::string_view &s) {
  int v = 0;
  size_t i = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
  if (i == 0) return -1;
  s.remove_prefix(i);
  return v;
}

std::string talker_name(std::string_view rest) { return std::string(kTalker) + std::string(rest); }
std::string talker_layer(int l, std::string_view rest) { return std::string(kTalker) + "model.layers." + std::to_string(l) + "." + std::string(rest); }
std::string predictor_name(std::string_view rest) { return std::string(kPredictor) + std::string(rest); }
std::string predictor_layer(int l, std::string_view rest) {
  return std::string(kPredictor) + "model.layers." + std::to_string(l) + "." + std::string(rest);
}

std::string shape_text(const std::vector<int64_t> &v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

// The layer-level role of a decoder stack's tensor name after "layers.N." (attention, MLP or a norm).
Component layer_component(std::string_view rest) {
  if (rest.starts_with("self_attn.")) return Component::attention;
  if (rest.starts_with("mlp.")) return Component::dense_mlp;
  if (rest.starts_with("input_layernorm.") || rest.starts_with("post_attention_layernorm.")) return Component::norm;
  return Component::other;
}

// Every tensor of one decoder stack's layers (talker or code predictor) as (name, shape): the attention with its
// per-head q / k norms, the SwiGLU MLP and the two pre-norms.
using NamedShape = std::pair<std::string, std::vector<int64_t>>;
std::vector<NamedShape> decoder_layer_tensors(const DecoderConfig &d, std::string (*name)(int, std::string_view)) {
  std::vector<NamedShape> out;
  const int64_t H = d.hidden, I = d.inter, Q = d.q_rows(), KV = d.kv_rows(), D = d.head_dim;
  for (int l = 0; l < d.layers; ++l) {
    out.push_back({name(l, "input_layernorm.weight"), {H}});
    out.push_back({name(l, "post_attention_layernorm.weight"), {H}});
    out.push_back({name(l, "self_attn.q_proj.weight"), {Q, H}});
    out.push_back({name(l, "self_attn.k_proj.weight"), {KV, H}});
    out.push_back({name(l, "self_attn.v_proj.weight"), {KV, H}});
    out.push_back({name(l, "self_attn.o_proj.weight"), {H, Q}});
    out.push_back({name(l, "self_attn.q_norm.weight"), {D}});
    out.push_back({name(l, "self_attn.k_norm.weight"), {D}});
    out.push_back({name(l, "mlp.gate_proj.weight"), {I, H}});
    out.push_back({name(l, "mlp.up_proj.weight"), {I, H}});
    out.push_back({name(l, "mlp.down_proj.weight"), {H, I}});
  }
  return out;
}

// Every tensor model.safetensors must hold, BF16, with its shape.
std::vector<NamedShape> expected_tensors(const Config &c) {
  const DecoderConfig &t = c.talker, &p = c.predictor;
  std::vector<NamedShape> out = decoder_layer_tensors(t, talker_layer);
  const int64_t TH = c.text_hidden;
  out.push_back({talker_name("model.text_embedding.weight"), {c.text_vocab, TH}});
  out.push_back({talker_name("model.codec_embedding.weight"), {t.vocab, t.hidden}});
  out.push_back({talker_name("model.norm.weight"), {t.hidden}});
  out.push_back({talker_name("codec_head.weight"), {t.vocab, t.hidden}});
  // text_projection: text_hidden -> text_hidden -> hidden, with biases
  out.push_back({talker_name("text_projection.linear_fc1.weight"), {TH, TH}});
  out.push_back({talker_name("text_projection.linear_fc1.bias"), {TH}});
  out.push_back({talker_name("text_projection.linear_fc2.weight"), {t.hidden, TH}});
  out.push_back({talker_name("text_projection.linear_fc2.bias"), {t.hidden}});
  for (auto &ns : decoder_layer_tensors(p, predictor_layer)) out.push_back(std::move(ns));
  out.push_back({predictor_name("model.norm.weight"), {p.hidden}});
  out.push_back({predictor_name("small_to_mtp_projection.weight"), {p.hidden, t.hidden}});
  out.push_back({predictor_name("small_to_mtp_projection.bias"), {p.hidden}});
  for (int g = 0; g + 1 < c.code_groups; ++g) {  // one input embedding (in the talker's width) and one head per code
    out.push_back({predictor_name("model.codec_embedding." + std::to_string(g) + ".weight"), {p.vocab, t.hidden}});
    out.push_back({predictor_name("lm_head." + std::to_string(g) + ".weight"), {p.vocab, p.hidden}});
  }
  return out;
}

// One expected tensor against the catalog: a problem line when absent or of another dtype / shape.
void check_tensor(const model::Checkpoint &ck, const std::string &name, DType dtype, const std::vector<int64_t> &shape, std::vector<std::string> &bad) {
  const model::TensorInfo *t = ck.find(name);
  if (!t) {
    bad.push_back("missing " + name);
    return;
  }
  if (t->dtype != dtype || t->shape != shape)
    bad.push_back(name + ": " + t->dtype_str + " " + shape_text(t->shape) + ", want " + std::string(model::dtype_name(dtype)) + " " + shape_text(shape));
}

// The tensors of the speech tokenizer's checkpoint that the decoder does not load: the speech encoder and the
// quantizers' input projections (both encode audio, used only for voice cloning).
bool codec_unused(std::string_view name) {
  return name.starts_with("encoder.") || (name.starts_with("decoder.quantizer.") && name.ends_with(".input_proj.weight"));
}

// The speech tokenizer's checkpoint, or a problem line when it cannot be opened.
std::optional<model::Checkpoint> open_codec(const Config &c, std::vector<std::string> &bad) {
  try {
    return model::Checkpoint::open(c.codec_dir);
  } catch (const std::exception &e) {
    bad.push_back(std::string("speech tokenizer: ") + e.what());
    return std::nullopt;
  }
}

// The codec decoder's checkpoint: every tensor its store loads present as F32 with its shape; any other `decoder.*`
// tensor is a problem (an unknown layout), the unused ones a warning.
void validate_codec(const Config &c, std::vector<std::string> &bad, std::vector<std::string> *warnings) {
  const std::optional<model::Checkpoint> ck = open_codec(c, bad);
  if (!ck) return;
  std::set<std::string, std::less<>> wanted;
  for (const CodecTensor &t : codec_decoder_tensors(c.codec_decoder)) {
    check_tensor(*ck, t.name, DType::f32, t.shape, bad);
    wanted.insert(t.name);
  }
  size_t unused = 0;
  for (const auto &t : ck->tensors()) {
    if (wanted.contains(t.name)) continue;
    if (codec_unused(t.name)) ++unused;
    else bad.push_back("speech tokenizer: unclassified tensor " + t.name);
  }
  if (warnings) warnings->push_back("speech tokenizer: " + std::to_string(unused) + " encoder tensors not loaded (audio -> codes is for voice cloning)");
}

// The codec decoder's bytes as stored (F32): what its store holds on the card.
double codec_decoder_bytes(const Config &c) {
  const model::Checkpoint ck = model::Checkpoint::open(c.codec_dir);
  double bytes = 0;
  for (const CodecTensor &t : codec_decoder_tensors(c.codec_decoder)) bytes += static_cast<double>(ck.at(t.name).bytes);
  return bytes;
}

// The 1.7B talker needs no tensor parallelism: one card holds every weight. `what` names the caller in the message.
void require_one_card(const model::DeployParams &p, std::string_view what) {
  if (p.cards != 1)
    throw std::runtime_error("qwen3_tts " + std::string(what) + ": the model runs on one card; plan it with 1 card (" + std::to_string(p.cards) + " asked)");
}

class Qwen3Tts final : public model::Arch {
 public:
  explicit Qwen3Tts(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "qwen3_tts"; }

  std::string describe() const override {
    const DecoderConfig &t = c_.talker, &p = c_.predictor;
    const CodecDecoderConfig &d = c_.codec_decoder;
    std::ostringstream o;
    o << "qwen3_tts (Qwen3-TTS 12 Hz, " << c_.model_kind << "): " << c_.code_groups << " codes per frame, " << d.samples_per_frame << " samples per frame at "
      << d.sample_rate << " Hz\n"
      << "  talker: " << t.layers << " layers, hidden " << t.hidden << ", " << t.q_heads << " q / " << t.kv_heads << " kv heads x " << t.head_dim
      << " with q/k RMS norms, SwiGLU " << t.inter << ", rope theta " << t.rope_theta << " (1-D), codec vocab " << t.vocab << ", positions "
      << t.max_positions << "\n"
      << "  inputs: text embedding " << c_.text_vocab << " x " << c_.text_hidden << " through a 2-layer projection, plus the codec embedding\n"
      << "  code predictor: " << p.layers << " layers, hidden " << p.hidden << ", " << p.q_heads << " q / " << p.kv_heads << " kv heads x " << p.head_dim
      << ", SwiGLU " << p.inter << "; " << c_.code_groups - 1 << " embeddings + heads of " << p.vocab << " codes\n"
      << "  codec decoder: " << d.quantizers << " codebooks of " << d.codebook_size << " x " << d.vq_dim() << ", transformer " << d.layers << " layers x "
      << d.hidden << " (" << d.heads << " heads x " << d.head_dim << ", window " << d.sliding_window << "), " << d.upsampling_ratios.size() + d.upsample_rates.size()
      << " upsampling stages (F32 in the checkpoint)\n"
      << "  weights BF16; the codec's control ids: pad " << c_.codec.pad << ", bos " << c_.codec.bos << ", eos " << c_.codec.eos << "; "
      << c_.codec.languages.size() << " languages";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    std::string_view s = name;
    if (!eat(s, kTalker)) return {};
    if (eat(s, "code_predictor.")) {  // the code predictor: Component::mtp, its own layer index
      int layer = -1;
      if (eat(s, "model.layers.")) layer = eat_int(s);
      return {Component::mtp, layer, -1};
    }
    if (eat(s, "text_projection.") || s.starts_with("model.text_embedding.") || s.starts_with("model.codec_embedding.")) return {Component::embedding, -1, -1};
    if (eat(s, "codec_head.")) return {Component::lm_head, -1, -1};
    if (eat(s, "model.norm.")) return {Component::norm, -1, -1};
    if (!eat(s, "model.layers.")) return {};
    const int layer = eat_int(s);
    if (layer < 0 || !eat(s, ".")) return {};
    return {layer_component(s), layer, -1};
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    std::vector<std::string> bad;
    for (const auto &[name, shape] : expected_tensors(c_)) check_tensor(ck, name, DType::bf16, shape, bad);
    constexpr size_t kListedUnclassified = 8;
    size_t other = 0;
    for (const auto &t : ck.tensors())
      if (classify(t.name).comp == Component::other && ++other <= kListedUnclassified) bad.push_back("unclassified tensor " + t.name);
    if (other > kListedUnclassified) bad.push_back("... " + std::to_string(other - kListedUnclassified) + " more unclassified");
    validate_codec(c_, bad, warnings);
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override;

 private:
  Config c_;
};

// One card holds everything (the 1.7B talker needs no tensor parallelism): every matrix whole, int8 per row
// (dense_bytes 1) or bf16 (2); the codec decoder in its own store.
model::Budget Qwen3Tts::budget(const model::Checkpoint &ck, const model::DeployParams &p) const {
  (void)ck;
  require_one_card(p, "budget");
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("qwen3_tts budget: dense_bytes must be 1 or 2");
  if (p.kv_bytes != 1 && p.kv_bytes != 2) throw std::runtime_error("qwen3_tts budget: kv_bytes must be 1 or 2");
  const DecoderConfig &t = c_.talker, &pr = c_.predictor;
  const double db = p.dense_bytes;
  constexpr double kRowScaleBytes = 4;  // an int8 row's fp32 scale
  auto dense = [&](double rows, double cols) { return rows * cols * db + (p.dense_bytes == 1 ? rows * kRowScaleBytes : 0); };
  auto bf16 = [](double rows, double cols) { return rows * cols * 2; };
  auto stack_bytes = [&](const DecoderConfig &d) {
    const double H = d.hidden, attn = dense(static_cast<double>(d.q_rows() + 2 * d.kv_rows()), H) + dense(H, static_cast<double>(d.q_rows()));
    return d.layers * (attn + dense(2.0 * d.inter, H) + dense(H, d.inter) + bf16(2, H) + bf16(2, d.head_dim));
  };

  model::Budget b;
  auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
  const double frame_passes = c_.code_groups - 1;  // the code predictor's passes per frame, one per code after code 0
  const double TH = c_.text_hidden, TV = static_cast<double>(c_.text_vocab);
  row("text embedding", p.embed_on_host ? 0 : bf16(TV, TH), 0,
      p.embed_on_host ? "pinned host table; only the prompt reads it" : "on the card; only the prompt reads it");
  row("text projection", dense(TH, TH) + dense(t.hidden, TH) + bf16(1, TH + t.hidden), 0,
      "prompt only: a decode step's text track is the constant tts_pad row, projected once");
  row("codec embeddings", bf16(static_cast<double>(t.vocab), t.hidden) + frame_passes * bf16(static_cast<double>(pr.vocab), t.hidden),
      c_.code_groups * bf16(1, t.hidden), "talker's + one per predicted code; a step gathers one row of each");
  {
    const double s = stack_bytes(t) + bf16(1, t.hidden);
    row("talker x" + std::to_string(t.layers), s, s, "attention (q | k | v one matrix), SwiGLU, norms");
  }
  row("codec head", dense(static_cast<double>(t.vocab), t.hidden), dense(static_cast<double>(t.vocab), t.hidden), "code 0 and the control ids");
  {
    const double s = stack_bytes(pr) + bf16(1, pr.hidden) + dense(pr.hidden, t.hidden) + bf16(1, pr.hidden);
    row("code predictor x" + std::to_string(pr.layers), s, s * frame_passes,
        std::to_string(c_.code_groups - 1) + " passes per frame (input projection included)");
  }
  {
    const double heads = frame_passes * dense(static_cast<double>(pr.vocab), pr.hidden);
    row("predictor heads x" + std::to_string(c_.code_groups - 1), heads, heads, "one head per pass");
  }
  row("codec decoder", codec_decoder_bytes(c_), 0, "F32 as stored; decodes chunks of frames beside the steps (not a step read)");

  constexpr double kKvScaleBytes = 4;  // 8-bit KV: one fp32 scale per (token, kv head)
  auto kv_per_token = [&](const DecoderConfig &d) {
    return d.layers * 2.0 * (static_cast<double>(d.kv_rows()) * p.kv_bytes + (p.kv_bytes == 1 ? d.kv_heads * kKvScaleBytes : 0));
  };
  b.kv_bytes_per_token = kv_per_token(t);
  {
    const double resident = b.kv_bytes_per_token * static_cast<double>(p.context) * p.seqs;
    row("talker KV (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot)", resident, resident,
        std::to_string(t.layers) + " layers, " + (p.kv_bytes == 1 ? "8-bit + scales" : "bf16") + "; dense attention reads every token per step");
  }
  {
    // the predictor restarts every frame: the talker's hidden and codes 0 .. code_groups - 2 as positions
    const double resident = kv_per_token(pr) * c_.code_groups * p.seqs;
    row("predictor KV (" + std::to_string(c_.code_groups) + " positions x " + std::to_string(p.seqs) + " slot)", resident, resident * frame_passes / 2,
        "a fresh cache per frame; the passes read half of it on average");
  }

  double resident = 0, step = 0;
  for (const auto &r : b.rows) {
    resident += r.resident_bytes;
    step += r.step_bytes;
  }
  b.resident_non_expert = resident;
  b.floor_ms = step / (p.bandwidth_gbs * 1e9) * 1e3;
  const double vram = p.vram_gib * (1ull << 30), reserve = p.reserve_gib * (1ull << 30);
  char buf[192];
  if (resident + reserve > vram)
    std::snprintf(buf, sizeof buf, "does NOT fit: %.2f GiB resident + %.2f reserve > %.2f GiB VRAM", resident / (1ull << 30), p.reserve_gib, p.vram_gib);
  else
    std::snprintf(buf, sizeof buf, "fits: %.2f GiB free after the reserve (room for %.0f more context tokens per slot)", (vram - reserve - resident) / (1ull << 30),
                  (vram - reserve - resident) / std::max(1.0, b.kv_bytes_per_token * p.seqs));
  b.notes.push_back(buf);
  b.notes.push_back("one decode step = one 80 ms frame: the talker once, the code predictor once per code after code 0");
  if (p.drafter) b.notes.push_back("no drafter in this family: --drafter ignored");
  b.notes.push_back("not modelled: activation scratch, the codec decoder's chunk buffers (covered by the reserve)");
  return b;
}

std::vector<model::DenseSpec> Qwen3Tts::dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const {
  require_one_card(p, "dense plan");
  using S = model::DenseSpec;
  std::vector<S> out;
  const S::Store mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  auto add = [&](std::string name, S::Split split, S::Store store, Component comp, int layer, std::vector<std::string> append = {}) {
    if (!ck.find(name)) throw std::runtime_error("qwen3_tts dense plan: missing " + name);
    for (const auto &a : append)
      if (!ck.find(a)) throw std::runtime_error("qwen3_tts dense plan: missing " + a);
    S sp;
    sp.name = std::move(name);
    sp.split = split;
    sp.store = store;
    sp.comp = comp;
    sp.layer = layer;
    sp.append = std::move(append);
    out.push_back(std::move(sp));
  };
  const auto R = S::Split::replicate;
  // One decoder stack's layers: q | k | v one matrix, gate | up one matrix, the norms as stored.
  auto add_stack = [&](const DecoderConfig &d, std::string (*name)(int, std::string_view), bool predictor) {
    for (int l = 0; l < d.layers; ++l) {
      const Component attn = predictor ? Component::mtp : Component::attention, mlp = predictor ? Component::mtp : Component::dense_mlp;
      const Component norm = predictor ? Component::mtp : Component::norm;
      add(name(l, "input_layernorm.weight"), R, S::Store::raw, norm, l);
      add(name(l, "post_attention_layernorm.weight"), R, S::Store::raw, norm, l);
      add(name(l, "self_attn.q_norm.weight"), R, S::Store::raw, attn, l);
      add(name(l, "self_attn.k_norm.weight"), R, S::Store::raw, attn, l);
      add(name(l, "self_attn.q_proj.weight"), R, mat, attn, l, {name(l, "self_attn.k_proj.weight"), name(l, "self_attn.v_proj.weight")});
      add(name(l, "self_attn.o_proj.weight"), R, mat, attn, l);
      add(name(l, "mlp.gate_proj.weight"), R, mat, mlp, l, {name(l, "mlp.up_proj.weight")});
      add(name(l, "mlp.down_proj.weight"), R, mat, mlp, l);
    }
  };
  const auto E = Component::embedding;
  add(talker_name("model.text_embedding.weight"), p.embed_on_host ? S::Split::host : R, S::Store::raw, E, -1);
  add(talker_name("text_projection.linear_fc1.weight"), R, mat, E, -1);
  add(talker_name("text_projection.linear_fc1.bias"), R, S::Store::raw, E, -1);
  add(talker_name("text_projection.linear_fc2.weight"), R, mat, E, -1);
  add(talker_name("text_projection.linear_fc2.bias"), R, S::Store::raw, E, -1);
  add(talker_name("model.codec_embedding.weight"), R, S::Store::raw, E, -1);
  add(talker_name("model.norm.weight"), R, S::Store::raw, Component::norm, -1);
  add(talker_name("codec_head.weight"), R, mat, Component::lm_head, -1);
  add_stack(c_.talker, talker_layer, false);
  const auto M = Component::mtp;
  add(predictor_name("small_to_mtp_projection.weight"), R, mat, M, -1);
  add(predictor_name("small_to_mtp_projection.bias"), R, S::Store::raw, M, -1);
  add(predictor_name("model.norm.weight"), R, S::Store::raw, M, -1);
  add_stack(c_.predictor, predictor_layer, true);
  for (int g = 0; g + 1 < c_.code_groups; ++g) {
    add(predictor_name("model.codec_embedding." + std::to_string(g) + ".weight"), R, S::Store::raw, M, -1);
    add(predictor_name("lm_head." + std::to_string(g) + ".weight"), R, mat, M, -1);
  }
  return out;
}

}  // namespace

model::ArchEntry entry() {
  return {
      "qwen3_tts",
      "Qwen3-TTS 12 Hz (qwen3_tts): a Qwen3 talker over text + codec inputs, a 5-layer code predictor for the frame's other codebooks, "
      "and the speech tokenizer's convolutional codec decoder; BF16",
      "Qwen3-TTS 1.7B VoiceDesign",
      "qwen3_tts",
      [](const ModelConfig &mc) {
        if (mc.model_type() == "qwen3_tts") return true;
        return std::ranges::any_of(mc.architectures(), [](const std::string &a) { return a == "Qwen3TTSForConditionalGeneration"; });
      },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Qwen3Tts>(Config::parse(mc)); },
      settings_profile,
      "text to speech, 1.7B, one card",
  };
}

}  // namespace xenithium::arch::qwen3_tts
