// Xenithium · Qwen3-TTS config.json + speech_tokenizer/config.json -> typed Config, and the codec decoder's tensor
// list. Host only (model/config.hpp and json), so the parser is testable without the SYCL tree.
#include "xenithium/arch/qwen3_tts/arch.hpp"

#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen3_tts {

namespace {

using model::ModelConfig;

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("qwen3_tts config: " + what); }

int as_int(int64_t v, const std::string &key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(key + " out of range (" + std::to_string(v) + ")");
  return static_cast<int>(v);
}

bool flag_true(const json::Value &obj, std::string_view key) {
  const json::Value *v = obj.get(key);
  return v && v->is_bool() && v->b;
}

const json::Value &need_object(const json::Value &obj, std::string_view key, std::string_view where) {
  const json::Value *v = obj.get_object(key);
  if (!v) invariant(std::string(where) + std::string(key) + " missing or not an object");
  return *v;
}

// The fields both decoder stacks share. `where` prefixes error messages ("talker_config.").
DecoderConfig parse_decoder(const json::Value &t, const std::string &where) {
  DecoderConfig d;
  auto int_key = [&](const char *key) { return as_int(ModelConfig::need_int(t, key), where + key); };
  d.layers = int_key("num_hidden_layers");
  d.hidden = int_key("hidden_size");
  d.inter = int_key("intermediate_size");
  d.q_heads = int_key("num_attention_heads");
  d.kv_heads = as_int(ModelConfig::int_or(t, "num_key_value_heads", d.q_heads), where + "num_key_value_heads");
  d.head_dim = as_int(ModelConfig::int_or(t, "head_dim", d.q_heads > 0 ? d.hidden / d.q_heads : 0), where + "head_dim");
  d.vocab = ModelConfig::need_int(t, "vocab_size");
  d.max_positions = ModelConfig::need_int(t, "max_position_embeddings");
  d.rms_eps = ModelConfig::need_num(t, "rms_norm_eps");
  d.rope_theta = ModelConfig::need_num(t, "rope_theta");
  if (flag_true(t, "attention_bias")) invariant(where + "attention_bias true is not implemented");
  if (flag_true(t, "use_sliding_window")) invariant(where + "use_sliding_window true is not implemented");
  if (const std::string act = ModelConfig::need_str(t, "hidden_act"); act != "silu") invariant(where + "hidden_act '" + act + "' (only silu is implemented)");
  if (d.q_heads <= 0 || d.kv_heads <= 0 || d.q_heads % d.kv_heads) invariant(where + "num_attention_heads is not a multiple of num_key_value_heads");
  if (d.head_dim <= 0 || d.head_dim % 2) invariant(where + "head_dim must be even (the rope rotates halves)");
  return d;
}

// The talker's rope: interleaved M-RoPE whose sections cover the rotated half of a head. With equal temporal, height
// and width positions (every TTS position) each frequency's angle is the same position times that frequency, so it is
// the 1-D rope; only the sections' sum is checked.
void check_talker_rope(const json::Value &t, const DecoderConfig &d) {
  const json::Value *rs = t.get("rope_scaling");
  if (!rs || rs->is_null()) return;
  if (!rs->is_object()) invariant("talker_config.rope_scaling is not an object");
  const std::string type = ModelConfig::str_or(*rs, "rope_type", ModelConfig::str_or(*rs, "type", "default"));
  if (type != "default") invariant("talker_config.rope_scaling type '" + type + "' (only the plain rope is implemented)");
  if (!rs->get("mrope_section")) return;
  const auto sections = ModelConfig::need_ints(*rs, "mrope_section");
  if (std::accumulate(sections.begin(), sections.end(), int64_t{0}) != d.head_dim / 2)
    invariant("talker_config.rope_scaling.mrope_section does not sum to head_dim / 2 (" + std::to_string(d.head_dim / 2) + ")");
}

CodecIds parse_codec_ids(const json::Value &t) {
  CodecIds c;
  c.pad = ModelConfig::need_int(t, "codec_pad_id");
  c.bos = ModelConfig::need_int(t, "codec_bos_id");
  c.eos = ModelConfig::need_int(t, "codec_eos_token_id");
  c.think = ModelConfig::need_int(t, "codec_think_id");
  c.nothink = ModelConfig::need_int(t, "codec_nothink_id");
  c.think_bos = ModelConfig::need_int(t, "codec_think_bos_id");
  c.think_eos = ModelConfig::need_int(t, "codec_think_eos_id");
  for (const auto &m : need_object(t, "codec_language_id", "talker_config.").obj) {
    if (!m.second.is_int()) invariant("talker_config.codec_language_id." + m.first + " is not an integer");
    c.languages.emplace_back(m.first, static_cast<int64_t>(m.second.num));
  }
  return c;
}

std::vector<int> need_ints32(const json::Value &obj, const std::string &key) {
  std::vector<int> out;
  for (const int64_t v : ModelConfig::need_ints(obj, key)) out.push_back(as_int(v, key));
  return out;
}

CodecDecoderConfig parse_codec_decoder(const ModelConfig &st) {
  const json::Value &root = st.root();
  if (const std::string type = st.model_type(); type != "qwen3_tts_tokenizer_12hz")
    invariant("speech_tokenizer model_type '" + type + "' (want qwen3_tts_tokenizer_12hz)");
  const json::Value &d = need_object(root, "decoder_config", "speech_tokenizer ");
  const std::string where = "speech_tokenizer decoder_config.";
  auto int_key = [&](const char *key) { return as_int(ModelConfig::need_int(d, key), where + key); };
  CodecDecoderConfig c;
  c.quantizers = int_key("num_quantizers");
  c.semantic_quantizers = int_key("num_semantic_quantizers");
  c.codebook_size = int_key("codebook_size");
  c.codebook_dim = int_key("codebook_dim");
  c.latent_dim = int_key("latent_dim");
  c.decoder_dim = int_key("decoder_dim");
  c.hidden = int_key("hidden_size");
  c.inter = int_key("intermediate_size");
  c.layers = int_key("num_hidden_layers");
  c.heads = int_key("num_attention_heads");
  c.kv_heads = int_key("num_key_value_heads");
  c.head_dim = int_key("head_dim");
  c.sliding_window = int_key("sliding_window");
  c.rms_eps = ModelConfig::need_num(d, "rms_norm_eps");
  c.rope_theta = ModelConfig::need_num(d, "rope_theta");
  c.upsampling_ratios = need_ints32(d, "upsampling_ratios");
  c.upsample_rates = need_ints32(d, "upsample_rates");
  c.sample_rate = as_int(ModelConfig::need_int(root, "output_sample_rate"), "speech_tokenizer output_sample_rate");
  c.samples_per_frame = as_int(ModelConfig::need_int(root, "decode_upsample_rate"), "speech_tokenizer decode_upsample_rate");
  if (flag_true(d, "attention_bias")) invariant(where + "attention_bias true is not implemented");
  if (const std::string act = ModelConfig::need_str(d, "hidden_act"); act != "silu") invariant(where + "hidden_act '" + act + "' (only silu is implemented)");
  if (c.semantic_quantizers != 1 || c.quantizers <= c.semantic_quantizers)
    invariant(where + "want one semantic quantizer and at least one acoustic (num_semantic_quantizers " + std::to_string(c.semantic_quantizers) + ")");
  if (c.codebook_dim % 2) invariant(where + "codebook_dim must be even (each codebook stores codebook_dim / 2 values)");
  if (c.heads != c.kv_heads) invariant(where + "num_key_value_heads differs from num_attention_heads (grouped attention is not implemented)");
  const size_t blocks = c.upsample_rates.size();
  constexpr size_t kMaxBlocks = 30;  // decoder_dim is an int: at most 30 halvings leave a channel
  if (blocks == 0 || blocks > kMaxBlocks || c.decoder_dim % (1 << blocks) != 0)
    invariant(where + "decoder_dim " + std::to_string(c.decoder_dim) + " does not halve over every one of the " + std::to_string(blocks) + " upsample blocks");
  int64_t total = 1;
  for (const int r : c.upsampling_ratios) total *= r;
  for (const int r : c.upsample_rates) total *= r;
  if (total != c.samples_per_frame)
    invariant(where + "the ratios and rates multiply to " + std::to_string(total) + ", decode_upsample_rate is " + std::to_string(c.samples_per_frame));
  return c;
}

}  // namespace

Config Config::parse(const ModelConfig &mc) {
  const json::Value &root = mc.root();
  Config c;
  c.model_kind = ModelConfig::need_str(root, "tts_model_type");
  if (c.model_kind != "voice_design")
    invariant("tts_model_type '" + c.model_kind + "' is not served (voice_design is; voice cloning needs the speech encoder)");
  if (const std::string tok = ModelConfig::need_str(root, "tokenizer_type"); tok != "qwen3_tts_tokenizer_12hz")
    invariant("tokenizer_type '" + tok + "' (want qwen3_tts_tokenizer_12hz)");
  c.im_start = ModelConfig::need_int(root, "im_start_token_id");
  c.im_end = ModelConfig::need_int(root, "im_end_token_id");
  c.assistant = ModelConfig::need_int(root, "assistant_token_id");
  c.tts_bos = ModelConfig::need_int(root, "tts_bos_token_id");
  c.tts_eos = ModelConfig::need_int(root, "tts_eos_token_id");
  c.tts_pad = ModelConfig::need_int(root, "tts_pad_token_id");

  const json::Value &t = need_object(root, "talker_config", "");
  c.talker = parse_decoder(t, "talker_config.");
  check_talker_rope(t, c.talker);
  c.code_groups = as_int(ModelConfig::need_int(t, "num_code_groups"), "talker_config.num_code_groups");
  c.text_hidden = as_int(ModelConfig::need_int(t, "text_hidden_size"), "talker_config.text_hidden_size");
  c.text_vocab = ModelConfig::need_int(t, "text_vocab_size");
  c.codec = parse_codec_ids(t);

  const json::Value &p = need_object(t, "code_predictor_config", "talker_config.");
  c.predictor = parse_decoder(p, "code_predictor_config.");
  if (const json::Value *types = p.get("layer_types"); types && types->is_array())
    for (const auto &lt : types->arr)
      if (!lt.is_string() || lt.str != "full_attention") invariant("code_predictor_config.layer_types holds '" + lt.str + "' (only full_attention is implemented)");
  if (ModelConfig::int_or(p, "num_code_groups", c.code_groups) != c.code_groups) invariant("code_predictor_config.num_code_groups differs from the talker's");
  if (flag_true(p, "tie_word_embeddings")) invariant("code_predictor_config.tie_word_embeddings true is not implemented");

  c.codec_dir = (std::filesystem::path(mc.dir()) / kCodecDir).string();
  if (!std::filesystem::exists(c.codec_dir + "/config.json")) invariant("no speech tokenizer: " + c.codec_dir + "/config.json is missing");
  c.codec_decoder = parse_codec_decoder(ModelConfig::load(c.codec_dir));

  // ---- invariants the runtime relies on ----
  if (c.code_groups < 2) invariant("talker_config.num_code_groups must be at least 2");
  if (c.code_groups != c.codec_decoder.quantizers)
    invariant("num_code_groups " + std::to_string(c.code_groups) + " differs from the speech tokenizer's num_quantizers " + std::to_string(c.codec_decoder.quantizers));
  if (c.predictor.vocab != c.codec_decoder.codebook_size) invariant("code_predictor_config.vocab_size differs from the speech tokenizer's codebook_size");
  if (c.talker.vocab <= c.predictor.vocab) invariant("talker_config.vocab_size must hold the codebook and the control ids");
  for (const int64_t id : {c.codec.pad, c.codec.bos, c.codec.eos, c.codec.think, c.codec.nothink, c.codec.think_bos, c.codec.think_eos})
    if (id < c.predictor.vocab || id >= c.talker.vocab) invariant("a codec control id (" + std::to_string(id) + ") lies outside the control range of talker_config.vocab_size");
  for (const auto &[name, id] : c.codec.languages)
    if (id < c.predictor.vocab || id >= c.talker.vocab) invariant("codec_language_id." + name + " lies outside the control range");
  for (const int64_t id : {c.im_start, c.im_end, c.assistant, c.tts_bos, c.tts_eos, c.tts_pad})
    if (id < 0 || id >= c.text_vocab) invariant("a text-track id (" + std::to_string(id) + ") lies outside text_vocab_size");
  return c;
}

namespace {

// The reach is walked back from a frame's first sample one op at a time, in whole positions at each op's own rate.
// A stride-s transposed conv's output n reads inputs floor(n / s) - (taps - 1) .. floor(n / s); a frame's first sample
// sits at a multiple of every stride above it, so `behind` output positions need ceil(behind / s) + taps - 1 input
// positions. (Summing frame fractions instead drops those ceilings and comes out short.)
[[nodiscard]] constexpr int behind_through_stride(int behind, int stride, int kernel) {
  const int taps = (kernel - 1) / stride + 1;  // the taps one output phase reads
  return (behind + stride - 1) / stride + taps - 1;
}

// Positions behind a frame's first latent position (at the last upsampling stage's rate, where decoder.0 reads) that
// the convolutional part reads.
[[nodiscard]] int deep_reach_positions(const CodecDecoderConfig &c) {
  int dilations = 0;
  for (const int d : kResidualDilations) dilations += d;
  const int units = (kWaveConvKernel - 1) * dilations;  // a block's residual units run one after another: their reaches add
  int behind = kWaveConvKernel - 1;                     // the last conv, at the waveform's rate
  for (size_t b = c.upsample_rates.size(); b-- > 0;) {
    behind += units;
    behind = behind_through_stride(behind, c.upsample_rates[b], kBlockKernelPerStride * c.upsample_rates[b]);
  }
  return behind + (kWaveConvKernel - 1);  // decoder.0
}

[[nodiscard]] int latent_rate(const CodecDecoderConfig &c) {
  int rate = 1;
  for (const int r : c.upsampling_ratios) rate *= r;
  return rate;
}

}  // namespace

int codec_deep_context(const CodecDecoderConfig &c) {
  const int rate = latent_rate(c);
  return (deep_reach_positions(c) + rate - 1) / rate;
}

int codec_left_context(const CodecDecoderConfig &c) {
  // The convolutional part's reach, then back through the upsampling stages (a ConvNeXt depthwise conv at the stage's
  // output rate, then its transposed conv, kernel = stride) to the frame rate, then the transformer and the
  // pre-convolution. Every transformer layer widens the reach by its whole window (each one attends the last `window`
  // positions of what the layer before it already mixed), so the layers' share is layers x (window - 1) - by far the
  // largest term. The host gate measures the reach on the network, not just on this walk.
  int behind = deep_reach_positions(c);
  for (size_t s = c.upsampling_ratios.size(); s-- > 0;) {
    behind += kConvNextKernel - 1;
    behind = behind_through_stride(behind, c.upsampling_ratios[s], c.upsampling_ratios[s]);
  }
  return behind + c.layers * (c.sliding_window - 1) + (kPreConvKernel - 1);
}

std::vector<CodecTensor> codec_decoder_tensors(const CodecDecoderConfig &c) {
  std::vector<CodecTensor> out;
  auto add = [&](std::string name, std::vector<int64_t> shape) { out.push_back({std::move(name), std::move(shape)}); };
  const int64_t vq = c.vq_dim(), cb = c.codebook_dim, cs = c.codebook_size, lat = c.latent_dim, H = c.hidden;
  // Split RVQ: the semantic codebook(s) and the acoustic ones, each group with its 1x1 output projection.
  for (const auto &[group, count] : {std::pair{"rvq_first", c.semantic_quantizers}, std::pair{"rvq_rest", c.quantizers - c.semantic_quantizers}}) {
    const std::string q = std::string("decoder.quantizer.") + group + ".";
    add(q + "output_proj.weight", {cb, vq, 1});
    for (int i = 0; i < count; ++i) {
      const std::string book = q + "vq.layers." + std::to_string(i) + "._codebook.";
      add(book + "cluster_usage", {cs});
      add(book + "embedding_sum", {cs, vq});
    }
  }
  add("decoder.pre_conv.conv.weight", {lat, cb, kPreConvKernel});
  add("decoder.pre_conv.conv.bias", {lat});
  const std::string tr = "decoder.pre_transformer.";
  const int64_t qkv = static_cast<int64_t>(c.heads) * c.head_dim;
  add(tr + "input_proj.weight", {H, lat});
  add(tr + "input_proj.bias", {H});
  add(tr + "output_proj.weight", {lat, H});
  add(tr + "output_proj.bias", {lat});
  add(tr + "norm.weight", {H});
  for (int l = 0; l < c.layers; ++l) {
    const std::string L = tr + "layers." + std::to_string(l) + ".";
    for (const char *norm : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn_layer_scale.scale", "mlp_layer_scale.scale"}) add(L + norm, {H});
    for (const char *proj : {"q_proj", "k_proj", "v_proj"}) add(L + "self_attn." + proj + ".weight", {qkv, H});
    add(L + "self_attn.o_proj.weight", {H, qkv});
    add(L + "mlp.gate_proj.weight", {c.inter, H});
    add(L + "mlp.up_proj.weight", {c.inter, H});
    add(L + "mlp.down_proj.weight", {H, c.inter});
  }
  // Upsampling stages: a transposed conv (weight [in][out][k], kernel = stride = the ratio) then a ConvNeXt block over
  // the latent channels (depthwise conv, LayerNorm, pointwise expand / project, a learned gamma).
  const int64_t expanded = static_cast<int64_t>(kConvNextExpand) * lat;
  for (size_t s = 0; s < c.upsampling_ratios.size(); ++s) {
    const std::string U = "decoder.upsample." + std::to_string(s) + ".";
    add(U + "0.conv.weight", {lat, lat, c.upsampling_ratios[s]});
    add(U + "0.conv.bias", {lat});
    add(U + "1.dwconv.conv.weight", {lat, 1, kConvNextKernel});
    add(U + "1.dwconv.conv.bias", {lat});
    for (const char *v : {"1.norm.weight", "1.norm.bias", "1.gamma", "1.pwconv2.bias"}) add(U + v, {lat});
    add(U + "1.pwconv1.weight", {expanded, lat});
    add(U + "1.pwconv1.bias", {expanded});
    add(U + "1.pwconv2.weight", {lat, expanded});
  }
  // decoder.decoder: [0] conv latent -> decoder_dim, [1..B] the upsampling blocks (SnakeBeta, transposed conv, the
  // residual units: SnakeBeta, dilated conv, SnakeBeta, 1x1 conv), [B+1] SnakeBeta, [B+2] conv to one channel.
  add("decoder.decoder.0.conv.weight", {c.decoder_dim, lat, kWaveConvKernel});
  add("decoder.decoder.0.conv.bias", {c.decoder_dim});
  const int blocks = static_cast<int>(c.upsample_rates.size());
  for (int b = 0; b < blocks; ++b) {
    const std::string B = "decoder.decoder." + std::to_string(b + 1) + ".block.";
    const int64_t in = c.decoder_dim >> b, out_ch = c.block_out(b);
    add(B + "0.alpha", {in});
    add(B + "0.beta", {in});
    add(B + "1.conv.weight", {in, out_ch, kBlockKernelPerStride * c.upsample_rates[static_cast<size_t>(b)]});
    add(B + "1.conv.bias", {out_ch});
    for (size_t u = 0; u < kResidualDilations.size(); ++u) {
      const std::string R = B + std::to_string(u + 2) + ".";  // after the activation [0] and the transposed conv [1]
      for (const char *v : {"act1.alpha", "act1.beta", "act2.alpha", "act2.beta", "conv1.conv.bias", "conv2.conv.bias"}) add(R + v, {out_ch});
      add(R + "conv1.conv.weight", {out_ch, out_ch, kWaveConvKernel});
      add(R + "conv2.conv.weight", {out_ch, out_ch, 1});
    }
  }
  const int64_t last = c.block_out(blocks - 1);
  add("decoder.decoder." + std::to_string(blocks + 1) + ".alpha", {last});
  add("decoder.decoder." + std::to_string(blocks + 1) + ".beta", {last});
  add("decoder.decoder." + std::to_string(blocks + 2) + ".conv.weight", {1, last, kWaveConvKernel});
  add("decoder.decoder." + std::to_string(blocks + 2) + ".conv.bias", {1});
  return out;
}

}  // namespace xenithium::arch::qwen3_tts
