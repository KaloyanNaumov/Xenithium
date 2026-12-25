// Muse Glimmer config.json -> typed Config. Kept in its own translation unit (only model/config.hpp
// and json.hpp are needed) so the parser is testable on the host without the SYCL tree.
#include "xenithium/arch/muse_glimmer/arch.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace xenithium::arch::muse_glimmer {

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("muse_glimmer config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

bool flag_true(const json::Value &obj, std::string_view key) {
  const json::Value *vvalue = obj.get(key);
  return vvalue && vvalue->is_bool() && vvalue->b;
}

}  // namespace

Config Config::parse(const model::ModelConfig &mc) {
  const json::Value &t = mc.text();  // text_config of the multimodal checkpoint
  Config c;

  const auto hidden = as_int(model::ModelConfig::need_int(t, "hidden_size"), "hidden_size");
  const auto layers = as_int(model::ModelConfig::need_int(t, "num_hidden_layers"), "num_hidden_layers");
  const auto inter = as_int(model::ModelConfig::need_int(t, "intermediate_size"), "intermediate_size");
  const auto vocab = model::ModelConfig::need_int(t, "vocab_size");
  const auto q_heads = as_int(model::ModelConfig::need_int(t, "num_attention_heads"), "num_attention_heads");
  const auto kv_heads = as_int(model::ModelConfig::int_or(t, "num_key_value_heads", q_heads), "num_key_value_heads");
  const auto head_dim = as_int(model::ModelConfig::int_or(t, "head_dim", q_heads > 0 ? hidden / q_heads : 0), "head_dim");
  const auto max_positions = model::ModelConfig::need_int(t, "max_position_embeddings");
  const double rms_eps = model::ModelConfig::need_num(t, "rms_norm_eps");
  const double post_eps = model::ModelConfig::need_num(t, "post_norm_eps");
  const double qk_scale = model::ModelConfig::need_num(t, "qk_scale_factor");
  const double softcap = model::ModelConfig::need_num(t, "final_logit_softcapping");
  const double multiplier = model::ModelConfig::need_num(t, "output_multiplier");
  const auto window = as_int(model::ModelConfig::need_int(t, "sliding_window"), "sliding_window");
  const std::string act = model::ModelConfig::need_str(t, "hidden_activation");
  if (flag_true(t, "attention_bias")) invariant("attention_bias true is not implemented");
  if (flag_true(t, "mlp_bias")) invariant("mlp_bias true is not implemented");
  if (model::ModelConfig::need_bool(t, "tie_word_embeddings")) invariant("tied embeddings are not implemented");
  if (act != "silu") invariant("hidden_activation '" + act + "' (only silu is implemented)");

  // Muse's layer pattern is explicit (sliding except every 4th layer, which is full / NoPE), and the
  // per-layer theta says the same thing: 500000 on sliding layers, 0 on the full ones.
  const json::Value *types = t.get("layer_types");
  if (!types || !types->is_array()) invariant("layer_types array missing");
  const json::Value *thetas = t.get("layer_rope_theta");
  if (!thetas || !thetas->is_array()) invariant("layer_rope_theta array missing");
  if (static_cast<int>(types->arr.size()) != layers || static_cast<int>(thetas->arr.size()) != layers)
    invariant("layer_types / layer_rope_theta length differs from num_hidden_layers");
  c.sliding.assign(static_cast<size_t>(layers), false);
  c.layer_rope_theta.resize(static_cast<size_t>(layers), 0);
  // In qwen35::Config full_attention means "softmax attention" (true) vs "GDN / linear attention"
  // (false): gdn.cpp:14 and attn.cpp:30 both branch on it. Muse has normal q/k/v/o attention on
  // every layer — sliding ones are still softmax, just windowed. Sliding vs full (and NoPE) is
  // carried by c.sliding / runtime.sliding + runtime.window, not by full_attention.
  c.runtime.full_attention.assign(static_cast<size_t>(layers), true);
  c.runtime.muse = true;  // selects the group-16 / weightless-norm / separate-gate path in phase 3
  c.runtime.muse_q_scale = static_cast<float>(qk_scale);
  c.runtime.muse_logit_cap = static_cast<float>(softcap);
  c.runtime.muse_out_mult = static_cast<float>(multiplier);
  c.runtime.muse_final_eps = static_cast<float>(post_eps);
  for (int l = 0; l < layers; ++l) {
    const auto &kind = types->arr[static_cast<size_t>(l)];
    const auto &theta = thetas->arr[static_cast<size_t>(l)];
    if (!kind.is_string() || !theta.is_number()) invariant("layer_types / layer_rope_theta entry " + std::to_string(l));
    const bool full = (l + 1) % 4 == 0, sliding = kind.str == "sliding_attention";
    if (sliding != !full) invariant("layer_types[" + std::to_string(l) + "] is not 'sliding except every 4th layer'");
    if (std::fabs(theta.num - (full ? 0.0 : 500000.0)) > 1e-6) invariant("layer_rope_theta[" + std::to_string(l) + "]");
    c.sliding[static_cast<size_t>(l)] = sliding;
    c.layer_rope_theta[static_cast<size_t>(l)] = theta.num;
  }
  const json::Value *rp = t.get("rope_parameters");
  const double rope_theta = rp && rp->get("rope_theta") && rp->get("rope_theta")->is_number()
                                ? rp->get("rope_theta")->num
                                : 500000.0;

  // Checkpoint format: the BF16 source has no quantization_config; a served checkpoint must be a
  // plain GPTQ int4 g128 symmetric export (the qwen35 dense convention, no repack needed).
  if (const json::Value *q = mc.root().get("quantization_config")) {
    c.quantized = true;
    c.w_method = model::ModelConfig::str_or(*q, "quant_method", "");
    if (c.w_method != "gptq") invariant("quantization_config.quant_method '" + c.w_method + "' (want gptq)");
    c.w_format = model::ModelConfig::str_or(*q, "format", "gptq");
    if (c.w_format.empty()) c.w_format = "gptq";
    if (c.w_format != "gptq") invariant("quantization_config.format '" + c.w_format + "' (want gptq)");
    if (model::ModelConfig::str_or(*q, "pack_dtype", "int32") != "int32") invariant("quantization_config.pack_dtype (want int32)");
    if (const json::Value *d = q->get("desc_act"); d && d->is_bool() && d->b) invariant("quantization_config.desc_act true is not implemented");
    c.w_bits = as_int(model::ModelConfig::need_int(*q, "bits"), "bits");
    c.w_group = as_int(model::ModelConfig::need_int(*q, "group_size"), "group_size");
    c.w_sym = model::ModelConfig::need_bool(*q, "sym");
    if (c.w_bits != 4 || c.w_group != 128 || !c.w_sym) invariant("weights must be symmetric int4, group 128");
  }

  // Vision tower. Phase 4 implements it; phase 1 parses and checks its geometry.
  if (const json::Value *v = mc.root().get("vision_config")) {
    c.vision_layers = as_int(model::ModelConfig::need_int(*v, "num_hidden_layers"), "vision num_hidden_layers");
    c.vision_hidden = as_int(model::ModelConfig::need_int(*v, "hidden_size"), "vision hidden_size");
    c.vision_heads = as_int(model::ModelConfig::need_int(*v, "num_attention_heads"), "vision num_attention_heads");
    c.vision_inter = as_int(model::ModelConfig::need_int(*v, "intermediate_size"), "vision intermediate_size");
    c.vision_patch = as_int(model::ModelConfig::need_int(*v, "patch_size"), "vision patch_size");
    c.vision_temporal = as_int(model::ModelConfig::need_int(*v, "patch_temporal"), "vision patch_temporal");
    c.vision_merge = as_int(model::ModelConfig::need_int(*v, "merge_size"), "vision merge_size");
    const json::Value *vt = v->get("layer_types");
    if (!vt || !vt->is_array() || static_cast<int>(vt->arr.size()) != c.vision_layers)
      invariant("vision_config.layer_types length differs from num_hidden_layers");
    for (const auto &kind : vt->arr)
      if (kind.is_string() && kind.str == "full_attention") ++c.vision_full_layers;
    c.vision_out_hidden = as_int(model::ModelConfig::need_int(mc.root(), "out_hidden_size"), "out_hidden_size");
    c.projector_hidden = as_int(model::ModelConfig::need_int(mc.root(), "projector_hidden_size"), "projector_hidden_size");
    c.image_token = as_int(model::ModelConfig::need_int(mc.root(), "image_token_id"), "image_token_id");
    c.video_token = as_int(model::ModelConfig::need_int(mc.root(), "video_token_id"), "video_token_id");
    // The exact Muse vision keys (pos_emb_height/width, layer_norm_eps, hidden_act, rope theta and the
    // per-layer full/window flags) are parsed into a Muse-only config; the flat fields above are kept
    // for the phase-1 gate. This does not touch the Qwen vision config in model/vision.hpp.
    c.vision = MuseVisionConfig::parse(mc);
  }

  if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads) invariant("num_attention_heads not a multiple of num_key_value_heads");
  if (head_dim != 128) invariant("head_dim 128 (kernel constant)");
  if (q_heads / kv_heads != 16) invariant("32 q / 2 kv heads (group 16) in this checkpoint");
  if (hidden % 128 || inter % 128 || (q_heads * head_dim) % 128) invariant("a Linear's input dim is not a multiple of 128");
  if (vocab % 32) invariant("vocab does not split into 16-row tiles per card");
  if (layers < 4 || window <= 0 || qk_scale <= 0 || softcap <= 0 || multiplier <= 0 || post_eps <= 0)
    invariant("invalid trunk geometry / scale / softcap / multiplier / post_norm_eps");
  if (c.vision_layers && (c.vision_hidden % c.vision_heads || c.vision_heads == 0 || c.vision_patch <= 0 || c.vision_temporal <= 0 ||
                          c.vision_merge <= 0 || c.vision_out_hidden <= 0 || c.projector_hidden <= 0))
    invariant("invalid vision geometry");

  // Fill the dense runtime's configuration with the Muse semantics. The separate q / gate
  // projections and the four-norm sandwich are handled by the new arch/runtime phases, so the
  // shared runtime fields stay conservative here.
  auto &r = c.runtime;
  r.prefix = kPrefix;
  r.norm_offset = true;  // centered norms: x_hat * (1 + w)
  r.qk_norm = true;  // weightless per-head q / k norms (the gain is applied separately)
  r.hidden = hidden;
  r.layers = layers;
  r.vocab = vocab;
  r.max_positions = max_positions;
  r.rms_eps = rms_eps;
  r.tie_embeddings = false;
  r.full_interval = 4;
  r.q_heads = q_heads;
  r.kv_heads = kv_heads;
  r.head_dim = head_dim;
  r.attn_output_gate = false;  // Muse has a separate gate_proj, not q | gate rows
  r.partial_rotary = 1.0;
  r.rope_theta = rope_theta;
  r.rope_type = "default";
  r.inter = inter;
  r.hidden_act = "silu";
  r.mtp_layers = 0;
  r.sliding = c.sliding;
  r.window = window;
  r.w_method = c.w_method;
  r.w_format = c.w_format;
  r.w_bits = c.w_bits;
  r.w_group = c.w_group;
  r.w_sym = c.w_sym;
  r.w_zero = !c.w_sym;
  c.bos = model::ModelConfig::int_or(t, "bos_token_id", -1);
  if (const json::Value *e = t.get("eos_token_id")) {
    if (e->is_array())
      for (const auto &v : e->arr) c.eos.push_back(static_cast<int64_t>(v.num));
    else if (e->is_number())
      c.eos.push_back(static_cast<int64_t>(e->num));
  }
  r.bos = c.bos;
  r.eos = c.eos;
  c.sliding_window = window;
  c.qk_scale_factor = qk_scale;
  c.final_logit_softcapping = softcap;
  c.output_multiplier = multiplier;
  c.post_norm_eps = post_eps;
  return c;
}

}  // namespace xenithium::arch::muse_glimmer
