// Xenithium · a DFlash 2 / DSpine drafter's tensor placement (see dflash_plan.hpp).
#include "xenithium/arch/common/dflash_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::arch {

namespace {
// `name` is an I8 tensor with its `<name>_scale` beside it (compressed-tensors int8 channel weights)
bool is_ct_i8(const model::Checkpoint &ck, const std::string &name) {
  const model::TensorInfo *t = ck.find(name);
  return t && t->dtype == model::DType::i8 && ck.find(name + "_scale");
}
}  // namespace

std::vector<model::DenseSpec> dflash_dense_plan(const model::Checkpoint &ck, int layers, int dense_bytes, bool dspine) {
  using S = model::DenseSpec;
  if (dense_bytes != 1 && dense_bytes != 2 && dense_bytes != 4) throw std::invalid_argument("dflash plan: dense_bytes 1 (int8), 2 (bf16) or 4 (int4 by RTN)");
  const S::Store mat = dense_bytes == 2 ? S::Store::bf16 : S::Store::i8;
  const S::Store big = dense_bytes == 4 ? S::Store::w4r : mat;  // q, o, gate | up, down
  std::vector<S> out;
  auto add = [&](std::string name, S::Split split, S::Store store, int layer, std::vector<std::string> append = {}) {
    if (!ck.find(name)) throw std::runtime_error("dflash plan: missing " + name);
    for (const auto &a : append)
      if (!ck.find(a)) throw std::runtime_error("dflash plan: missing " + a);
    S sp;
    sp.name = std::move(name);
    sp.split = split;
    sp.store = store;
    sp.append = std::move(append);
    sp.comp = model::Component::mtp;
    sp.layer = layer;
    out.push_back(std::move(sp));
  };
  // A Linear: `.weight` (bf16 / f16) keeps `intended`; `.qweight` is the GPTQ int4 path the 27B body
  // and MTP already use. The store is keyed as `<module>.weight` so the drafter's lookups stay the same.
  auto add_mat = [&](const std::string &module, S::Split split, S::Store intended, int layer, std::vector<std::string> append_mods = {}) {
    if (is_ct_i8(ck, module + ".weight")) {  // compressed-tensors int8: stored as the codes and scales the file holds
      if (dense_bytes != 1)
        throw std::runtime_error("dflash plan: " + module + " is a compressed-tensors int8 Linear (I8 codes + weight_scale): it loads at dense_bytes 1 (int8 per row) only, not " +
                                 std::to_string(dense_bytes) + " (bf16 or int4 would round its codes again)");
      std::vector<std::string> ap;
      for (const auto &m : append_mods) {
        if (!is_ct_i8(ck, m + ".weight")) throw std::runtime_error("dflash plan: " + m + ".weight is not a compressed-tensors int8 Linear beside " + module + ".weight");
        ap.push_back(m + ".weight");
      }
      add(module + ".weight", split, S::Store::i8, layer, std::move(ap));
      out.back().ct_i8 = true;
      return;
    }
    const bool gptq = ck.find(module + ".qweight") && !ck.find(module + ".weight");
    if (!gptq && !ck.find(module + ".weight")) throw std::runtime_error("dflash plan: missing " + module + ".weight or .qweight");
    std::vector<std::string> ap;
    for (const auto &m : append_mods) {
      const bool a_q = ck.find(m + ".qweight") && !ck.find(m + ".weight");
      if (!a_q && !ck.find(m + ".weight")) throw std::runtime_error("dflash plan: missing " + m + ".weight or .qweight");
      if (a_q != gptq) throw std::runtime_error("dflash plan: mixed .weight / .qweight append on " + module);
      ap.push_back(m + (a_q ? ".qweight" : ".weight"));
    }
    if (!gptq) {
      add(module + ".weight", split, intended, layer, std::move(ap));
      return;
    }
    if (intended == S::Store::w4r) {
      add(module + ".qweight", split, S::Store::w4, layer, std::move(ap));  // already int4: pack into the W4 GEMM layout
    } else {
      add(module + ".qweight", split, S::Store::w4d, layer, std::move(ap));  // fc (and other dense-only mats): dequant to mat precision
      out.back().dense_bytes = intended == S::Store::bf16 ? 2 : 1;
    }
    out.back().w4_layout = S::W4Layout::gptq;
    out.back().key = module + ".weight";
  };
  add_mat("fc", S::Split::cols, mat, 0);
  add("hidden_norm.weight", S::Split::replicate, S::Store::raw, 0);
  add("norm.weight", S::Split::replicate, S::Store::raw, layers - 1);
  if (!dspine) add_mat("candidate_selector.hidden_projection", S::Split::replicate, mat, layers - 1);
  for (int l = 0; l < layers; ++l) {
    const std::string L = "layers." + std::to_string(l) + ".";
    add(L + "input_layernorm.weight", S::Split::replicate, S::Store::raw, l);
    add(L + "post_attention_layernorm.weight", S::Split::replicate, S::Store::raw, l);
    add_mat(L + "self_attn.q_proj", S::Split::rows, big, l);
    add_mat(L + "self_attn.k_proj", S::Split::rows, mat, l, {L + "self_attn.v_proj"});
    add_mat(L + "self_attn.o_proj", S::Split::cols, big, l);
    add(L + "self_attn.q_norm.weight", S::Split::replicate, S::Store::raw, l);
    add(L + "self_attn.k_norm.weight", S::Split::replicate, S::Store::raw, l);
    add_mat(L + "mlp.gate_proj", S::Split::rows, big, l, {L + "mlp.up_proj"});
    add_mat(L + "mlp.down_proj", S::Split::cols, big, l);
    if (dspine) continue;  // DSpine: no convolution (its bridge loads in DFlash::load_dspine)
    add_mat(L + "attention_conv.kernel_projection", S::Split::replicate, mat, l);
    add(L + "attention_conv.base_kernel", S::Split::replicate, S::Store::raw, l);
    add_mat(L + "mlp_conv.kernel_projection", S::Split::replicate, mat, l);
    add(L + "mlp_conv.base_kernel", S::Split::replicate, S::Store::raw, l);
  }
  return out;
}

namespace {
void quant_need(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("dflash config.json: quantization_config: " + what);
}
const json::Value &quant_obj(const json::Value &parent, const char *key, const std::string &where) {
  const json::Value *v = parent.get(key);
  quant_need(v && v->is_object(), where + " is missing or not an object");
  return *v;
}
}  // namespace

DFlashQuant dflash_quant_config(const json::Value &root) {
  using model::ModelConfig;
  DFlashQuant out;
  const json::Value *qp = root.get("quantization_config");
  if (!qp || qp->is_null()) return out;
  const json::Value &q = *qp;
  const std::string method = ModelConfig::str_or(q, "quant_method", "");
  if (method == "gptq") {
    quant_need(ModelConfig::need_int(q, "bits") == 4 && ModelConfig::need_int(q, "group_size") == kernels::kW4Group, "bits 4, group_size 128");
    const json::Value *sym = q.get("sym"), *act = q.get("desc_act");
    quant_need(sym && sym->is_bool() && sym->b, "sym true");
    quant_need(!act || !act->is_bool() || !act->b, "desc_act true (act order) is not implemented");
    out.kind = DFlashQuant::Kind::gptq;
    return out;
  }
  quant_need(method == "compressed-tensors", "quant_method gptq or compressed-tensors (got '" + method + "')");
  quant_need(ModelConfig::str_or(q, "format", "") == "int-quantized", "compressed-tensors format int-quantized (got '" + ModelConfig::str_or(q, "format", "") + "')");
  const json::Value &groups = quant_obj(q, "config_groups", "config_groups");
  quant_need(groups.obj.size() == 1, "one config group (group_0) expected, got " + std::to_string(groups.obj.size()));
  const json::Value &g = groups.obj.front().second;
  quant_need(g.is_object(), "config_groups.group_0 is not an object");
  quant_need(ModelConfig::str_or(g, "format", "int-quantized") == "int-quantized", "config_groups.group_0.format int-quantized");
  const json::Value *targets = g.get("targets");
  bool linear = false;
  if (targets && targets->is_array())
    for (const auto &t : targets->arr) linear |= t.is_string() && t.str == "Linear";
  quant_need(linear, "config_groups.group_0.targets names Linear");
  const json::Value &w = quant_obj(g, "weights", "config_groups.group_0.weights");
  quant_need(ModelConfig::str_or(w, "type", "") == "int" && ModelConfig::need_int(w, "num_bits") == 8, "weights: int, 8 bits (FP8 or other widths are not implemented)");
  quant_need(ModelConfig::str_or(w, "strategy", "") == "channel", "weights: strategy channel (group / tensor strategies are not implemented)");
  const json::Value *wsym = w.get("symmetric"), *wdyn = w.get("dynamic");
  quant_need(wsym && wsym->is_bool() && wsym->b, "weights: symmetric true");
  quant_need(!wdyn || !wdyn->is_bool() || !wdyn->b, "weights: dynamic true is not implemented");
  if (const json::Value *a = g.get("input_activations"); a && !a->is_null()) {
    quant_need(a->is_object(), "input_activations is not an object");
    quant_need(ModelConfig::str_or(*a, "type", "") == "int" && ModelConfig::need_int(*a, "num_bits") == 8, "input_activations: int, 8 bits");
    quant_need(ModelConfig::str_or(*a, "strategy", "") == "token", "input_activations: strategy token (one scale per row)");
    const json::Value *asym = a->get("symmetric"), *adyn = a->get("dynamic");
    quant_need(asym && asym->is_bool() && asym->b, "input_activations: symmetric true");
    quant_need(adyn && adyn->is_bool() && adyn->b, "input_activations: dynamic true (static activation scales are not implemented)");
    out.act_int8 = true;
  }
  if (const json::Value *og = g.get("output_activations"); og && !og->is_null()) quant_need(false, "output_activations are not implemented");
  out.kind = DFlashQuant::Kind::ct_int8;
  return out;
}

int64_t dflash_specials_row(const std::vector<int64_t> &eos) {
  if (eos.empty()) throw std::invalid_argument("dflash: a draft vocabulary needs the target's eos id");
  return *std::min_element(eos.begin(), eos.end()) / 64 * 64;
}

model::DenseSpec dflash_head_spec(const model::Checkpoint &target, int64_t vocab, int64_t specials, bool head_w4, int dense_bytes) {
  model::DenseSpec sp;
  sp.name = head_w4 ? "lm_head.qweight" : "lm_head.weight";  // the target's int4 head rows
  sp.key = "lm_head.weight";
  sp.split = model::DenseSpec::Split::rows;
  sp.store = head_w4 ? model::DenseSpec::Store::w4 : dense_bytes == 2 ? model::DenseSpec::Store::bf16 : model::DenseSpec::Store::i8;
  sp.w4_layout = model::DenseSpec::W4Layout::gptq;
  if (target.find("lm_head.biases")) {  // an affine int4 head (arch flint): its own rows, as the target reads them
    sp.name = "lm_head.weight";
    sp.store = model::DenseSpec::Store::w4;
    sp.w4_layout = model::DenseSpec::W4Layout::mlx;
    sp.w4_group = kernels::kW4AffGroup;
  }
  sp.row_ranges = {{0, vocab}, {specials, specials + 128}};
  sp.comp = model::Component::mtp;
  sp.layer = 0;
  if (!target.find(sp.name)) throw std::runtime_error("dflash: the target has no " + sp.name + " for the draft vocabulary");
  return sp;
}

int dflash_ring_rows(int window, int step_rows) { return (window + 2 * std::max(step_rows, kernels::kStepRows64) + 127) / 128 * 128; }

}  // namespace xenithium::arch
