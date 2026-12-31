// Host gate for the muse_glimmer config parser, arch selection and tensor roles (no SYCL needed).
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

#include "xenithium/arch/muse_glimmer/arch.hpp"
#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace fs = std::filesystem;
namespace mg = xenithium::arch::muse_glimmer;
namespace m = xenithium::model;

namespace {
int g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

void throws(const std::function<void()> &fn, const std::string &needle, const std::string &what) {
  try {
    fn();
    expect(false, what + " (no exception)");
  } catch (const std::exception &e) {
    expect(std::string(e.what()).find(needle) != std::string::npos, what + " (" + e.what() + ")");
  }
}

std::string fixture() {
  std::ifstream f("tests/data/muse-glimmer-1.5-30B-config.json");
  if (!f) throw std::runtime_error("missing tests/data/muse-glimmer-1.5-30B-config.json");
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Dir {
  fs::path path;
  Dir() : path(fs::temp_directory_path() / ("xenithium-test-muse-" + std::to_string(::getpid()))) {
    fs::create_directories(path);
  }
  ~Dir() { fs::remove_all(path); }
  void write(const std::string &json) {
    std::ofstream f(path / "config.json");
    f << json;
  }
  m::ModelConfig load() const { return m::ModelConfig::load(path.string()); }
};

std::string replace(const std::string &s, const std::string &from, const std::string &to) {
  const size_t at = s.find(from);
  if (at == std::string::npos) return s;
  return s.substr(0, at) + to + s.substr(at + from.size());
}
}  // namespace

int main() {
  try {
    const std::string json = fixture();
    Dir d;
    d.write(json);
    const auto mc = d.load();
    const auto c = mg::Config::parse(mc);

    expect(c.runtime.muse && !c.runtime.flint, "Muse runtime flag (not flint)");
    expect(c.runtime.layers == 52, "52 decoder layers");
    expect(c.runtime.hidden == 6656 && c.runtime.inter == 19968, "hidden 6656 / ff 19968");
    expect(c.runtime.vocab == 202048 && !c.runtime.tie_embeddings, "untied vocab 202048");
    expect(c.runtime.q_heads == 32 && c.runtime.kv_heads == 2 && c.runtime.head_dim == 128, "GQA 32/2 x 128");
    expect(c.sliding_window == 2048 && c.runtime.full_interval == 4, "sliding 2048, full every 4th layer");
    int full = 0, sliding = 0;
    for (int l = 0; l < c.runtime.layers; ++l) {
      // full_attention = softmax attention in the qwen35 runtime; every Muse layer is softmax.
      // Sliding vs full (NoPE) is the separate `sliding` flag the window kernels consume.
      const bool win = c.sliding[static_cast<size_t>(l)];
      expect(c.runtime.full_attention[l] && win == ((l + 1) % 4 != 0),
             "layer " + std::to_string(l) + (win ? " sliding" : " full") + " softmax attention");
      if (win) ++sliding; else ++full;
    }
    expect(full == 13 && sliding == 39, "13 full / 39 sliding layers");
    expect(c.layer_rope_theta[0] == 500000.0 && c.layer_rope_theta[3] == 0.0, "rope theta 500000 / NoPE on full");
    expect(c.qk_scale_factor == 3.87 && c.final_logit_softcapping == 20.0, "qk scale 3.87 / softcap 20");
    expect(std::fabs(c.output_multiplier - 0.19611613513818404) < 1e-12 && c.post_norm_eps == 1e-8,
           "output multiplier / post norm eps");
    expect(c.vision_layers == 50 && c.vision_hidden == 1536 && c.vision_heads == 16, "vision 50 x 1536 / 16 heads");
    expect(c.vision_patch == 14 && c.vision_temporal == 2 && c.vision_merge == 2 && c.vision_out_hidden == 6144,
           "vision patch 14 / temporal 2 / merge 2 -> 6144");
    expect(c.projector_hidden == 4096, "projector hidden 4096");
    expect(c.vision_inter == 8960 && c.image_token == 200092 && c.video_token == 200091,
           "vision ff 8960 / image token 200092 / video token 200091");
    expect(c.vision_full_layers == 13, "13 full vision layers (every 4th + final layer 49)");
    expect(!c.quantized, "BF16 source config detected (not quantized yet)");

    const auto e = mg::entry();
    expect(e.matches(mc) && e.create(mc)->id() == "muse_glimmer", "arch entry selects muse_glimmer");
    const auto arch = e.create(mc);
    expect(arch->classify("lm_head.weight").comp == m::Component::lm_head, "classify lm_head");
    expect(arch->classify("model.language_model.embed_tokens.weight").comp == m::Component::embedding, "classify embedding");
    expect(arch->classify("model.language_model.layers.7.self_attn.q_proj.qweight").comp == m::Component::attention,
           "classify attention with layer 7");
    expect(arch->classify("model.language_model.layers.7.mlp.down_proj.qweight").comp == m::Component::dense_mlp,
           "classify dense MLP");
    expect(arch->classify("model.vision_tower.layers.0.attn.q_proj.weight").comp == m::Component::vision,
           "classify vision tower");
    expect(arch->classify("model.language_model.layers.3.input_layernorm.weight").comp == m::Component::norm,
           "classify norm");
    expect(arch->classify("model.vision_projection.weight").comp == m::Component::vision, "classify vision projection");
    expect(arch->classify("model.language_model.layers.51.mlp.down_proj.qweight").layer == 51,
           "classify layer 51");

    // validate / budget / dense_plan on a checkpoint with no tensors: the diagnostics must name what is
    // absent, and budget must reject a card count the heads cannot split over.
    const m::Checkpoint empty;
    const auto bad = arch->validate(empty, nullptr);
    bool unquantized = false, missing_embed = false;
    for (const auto &s : bad) {
      unquantized |= s.find("no quantization_config") != std::string::npos;
      missing_embed |= s.find("model.language_model.embed_tokens.weight") != std::string::npos;
    }
    expect(unquantized && missing_embed, "validate names the unquantized state and the missing embedding");

    m::DeployParams p;
    p.cards = 2;
    p.dense_bytes = 1;
    p.kv_bytes = 1;
    p.context = 8192;
    const auto b = arch->budget(empty, p);
    expect(b.rows.size() == 2 && b.kv_bytes_per_token > 0, "budget: dense weights + KV rows");
    p.cards = 3;
    throws([&] { arch->budget(empty, p); }, "do not split", "budget refuses 3 cards for 32 q heads");
    p.cards = 2;
    p.dense_bytes = 3;
    throws([&] { arch->budget(empty, p); }, "dense_bytes", "budget refuses dense_bytes 3");
    p.dense_bytes = 1;
    throws([&] { arch->dense_plan(empty, p); }, "missing", "dense_plan refuses an empty checkpoint");

    // --lm-head int4-rescore on a bf16 head (the GPTQ export's): int4 rows made at load, the int8 rows beside them.
    // With the checkpoint's own int4 rows, those.
    using S = m::DenseSpec;
    const auto head_plan = [&](const std::vector<std::string> &tensors, bool rescore) {
      std::string hdr = "{", data(2 * tensors.size(), '\0');
      for (size_t i = 0; i < tensors.size(); ++i)
        hdr += (i ? ",\"" : "\"") + tensors[i] + "\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[" + std::to_string(2 * i) + "," + std::to_string(2 * i + 2) + "]}";
      hdr += "}";
      const uint64_t len = hdr.size();
      std::ofstream f(d.path / "model.safetensors", std::ios::binary);
      f.write(reinterpret_cast<const char *>(&len), sizeof len);
      f << hdr << data;
      f.close();
      S norm, head;
      norm.name = "model.language_model.norm.weight";
      head.name = "lm_head.weight", head.split = S::Split::rows, head.store = S::Store::i8, head.w4_layout = S::W4Layout::gptq;
      std::vector<S> plan = {norm, head};
      xenithium::arch::qwen35::set_int4_lm_head(plan, m::Checkpoint::open(d.path.string()), rescore);
      return plan;
    };
    const auto made = head_plan({"lm_head.weight"}, true);
    expect(made.size() == 3 && made[0].name == "model.language_model.norm.weight" && made[0].store == S::Store::raw, "int4 head: the other tensors stay");
    expect(made[1].name == "lm_head.weight" && made[1].key == "lm_head.weight" && made[1].store == S::Store::w4r && made[1].w4_mse && made[1].w4_layout == S::W4Layout::ct &&
               made[1].split == S::Split::rows, "int4-rescore without lm_head.qweight: int4 rows from lm_head.weight at load");
    expect(made[2].name == "lm_head.weight" && made[2].key == xenithium::arch::qwen35::kHeadI8Key && made[2].store == S::Store::i8 && made[2].split == S::Split::rows,
           "int4-rescore without lm_head.qweight: the int8 rows beside them");
    const auto own = head_plan({"lm_head.weight", "lm_head.qweight"}, true);
    expect(own.size() == 3 && own[1].name == "lm_head.qweight" && own[1].store == S::Store::w4 && own[1].w4_layout == S::W4Layout::gptq && !own[1].w4_mse &&
               own[2].name == "lm_head.weight" && own[2].store == S::Store::i8, "int4-rescore with lm_head.qweight: the checkpoint's int4 rows");
    const auto plain = head_plan({"lm_head.weight", "lm_head.qweight"}, false);
    expect(plain.size() == 2 && plain[1].name == "lm_head.qweight" && plain[1].key == "lm_head.weight" && plain[1].store == S::Store::w4, "int4: one head, the checkpoint's int4 rows");

    // A served checkpoint must be a plain GPTQ int4 g128 symmetric export. quantization_config lives at the
    // top level (sibling of text_config), so anchor the insertion on the root model_type, not bos_token_id.
    const std::string anchor = "\"model_type\": \"muse_glimmer\",";
    d.write(replace(json, anchor,
                    "\"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, \"group_size\": 128, \"sym\": true}, " + anchor));
    expect(mg::Config::parse(d.load()).quantized, "GPTQ quantization_config accepted");
    d.write(replace(json, anchor,
                    "\"quantization_config\": {\"quant_method\": \"compressed-tensors\"}, " + anchor));
    throws([&] { mg::Config::parse(d.load()); }, "quant_method 'compressed-tensors'", "compressed-tensors refused");
    d.write(replace(json, anchor,
                    "\"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, \"group_size\": 128, \"sym\": false}, " + anchor));
    throws([&] { mg::Config::parse(d.load()); }, "symmetric int4", "asymmetric GPTQ refused");

    // Break the explicit layer pattern and the vision geometry.
    d.write(replace(json, "\"sliding_attention\",\n      \"sliding_attention\",\n      \"sliding_attention\",\n      \"full_attention\"",
                    "\"full_attention\",\n      \"sliding_attention\",\n      \"sliding_attention\",\n      \"full_attention\""));
    throws([&] { mg::Config::parse(d.load()); }, "layer_types", "wrong layer pattern refused");
  } catch (const std::exception &e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 2;
  }
  std::printf("\n%s (%d failure(s))\n", g_fail ? "FAILED" : "OK", g_fail);
  return g_fail ? 1 : 0;
}
