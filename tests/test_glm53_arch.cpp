// Xenithium · GLM-5.3-Flash arch module gate (host only): config.json parsing and its checks; the tensor roles of every
// real GGUF name (tests/data/glm53/tensors.tsv); validate, the dense plan and the budget on a synthetic checkpoint made
// from that list as the store writes it (shape = the GGUF dims reversed, matrices BF16, vectors and small tables F32). The synthetic shard is one sparse file: a real header, no tensor data written (about 18 GB of holes).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/kernels/attention/mla_ref.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"
#include "../src/arch/glm53/prompt_group_memory.hpp"

namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace g = xenithium::arch::glm53;
namespace json = xenithium::json;
using m::Component;

namespace {

int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
bool throws(const std::function<void()> &f, std::string *msg = nullptr) {
  try {
    f();
  } catch (const std::exception &e) {
    if (msg) *msg = e.what();
    return true;
  }
  return false;
}

const fs::path kData = fs::path(XENITHIUM_SOURCE_DIR) / "tests/data/glm53";

fs::path scratch(const std::string &tag) {
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ("xen-test-glm53-" + tag + "-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

void write_file(const fs::path &p, const std::string &text) { std::ofstream(p, std::ios::binary) << text; }

// ---- the real tensor list: name, GGUF type, GGUF dims (ne0 first) ----
struct Row {
  std::string name, type;
  std::vector<int64_t> dims;
};
std::vector<Row> read_tsv() {
  std::ifstream in(kData / "tensors.tsv");
  std::vector<Row> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line);
    Row r;
    std::string dims;
    std::getline(ls, r.name, '\t');
    std::getline(ls, r.type, '\t');
    std::getline(ls, dims, '\t');
    std::istringstream ds(dims);
    for (std::string d; std::getline(ds, d, 'x');) r.dims.push_back(std::stoll(d));
    out.push_back(std::move(r));
  }
  return out;
}
int block_of(const std::string &name) { return name.rfind("blk.", 0) == 0 ? std::stoi(name.substr(4)) : -1; }
std::string rest_of(const std::string &name) { return block_of(name) < 0 ? name : name.substr(name.find('.', 4) + 1); }
bool is_expert(const std::string &name) { return name.find("_exps.") != std::string::npos; }
bool ends_with(const std::string &s, const std::string &e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }
// Vectors and small tables stay F32 (norm weights, biases, ssm_a, ssm_dt, ssm_conv1d_*, ssm_norm, hc_*_base,
// hc_*_scale, exp_probs_b, indexer.k_norm.*, indexer_compressor_ape); every other tensor is a BF16 matrix.
bool small_table(const std::string &rest) {
  for (const char *e : {"norm.weight", ".bias", "ssm_a", "conv1d_q.weight", "conv1d_k.weight", "conv1d_v.weight", "_base.weight", "_scale.weight",
                        "indexer_compressor_ape.weight"})
    if (ends_with(rest, e)) return true;
  return false;
}

std::unique_ptr<m::Arch> open_fixture() { return m::open_arch(m::ModelConfig::load(kData.string())); }

void prompt_group_budget() {
  namespace k = xenithium::kernels;
  const auto cfg = g::Config::parse(m::ModelConfig::load(kData.string()));
  const int rows = g::kDefaultPromptGroupRows;
  const int chunks = rows / k::kStepRows32;
  const auto layout = k::iq_tp_layout(cfg.hidden, cfg.moe_inter, 4, k::IqType::iq4_xs, k::IqType::q6_k);
  // Device scratch for the TP4 512-row expert pass with the shared expert split over four cards.
  constexpr size_t scratch = 48807072;
  const size_t base = g::kPromptGroupStateBytes + chunks * g::prompt_chunk_bytes(k::kStepRows32, cfg.hidden, cfg.hc_width());
  const size_t fixed = g::prompt_stream_fixed_bytes(rows, cfg.hidden, cfg.experts, cfg.moe_layers(), cfg.topk, scratch, true);
  const size_t budget = static_cast<size_t>(g::kDefaultPromptGroupMiB) << 20;
  const size_t room = budget > base + fixed ? budget - base - fixed : 0;
  const int slots = g::prompt_ring_slots(room, cfg.experts, layout.stride, g::kDefaultPromptRingSlots);
  expect(rows == 4096 && slots == 7, "prompt group: 4096 rows and a 2 x 7 expert ring fit in 400 MiB per card");
}

// ---------------------------------------------------------------- config
void parse_ok() {
  const auto mc = m::ModelConfig::load(kData.string());
  const g::Config c = g::Config::parse(mc);
  expect(c.hidden == 4096 && c.vocab == 154880 && c.layers == 45 && c.rms_eps == 1e-5, "config: 45 layers x 4096, vocab 154,880, rms eps 1e-5");
  bool pattern = true;
  for (int l = 0; l < 45; ++l) pattern = pattern && c.is_mla(l) == (l % 4 == 3);
  expect(pattern && c.mla_layers() == 11 && c.kda_layers() == 34 && c.is_mla(3) && c.is_mla(43) && !c.is_mla(44) && !c.is_mla(-1) && !c.is_mla(45),
         "config: MLA at 3, 7, ..., 43 (11), KDA at the other 34");
  expect(c.moe_slot(0) == -1 && c.moe_slot(2) == -1 && c.moe_slot(3) == 0 && c.moe_slot(44) == 41 && c.moe_slot(45) == -1 && c.moe_layers() == 42,
         "config: moe_slot = layer - 3 for 3..44, -1 for the dense layers 0-2");
  expect(c.inter == 12288 && c.experts == 288 && c.topk == 8 && c.moe_inter == 2048 && c.shared_inter() == 2048 && c.route_scale == 2.5 &&
             c.route_floor == 6.1e-5 && c.act_clamp == 10,
         "config: dense inner 12,288; 288 experts top-8, inner 2,048, shared 2,048; scale 2.5, floor 6.1e-5, clamp 10");
  expect(c.kda_width() == 8192 && c.mla_q_width() == 16384 && c.hc_width() == 16384 && c.hc_mixes() == 24, "config: widths 8,192 / 16,384 / 16,384, 24 mixes");
  expect(c.bos == 154822 && c.eos == 154820 && c.eot == 154827 && c.eom == 154829, "config: bos / eos / eot / eom ids");
  const g::MoeDims md = c.moe_dims();
  expect(md.hidden == 4096 && md.inter == 2048 && md.experts == 288 && md.topk == 8 && md.shared_inter == 2048 && md.route_scale == 2.5f &&
             md.route_floor == 6.1e-5f && md.act_clamp == 10.0f && md.route_bias && !md.shared_gate,
         "config: MoeDims");
  const g::KdaDims kd = c.kda_dims();
  expect(kd.hidden == 4096 && kd.heads == 64 && kd.dim == 128 && kd.taps == 4 && kd.rank == 128 && kd.gate_lower_bound == -5.0f, "config: KdaDims");
  const g::MlaDims ad = c.mla_dims();
  expect(ad.hidden == 4096 && ad.heads == 64 && ad.q_rank == 1536 && ad.latent == 512 && ad.qk_dim == 256 && ad.idx_heads == 32 && ad.idx_dim == 128 &&
             ad.idx_topk == 2048 && ad.idx_pool == 4,
         "config: MlaDims");
  const g::MhcDims hd = c.mhc_dims();
  expect(hd.hidden == 4096 && hd.streams == 4 && hd.sinkhorn == 20 && hd.eps == 1e-6f, "config: MhcDims");
  const auto arch = m::open_arch(mc);
  expect(arch->id() == "glm53" && arch->describe().find("11 MLA + DSA, 34 KDA") != std::string::npos, "registry: model_type glm53 opens arch glm53");
}

// Each broken key throws, and the message names the key.
void parse_broken() {
  json::Value base;
  std::ifstream in(kData / "config.json");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  expect(json::parse(text, base), "config fixture parses");
  const fs::path dir = scratch("cfg");
  struct Case {
    std::string key;
    std::function<void(json::Value &)> edit;
  };
  auto set = [](const char *k, json::Value v) { return [k, v](json::Value &r) { r.set(k, v); }; };
  auto type_at = [](int l, const char *t) {
    return [l, t](json::Value &r) { r.get("layer_types")->arr[static_cast<size_t>(l)] = json::Value::string(t); };
  };
  const std::vector<Case> cases = {
      {"kda_heads", [](json::Value &r) { r.erase("kda_heads"); }},
      {"index_kpool", [](json::Value &r) { r.erase("index_kpool"); }},
      {"layer_types", [](json::Value &r) { r.get("layer_types")->arr.pop_back(); }},
      {"layer_types", type_at(4, "mla")},
      {"layer_types", type_at(3, "kda")},
      {"layer_types", type_at(0, "gdn")},
      {"first_k_dense_replace", set("first_k_dense_replace", json::Value::integer(4))},
      {"num_hidden_layers", set("num_hidden_layers", json::Value::integer(46))},
      {"moe_intermediate_size", set("moe_intermediate_size", json::Value::integer(2304))},
      {"intermediate_size", set("intermediate_size", json::Value::integer(12000))},
      {"hidden_size", set("hidden_size", json::Value::integer(4000))},
      {"n_routed_experts", set("n_routed_experts", json::Value::integer(2048))},
      {"num_experts_per_tok", set("num_experts_per_tok", json::Value::integer(17))},
      {"n_shared_experts", set("n_shared_experts", json::Value::integer(2))},
      {"routed_scaling_factor", set("routed_scaling_factor", json::Value::string("2.5"))},
      {"router_norm_floor", set("router_norm_floor", json::Value::real(0))},
      {"hc_mult", set("hc_mult", json::Value::integer(2))},
      {"kda_head_dim", set("kda_head_dim", json::Value::integer(64))},
      {"kda_gate_lower_bound", set("kda_gate_lower_bound", json::Value::integer(5))},
      {"mla_heads", set("mla_heads", json::Value::integer(63))},
      {"index_topk", set("index_topk", json::Value::integer(2050))},
      {"eos_token_id", set("eos_token_id", json::Value::integer(200000))},
      {"model_type", set("model_type", json::Value::string("glm5"))},
  };
  for (const auto &cs : cases) {
    json::Value v = base;
    cs.edit(v);
    write_file(dir / "config.json", json::dump(v));
    std::string msg;
    const bool t = throws([&] { g::Config::parse(m::ModelConfig::load(dir.string())); }, &msg);
    expect(t && msg.find(cs.key) != std::string::npos, "config: broken " + cs.key + " throws (" + msg + ")");
  }
  // another model_type is not this arch's: the registry does not open glm53 for it
  {
    json::Value v = base;
    v.set("model_type", json::Value::string("glm5"));
    write_file(dir / "config.json", json::dump(v));
    std::string msg;
    expect(throws([&] { m::open_arch(m::ModelConfig::load(dir.string())); }, &msg) && msg.find("known:") != std::string::npos &&
               msg.find("glm53") != std::string::npos,
           "registry: model_type glm5 is not served (the known list names glm53)");
  }
  fs::remove_all(dir);
}

// ---------------------------------------------------------------- tensor roles
void classify_real() {
  const auto rows = read_tsv();
  const auto arch = open_fixture();
  expect(rows.size() == 1412, "tensor list: 1,412 GGUF tensors (" + std::to_string(rows.size()) + ")");
  std::map<Component, int> count;
  int wrong_layer = 0;
  std::string first_bad;
  for (const auto &r : rows) {
    const auto role = arch->classify(r.name);
    ++count[role.comp];
    const int b = block_of(r.name);
    const bool ok = b >= 45 ? role.comp == Component::mtp && role.layer == -1
                            : role.comp != Component::other && role.comp != Component::mtp && role.layer == b && role.expert == -1 &&
                                  is_expert(r.name) == (role.comp == Component::routed_experts);
    if (!ok && ++wrong_layer == 1) first_bad = r.name + " -> " + std::string(m::component_name(role.comp)) + " layer " + std::to_string(role.layer);
  }
  expect(wrong_layer == 0, "classify: every real name has a class and its block's layer; experts routed_experts; blk.45 mtp (" + first_bad + ")");
  expect(count[Component::other] == 0 && count[Component::mtp] == 29 && count[Component::routed_experts] == 126,
         "classify: nothing other; 29 MTP (block 45), 126 stacked expert tensors (42 x 3)");
  expect(count[Component::linear_attention] == 34 * 15 && count[Component::attention] == 11 * 15 && count[Component::hyper_connection] == 45 * 6 &&
             count[Component::norm] == 45 * 2 + 1 && count[Component::dense_mlp] == 9 && count[Component::router] == 84 &&
             count[Component::shared_expert] == 126 && count[Component::embedding] == 1 && count[Component::lm_head] == 1,
         "classify: 510 KDA, 165 MLA, 270 mHC, 91 norms, 9 dense FFN, 84 router, 126 shared expert, 1 embedding, 1 lm_head");
  struct S {
    const char *name;
    Component comp;
    int layer;
  };
  for (const S &s : {S{"blk.0.attn_q.weight", Component::linear_attention, 0}, S{"blk.4.attn_output.weight", Component::linear_attention, 4},
                     S{"blk.3.attn_output.weight", Component::attention, 3}, S{"blk.43.attn_k_b.weight", Component::attention, 43},
                     S{"blk.7.indexer.proj.weight", Component::attention, 7}, S{"blk.11.indexer_compressor_ape.weight", Component::attention, 11},
                     S{"blk.10.ssm_a", Component::linear_attention, 10}, S{"blk.11.ffn_gate_exps.weight", Component::routed_experts, 11},
                     S{"blk.44.ffn_down_exps.weight", Component::routed_experts, 44}, S{"blk.44.ffn_gate_inp.weight", Component::router, 44},
                     S{"blk.3.exp_probs_b.bias", Component::router, 3}, S{"blk.7.ffn_down_shexp.weight", Component::shared_expert, 7},
                     S{"blk.2.ffn_up.weight", Component::dense_mlp, 2}, S{"blk.20.hc_ffn_fn.weight", Component::hyper_connection, 20},
                     S{"blk.20.ffn_norm.weight", Component::norm, 20}, S{"token_embd.weight", Component::embedding, -1},
                     S{"output.weight", Component::lm_head, -1}, S{"output_norm.weight", Component::norm, -1},
                     S{"blk.45.nextn.eh_proj.weight", Component::mtp, -1}, S{"blk.45.attn_q_b.weight", Component::mtp, -1},
                     // not in this model: a KDA tensor on an MLA layer, a router on a dense layer, an expert on a dense layer
                     S{"blk.3.ssm_a", Component::other, 3}, S{"blk.0.ffn_gate_inp.weight", Component::other, 0},
                     S{"blk.1.ffn_up_exps.weight", Component::other, 1}, S{"blk.4.attn_q_b.weight", Component::other, 4},
                     S{"model.embed_tokens.weight", Component::other, -1}, S{"blk.x.attn_norm.weight", Component::other, -1}}) {
    const auto role = arch->classify(s.name);
    expect(role.comp == s.comp && role.layer == s.layer,
           std::string("classify: ") + s.name + " -> " + std::string(m::component_name(role.comp)) + " " + std::to_string(role.layer));
  }
}

// ---------------------------------------------------------------- synthetic checkpoint
// The model folder as the store writes it: config.json, one trunk shard (header + holes), native/XIQ.json. `keep`
// filters the tensors, `dtype_of` may change a dtype.
struct Pack {
  fs::path dir;
  size_t tensors = 0;
  uint64_t bytes = 0;
};
Pack make_pack(const std::string &tag, const std::function<bool(const Row &)> &keep = nullptr,
               const std::function<std::string(const Row &, const std::string &)> &dtype_of = nullptr, bool xiq = true) {
  Pack p;
  p.dir = scratch(tag);
  fs::copy_file(kData / "config.json", p.dir / "config.json");
  if (xiq) {
    fs::create_directories(p.dir / "native");
    write_file(p.dir / g::kXiqManifest, R"({"hidden":4096,"inter":2048,"experts":288,"topk":8,"slots":[]})");
  }
  std::string hdr = "{";
  uint64_t off = 0;
  for (const auto &r : read_tsv()) {
    if (block_of(r.name) >= 45 || is_expert(r.name)) continue;  // no MTP block, no routed experts
    if (keep && !keep(r)) continue;
    std::string dt = small_table(rest_of(r.name)) ? "F32" : "BF16";
    if (dtype_of) dt = dtype_of(r, dt);
    uint64_t n = 1;
    std::string shape;
    for (size_t i = r.dims.size(); i-- > 0;) {  // reversed: [out][in]
      n *= static_cast<uint64_t>(r.dims[i]);
      shape += (shape.empty() ? "" : ",") + std::to_string(r.dims[i]);
    }
    const uint64_t b = n * (dt == "F32" ? 4 : 2);
    hdr += std::string(p.tensors ? "," : "") + "\"" + r.name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
           std::to_string(off) + "," + std::to_string(off + b) + "]}";
    off += b;
    ++p.tensors;
  }
  hdr += "}";
  const fs::path shard = p.dir / "trunk-00.safetensors";
  {
    std::ofstream o(shard, std::ios::binary);
    const uint64_t n = hdr.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((n >> (8 * i)) & 0xff));
    o << hdr;
  }
  fs::resize_file(shard, 8 + hdr.size() + off);  // the data: a hole, never written or read
  p.bytes = off;
  return p;
}

void synthetic_checkpoint() {
  const Pack pk = make_pack("ck");
  const auto ck = m::Checkpoint::open(pk.dir.string());
  const auto arch = m::open_arch(m::ModelConfig::load(pk.dir.string()));
  expect(ck.size() == 1257, "synthetic pack: 1,257 non-expert tensors of blocks 0-44 + 3 globals (" + std::to_string(ck.size()) + ", " +
                                std::to_string(pk.bytes >> 20) + " MiB of holes)");
  std::vector<std::string> warnings;
  const auto problems = arch->validate(ck, &warnings);
  expect(problems.empty() && warnings.empty(), "validate: no problems, no warnings on the full pack (" + std::to_string(problems.size()) + ")");
  for (size_t i = 0; i < problems.size() && i < 10; ++i) std::printf("    %s\n", problems[i].c_str());

  // ---- the dense plan: every non-expert tensor exactly once, as the dense store can take it ----
  for (const int db : {1, 2}) {
    m::DeployParams dp;
    dp.dense_bytes = db;
    const auto plan = arch->dense_plan(ck, dp);
    std::map<std::string, int> seen;
    int split_bad = 0;
    std::string first_bad;
    auto bad = [&](const std::string &why) {
      if (++split_bad == 1) first_bad = why;
    };
    for (const auto &sp : plan) {
      ++seen[sp.name];
      for (const auto &a : sp.append) ++seen[a];
      // the dense store's rules (load/dense_store.cpp): a matrix is bf16 with k % 16 per card; rows / cols split evenly;
      // appended tensors need a matrix with the same columns and dtype
      const auto &t = ck.at(sp.name);
      const int64_t d0 = t.dim(0), cols = t.numel() / d0;
      const bool mat = sp.store != m::DenseSpec::Store::raw;
      if (mat && t.dtype != m::DType::bf16) bad(sp.name + ": a matrix from a non-bf16 tensor");
      if (sp.split == m::DenseSpec::Split::rows && d0 % 2) bad(sp.name + ": rows do not split");
      if (sp.split == m::DenseSpec::Split::cols && (cols % 2 || !mat)) bad(sp.name + ": columns do not split");
      if (mat && (sp.split == m::DenseSpec::Split::cols ? cols / 2 : cols) % 16) bad(sp.name + ": k not a multiple of 16");
      for (const auto &a : sp.append) {
        const auto &at = ck.at(a);
        if (!mat || at.dtype != t.dtype || at.numel() / at.dim(0) != cols || (sp.split == m::DenseSpec::Split::rows && at.dim(0) % 2))
          bad(a + ": does not append to " + sp.name);
      }
      if (sp.store == m::DenseSpec::Store::i8 && db != 1) bad(sp.name + ": int8 at dense_bytes 2");
      if (arch->classify(sp.name).comp != sp.comp || arch->classify(sp.name).layer != sp.layer) bad(sp.name + ": comp / layer differ from classify");
    }
    int once = 0, missing = 0;
    for (const auto &t : ck.tensors()) {
      const auto it = seen.find(t.name);
      if (it == seen.end()) ++missing;
      else if (it->second == 1) ++once;
    }
    expect(once == 1257 && missing == 0 && seen.size() == 1257,
           "dense plan (dense_bytes " + std::to_string(db) + "): every non-expert tensor exactly once (" + std::to_string(once) + " once, " +
               std::to_string(missing) + " missing, " + std::to_string(plan.size()) + " specs)");
    expect(split_bad == 0, "dense plan (dense_bytes " + std::to_string(db) + "): splits, appends and stores fit the dense store (" + first_bad + ")");
    if (db != 1) continue;
    auto find = [&](const std::string &n) -> const m::DenseSpec * {
      for (const auto &sp : plan)
        if (sp.name == n) return &sp;
      return nullptr;
    };
    using Sp = m::DenseSpec::Split;
    using St = m::DenseSpec::Store;
    auto is = [&](const std::string &n, Sp split, St store, std::vector<std::string> app) {
      const auto *sp = find(n);
      return sp && sp->split == split && sp->store == store && sp->append == app;
    };
    expect(is("token_embd.weight", Sp::host, St::raw, {}) && is("output.weight", Sp::rows, St::i8, {}) && is("output_norm.weight", Sp::replicate, St::raw, {}),
           "dense plan: embedding on the host, lm_head int8 rows split, output_norm raw");
    expect(is("blk.0.attn_q.weight", Sp::rows, St::i8, {"blk.0.attn_k.weight", "blk.0.attn_v.weight"}) && is("blk.0.attn_output.weight", Sp::cols, St::i8, {}) &&
               is("blk.0.ssm_f_a.weight", Sp::replicate, St::bf16, {"blk.0.ssm_g_a.weight"}) && is("blk.0.ssm_f_b.weight", Sp::rows, St::raw, {}) && is("blk.0.ssm_g_b.weight", Sp::rows, St::raw, {}) &&
               is("blk.0.ssm_beta.weight", Sp::rows, St::bf16, {}) && is("blk.0.ssm_conv1d_v.weight", Sp::rows, St::raw, {}) &&
               is("blk.0.ssm_a", Sp::rows, St::raw, {}) && is("blk.0.ssm_norm.weight", Sp::replicate, St::raw, {}),
           "dense plan: KDA q | k | v int8 rows by head, output columns, f_a | g_a bf16 replicated, beta bf16 rows, f_b / g_b / conv / A raw rows");
    expect(is("blk.3.attn_q_a.weight", Sp::replicate, St::i8, {"blk.3.attn_kv_a_mqa.weight"}) && is("blk.3.attn_q_b.weight", Sp::rows, St::i8, {}) &&
               is("blk.3.attn_k_b.weight", Sp::rows, St::raw, {}) && is("blk.3.attn_v_b.weight", Sp::rows, St::raw, {}) &&
               is("blk.3.attn_output.weight", Sp::cols, St::i8, {}) && is("blk.3.indexer.attn_q_b.weight", Sp::replicate, St::bf16, {}) &&
               is("blk.3.indexer.attn_k.weight", Sp::replicate, St::bf16, {"blk.3.indexer_compressor_gate.weight", "blk.3.indexer.proj.weight"}),
           "dense plan: MLA q_a | kv_a int8 replicated, q_b rows, k_b / v_b raw rows by head, output columns, indexer bf16 replicated");
    expect(is("blk.1.ffn_gate.weight", Sp::rows, St::i8, {"blk.1.ffn_up.weight"}) && is("blk.1.ffn_down.weight", Sp::cols, St::i8, {}) &&
               is("blk.3.ffn_gate_inp.weight", Sp::replicate, St::bf16, {}) && is("blk.3.exp_probs_b.bias", Sp::replicate, St::raw, {}) &&
               is("blk.3.ffn_gate_shexp.weight", Sp::rows, St::i8, {"blk.3.ffn_up_shexp.weight"}) &&
               is("blk.3.ffn_down_shexp.weight", Sp::cols, St::i8, {}) && find("blk.3.ffn_down_shexp.weight")->row_scale_all &&
               !find("blk.1.ffn_down.weight")->row_scale_all && is("blk.9.hc_attn_fn.weight", Sp::replicate, St::raw, {}) &&
               is("blk.9.hc_attn_base.weight", Sp::replicate, St::raw, {}),
           "dense plan: dense FFN gate | up rows, down columns; router bf16 + exp_probs_b raw; shared expert int8 gate | up rows, down columns with "
           "whole-row scales; mHC fn raw");
  }

  // ---- the budget (2 cards, defaults: 8K context, 1 slot, int8 dense) ----
  {
    m::DeployParams dp;
    dp.vram_gib = 31.85;  // the B70's free memory (util/cards.hpp), not this host's card
    setenv("XEN_MLA_INT8", "0", 1);  // the bf16 latent first: the budget before the int8 latent
    const auto b = arch->budget(ck, dp);
    expect(b.experts_per_card == 12096 && std::abs(b.expert_bytes * 12096 - 46270513152.0) < 1, "budget: 12,096 expert card blobs per card, 46,270,513,152 B");
    expect(b.kv_bytes_per_token == 11 * (512 * 2 + 128 * 2 / 4), "budget: latent cache 11 x (512 bf16 + 128 bf16 / 4 tokens) = 11,968 B per token per card");
    double kda_state = -1;
    for (const auto &r : b.rows)
      if (r.name.rfind("KDA state", 0) == 0) kda_state = r.resident_bytes;
    expect(kda_state == 34.0 * (32 * 128 * 128 * 4 + 3 * 3 * 4096 * 4), "budget: KDA state 34 x (32 x 128 x 128 fp32 + conv tails) per slot per card");
    expect(b.hot_experts_fit > 0 && b.hot_experts_fit < b.experts_per_card && b.floor_ms > 0,
           "budget: " + std::to_string(b.hot_experts_fit) + " of 12,096 experts hot per card, " + std::to_string(b.resident_non_expert / (1 << 30)).substr(0, 5) +
               " GiB non-expert, floor " + std::to_string(b.floor_ms).substr(0, 5) + " ms");
    for (const auto &r : b.rows) std::printf("    %-40s %9.1f MiB  step %8.1f MiB  %s\n", r.name.c_str(), r.resident_bytes / (1 << 20), r.step_bytes / (1 << 20), r.note.c_str());
    // The shared expert's inner columns split: on 4 cards a card holds 1/4 of it, and the 3/4 it no longer holds
    // (0.739 GiB) is room for hot experts. 16 GiB cards: the hot pool must not hold every expert.
    m::DeployParams d4 = dp;
    d4.cards = 4;
    d4.vram_gib = 16;
    const auto b4 = arch->budget(ck, d4);
    double shared4 = -1;
    for (const auto &r : b4.rows)
      if (r.name.rfind("shared expert", 0) == 0) shared4 = r.resident_bytes;
    const double shared_all = 42.0 * (3.0 * 2048 * 4096 + (2 * 2048 + 4096) * 4);  // int8 gate | up and down + one fp32 scale per row
    const double room4 = d4.vram_gib * (1ull << 30) - d4.reserve_gib * (1ull << 30) - b4.resident_non_expert;
    const auto fit_replicated = static_cast<int64_t>((room4 - 0.75 * shared_all) / b4.expert_bytes);
    expect(shared4 == shared_all / 4 && std::abs(0.75 * shared_all / (1ull << 30) - 0.739) < 0.001 && b4.hot_experts_fit < b4.experts_per_card &&
               b4.hot_experts_fit - fit_replicated >= static_cast<int64_t>(0.75 * shared_all / b4.expert_bytes),
           "budget, 4 cards: the shared expert takes 1/4 per card; the 0.739 GiB saved holds " + std::to_string(b4.hot_experts_fit - fit_replicated) +
               " more hot experts per card");
    m::DeployParams bad;
    bad.kv_bytes = 1;
    expect(throws([&] { arch->budget(ck, bad); }), "budget: kv_bytes 1 is refused (XEN_MLA_INT8 picks the latent cache's format)");
    // The int8 latent (XEN_MLA_INT8, the default): 514 B per token and layer in place of 1,024 B. 4 cards, 4 slots of
    // 32K context (131,072 tokens per card): 11 layers free 0.685 GiB per card; a drafter cache per slot (1 layer, not
    // in this budget) frees 0.062 GiB more.
    namespace k = xenithium::kernels;
    m::DeployParams s4 = d4;
    s4.context = 32768;
    s4.seqs = 4;
    const auto bf = arch->budget(ck, s4);
    unsetenv("XEN_MLA_INT8");
    const bool on = k::mla_int8();
    const auto i8 = arch->budget(ck, s4);
    setenv("XEN_MLA_INT8", "1", 1);
    const auto i8_1 = arch->budget(ck, s4);
    const double tokens = 131072, trunk = 11 * 510 * tokens, drafter = 510 * tokens, gib = static_cast<double>(1ull << 30);
    expect(on && k::mla_lat_token_bytes(false) == 1024 && k::mla_lat_token_bytes(true) == 514 && i8.kv_bytes_per_token == 11 * (512 + 2 + 128 * 2 / 4) &&
               i8_1.kv_bytes_per_token == i8.kv_bytes_per_token && bf.kv_bytes_per_token == 11 * (512 * 2 + 128 * 2 / 4),
           "budget: the int8 latent is the default: 11 x (512 codes + 1 fp16 scale + 128 bf16 / 4 tokens) = 6,358 B per token per card; XEN_MLA_INT8=0: 11,968 B");
    const int64_t more = i8.hot_experts_fit - bf.hot_experts_fit, want = static_cast<int64_t>(trunk / bf.expert_bytes);
    expect(std::abs(bf.resident_non_expert - i8.resident_non_expert - trunk) < 1 && std::abs(trunk / gib - 0.685) < 0.0005 && std::abs(drafter / gib - 0.062) < 0.0005 &&
               (more == want || more == want + 1),
           "budget, 4 cards x 4 slots x 32K: the int8 latent frees 0.685 GiB per card (" + std::to_string(more) + " more hot experts per card; with the drafter's 0.062 GiB " +
               std::to_string(static_cast<int64_t>((trunk + drafter) / bf.expert_bytes)) + ")");
  }
  fs::remove_all(pk.dir);

  // ---- validate finds what is wrong, by name ----
  {
    const Pack p = make_pack("miss", [](const Row &r) { return r.name != "blk.7.attn_k_b.weight"; });
    const auto ck2 = m::Checkpoint::open(p.dir.string());
    const auto pr = arch->validate(ck2, nullptr);
    expect(pr.size() == 1 && pr[0] == "missing blk.7.attn_k_b.weight", "validate: a missing tensor is named (" + (pr.empty() ? "" : pr[0]) + ")");
    std::string msg;
    expect(throws([&] { arch->dense_plan(ck2, m::DeployParams{}); }, &msg) && msg.find("blk.7.attn_k_b.weight") != std::string::npos,
           "dense plan: a missing tensor throws naming it");
    fs::remove_all(p.dir);
  }
  {
    const Pack p = make_pack("dtype", nullptr, [](const Row &r, const std::string &dt) { return r.name == "blk.5.ffn_gate_inp.weight" ? "F32" : dt; });
    const auto pr = arch->validate(m::Checkpoint::open(p.dir.string()), nullptr);
    expect(pr.size() == 1 && pr[0].find("blk.5.ffn_gate_inp.weight: F32 [288, 4096], want") == 0, "validate: a wrong dtype is named (" + (pr.empty() ? "" : pr[0]) + ")");
    fs::remove_all(p.dir);
  }
  {
    const Pack p = make_pack("xiq", nullptr, nullptr, false);
    const auto pr = arch->validate(m::Checkpoint::open(p.dir.string()), nullptr);
    expect(pr.size() == 1 && pr[0].find("missing native/XIQ.json") == 0, "validate: a missing XIQ.json is a problem (" + (pr.empty() ? "" : pr[0]) + ")");
    fs::remove_all(p.dir);
  }
}

}  // namespace

int main() {
  try {
    parse_ok();
    prompt_group_budget();
    parse_broken();
    classify_real();
    synthetic_checkpoint();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
