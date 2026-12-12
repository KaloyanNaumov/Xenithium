// Xenithium · gate drafter-w8a8-host: a compressed-tensors W8A8 drafter (an int8 DFlash 2 export: I8 `.weight` codes + `.weight_scale`
// per output row, dynamic per-token int8 activations) on the engine's drafter loader, and the s8 x s8 arithmetic it runs. Host only:
//   the config         dflash_quant_config reads the real export's quantization_config (int8 per channel, dynamic per-token int8
//                      activations) and refuses what the loader does not serve, naming it (FP8, 4-bit, group strategy, static
//                      activations, asymmetric weights, output activations); GPTQ and "none" as before;
//   the plan           dflash_dense_plan keeps every Linear of the export as DenseSpec::ct_i8 (int8 store, k | v appended, the selector
//                      and the norms as before), refuses dense_bytes 2 / 4 and a half-quantised k | v pair;
//   the slices         dense_slices on two cards (rows split, cols split, the appended k | v): every row of every slice taken through
//                      ct_i8_slice_row (the dense store's own gather) is the source row's codes byte for byte, this card's columns
//                      of them, with the source row's scale widened to fp32 exactly (bf16, f16 and f32 scale tensors); the slices'
//                      bytes are those of an int8 matrix, so the memory plan is unchanged;
//   no second rounding the engine's own int8 rule (amax / 127, clamp +-127) applied to the dequantised weights moves codes: the
//                      export's grid is amax / 127.5 with codes down to -128, so a "convert to bf16 and let the engine round it" bridge is
//                      not the same weights;
//   the s8 x s8 body   the W8A8 reference (rows quantised per row: scale amax / 127, rne, clamp +-127; exact int32 sums; (sum x row
//                      scale) x column scale) against the bf16-activation reference: every element within the activation rounding's
//                      own bound (half a step per activation x sum of |w|), the int32 sums exact at the export's widest k, an
//                      all-zero row stays zero, a row already on the grid is exact. -128 codes included.
// The device kernels (pf_dense's per-row body, pf_a8_quantize) are held to this reference by the card window (owed, see the run).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/common/dflash_plan.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/load/ct_i8.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace ld = xenithium::load;
namespace ar = xenithium::arch;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// ---- config -------------------------------------------------------------------------------------------------------

// quantization_config of the W8A8 DFlash 2 export (qfn-dflash2-incoai-a22a174-w8a8), as written
const char *kRealQuant = R"({"config_groups":{"group_0":{"format":"int-quantized","input_activations":{"dynamic":true,"group_size":null,"num_bits":8,)"
                         R"("strategy":"token","symmetric":true,"type":"int"},"output_activations":null,"targets":["Linear"],"weights":{"dynamic":false,)"
                         R"("group_size":null,"num_bits":8,"observer":"memoryless_minmax","strategy":"channel","symmetric":true,"type":"int"}}},)"
                         R"("format":"int-quantized","global_compression_ratio":null,"ignore":["candidate_selector.hidden_projection"],"kv_cache_scheme":null,)"
                         R"("moe_sparsity_config":null,"quant_method":"compressed-tensors","quantization_status":"compressed","sparsity_config":{},)"
                         R"("transform_config":{},"version":"0.20.1"})";

ar::DFlashQuant parse_quant(const std::string &quant_json) {
  xenithium::json::Value root;
  std::string err;
  const std::string text = quant_json.empty() ? "{}" : "{\"quantization_config\":" + quant_json + "}";
  if (!xenithium::json::parse(text, root, &err)) throw std::runtime_error("test json: " + err);
  return ar::dflash_quant_config(root);
}
std::string quant_error(const std::string &quant_json) {
  try {
    (void)parse_quant(quant_json);
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}
std::string replaced(std::string s, const std::string &from, const std::string &to) {
  const size_t i = s.find(from);
  if (i == std::string::npos) throw std::runtime_error("test: '" + from + "' not in the config");
  return s.replace(i, from.size(), to);
}

void test_config() {
  const auto real = parse_quant(kRealQuant);
  expect(real.kind == ar::DFlashQuant::Kind::ct_int8 && real.act_int8, "config: the W8A8 export reads as int8 weights per channel + dynamic per-token int8 activations");
  const auto none = parse_quant("");
  expect(none.kind == ar::DFlashQuant::Kind::none && !none.act_int8, "config: no quantization_config is none");
  const auto gptq = parse_quant(R"({"quant_method":"gptq","bits":4,"group_size":128,"sym":true,"desc_act":false})");
  expect(gptq.kind == ar::DFlashQuant::Kind::gptq, "config: GPTQ int4 g128 as before");
  const auto w_only = parse_quant(replaced(kRealQuant, R"("input_activations":{"dynamic":true,"group_size":null,"num_bits":8,"strategy":"token","symmetric":true,"type":"int"},)", ""));
  expect(w_only.kind == ar::DFlashQuant::Kind::ct_int8 && !w_only.act_int8, "config: int8 weights without input_activations (a W8A16 export) is ct_int8, act_int8 false");
  struct Case {
    const char *what, *from, *to, *needle;
  };
  const Case bad[] = {
      {"FP8 weights", R"("type":"int"}}},)", R"("type":"float"}}},)", "weights: int, 8 bits"},
      {"4-bit weights", R"("num_bits":8,"observer")", R"("num_bits":4,"observer")", "weights: int, 8 bits"},
      {"group strategy", R"("strategy":"channel")", R"("strategy":"group")", "strategy channel"},
      {"asymmetric weights", R"("observer":"memoryless_minmax","strategy":"channel","symmetric":true)", R"("observer":"memoryless_minmax","strategy":"channel","symmetric":false)",
       "weights: symmetric true"},
      {"static activations", R"("dynamic":true,"group_size":null,"num_bits":8,"strategy":"token")", R"("dynamic":false,"group_size":null,"num_bits":8,"strategy":"token")",
       "static activation scales"},
      {"per-tensor activations", R"("strategy":"token")", R"("strategy":"tensor")", "strategy token"},
      {"output activations", R"("output_activations":null)", R"("output_activations":{"num_bits":8,"type":"int"})", "output_activations are not implemented"},
      {"another format", R"("format":"int-quantized","global_compression_ratio")", R"("format":"pack-quantized","global_compression_ratio")", "format int-quantized"},
      {"another method", R"("quant_method":"compressed-tensors")", R"("quant_method":"awq")", "quant_method gptq or compressed-tensors"},
  };
  for (const Case &c : bad) {
    const std::string e = quant_error(replaced(kRealQuant, c.from, c.to));
    expect(e.find("dflash config.json: quantization_config: ") == 0 && e.find(c.needle) != std::string::npos, std::string("config: ") + c.what + " is refused naming it (" + e + ")");
  }
}

// ---- a synthetic export -------------------------------------------------------------------------------------------

struct Mat {
  int n = 0, k = 0;
  std::vector<int8_t> codes;
  std::vector<float> scale;  // the value the scale tensor holds, as fp32
  const char *sdt = "BF16";  // the scale tensor's dtype
};

uint16_t bf16_of(float v) { return k::bf16_bits(v); }
uint16_t f16_of(float v) {
  const _Float16 h = static_cast<_Float16>(v);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

Mat make_mat(int n, int kk, const char *sdt, std::mt19937 &rng) {
  Mat t;
  t.n = n, t.k = kk, t.sdt = sdt;
  t.codes.resize(static_cast<size_t>(n) * kk);
  std::uniform_int_distribution<int> cd(-128, 127);  // the export's full range, -128 included
  for (auto &c : t.codes) c = static_cast<int8_t>(cd(rng));
  for (int r = 0; r < n; ++r) t.codes[static_cast<size_t>(r) * kk] = -128;  // every row holds a -128
  std::uniform_real_distribution<float> sd(0.0005f, 0.02f);
  for (int r = 0; r < n; ++r) {
    float v = sd(rng);
    // the value the dtype holds: a scale tensor stores bf16 / f16 / f32, so the expected fp32 is that stored value
    if (std::string(sdt) == "BF16") v = k::bf16_value(bf16_of(v));
    else if (std::string(sdt) == "F16") v = static_cast<float>(static_cast<_Float16>(v));
    t.scale.push_back(v);
  }
  return t;
}

struct Export {
  fs::path dir;
  std::map<std::string, Mat> mats;  // module -> codes + scales
  m::Checkpoint ck;
  std::vector<uint8_t> file;  // the shard's bytes
};

// Writes dir/m.safetensors: the matrices as `<module>.weight` I8 + `<module>.weight_scale`, bf16 vectors, the selector bf16.
Export build(const fs::path &dir, bool v_proj_bf16 = false) {
  Export ex;
  ex.dir = dir;
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::mt19937 rng(87);
  const int H = 64, Q = 64, KV = 16, I = 96, FC = 160, PJ = 16;  // hidden, q rows, one of k | v rows, intermediate, fc's k, conv projection rows
  const std::pair<std::string, std::pair<int, int>> shapes[] = {
      {"fc", {H, FC}},
      {"layers.0.self_attn.q_proj", {Q, H}},
      {"layers.0.self_attn.k_proj", {KV, H}},
      {"layers.0.self_attn.v_proj", {KV, H}},
      {"layers.0.self_attn.o_proj", {H, Q}},
      {"layers.0.mlp.gate_proj", {I, H}},
      {"layers.0.mlp.up_proj", {I, H}},
      {"layers.0.mlp.down_proj", {H, I}},
      {"layers.0.attention_conv.kernel_projection", {PJ, H}},
      {"layers.0.mlp_conv.kernel_projection", {PJ, H}},
  };
  std::string hdr = "{", data;
  auto add = [&](const std::string &name, const char *dt, std::vector<int64_t> shape, const std::string &bytes) {
    if (hdr.size() > 1) hdr += ",";
    hdr += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(shape[i]);
    hdr += "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + bytes.size()) + "]}";
    data += bytes;
  };
  auto zeros = [](size_t n) { return std::string(n, '\0'); };
  for (const auto &[name, nk] : shapes) {
    const char *sdt = name.find("k_proj") != std::string::npos ? "BF16" : name.find("v_proj") != std::string::npos ? "F16" : name == "fc" ? "F32" : "BF16";
    if (name.find("v_proj") != std::string::npos && v_proj_bf16) {
      // a bf16 v_proj beside a quantised k_proj: the pair is half-quantised
      add(name + ".weight", "BF16", {nk.first, nk.second}, zeros(static_cast<size_t>(nk.first) * nk.second * 2));
      continue;
    }
    Mat t = make_mat(nk.first, nk.second, sdt, rng);
    add(name + ".weight", "I8", {nk.first, nk.second}, std::string(reinterpret_cast<const char *>(t.codes.data()), t.codes.size()));
    std::string sb;
    for (float v : t.scale) {
      if (std::string(sdt) == "F32") sb.append(reinterpret_cast<const char *>(&v), 4);
      else {
        const uint16_t u = std::string(sdt) == "F16" ? f16_of(v) : bf16_of(v);
        sb.append(reinterpret_cast<const char *>(&u), 2);
      }
    }
    add(name + ".weight_scale", sdt, {nk.first, 1}, sb);
    ex.mats[name] = std::move(t);
  }
  for (const char *nm : {"hidden_norm.weight", "norm.weight", "layers.0.input_layernorm.weight", "layers.0.post_attention_layernorm.weight"}) add(nm, "BF16", {H}, zeros(H * 2));
  for (const char *nm : {"layers.0.self_attn.q_norm.weight", "layers.0.self_attn.k_norm.weight"}) add(nm, "BF16", {128}, zeros(256));
  for (const char *nm : {"layers.0.attention_conv.base_kernel", "layers.0.mlp_conv.base_kernel"}) add(nm, "BF16", {2, 2, H}, zeros(static_cast<size_t>(4) * H * 2));
  add("candidate_selector.hidden_projection.weight", "BF16", {16, H}, zeros(static_cast<size_t>(16) * H * 2));  // `ignore`d: stays bf16
  hdr += "}";
  {
    std::ofstream o(dir / "m.safetensors", std::ios::binary);
    uint64_t n = hdr.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((n >> (8 * i)) & 0xff));
    o << hdr << data;
  }
  ex.ck = m::Checkpoint::open(dir.string());
  std::ifstream in(dir / "m.safetensors", std::ios::binary);
  ex.file.assign(std::istreambuf_iterator<char>(in), {});
  return ex;
}

const m::DenseSpec *by_key(const std::vector<m::DenseSpec> &plan, const std::string &key) {
  for (const auto &sp : plan)
    if ((sp.key.empty() ? sp.name : sp.key) == key) return &sp;
  return nullptr;
}

template <class F>
std::string throws_msg(F &&f) {
  try {
    f();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

void test_plan_and_slices(Export &ex) {
  const auto plan = ar::dflash_dense_plan(ex.ck, 1, 1);
  bool all_ct = true;
  for (const char *nm : {"fc.weight", "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight", "layers.0.self_attn.o_proj.weight",
                         "layers.0.mlp.gate_proj.weight", "layers.0.mlp.down_proj.weight", "layers.0.attention_conv.kernel_projection.weight",
                         "layers.0.mlp_conv.kernel_projection.weight"}) {
    const auto *sp = by_key(plan, nm);
    all_ct &= sp && sp->ct_i8 && sp->store == m::DenseSpec::Store::i8 && sp->name == nm;
  }
  expect(all_ct, "plan: every Linear of the export is Store::i8 + ct_i8");
  const auto *kv = by_key(plan, "layers.0.self_attn.k_proj.weight");
  const auto *gu = by_key(plan, "layers.0.mlp.gate_proj.weight");
  expect(kv && kv->append == std::vector<std::string>{"layers.0.self_attn.v_proj.weight"} && gu && gu->append == std::vector<std::string>{"layers.0.mlp.up_proj.weight"},
         "plan: k | v and gate | up stay one matrix with the second tensor appended");
  const auto *sel = by_key(plan, "candidate_selector.hidden_projection.weight");
  expect(sel && !sel->ct_i8 && sel->store == m::DenseSpec::Store::i8, "plan: the ignored selector (bf16 in the export) takes the engine's own int8 rounding as before");
  expect(throws_msg([&] { (void)ar::dflash_dense_plan(ex.ck, 1, 2); }).find("compressed-tensors int8") != std::string::npos,
         "plan: dense_bytes 2 (bf16) refused for an int8 export, naming it");
  expect(throws_msg([&] { (void)ar::dflash_dense_plan(ex.ck, 1, 4); }).find("compressed-tensors int8") != std::string::npos,
         "plan: dense_bytes 4 (int4 by RTN) refused for an int8 export, naming it");

  // per card: the slices' geometry, and every row through the store's own gather
  const int C = 2;
  const auto slices = ld::dense_slices(ex.ck, plan, C);
  auto data = [&ex](const m::TensorInfo &t) { return ex.file.data() + t.offset; };
  size_t rows_checked = 0, bad_codes = 0, bad_scale = 0, bad_bytes = 0, n_slices = 0;
  for (const ld::DenseSlice &sl : slices) {
    const m::DenseSpec &sp = plan[sl.spec];
    if (!sp.ct_i8) continue;
    ++n_slices;
    // the expected source rows: this card's 1/C of the first tensor, then of each appended one (rows split), else all
    std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> want;  // module, source row range
    auto mod = [](const std::string &w) { return w.substr(0, w.size() - 7); };
    std::vector<std::string> names{sp.name};
    names.insert(names.end(), sp.append.begin(), sp.append.end());
    for (const auto &nm : names) {
      const Mat &t = ex.mats.at(mod(nm));
      if (sp.split == m::DenseSpec::Split::rows) want.push_back({mod(nm), {t.n / C * sl.card, t.n / C * (sl.card + 1)}});
      else want.push_back({mod(nm), {0, t.n}});
    }
    const Mat &first = ex.mats.at(mod(sp.name));
    const int64_t cols_all = first.k, col0 = sp.split == m::DenseSpec::Split::cols ? cols_all / C * sl.card : 0;
    int64_t rows_total = 0;
    for (const auto &w : want) rows_total += w.second.second - w.second.first;
    bad_bytes += sl.rows != rows_total || sl.cols != (sp.split == m::DenseSpec::Split::cols ? cols_all / C : cols_all) || sl.col0 != col0;
    bad_bytes += sl.payload != static_cast<size_t>(sl.rows * sl.cols + sl.rows * 4);  // an int8 matrix's: codes + one fp32 scale a row
    bad_bytes += sl.rows_pad != (sl.rows + 15) / 16 * 16;
    std::vector<int8_t> got(static_cast<size_t>(sl.cols));
    int64_t r = 0;
    for (const auto &w : want) {
      const Mat &t = ex.mats.at(w.first);
      for (int64_t sr = w.second.first; sr < w.second.second; ++sr, ++r) {
        const float sc = ld::ct_i8_slice_row(sl, r, data, got.data());
        ++rows_checked;
        bad_scale += !(sc == t.scale[static_cast<size_t>(sr)] && std::memcmp(&sc, &t.scale[static_cast<size_t>(sr)], 4) == 0);
        bad_codes += std::memcmp(got.data(), &t.codes[static_cast<size_t>(sr) * t.k + static_cast<size_t>(col0)], static_cast<size_t>(sl.cols)) != 0;
      }
    }
  }
  expect(n_slices == 8u * C, "slices: eight int8 matrices on two cards (" + std::to_string(n_slices) + ")");
  expect(bad_bytes == 0, "slices: rows, columns, first column, padded rows and payload bytes are those of an int8 matrix (" + std::to_string(bad_bytes) + " off)");
  expect(rows_checked > 0 && bad_codes == 0, "slices: " + std::to_string(rows_checked) + " rows, each the source row's codes byte for byte over this card's columns (" +
                                                 std::to_string(bad_codes) + " differ)");
  expect(bad_scale == 0, "slices: each row's scale is the source row's, widened to fp32 exactly (bf16, f16 and f32 scale tensors; " + std::to_string(bad_scale) + " differ)");

  // the half-quantised pair: k_proj I8, v_proj bf16
  Export half = build(ex.dir.parent_path() / (ex.dir.filename().string() + "-half"), true);
  expect(throws_msg([&] { (void)ar::dflash_dense_plan(half.ck, 1, 1); }).find("is not a compressed-tensors int8 Linear beside") != std::string::npos,
         "plan: an int8 k_proj with a bf16 v_proj is refused, naming the pair");
  fs::remove_all(half.dir);
}

// ---- no second rounding --------------------------------------------------------------------------------------------

void test_grid() {
  // A row of the export's grid: scale s = amax / 127.5 (bf16), codes rne(w / s) in [-128, 127]. The engine's own rule (amax / 127,
  // +-127) on the dequantised bf16 weights: a row whose largest value sits at -128 is on another grid (127.5 / 127 apart), so its
  // codes from 64 up move by one; the other rows come back except where bf16 rounding of code x scale tips a rounding.
  std::mt19937 rng(9);
  std::normal_distribution<float> nd(0.f, 0.02f);
  const int n = 64, kk = 2560;
  size_t moved = 0, total = 0, off_by_more = 0, neg_rows = 0, neg_rows_moved = 0;
  std::vector<uint16_t> w(static_cast<size_t>(kk));
  std::vector<int8_t> codes(w.size()), again(w.size());
  float sc2;
  for (int r = 0; r < n; ++r) {
    std::vector<float> v(static_cast<size_t>(kk));
    float amax = 0;
    for (auto &x : v) amax = std::fmax(amax, std::fabs(x = nd(rng)));
    const float s = k::bf16_value(bf16_of(amax / 127.5f));  // the export's scale tensor is bf16
    bool has_min = false;
    for (int c = 0; c < kk; ++c) {
      codes[static_cast<size_t>(c)] = static_cast<int8_t>(std::clamp(std::nearbyint(v[static_cast<size_t>(c)] / s), -128.f, 127.f));
      has_min |= codes[static_cast<size_t>(c)] == -128;
    }
    for (int c = 0; c < kk; ++c) w[static_cast<size_t>(c)] = bf16_of(static_cast<float>(codes[static_cast<size_t>(c)]) * s);  // the dequantised bf16 file
    k::quantize_i8_rows(w.data(), 1, kk, again.data(), &sc2);
    size_t row_moved = 0;
    for (int c = 0; c < kk; ++c) {
      ++total;
      row_moved += codes[static_cast<size_t>(c)] != again[static_cast<size_t>(c)];
      off_by_more += std::abs(codes[static_cast<size_t>(c)] - again[static_cast<size_t>(c)]) > 1;
    }
    moved += row_moved;
    neg_rows += has_min;
    neg_rows_moved += has_min && row_moved > 0;
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "grid: the engine's rule on the dequantised weights moves %.2f %% of the codes (by one, never more), every row holding a -128 (%zu of %d) among them: "
                "a bf16 'bridge' is not the same weights; the loader copies the codes",
                100.0 * static_cast<double>(moved) / static_cast<double>(total), neg_rows, n);
  expect(moved > 0 && off_by_more == 0 && neg_rows > 0 && neg_rows_moved == neg_rows, buf);
}

// ---- the s8 x s8 body ----------------------------------------------------------------------------------------------

struct A8Out {
  std::vector<double> y;
  int64_t max_abs_sum = 0;
};

// The W8A8 rule (pf_dense's per-row body): per activation row s = amax / 127, code = rne(v x (127 / amax)) clamped to +-127 (0 for a
// zero row), int32 sum over k, out = (float(sum) x s) x column scale.
A8Out a8_ref(const std::vector<float> &x, const std::vector<int8_t> &w, const std::vector<float> &ws, int rows, int n, int kk) {
  A8Out o;
  o.y.assign(static_cast<size_t>(rows) * n, 0.0);
  std::vector<int8_t> q(static_cast<size_t>(kk));
  for (int r = 0; r < rows; ++r) {
    float amax = 0.f;
    for (int i = 0; i < kk; ++i) amax = std::fmax(amax, std::fabs(x[static_cast<size_t>(r) * kk + i]));
    const float s = amax > 0.f ? amax / 127.f : 0.f, inv = amax > 0.f ? 127.f / amax : 0.f;
    for (int i = 0; i < kk; ++i) q[static_cast<size_t>(i)] = inv == 0.f ? 0 : static_cast<int8_t>(std::clamp(std::nearbyint(x[static_cast<size_t>(r) * kk + i] * inv), -127.f, 127.f));
    for (int c = 0; c < n; ++c) {
      int32_t sum = 0;
      for (int i = 0; i < kk; ++i) sum += static_cast<int32_t>(q[static_cast<size_t>(i)]) * static_cast<int32_t>(w[static_cast<size_t>(c) * kk + i]);
      o.max_abs_sum = std::max<int64_t>(o.max_abs_sum, std::llabs(sum));
      o.y[static_cast<size_t>(r) * n + c] = static_cast<double>((static_cast<float>(sum) * s) * ws[static_cast<size_t>(c)]);
    }
  }
  return o;
}

void test_a8(int rows, int n, int kk, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> xd(0.f, 1.f), wsd(0.f, 1.f);
  std::uniform_int_distribution<int> cd(-128, 127);
  std::vector<int8_t> w(static_cast<size_t>(n) * kk);
  for (auto &c : w) c = static_cast<int8_t>(cd(rng));
  std::vector<float> ws(static_cast<size_t>(n));
  for (auto &s : ws) s = k::bf16_value(bf16_of(0.002f + 0.004f * std::fabs(wsd(rng))));
  std::vector<float> x(static_cast<size_t>(rows) * kk);
  for (auto &v : x) v = k::bf16_value(bf16_of(xd(rng)));  // activations are bf16 on the card
  for (int c = 0; c < kk; c += 97) x[static_cast<size_t>(c)] *= 12.f;  // a few outliers in row 0 (the quantiser's scale follows the largest)
  if (rows > 1) std::fill_n(x.begin() + kk, kk, 0.f);  // row 1: all zero
  if (rows > 2) {  // row 2: already on the int8 grid: integers in [-127, 127] holding 127, so the row's scale is 1 and the quantiser is the identity
    for (int i = 0; i < kk; ++i) x[static_cast<size_t>(2) * kk + i] = static_cast<float>(cd(rng) % 128);
    x[static_cast<size_t>(2) * kk] = 127.f;
  }
  std::vector<double> y16(static_cast<size_t>(rows) * n);
  k::dense_ref_i8(x.data(), w.data(), ws.data(), rows, n, kk, y16.data());
  const A8Out a = a8_ref(x, w, ws, rows, n, kk);
  size_t outside = 0;
  double max_ratio = 0, se = 0, sy = 0;
  for (int r = 0; r < rows; ++r) {
    float amax = 0.f;
    for (int i = 0; i < kk; ++i) amax = std::fmax(amax, std::fabs(x[static_cast<size_t>(r) * kk + i]));
    const double half_step = static_cast<double>(amax) / 127.0 / 2.0;
    for (int c = 0; c < n; ++c) {
      double sabs = 0;
      for (int i = 0; i < kk; ++i) sabs += std::abs(static_cast<double>(w[static_cast<size_t>(c) * kk + i]));
      sabs *= static_cast<double>(ws[static_cast<size_t>(c)]);
      const double bound = half_step * sabs + 4e-6 * sabs * static_cast<double>(amax);  // half a step per activation, + fp32 rounding of the fold
      const double d = std::fabs(a.y[static_cast<size_t>(r) * n + c] - y16[static_cast<size_t>(r) * n + c]);
      outside += d > bound;
      if (bound > 0) max_ratio = std::max(max_ratio, d / bound);
      se += d * d;
      sy += y16[static_cast<size_t>(r) * n + c] * y16[static_cast<size_t>(r) * n + c];
    }
  }
  const std::string tag = "a8 " + std::to_string(rows) + " x " + std::to_string(n) + " x k " + std::to_string(kk) + ": ";
  char buf[160];
  std::snprintf(buf, sizeof buf, "every element within the activation rounding's bound (worst %.2f of it; RMSE %.2f %% of the output's RMS)", max_ratio, 100.0 * std::sqrt(se / std::max(sy, 1e-30)));
  expect(outside == 0, tag + buf);
  expect(a.max_abs_sum < (int64_t{1} << 31) - 1 && static_cast<int64_t>(kk) * 127 * 128 < (int64_t{1} << 31), tag + "the int32 sum is exact (max |sum| " + std::to_string(a.max_abs_sum) + ", k x 127 x 128 below 2^31)");
  bool zero_row = true;
  for (int c = 0; rows > 1 && c < n; ++c) zero_row &= a.y[static_cast<size_t>(n) + c] == 0.0;
  expect(zero_row, tag + "an all-zero activation row gives zero outputs (scale 0, no division)");
  if (rows > 2) {
    double d = 0;
    for (int c = 0; c < n; ++c) d = std::max(d, std::fabs(a.y[static_cast<size_t>(2) * n + c] - y16[static_cast<size_t>(2) * n + c]));
    double ymax = 0;
    for (int c = 0; c < n; ++c) ymax = std::max(ymax, std::fabs(y16[static_cast<size_t>(2) * n + c]));
    expect(d <= 4e-6 * ymax + 1e-9, tag + "a row already on the int8 grid is exact up to the fp32 fold (the quantiser is the identity there)");
  }
}

}  // namespace

int main() {
  test_config();
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ("xen-test-drafter-w8a8-" + std::to_string(::getpid()));
  {
    Export ex = build(dir);
    test_plan_and_slices(ex);
  }
  fs::remove_all(dir);
  test_grid();
  test_a8(4, 64, 2560, 1);    // a decode step's 4 rows
  test_a8(16, 96, 2560, 2);   // 16 rows
  test_a8(64, 32, 3840, 3);   // the widest step; the down projection's k at TP2
  test_a8(5, 48, 6400, 4);    // fc's k at TP2
  test_a8(3, 16, 10240, 5);   // the quantiser's widest k
  std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "all passed", g_failures, g_failures == 1 ? "" : "s");
  return g_failures ? 1 : 0;
}
