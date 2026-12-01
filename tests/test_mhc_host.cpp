// Gate for the GLM-5.3 mHC host reference (mhc_ref.hpp) against llama.cpp's states (the golden dump, spec 9): for
// layers 0, 3 and 44 and all golden tokens, from the streams before the layer and the golden block outputs:
//   attention sub-block: the block input (attn_norm-L) and the streams after it (hc_attn_post-L)
//   FFN sub-block, from hc_attn_post-L: the block input (ffn_norm-L) and the streams after it (l_out-L)
// relative error (L2 of the difference / L2 of llama.cpp's) at or below 1e-3.
// Inputs (skips when absent): XEN_GLM_GOLDEN = the golden folder (INDEX.json), XEN_MHC_WEIGHTS = a safetensors folder
// with blk.L.hc_{attn,ffn}_{fn,base,scale}.weight and blk.L.{attn,ffn}_norm.weight (F32 or BF16: the model pack, or
// the F32 decode of the GGUF that scripts/mhc_weights.py of the port writes).
// DeepSeek-V4.1 (MhcShape::lag_pre, hidden 5120): XEN_DS_GOLDEN (part V's full32 folder) and XEN_DS_MHC_WEIGHTS (the same
// tensor names, plus output_norm.weight). Layers 0, 1, 39; the streams before layer L are engram_out-L when the dump has
// it, else l_out-(L-1) (hc_init for L = 0). The attention block input uses the previous FFN mix's pre (golden
// hc_pre-(L-1) occurrence 1; none at L = 0: stream 0), the FFN block input the attention mix of this call (chained).
// Checks at 1e-3: hc_pre (both mixes), attn_norm-L, hc_attn_post-L, ffn_norm-L, l_out-L; for L = 39 the head: hc_out
// (collapse, no norm) and result_norm (collapse, output_norm).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
namespace json = xenithium::json;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string slurp(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

// The golden folder: INDEX.json entries {name, layer, file, ...}; a tensor without a layer has layer null / absent.
struct Golden {
  std::string dir;
  json::Value index;
  const json::Value *entries = nullptr;
  explicit Golden(std::string d) : dir(std::move(d)) {
    std::string err;
    if (!json::parse(slurp(dir + "/INDEX.json"), index, &err)) throw std::runtime_error("INDEX.json: " + err);
    if (index.is_array()) entries = &index;
    for (const auto &m : index.obj)
      if (!entries && m.second.is_array() && !m.second.arr.empty() && m.second.arr[0].is_object()) entries = &m.second;
    if (!entries) throw std::runtime_error("INDEX.json: no list of tensors");
  }
  const json::Value *find(const std::string &name, int layer, int occ = 0) const {
    for (const auto &e : entries->arr) {
      const auto *n = e.get_string("name");
      const auto *l = e.get("layer");
      const auto *o = e.get("occurrence");
      const int el = l && l->is_number() ? static_cast<int>(l->num) : -1;
      const int eo = o && o->is_number() ? static_cast<int>(o->num) : 0;
      if (n && *n == name && el == layer && eo == occ) return &e;
    }
    return nullptr;
  }
  std::vector<float> load(const std::string &name, int layer, int occ = 0) const {
    const auto *e = find(name, layer, occ);
    if (!e) throw std::runtime_error("golden: no " + name + "-" + std::to_string(layer));
    const std::string data = slurp(dir + "/" + *e->get_string("file"));
    std::vector<float> v(data.size() / 4);
    std::memcpy(v.data(), data.data(), v.size() * 4);
    return v;
  }
};

std::vector<float> weight(const xenithium::model::Checkpoint &ck, const std::string &name) {
  const auto &t = ck.at(name);
  std::ifstream f(ck.shards()[t.shard].path, std::ios::binary);
  std::string raw(t.bytes, '\0');
  f.seekg(static_cast<std::streamoff>(t.offset));
  f.read(raw.data(), static_cast<std::streamsize>(raw.size()));
  std::vector<float> v(t.numel());
  if (t.dtype == xenithium::model::DType::f32) {
    std::memcpy(v.data(), raw.data(), v.size() * 4);
  } else if (t.dtype == xenithium::model::DType::bf16) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = k::bf16_value(static_cast<uint16_t>(static_cast<uint8_t>(raw[2 * i]) | static_cast<uint8_t>(raw[2 * i + 1]) << 8));
  } else {
    throw std::runtime_error(name + ": F32 or BF16 only");
  }
  return v;
}

double rel(const std::vector<float> &a, const std::vector<float> &ref) {
  double d = 0, r = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    d += (static_cast<double>(a[i]) - ref[i]) * (static_cast<double>(a[i]) - ref[i]);
    r += static_cast<double>(ref[i]) * ref[i];
  }
  return std::sqrt(d / r);
}

// One sub-block: streams in -> (block input, streams out); compared with llama.cpp's.
void sub_block(const xenithium::model::Checkpoint &ck, int L, const char *kind, const std::vector<float> &in, const std::vector<float> &block,
               const std::vector<float> &want_x, const std::vector<float> &want_out) {
  k::MhcShape s;
  const int H = s.hidden, rows = static_cast<int>(in.size() / s.width());
  const std::string p = "blk." + std::to_string(L) + ".";
  const auto fn = weight(ck, p + "hc_" + kind + "_fn.weight"), base = weight(ck, p + "hc_" + kind + "_base.weight"),
             scale = weight(ck, p + "hc_" + kind + "_scale.weight"), nw = weight(ck, p + kind + "_norm.weight");
  std::vector<float> x(static_cast<size_t>(rows) * H), out = in;
  std::vector<k::MhcMix> mix(rows);
  k::mhc_pre_ref(s, rows, in.data(), fn.data(), base.data(), scale.data(), nw.data(), x.data(), mix.data());
  k::mhc_post_ref(s, rows, out.data(), block.data(), mix.data());
  const double ex = rel(x, want_x), eo = rel(out, want_out);
  char b[160];
  std::snprintf(b, sizeof b, "layer %d %s, %d tokens: block input rel %.2e, streams after rel %.2e (<= 1e-3)", L, kind, rows, ex, eo);
  expect(ex <= 1e-3 && eo <= 1e-3, b);
}

// DeepSeek-V4.1: one layer's two lagged sub-blocks (and the head for the last layer). prev: the previous FFN mix (pre
// only) or null.
void ds_layer(const Golden &g, const xenithium::model::Checkpoint &ck, int L, bool head) {
  k::MhcShape s;
  s.hidden = 5120, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;
  const int H = s.hidden;
  const std::string p = "blk." + std::to_string(L) + ".";
  const auto in = L == 0 ? g.load("hc_init", -1) : g.find("engram_out", L) ? g.load("engram_out", L) : g.load("l_out", L - 1);
  const int rows = static_cast<int>(in.size() / s.width());
  std::vector<k::MhcMix> prev(rows), ma(rows), mf(rows);
  if (L > 0) {
    const auto pp = g.load("hc_pre", L - 1, 1);
    for (int r = 0; r < rows; ++r) std::memcpy(prev[r].pre, &pp[static_cast<size_t>(r) * 4], 16);
  }
  auto pre_rel = [&](const std::vector<k::MhcMix> &m, const std::vector<float> &want) {
    std::vector<float> v(static_cast<size_t>(rows) * 4);
    for (int r = 0; r < rows; ++r) std::memcpy(&v[static_cast<size_t>(r) * 4], m[r].pre, 16);
    return rel(v, want);
  };
  std::vector<float> x(static_cast<size_t>(rows) * H);
  char b[200];
  for (int part = 0; part < 2; ++part) {
    const char *kind = part ? "ffn" : "attn";
    const auto fn = weight(ck, p + "hc_" + kind + "_fn.weight"), base = weight(ck, p + "hc_" + kind + "_base.weight"),
               scale = weight(ck, p + "hc_" + kind + "_scale.weight"), nw = weight(ck, p + kind + "_norm.weight");
    auto res = part ? g.load("hc_attn_post", L) : in;
    auto &mix = part ? mf : ma;
    const k::MhcMix *pv = part ? ma.data() : (L > 0 ? prev.data() : nullptr);
    k::mhc_pre_ref(s, rows, res.data(), fn.data(), base.data(), scale.data(), nw.data(), x.data(), mix.data(), nullptr, pv);
    const double ex = rel(x, g.load(std::string(kind) + "_norm", L)), ep = pre_rel(mix, g.load("hc_pre", L, part));
    k::mhc_post_ref(s, rows, res.data(), g.load(part ? "ffn_out" : "attn_out", L).data(), mix.data());
    const double eo = rel(res, g.load(part ? "l_out" : "hc_attn_post", L));
    std::snprintf(b, sizeof b, "ds41 layer %d %s, %d tokens: pre rel %.2e, block input rel %.2e, streams after rel %.2e (<= 1e-3)", L, kind, rows, ep, ex,
                  eo);
    expect(ep <= 1e-3 && ex <= 1e-3 && eo <= 1e-3, b);
  }
  if (head) {
    const auto res = g.load("l_out", L), on = weight(ck, "output_norm.weight");
    k::mhc_collapse_ref(s, rows, res.data(), mf.data(), nullptr, x.data());
    const double e0 = rel(x, g.load("hc_out", -1));
    k::mhc_collapse_ref(s, rows, res.data(), mf.data(), on.data(), x.data());
    const double e1 = rel(x, g.load("result_norm", -1));
    std::snprintf(b, sizeof b, "ds41 head (layer %d's FFN pre), %d tokens: hc_out rel %.2e, result_norm rel %.2e (<= 1e-3)", L, rows, e0, e1);
    expect(e0 <= 1e-3 && e1 <= 1e-3, b);
  }
}

int run_ds(const char *gd, const char *wd) {
  try {
    const Golden g(gd);
    const auto ck = xenithium::model::Checkpoint::open(wd, false);
    for (int L : {0, 1, 39}) {
      if (!ck.find("blk." + std::to_string(L) + ".hc_attn_fn.weight")) {
        std::printf("[SKIP] ds41 layer %d: no weights in %s\n", L, wd);
        continue;
      }
      ds_layer(g, ck, L, L == 39);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] ds41 exception: %s\n", e.what());
    ++g_failures;
  }
  return 0;
}

}  // namespace

int main() {
  const char *gd = std::getenv("XEN_GLM_GOLDEN"), *wd = std::getenv("XEN_MHC_WEIGHTS");
  const char *dgd = std::getenv("XEN_DS_GOLDEN"), *dwd = std::getenv("XEN_DS_MHC_WEIGHTS");
  if (dgd && dwd) run_ds(dgd, dwd);
  else std::printf("SKIP ds41: set XEN_DS_GOLDEN (golden folder) and XEN_DS_MHC_WEIGHTS (safetensors folder)\n");
  if (!gd || !wd) {
    std::printf("SKIP: set XEN_GLM_GOLDEN (golden folder) and XEN_MHC_WEIGHTS (safetensors folder)\n");
    if (g_failures) {
      std::printf("FAILED: %d failure(s)\n", g_failures);
      return 1;
    }
    return 0;
  }
  try {
    const Golden g(gd);
    const auto ck = xenithium::model::Checkpoint::open(wd, false);
    for (int L : {0, 3, 44}) {
      if (!ck.find("blk." + std::to_string(L) + ".hc_attn_fn.weight")) {
        std::printf("[SKIP] layer %d: no weights in %s\n", L, wd);
        continue;
      }
      const auto in = L == 0 ? g.load("hc_init", -1) : g.load("l_out", L - 1);
      const auto attn = g.find("attn_out", L) ? g.load("attn_out", L) : g.load("kda_out", L);
      const auto mid = g.load("hc_attn_post", L);
      sub_block(ck, L, "attn", in, attn, g.load("attn_norm", L), mid);
      sub_block(ck, L, "ffn", mid, g.load("ffn_out", L), g.load("ffn_norm", L), g.load("l_out", L));
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
