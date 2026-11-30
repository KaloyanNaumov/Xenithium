// Gate for the GLM-5.3 mHC host reference (mhc_ref.hpp) against llama.cpp's states (the golden dump, spec 9): for
// layers 0, 3 and 44 and all golden tokens, from the streams before the layer and the golden block outputs:
//   attention sub-block: the block input (attn_norm-L) and the streams after it (hc_attn_post-L)
//   FFN sub-block, from hc_attn_post-L: the block input (ffn_norm-L) and the streams after it (l_out-L)
// relative error (L2 of the difference / L2 of llama.cpp's) at or below 1e-3.
// Inputs (skips when absent): XEN_GLM_GOLDEN = the golden folder (INDEX.json), XEN_MHC_WEIGHTS = a safetensors folder
// with blk.L.hc_{attn,ffn}_{fn,base,scale}.weight and blk.L.{attn,ffn}_norm.weight (F32 or BF16: the model pack, or
// the F32 decode of the GGUF that scripts/mhc_weights.py of the port writes).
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
  const json::Value *find(const std::string &name, int layer) const {
    for (const auto &e : entries->arr) {
      const auto *n = e.get_string("name");
      const auto *l = e.get("layer");
      const int el = l && l->is_number() ? static_cast<int>(l->num) : -1;
      if (n && *n == name && el == layer) return &e;
    }
    return nullptr;
  }
  std::vector<float> load(const std::string &name, int layer) const {
    const auto *e = find(name, layer);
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

}  // namespace

int main() {
  const char *gd = std::getenv("XEN_GLM_GOLDEN"), *wd = std::getenv("XEN_MHC_WEIGHTS");
  if (!gd || !wd) {
    std::printf("SKIP: set XEN_GLM_GOLDEN (golden folder) and XEN_MHC_WEIGHTS (safetensors folder)\n");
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
