// Gate for the DeepSeek-V4.1 n-gram table block on one card (kernels/embed/engram.hpp) with the real weights, against
// llama.cpp's states (part V's full32 dump): table layers 1 and 14, all golden tokens. Inputs: the golden table rows
// (engram_rows-L, rounded to bf16 as EngramTable gives them) and the streams before the block (l_out-(L-1), bf16);
// weights: the pack's engram_kv (BF16 = the GGUF's Q5_K decoded) quantised to int8 per row as the engine loads it
// (quantize_i8_rows, plain amax), and engram_gate (F32).
//   out (engram_out-L): relative L2 at most 1e-2 per call shape (the gate, lead b87a1596 23:16 UTC), in one call of all
//                       rows and in one call per row (the decode shape). The worst element over max(|golden|, stream
//                       rms) is printed for information only: int8 weights give 5.3e-2 / 4.6e-2 and no affordable weight
//                       format reaches 2e-2 (bf16 weights 2.6-2.8e-2; llama.cpp's own kv with bf16 streams 1.0e-2).
//   kv (engram_kv-L): relative L2 printed (llama.cpp rounds the rows to Q8_K, the engine the weights to int8)
// Inputs (skips when absent): XEN_DS_GOLDEN = the golden folder, XEN_DS_PACK = a safetensors folder with
// blk.{1,14}.engram_kv.weight and blk.{1,14}.engram_gate.weight (the DeepSeek pack or its dev pack).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/kernels/embed/engram.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
namespace json = xenithium::json;
using bf16 = sycl::ext::oneapi::bfloat16;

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

struct Golden {
  std::string dir;
  json::Value index;
  const json::Value *entries = nullptr;
  explicit Golden(std::string d) : dir(std::move(d)) {
    std::string err;
    if (!json::parse(slurp(dir + "/INDEX.json"), index, &err)) throw std::runtime_error("INDEX.json: " + err);
    for (const auto &m : index.obj)
      if (!entries && m.second.is_array() && !m.second.arr.empty() && m.second.arr[0].is_object()) entries = &m.second;
    if (!entries) throw std::runtime_error("INDEX.json: no list of tensors");
  }
  std::vector<float> load(const std::string &name, int layer) const {
    for (const auto &e : entries->arr) {
      const auto *n = e.get_string("name");
      const auto *l = e.get("layer");
      const auto *o = e.get("occurrence");
      const int el = l && l->is_number() ? static_cast<int>(l->num) : -1;
      const int eo = o && o->is_number() ? static_cast<int>(o->num) : 0;
      if (!n || *n != name || el != layer || eo != 0) continue;
      const std::string data = slurp(dir + "/" + *e.get_string("file"));
      std::vector<float> v(data.size() / 4);
      std::memcpy(v.data(), data.data(), v.size() * 4);
      return v;
    }
    throw std::runtime_error("golden: no " + name + "-" + std::to_string(layer));
  }
};

// The tensor's raw bf16 bits (BF16) or fp32 values converted to bf16 bits (F32).
std::vector<uint16_t> weight_bf16(const xenithium::model::Checkpoint &ck, const std::string &name) {
  const auto &t = ck.at(name);
  std::ifstream f(ck.shards()[t.shard].path, std::ios::binary);
  std::string raw(t.bytes, '\0');
  f.seekg(static_cast<std::streamoff>(t.offset));
  f.read(raw.data(), static_cast<std::streamsize>(raw.size()));
  std::vector<uint16_t> v(t.numel());
  if (t.dtype == xenithium::model::DType::bf16) std::memcpy(v.data(), raw.data(), v.size() * 2);
  else if (t.dtype == xenithium::model::DType::f32)
    for (size_t i = 0; i < v.size(); ++i) {
      float x;
      std::memcpy(&x, raw.data() + 4 * i, 4);
      v[i] = k::bf16_bits(x);
    }
  else throw std::runtime_error(name + ": F32 or BF16 only");
  return v;
}
std::vector<float> weight_f32(const xenithium::model::Checkpoint &ck, const std::string &name) {
  const auto &t = ck.at(name);
  if (t.dtype != xenithium::model::DType::f32) {
    const auto b = weight_bf16(ck, name);
    std::vector<float> v(b.size());
    for (size_t i = 0; i < b.size(); ++i) v[i] = k::bf16_value(b[i]);
    return v;
  }
  std::ifstream f(ck.shards()[t.shard].path, std::ios::binary);
  std::vector<float> v(t.numel());
  f.seekg(static_cast<std::streamoff>(t.offset));
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  return v;
}

double rel(const std::vector<float> &a, const std::vector<float> &ref, size_t n) {
  double d = 0, r = 0;
  for (size_t i = 0; i < n; ++i) {
    d += (static_cast<double>(a[i]) - ref[i]) * (static_cast<double>(a[i]) - ref[i]);
    r += static_cast<double>(ref[i]) * ref[i];
  }
  return std::sqrt(d / r);
}
// worst |dev - ref| / max(|ref|, rms of the ref's stream) over [rows][S][H]
double worst_scaled(const std::vector<float> &dev, const std::vector<float> &ref, int rows, int S, int H) {
  double w = 0;
  for (int r = 0; r < rows * S; ++r) {
    const float *a = dev.data() + static_cast<size_t>(r) * H, *b = ref.data() + static_cast<size_t>(r) * H;
    double ss = 0;
    for (int i = 0; i < H; ++i) ss += static_cast<double>(b[i]) * b[i];
    const double rms = std::sqrt(ss / H);
    for (int i = 0; i < H; ++i) w = std::max(w, std::fabs(static_cast<double>(a[i]) - b[i]) / std::max({std::fabs(static_cast<double>(b[i])), rms, 1e-30}));
  }
  return w;
}

void layer(xenithium::Fabric &f, const Golden &g, const xenithium::model::Checkpoint &ck, int L) {
  auto &q = f.compute(0);
  k::EngramShape s;
  const int H = s.hidden, S = s.streams, KV = s.kv_n(), E = s.emb, C = s.width();
  const std::string p = "blk." + std::to_string(L) + ".";
  const auto rows_in = g.load("engram_rows", L), x0 = g.load("l_out", L - 1), kv_g = g.load("engram_kv", L), out_g = g.load("engram_out", L);
  const int rows = static_cast<int>(rows_in.size() / E);
  if (rows < 1 || rows > 32 || x0.size() != static_cast<size_t>(rows) * C || kv_g.size() != static_cast<size_t>(rows) * KV ||
      out_g.size() != static_cast<size_t>(rows) * C)
    throw std::runtime_error("layer " + std::to_string(L) + ": golden sizes do not match");
  std::vector<void *> mem;
  auto up = [&](const void *src, size_t bytes) {
    void *d = f.alloc(0, std::max<size_t>(bytes, 64));
    q.memcpy(d, src, bytes).wait();
    mem.push_back(d);
    return d;
  };
  k::EngramWeights w;
  {
    const auto wb = weight_bf16(ck, p + "engram_kv.weight");
    if (wb.size() != static_cast<size_t>(KV) * E) throw std::runtime_error(p + "engram_kv.weight: shape");
    std::vector<int8_t> codes(wb.size());
    std::vector<float> sc(KV);
    k::quantize_i8_rows(wb.data(), KV, E, codes.data(), sc.data(), 1);
    std::vector<int8_t> packed(k::dense_packed_elems(KV, E));
    k::pack_dense_i8(codes.data(), KV, E, packed.data());
    w.kv = k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(sc.data(), sc.size() * 4)), k::DenseKind::i8, KV, E};
  }
  const auto gate = weight_f32(ck, p + "engram_gate.weight");
  if (gate.size() != static_cast<size_t>(C)) throw std::runtime_error(p + "engram_gate.weight: shape");
  w.gate = static_cast<const float *>(up(gate.data(), gate.size() * 4));
  std::vector<uint16_t> eb(static_cast<size_t>(32) * E, 0), xb(static_cast<size_t>(rows) * C);
  for (size_t i = 0; i < rows_in.size(); ++i) eb[i] = k::bf16_bits(rows_in[i]);
  for (size_t i = 0; i < x0.size(); ++i) xb[i] = k::bf16_bits(x0[i]);
  auto *embd = static_cast<bf16 *>(f.alloc(0, eb.size() * 2));
  auto *kvd = static_cast<float *>(f.alloc(0, static_cast<size_t>(32) * KV * 4));
  auto *resd = static_cast<bf16 *>(f.alloc(0, xb.size() * 2));
  mem.insert(mem.end(), {embd, kvd, resd});
  const k::EngramScratch scr{embd, kvd};
  std::vector<float> kv(static_cast<size_t>(rows) * KV), out(static_cast<size_t>(rows) * C), kv1(kv.size()), out1(out.size());
  std::vector<uint16_t> ob(xb.size());
  auto read_out = [&](std::vector<float> &o) {
    q.memcpy(ob.data(), resd, ob.size() * 2).wait();
    for (size_t i = 0; i < ob.size(); ++i) o[i] = k::bf16_value(ob[i]);
  };
  // all rows in one call
  q.memcpy(embd, eb.data(), eb.size() * 2).wait();
  q.memcpy(resd, xb.data(), xb.size() * 2).wait();
  k::engram_add(q, s, rows, nullptr, w, scr, resd).gate.wait();
  q.memcpy(kv.data(), kvd, kv.size() * 4).wait();
  read_out(out);
  // one call per row (the decode shape)
  q.memcpy(resd, xb.data(), xb.size() * 2).wait();
  for (int r = 0; r < rows; ++r) {
    q.memcpy(embd, eb.data() + static_cast<size_t>(r) * E, static_cast<size_t>(E) * 2).wait();
    const k::EngramScratch sr{embd, kvd};
    k::engram_add(q, s, 1, nullptr, w, sr, resd + static_cast<size_t>(r) * C).gate.wait();
    q.memcpy(kv1.data() + static_cast<size_t>(r) * KV, kvd, static_cast<size_t>(KV) * 4).wait();
  }
  read_out(out1);
  for (auto *m : mem) f.release(m);
  const double ek = rel(kv, kv_g, kv.size()), ek1 = rel(kv1, kv_g, kv1.size());
  const double eo = worst_scaled(out, out_g, rows, S, H), eo1 = worst_scaled(out1, out_g, rows, S, H);
  const double ro = rel(out, out_g, out.size()), ro1 = rel(out1, out_g, out1.size());
  // the add alone: (out - x) against llama.cpp's (out - x), relative L2 (how close the table's contribution is)
  std::vector<float> dd(out.size()), dg(out.size()), dd1(out.size());
  for (size_t i = 0; i < out.size(); ++i) dd[i] = out[i] - k::bf16_value(xb[i]), dd1[i] = out1[i] - k::bf16_value(xb[i]), dg[i] = out_g[i] - x0[i];
  char b[300];
  std::snprintf(b, sizeof b,
                "ds41 engram device, layer %d, %d rows in one call: out rel %.2e (<= 1e-2); info: out worst %.2e of max(|golden|, rms), kv rel "
                "%.2e, added part rel %.2e",
                L, rows, ro, eo, ek, rel(dd, dg, dd.size()));
  expect(ro <= 1e-2, b);
  std::snprintf(b, sizeof b,
                "ds41 engram device, layer %d, %d calls of 1 row: out rel %.2e (<= 1e-2); info: out worst %.2e of max(|golden|, rms), kv rel "
                "%.2e, added part rel %.2e",
                L, rows, ro1, eo1, ek1, rel(dd1, dg, dd1.size()));
  expect(ro1 <= 1e-2, b);
}

}  // namespace

int main() {
  const char *gd = std::getenv("XEN_DS_GOLDEN"), *wd = std::getenv("XEN_DS_PACK");
  if (!gd || !wd) {
    std::printf("SKIP ds41 engram device golden: set XEN_DS_GOLDEN (golden folder) and XEN_DS_PACK (safetensors folder)\n");
    return 0;
  }
  try {
    const Golden g(gd);
    const auto ck = xenithium::model::Checkpoint::open(wd, false);
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, {0});
    for (int L : {1, 14}) {
      if (!ck.find("blk." + std::to_string(L) + ".engram_kv.weight")) {
        std::printf("[SKIP] layer %d: no weights in %s\n", L, wd);
        continue;
      }
      layer(f, g, ck, L);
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
