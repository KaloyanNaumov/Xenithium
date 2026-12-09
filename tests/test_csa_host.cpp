// Host-only gate for the DeepSeek-V4.1 CSA reference: the layer roles, the candidate selection, the head split; then,
// when the data exists, the reference against llama.cpp's dumps of a 6-layer test model (scripts/ds41_mini_gguf.py:
// layers 0, 2, 3, 20, 24, 25 of DeepSeek-V4.1-Flash, attention weights in F32, candidate_top_k_blocks 96) with an F32
// cache: attn_out relative error <= 1e-3 per layer, and the selected rows equal for >= 99 % of the rows, each row in one
// set only within 1e-4 (relative) of the 512th score.
//   XEN_CSA_GGUF    the test GGUF (default /srv/storage4b/coordinator-data/xen-ds-f67f47b7/mini/ds41-csa-mini.gguf)
//   XEN_CSA_GOLDEN  golden-dump output with INDEX.json (default /srv/storage4b/coordinator-data/xen-ds-f67f47b7/golden)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// The weights of every layer as fp32 buffers (owned) and the reference views of them.
struct Model {
  k::CsaShape s;
  std::vector<k::CsaRefWeights> w;
  std::vector<std::vector<float>> bufs;
  float *add(size_t n) {
    bufs.emplace_back(n);
    return bufs.back().data();
  }
};

// The DeepSeek-V4.1 roles of the test model's 6 layers at a small width.
Model synthetic(uint32_t seed) {
  Model m;
  k::CsaShape &s = m.s;
  s.hidden = 256;
  s.heads = 16;
  s.q_rank = 64;
  s.groups = 2;
  s.o_rank = 32;
  s.top_k = 16;
  s.cand_src = 3;
  s.cand_blocks = 4;
  s.cand_block = 8;
  s.eps = 1e-6f;
  s.rope_plain = k::csa_rope_plain(10000.f);
  s.rope_comp = k::csa_rope_yarn(160000.f, 16.f, 32.f, 1.f, 65536);
  s.layers = k::csa_layers({0, 2, 2, 1, 1, 1}, {1, 3}, {1, 3, 4});
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto fill = [&](size_t n, float sd, float mean = 0.f) {
    float *p = m.add(n);
    for (size_t i = 0; i < n; ++i) p[i] = mean + sd * nd(rng);
    return p;
  };
  const int H = s.hidden, D = k::kCsaLat;
  const float sh = 1.f / std::sqrt(static_cast<float>(H));
  for (const k::CsaLayer &L : s.layers) {
    k::CsaRefWeights w;
    w.q_a = fill(static_cast<size_t>(s.q_rank) * H, sh);
    w.q_norm = fill(s.q_rank, 0.1f, 1.f);
    w.q_b = fill(static_cast<size_t>(s.heads) * D * s.q_rank, 1.f / 8.f);
    w.kv = fill(static_cast<size_t>(D) * H, sh);
    w.kv_norm = fill(D, 0.1f, 1.f);
    w.sinks = fill(s.heads, 1.f);
    w.o_a = fill(static_cast<size_t>(s.groups) * s.o_rank * k::kCsaHeadGroup * D, 1.f / 64.f);
    w.o_b = fill(static_cast<size_t>(H) * s.groups * s.o_rank, 1.f / 8.f);
    const int l = static_cast<int>(m.w.size());
    if (L.ratio && L.kv_src == l) {
      w.c_kv = fill(static_cast<size_t>(D) * H, sh);
      if (L.ratio > 1) w.c_gate = fill(static_cast<size_t>(D) * H, sh);
      w.c_norm = fill(D, 0.1f, 1.f);
      w.ik = fill(static_cast<size_t>(k::kCsaIdxDim) * D, 1.f / 22.6f);
      w.ik_norm = fill(k::kCsaIdxDim, 0.1f, 1.f);
    }
    if (L.ratio && L.topk_src == l) {
      w.iq_b = fill(static_cast<size_t>(k::kCsaIdxHeads) * k::kCsaIdxDim * s.q_rank, 1.f / 8.f);
      w.proj = fill(static_cast<size_t>(k::kCsaIdxHeads) * H, sh);
    }
    m.w.push_back(w);
  }
  return m;
}

double rel_err(const float *a, const float *b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    num += d * d;
    den += static_cast<double>(b[i]) * b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

void test_layers() {
  const auto L = k::csa_layers({0, 2, 2, 1, 1, 1}, {1, 3}, {1, 3, 4});
  const int kv[] = {-1, 1, 1, 3, 3, 3}, tk[] = {-1, 1, 1, 3, 4, 4};
  bool ok = L.size() == 6;
  for (int l = 0; ok && l < 6; ++l) ok &= L[l].kv_src == kv[l] && L[l].topk_src == tk[l];
  expect(ok, "roles of ratios [0,2,2,1,1,1], kv sources [1,3], index sources [1,3,4]: kv [-,1,1,3,3,3], top-k [-,1,1,3,4,4]");
  bool threw = false;
  try {
    k::csa_layers({0, 2, 1}, {1}, {1});  // layer 2 (ratio 1) has only a ratio-2 source
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  expect(threw, "a layer without a source of its ratio is refused");
}

// 200 positions of random inputs through the 6 layers: the candidate selection's invariants, and the two halves of
// the heads add up to the output of all heads.
void test_synthetic() {
  Model m = synthetic(7);
  const k::CsaShape &s = m.s;
  const int N = 200, H = s.hidden;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  k::CsaRefSeq st(6);
  std::vector<float> x(H), out(H), half0(H), half1(H);
  bool cand_ok = true, split_ok = true, fin = true;
  int truncated = 0;
  double split_err = 0;
  for (int p = 0; p < N; ++p) {
    for (float &v : x) v = nd(rng);
    for (int l = 0; l < 6; ++l) {
      const bool split = l == 5 && p % 50 == 49;
      k::CsaRefSeq copy0 = split ? st : k::CsaRefSeq(0), copy1 = split ? st : k::CsaRefSeq(0);
      k::CsaRefTrace tr;
      k::csa_ref_step(s, l, m.w[l], x.data(), st, out.data(), &tr);
      for (float v : out) fin &= std::isfinite(v);
      if (l == 3) {
        // candidate source: the newest block kept, every kept block inside the visible rows
        const int nv = p + 1, nb = (nv + 7) / 8;
        const auto &blocks = st.sel[3].blocks;
        cand_ok &= std::find(blocks.begin(), blocks.end(), (nv - 1) / 8) != blocks.end();
        cand_ok &= static_cast<int>(blocks.size()) == std::min(nb, s.cand_blocks) && blocks.back() < nb;
      }
      if (l == 4) {
        // the next index source: the top 16 of the candidate rows only
        const auto &blocks = st.sel[3].blocks;
        int ncand = 0;
        for (int b : blocks) ncand += std::min(8, p + 1 - b * 8);
        cand_ok &= static_cast<int>(tr.ids.size()) == std::min(ncand, s.top_k);
        for (int r : tr.ids) cand_ok &= std::find(blocks.begin(), blocks.end(), r / 8) != blocks.end();
        truncated += ncand > s.top_k;
      }
      if (split) {
        k::CsaRefOpts o0, o1;
        o0.nheads = o1.nheads = 8;
        o1.head0 = 8;
        // the earlier layers' states of this position are in the copies already; layer 5 is a consumer
        k::csa_ref_step(s, l, m.w[l], x.data(), copy0, half0.data(), nullptr, o0);
        k::csa_ref_step(s, l, m.w[l], x.data(), copy1, half1.data(), nullptr, o1);
        for (int i = 0; i < H; ++i) half0[i] += half1[i];
        const double e = rel_err(half0.data(), out.data(), H);
        split_err = std::max(split_err, e);
        split_ok &= e <= 1e-6;
      }
    }
  }
  expect(cand_ok && truncated > 0, "candidate blocks: the newest kept, at most 4; layer 4 picks its top 16 inside them (" +
                                       std::to_string(truncated) + " positions with more than 16 candidates)");
  char buf[160];
  std::snprintf(buf, sizeof buf, "heads 0-7 + heads 8-15 = all heads (layer 5, 4 positions): rel err %.1e <= 1e-6", split_err);
  expect(split_ok, buf);
  expect(fin, "finite outputs, 200 positions x 6 layers");
}

// ---- llama.cpp golden data ----------------------------------------------------------------------------------------------
// One dump file: the rows of each token (parts of the decode calls; a regular file is one part).
struct Dump {
  struct Part {
    int64_t pos0 = 0, n = 0;
    size_t off = 0, bytes = 0;
  };
  std::vector<char> data;
  std::vector<Part> parts;
  // Row of token t and its length in 4-byte values; nullptr when no part holds t.
  const void *row(int64_t t, int64_t *len) const {
    for (const Part &p : parts)
      if (t >= p.pos0 && t < p.pos0 + p.n) {
        *len = static_cast<int64_t>(p.bytes / 4 / p.n);
        return data.data() + p.off + static_cast<size_t>(t - p.pos0) * *len * 4;
      }
    return nullptr;
  }
};

Dump load_dump(const xenithium::json::Value &index, const std::string &dir, const std::string &name, int layer) {
  Dump d;
  const auto *files = index.get_array("files");
  if (!files) return d;
  for (const auto &f : files->arr) {
    const auto *n = f.get_string("name");
    const auto *l = f.get("layer");
    const auto *occ = f.get("occurrence");
    if (!n || *n != name || !l || static_cast<int>(l->num) != layer || (occ && occ->num != 0)) continue;
    std::ifstream in(dir + "/" + *f.get_string("file"), std::ios::binary);
    d.data.assign(std::istreambuf_iterator<char>(in), {});
    const auto *reg = f.get("regular");
    if (reg && reg->b) {
      const auto *shape = f.get_array("shape");
      d.parts.push_back({0, static_cast<int64_t>(shape->arr[0].num), 0, d.data.size()});
    } else if (const auto *parts = f.get_array("parts")) {
      for (const auto &p : parts->arr) {
        if (p.get("token_axis")->num < 0) continue;
        d.parts.push_back({static_cast<int64_t>(p.get("pos0")->num), static_cast<int64_t>(p.get("n_tokens")->num),
                           static_cast<size_t>(p.get("offset")->num), static_cast<size_t>(p.get("nbytes")->num)});
      }
    }
    break;
  }
  return d;
}

// The test model's shape and weights from its GGUF.
Model load_model(const xenithium::model::GgufModel &g) {
  Model m;
  k::CsaShape &s = m.s;
  const std::string a = "deepseek41.";
  s.hidden = static_cast<int>(g.get_int(a + "embedding_length"));
  s.heads = static_cast<int>(g.get_int(a + "attention.head_count"));
  s.q_rank = static_cast<int>(g.get_int(a + "attention.q_lora_rank"));
  s.groups = static_cast<int>(g.get_int(a + "attention.output_group_count"));
  s.o_rank = static_cast<int>(g.get_int(a + "attention.output_lora_rank"));
  s.top_k = static_cast<int>(g.get_int(a + "attention.indexer.top_k"));
  s.cand_src = static_cast<int>(g.get_int(a + "attention.indexer.candidate_source_layer", -1));
  s.cand_blocks = static_cast<int>(g.get_int(a + "attention.indexer.candidate_top_k_blocks", 0));
  s.cand_block = static_cast<int>(g.get_int(a + "attention.indexer.candidate_block_size", 0));
  s.eps = static_cast<float>(g.get_num(a + "attention.layer_norm_rms_epsilon"));
  s.rope_plain = k::csa_rope_plain(static_cast<float>(g.get_num(a + "rope.freq_base")));
  s.rope_comp = k::csa_rope_yarn(static_cast<float>(g.get_num(a + "attention.compress_rope_freq_base")),
                                 static_cast<float>(g.get_num(a + "rope.scaling.factor")),
                                 static_cast<float>(g.get_num(a + "rope.scaling.yarn_beta_fast")),
                                 static_cast<float>(g.get_num(a + "rope.scaling.yarn_beta_slow")),
                                 static_cast<int>(g.get_int(a + "rope.scaling.original_context_length")));
  auto ints = [&](const std::string &key) {
    std::vector<int> v;
    for (int64_t x : g.get_ints(a + key)) v.push_back(static_cast<int>(x));
    return v;
  };
  s.layers = k::csa_layers(ints("attention.compress_ratios"), ints("attention.kv_source_layers"), ints("attention.indexer.source_layers"));
  auto load = [&](const std::string &name) -> const float * {
    const auto *t = g.find(name);
    if (!t) return nullptr;
    float *p = m.add(static_cast<size_t>(t->numel()));
    g.read_rows_f32(*t, 0, t->rows(), p);
    return p;
  };
  for (size_t l = 0; l < s.layers.size(); ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    k::CsaRefWeights w;
    w.q_a = load(b + "attn_q_a.weight");
    w.q_norm = load(b + "attn_q_a_norm.weight");
    w.q_b = load(b + "attn_q_b.weight");
    w.kv = load(b + "attn_kv.weight");
    w.kv_norm = load(b + "attn_kv_a_norm.weight");
    w.sinks = load(b + "attn_sinks.weight");
    w.o_a = load(b + "attn_output_a.weight");
    w.o_b = load(b + "attn_output_b.weight");
    w.c_kv = load(b + "attn_compressor_kv.weight");
    w.c_gate = load(b + "attn_compressor_gate.weight");
    w.c_norm = load(b + "attn_compressor_norm.weight");
    w.ik = load(b + "indexer.attn_k.weight");
    w.ik_norm = load(b + "indexer.k_norm.weight");
    w.iq_b = load(b + "indexer.attn_q_b.weight");
    w.proj = load(b + "indexer.proj.weight");
    m.w.push_back(w);
  }
  return m;
}

// Error sums of one compared tensor of one layer.
struct Acc {
  double num = 0, den = 0, worst = 0;
  int64_t n = 0;
  void add(const float *got, const float *ref, size_t len) {
    double a = 0, b = 0;
    for (size_t i = 0; i < len; ++i) {
      const double d = static_cast<double>(got[i]) - ref[i];
      a += d * d;
      b += static_cast<double>(ref[i]) * ref[i];
    }
    num += a;
    den += b;
    worst = std::max(worst, b > 0 ? std::sqrt(a / b) : std::sqrt(a));
    ++n;
  }
  double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

void test_golden() {
  const char *ge = std::getenv("XEN_CSA_GGUF");
  const char *gd = std::getenv("XEN_CSA_GOLDEN");
  const std::string gguf = ge ? ge : "/srv/storage4b/coordinator-data/xen-ds-f67f47b7/mini/ds41-csa-mini.gguf";
  const std::string dir = gd ? gd : "/srv/storage4b/coordinator-data/xen-ds-f67f47b7/golden";
  std::ifstream ji(dir + "/INDEX.json");
  if (!ji || !std::ifstream(gguf)) {
    std::printf("[SKIP] golden comparison: no %s/INDEX.json or %s\n", dir.c_str(), gguf.c_str());
    return;
  }
  std::stringstream ss;
  ss << ji.rdbuf();
  xenithium::json::Value index;
  std::string err;
  if (!xenithium::json::parse(ss.str(), index, &err)) {
    expect(false, "INDEX.json parses: " + err);
    return;
  }
  const auto g = xenithium::model::GgufModel::open(gguf);
  Model m = load_model(g);
  const k::CsaShape &s = m.s;
  const int NL = static_cast<int>(s.layers.size()), H = s.hidden;

  std::vector<Dump> x(NL), ref(NL), kv(NL), qr(NL), score(NL), topk(NL);
  for (int l = 0; l < NL; ++l) {
    x[l] = load_dump(index, dir, "attn_norm", l);
    ref[l] = load_dump(index, dir, "attn_out", l);
    kv[l] = load_dump(index, dir, "kv", l);
    qr[l] = load_dump(index, dir, "qr_norm", l);
    score[l] = load_dump(index, dir, "idx_score", l);
    topk[l] = load_dump(index, dir, "idx_top_k", l);
    if (x[l].parts.empty() || ref[l].parts.empty()) {
      expect(false, "layer " + std::to_string(l) + ": attn_norm and attn_out dumps in " + dir);
      return;
    }
  }
  const int64_t T = x[0].parts.back().pos0 + x[0].parts.back().n;
  // full steps (attention + output) at these positions; the store and the selection at every position
  auto full = [&](int64_t t) { return t < 8 || t % 61 == 0 || t >= T - 24; };
  std::printf("  golden: %s, %lld tokens, %d layers\n", dir.c_str(), static_cast<long long>(T), NL);

  k::CsaRefSeq st(NL);
  std::vector<Acc> e_out(NL), e_kv(NL), e_qr(NL), e_score(NL);
  // selection: ids compared, ids equal, ids in one set only, of them near-ties; selections with more candidates than top_k
  int64_t ids_all = 0, ids_eq = 0, ids_diff = 0, ids_near = 0, sel_trunc = 0, sel_exact = 0;
  double worst_tie_rel = 0, worst_tie_abs = 0;
  std::vector<float> out(H);
  for (int64_t t = 0; t < T; ++t) {
    for (int l = 0; l < NL; ++l) {
      const k::CsaLayer &L = s.layers[l];
      int64_t len = 0;
      const float *xt = static_cast<const float *>(x[l].row(t, &len));
      k::CsaRefTrace tr;
      if (full(t)) {
        k::csa_ref_step(s, l, m.w[l], xt, st, out.data(), &tr);
        if (const float *r = static_cast<const float *>(ref[l].row(t, &len))) e_out[l].add(out.data(), r, H);
      } else {
        k::csa_ref_store(s, l, m.w[l], xt, st, &tr);
        k::csa_ref_select(s, l, m.w[l], xt, st, &tr);
      }
      if (const float *r = static_cast<const float *>(kv[l].row(t, &len))) e_kv[l].add(tr.kv.data(), r, tr.kv.size());
      if (!tr.qr.empty())
        if (const float *r = static_cast<const float *>(qr[l].row(t, &len))) e_qr[l].add(tr.qr.data(), r, tr.qr.size());
      if (L.ratio == 0 || L.topk_src != l) continue;

      // the index scores of the visible rows, then the selection as sets (llama.cpp's ids of invisible rows dropped)
      const int nv = static_cast<int>((t + 1) / L.ratio);
      if (nv == 0) continue;
      if (const float *r = static_cast<const float *>(score[l].row(t, &len)); r && len >= nv) e_score[l].add(tr.score.data(), r, nv);
      const int32_t *lt = static_cast<const int32_t *>(topk[l].row(t, &len));
      if (!lt) continue;
      std::vector<int> lc;
      for (int64_t i = 0; i < len; ++i)
        if (lt[i] >= 0 && lt[i] < nv) lc.push_back(lt[i]);
      std::sort(lc.begin(), lc.end());
      const std::vector<int> &mine = tr.ids;
      std::vector<int> both;
      std::set_intersection(mine.begin(), mine.end(), lc.begin(), lc.end(), std::back_inserter(both));
      ids_all += static_cast<int64_t>(mine.size());
      ids_eq += static_cast<int64_t>(both.size());
      const bool trunc = static_cast<int>(mine.size()) == s.top_k && nv > s.top_k;
      sel_trunc += trunc;
      sel_exact += trunc && both.size() == mine.size() && lc.size() == mine.size();
      if (both.size() == mine.size() && lc.size() == mine.size()) continue;
      float kth = INFINITY;
      for (int r : mine) kth = std::min(kth, tr.score[r]);
      std::vector<int> diff;
      std::set_symmetric_difference(mine.begin(), mine.end(), lc.begin(), lc.end(), std::back_inserter(diff));
      for (int r : diff) {
        const double ab = std::fabs(static_cast<double>(tr.score[r]) - kth), rel = ab / std::max(1e-30, std::fabs(static_cast<double>(kth)));
        ++ids_diff;
        ids_near += rel <= 1e-4;
        worst_tie_rel = std::max(worst_tie_rel, rel);
        worst_tie_abs = std::max(worst_tie_abs, ab);
      }
    }
  }

  for (int l = 0; l < NL; ++l) {
    std::printf("  layer %d (ratio %d): kv %.2e  qr_norm %.2e  idx_score %.2e (%lld rows)  attn_out %.2e (worst token %.2e, %lld tokens)\n", l,
                s.layers[l].ratio, e_kv[l].rel(), e_qr[l].rel(), e_score[l].rel(), static_cast<long long>(e_score[l].n), e_out[l].rel(),
                e_out[l].worst, static_cast<long long>(e_out[l].n));
    char buf[160];
    std::snprintf(buf, sizeof buf, "layer %d: attn_out vs llama.cpp over %lld tokens: rel err %.3e <= 1e-3", l, static_cast<long long>(e_out[l].n),
                  e_out[l].rel());
    expect(e_out[l].n > 0 && e_out[l].rel() <= 1e-3, buf);
  }
  const double frac = ids_all ? static_cast<double>(ids_eq) / ids_all : 0;
  char buf[320];
  std::snprintf(buf, sizeof buf,
                "selection: %lld of %lld selected rows equal (%.4f %% >= 99 %%); %lld of %lld truncated selections exact; %lld rows in one set "
                "only, %lld of them within 1e-4 of the 512th score (worst rel %.2e, abs %.2e)",
                static_cast<long long>(ids_eq), static_cast<long long>(ids_all), 100 * frac, static_cast<long long>(sel_exact),
                static_cast<long long>(sel_trunc), static_cast<long long>(ids_diff), static_cast<long long>(ids_near), worst_tie_rel, worst_tie_abs);
  expect(ids_all > 0 && sel_trunc > 0 && frac >= 0.99 && ids_near == ids_diff, buf);
}
}  // namespace

int main() {
  test_layers();
  test_synthetic();
  test_golden();
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures);
  return g_failures ? 1 : 0;
}
