// Gate for the CSA attention core on the device (kernels/attention/csa.hpp: csa_prep + csa_decode) against the host
// reference csa_ref_step, on the 6-layer test model (layers 0, 2, 3, 20, 24, 25 of DeepSeek-V4.1-Flash, F32 attention
// weights) with llama.cpp's block inputs (attn_norm) of its golden prompt.
// The device weights: Wa = [attn_q_a | attn_kv], attn_q_b, attn_output_a and attn_output_b int8 per row (attn_output_b:
// each card quantises its own k slice). The reference runs on the same dequantised values and the bf16 x.
// The compressed rows and the selections are part A2's (csa_index): here the host reference's rows (as bf16) fill the
// device's CsaKv, and its selection of each checked row fills the CsaSel. The device computes the window itself.
// Context N: the first checked row is at position N - 1. N = 64 (window not full), 700 (ratio-1 layers select 512 of
// their rows), 1600 (every compressed layer selects, the candidate blocks restrict layers 4 and 5). Per layer and
// context: csa_prep fills the window from position N - 129 in 32-row steps, then steps of 1, 4 and 32 rows at N - 1:
//   out     per-row relative L2 <= 2e-2 against the reference (the error against llama.cpp's attn_out is printed)
//   window  the step's window rows and qr against the reference: <= 2 bf16 ulps, or <= 2^-8 x the row's rms
// XEN_CSA_CARDS = 1: one card with all 64 heads. 2 (default): two cards with 32 heads each and the pair wire; both
// cards' out must be bit-identical.
//   XEN_CSA_GGUF    the test GGUF (default /srv/storage4b/coordinator-data/xen-ds-f67f47b7/mini/ds41-csa-mini.gguf)
//   XEN_CSA_GOLDEN  golden-dump folder (default /srv/storage4b/coordinator-data/xen-ds-f67f47b7/golden)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa.hpp"
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kD = k::kCsaLat;
constexpr int kR = k::kStepRows32;
constexpr int kContexts[] = {64, 700, 1600};
constexpr int kTmax = 1600 + kR - 1;  // positions the reference runs
constexpr int kPoolRows = 4096;       // compressed rows per kv source on the card (pages of 64, shuffled)
constexpr double kOutRel = 2e-2;
constexpr int kUlps = 2;

int g_failures = 0;
int g_parity = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
template <typename... A>
std::string fmt(const char *f, A... a) {
  char b[512];
  std::snprintf(b, sizeof b, f, a...);
  return b;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }
int ord16(uint16_t b) { return (b & 0x8000) ? -static_cast<int>(b & 0x7fff) : static_cast<int>(b); }
template <typename T>
std::vector<T> rd(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}
std::vector<uint16_t> rd16(sycl::queue &q, const bf16 *p, size_t n) { return rd(q, reinterpret_cast<const uint16_t *>(p), n); }

// ---------------------------------------------------------------- model
struct Model {
  k::CsaShape s;
  std::vector<k::CsaRefWeights> w;
  std::vector<std::vector<float>> bufs;
  float *add(size_t n) {
    bufs.emplace_back(n);
    return bufs.back().data();
  }
};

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

// The first `rows` rows of a golden regular file [tokens][n] f32.
std::vector<float> read_rows(const std::string &path, int rows, int n) {
  std::vector<float> v(static_cast<size_t>(rows) * n);
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  if (!in) throw std::runtime_error("cannot read " + std::to_string(rows) + " rows from " + path);
  return v;
}

// Rows of w [n][kk] to int8 codes and one scale per row (of the bf16 values); w gets the dequantised values.
void quant_rows(float *w, int n, int kk, int8_t *codes, float *scale) {
  const size_t nk = static_cast<size_t>(n) * kk;
  std::vector<uint16_t> b(nk);
  for (size_t i = 0; i < nk; ++i) b[i] = k::bf16_bits(w[i]);
  k::quantize_i8_rows(b.data(), n, kk, codes, scale, 1);
  for (int r = 0; r < n; ++r)
    for (int j = 0; j < kk; ++j) w[static_cast<size_t>(r) * kk + j] = codes[static_cast<size_t>(r) * kk + j] * scale[r];
}

// The int8 matrices of one layer for every card. quantise() also changes the model's fp32 values to the dequantised ones.
struct Codes {
  std::vector<int8_t> a, qb, oa;  // a [q_rank + 512][H], qb [heads x 512][q_rank], oa [groups x o_rank][4096]
  std::vector<float> a_s, qb_s, oa_s;
  std::vector<std::vector<int8_t>> ob;  // per card: [H][ob_k]
  std::vector<std::vector<float>> ob_s;
};
Codes quantise(const k::CsaShape &s, k::CsaRefWeights &w, int cards) {
  Codes c;
  const int H = s.hidden, QR = s.q_rank, NQ = s.heads * kD, NO = s.groups * s.o_rank, OK = k::kCsaHeadGroup * kD;
  auto *q_a = const_cast<float *>(w.q_a), *kv = const_cast<float *>(w.kv), *q_b = const_cast<float *>(w.q_b);
  auto *o_a = const_cast<float *>(w.o_a), *o_b = const_cast<float *>(w.o_b);
  c.a.resize(static_cast<size_t>(QR + kD) * H);
  c.a_s.resize(QR + kD);
  quant_rows(q_a, QR, H, c.a.data(), c.a_s.data());
  quant_rows(kv, kD, H, c.a.data() + static_cast<size_t>(QR) * H, c.a_s.data() + QR);
  c.qb.resize(static_cast<size_t>(NQ) * QR);
  c.qb_s.resize(NQ);
  quant_rows(q_b, NQ, QR, c.qb.data(), c.qb_s.data());
  c.oa.resize(static_cast<size_t>(NO) * OK);
  c.oa_s.resize(NO);
  quant_rows(o_a, NO, OK, c.oa.data(), c.oa_s.data());
  const int ok = NO / cards;
  for (int cd = 0; cd < cards; ++cd) {
    std::vector<float> sl(static_cast<size_t>(H) * ok);
    for (int n = 0; n < H; ++n) std::memcpy(&sl[static_cast<size_t>(n) * ok], o_b + static_cast<size_t>(n) * NO + static_cast<size_t>(cd) * ok, ok * 4ull);
    c.ob.emplace_back(sl.size());
    c.ob_s.emplace_back(H);
    quant_rows(sl.data(), H, ok, c.ob.back().data(), c.ob_s.back().data());
    for (int n = 0; n < H; ++n) std::memcpy(o_b + static_cast<size_t>(n) * NO + static_cast<size_t>(cd) * ok, &sl[static_cast<size_t>(n) * ok], ok * 4ull);
  }
  return c;
}

// ---------------------------------------------------------------- the reference pass
// Per layer and checked position: the reference out, the window row (kv), qr and the attended compressed rows.
struct Rec {
  std::vector<float> out, kv, qr;
  std::vector<int> ids;
};
bool checked(int t) {
  for (int N : kContexts)
    if (t >= N - 1 && t < N - 1 + kR) return true;
  return false;
}

// ---------------------------------------------------------------- cards
struct Card {
  sycl::queue *q = nullptr;
  k::CsaTp tp;
  k::CsaWin win;
  k::CsaScratch sc;
  k::CsaSel sel;
  k::PairWire wire;
  std::vector<k::CsaKv> kv;  // per layer (kv sources only)
  std::vector<std::vector<int32_t>> pages;
  float *rope_plain = nullptr, *rope_comp = nullptr;
  bf16 *x = nullptr, *out = nullptr;
  int32_t *pos = nullptr;
  std::vector<void *> mem;
};
void *dev(xenithium::Fabric &f, int c, size_t bytes, std::vector<void *> &mem) {
  void *p = f.alloc(c, std::max<size_t>(bytes, 64));
  mem.push_back(p);
  return p;
}
template <typename T>
T *upn(xenithium::Fabric &f, int c, const T *v, size_t n, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(dev(f, c, n * sizeof(T), mem));
  f.compute(c).memcpy(p, v, n * sizeof(T)).wait();
  return p;
}
k::DenseWeights dense_i8(xenithium::Fabric &f, int c, const int8_t *codes, const float *scale, int n, int kk, std::vector<void *> &mem) {
  std::vector<int8_t> packed(k::dense_packed_elems(n, kk));
  k::pack_dense_i8(codes, n, kk, packed.data());
  return k::DenseWeights{upn(f, c, packed.data(), packed.size(), mem), upn(f, c, scale, static_cast<size_t>(n), mem), k::DenseKind::i8, n, kk};
}

Card make_card(xenithium::Fabric &f, int c, int cards, const k::CsaShape &s, const std::vector<float> &rp, const std::vector<float> &rc) {
  Card d;
  d.q = &f.compute(c);
  d.tp.cards = cards;
  d.tp.card = c;
  auto &m = d.mem;
  const int hq = d.tp.hq(s), ng = hq / k::kCsaHeadGroup;
  const size_t R = kR;
  d.win.rows = static_cast<bf16 *>(dev(f, c, k::csa_win_elems() * 2, m));
  d.q->memset(d.win.rows, 0xA5, k::csa_win_elems() * 2).wait();
  d.sc.ya = static_cast<float *>(dev(f, c, R * (s.q_rank + kD) * 4, m));
  d.sc.qr = static_cast<bf16 *>(dev(f, c, R * s.q_rank * 2, m));
  d.sc.yq = static_cast<float *>(dev(f, c, R * hq * kD * 4, m));
  d.sc.part = static_cast<float *>(dev(f, c, k::csa_part_floats(s, d.tp, kR) * 4, m));
  d.sc.ol = static_cast<bf16 *>(dev(f, c, R * hq * kD * 2, m));
  d.sc.oa = static_cast<bf16 *>(dev(f, c, R * ng * s.o_rank * 2, m));
  d.sc.partial = static_cast<float *>(dev(f, c, R * s.hidden * 4, m));
  d.sel.ids = static_cast<int32_t *>(dev(f, c, R * s.top_k * 4, m));
  d.sel.n = static_cast<int32_t *>(dev(f, c, R * 4, m));
  d.rope_plain = upn(f, c, rp.data(), rp.size(), m);
  d.rope_comp = upn(f, c, rc.data(), rc.size(), m);
  d.x = static_cast<bf16 *>(dev(f, c, R * s.hidden * 2, m));
  d.q->memset(d.x, 0, R * s.hidden * 2).wait();
  d.out = static_cast<bf16 *>(dev(f, c, R * s.hidden * 2, m));
  d.pos = static_cast<int32_t *>(dev(f, c, 64, m));
  d.kv.resize(s.layers.size());
  d.pages.resize(s.layers.size());
  if (cards > 1) {
    d.wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(s.hidden, cards) * 4));
    m.push_back(d.wire.inbox);
    d.wire.error = static_cast<uint32_t *>(dev(f, c, 4096, m));
    k::pair_wire_init(*d.q, s.hidden, d.wire.inbox, cards).wait();
    d.q->memset(d.wire.error, 0, 4).wait();
  }
  return d;
}

// The reference's compressed rows of kv source `l` (latents as bf16) into a page pool of twice the logical pages, by a
// shuffled page table. Unused rows keep the poison.
void upload_kv(xenithium::Fabric &f, int c, Card &d, int l, const k::CsaRefKv &ref) {
  const int lp = kPoolRows / k::kCsaPage, pp = 2 * lp;
  std::vector<int32_t> all(pp);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), std::mt19937(91 + l));
  d.pages[l].assign(all.begin(), all.begin() + lp);
  std::vector<uint16_t> lat(static_cast<size_t>(pp) * k::csa_page_lat_elems(), 0xA5A5);
  if (ref.n_rows > kPoolRows) throw std::runtime_error("upload_kv: more rows than the test pool");
  for (int i = 0; i < ref.n_rows; ++i) {
    const size_t row = static_cast<size_t>(d.pages[l][i / k::kCsaPage]) * k::kCsaPage + i % k::kCsaPage;
    for (int j = 0; j < kD; ++j) lat[row * kD + j] = k::bf16_bits(ref.rows[static_cast<size_t>(i) * k::kCsaRow + j]);
  }
  k::CsaKv kv;
  kv.lat = reinterpret_cast<bf16 *>(upn(f, c, lat.data(), lat.size(), d.mem));
  kv.pages = upn(f, c, d.pages[l].data(), d.pages[l].size(), d.mem);
  kv.max_rows = kPoolRows;
  d.kv[l] = kv;
}

struct LayerDev {
  k::CsaWeights w;
  std::vector<void *> mem;
};
LayerDev upload_layer(xenithium::Fabric &f, int c, const Card &d, const k::CsaShape &s, int l, const k::CsaRefWeights &rw, const Codes &cd) {
  LayerDev L;
  auto &m = L.mem;
  const int hq = d.tp.hq(s), ng = hq / k::kCsaHeadGroup, QR = s.q_rank, OK = k::kCsaHeadGroup * kD;
  L.w.a = dense_i8(f, c, cd.a.data(), cd.a_s.data(), QR + kD, s.hidden, m);
  L.w.qb = dense_i8(f, c, cd.qb.data() + static_cast<size_t>(c) * hq * kD * QR, cd.qb_s.data() + static_cast<size_t>(c) * hq * kD, hq * kD, QR, m);
  L.w.oa = dense_i8(f, c, cd.oa.data() + static_cast<size_t>(c) * ng * s.o_rank * OK, cd.oa_s.data() + static_cast<size_t>(c) * ng * s.o_rank,
                    ng * s.o_rank, OK, m);
  L.w.ob = dense_i8(f, c, cd.ob[c].data(), cd.ob_s[c].data(), s.hidden, ng * s.o_rank, m);
  L.w.q_norm = upn(f, c, rw.q_norm, static_cast<size_t>(QR), m);
  L.w.kv_norm = upn(f, c, rw.kv_norm, static_cast<size_t>(kD), m);
  L.w.sinks = upn(f, c, rw.sinks, static_cast<size_t>(s.heads), m);
  L.w.rope = s.layers[l].ratio ? d.rope_comp : d.rope_plain;
  L.w.rope_positions = kTmax;
  return L;
}

// One step of `rows` rows at position p0 of layer l on every card: csa_prep, then (decode) the selection upload and
// csa_decode. Each card submits before any card waits (the wire).
void step(std::vector<Card> &cs, const std::vector<LayerDev> &lw, const k::CsaShape &s, int l, const std::vector<float> &x, int p0, int rows,
          const std::vector<Rec> *rec, bool decode) {
  std::vector<uint16_t> xb(static_cast<size_t>(rows) * s.hidden);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = k::bf16_bits(x[static_cast<size_t>(p0) * s.hidden + i]);
  const k::CsaLayer &L = s.layers[l];
  std::vector<int32_t> ids(static_cast<size_t>(rows) * s.top_k, 0), n(rows, 0);
  if (decode && L.ratio)
    for (int j = 0; j < rows; ++j) {
      const auto &v = (*rec)[p0 + j].ids;
      n[j] = static_cast<int>(v.size());
      std::copy(v.begin(), v.end(), ids.begin() + static_cast<size_t>(j) * s.top_k);
    }
  for (size_t c = 0; c < cs.size(); ++c) {
    auto &d = cs[c];
    d.q->memcpy(d.x, xb.data(), xb.size() * 2);
    d.q->memcpy(d.pos, &p0, 4);
    const k::CsaStep st{d.pos, p0 + rows, 0, 0};
    k::csa_prep(*d.q, s, d.tp, l, rows, d.x, lw[c].w, d.win, st, d.sc);
    if (!decode) continue;
    d.q->memcpy(d.sel.ids, ids.data(), ids.size() * 4);
    d.q->memcpy(d.sel.n, n.data(), n.size() * 4);
    const k::CsaKv *kv = L.ratio ? &d.kv[L.kv_src] : nullptr;
    const k::CsaSel *sel = L.ratio ? &d.sel : nullptr;
    k::csa_decode(*d.q, s, d.tp, l, rows, lw[c].w, d.win, kv, sel, st, d.sc, cs.size() > 1 ? &d.wire : nullptr, g_parity & 1, d.out);
  }
  if (decode) ++g_parity;
  for (auto &d : cs) d.q->wait_and_throw();
}

struct UlpCmp {
  size_t n = 0, bad = 0;
  int worst = 0;
  void add_row(const uint16_t *dv, const float *ref, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double floor = std::ldexp(std::sqrt(ss / len), -8);
    for (int i = 0; i < len; ++i) {
      const int u = std::abs(ord16(dv[i]) - ord16(k::bf16_bits(ref[i])));
      ++n;
      worst = std::max(worst, u);
      if (u > kUlps && !(std::fabs(static_cast<double>(k::bf16_value(dv[i])) - ref[i]) <= floor)) ++bad;
    }
  }
};

double rel_l2(const float *a, const float *b, int n) {
  double se = 0, ss = 0;
  for (int i = 0; i < n; ++i) {
    se += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    ss += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(se / std::max(ss, 1e-300));
}

}  // namespace

int main() {
  try {
    const char *ce = std::getenv("XEN_CSA_CARDS");
    const int cards = ce && *ce ? std::atoi(ce) : 2;
    if (cards != 1 && cards != 2) throw std::runtime_error("XEN_CSA_CARDS must be 1 or 2");
    const char *ge = std::getenv("XEN_CSA_GGUF");
    const char *gd = std::getenv("XEN_CSA_GOLDEN");
    const std::string gguf = ge ? ge : "/srv/storage4b/coordinator-data/xen-ds-f67f47b7/mini/ds41-csa-mini.gguf";
    const std::string dir = gd ? gd : "/srv/storage4b/coordinator-data/xen-ds-f67f47b7/golden";
    if (!std::ifstream(gguf) || !std::ifstream(dir + "/INDEX.json")) {
      std::printf("[SKIP] no %s or %s/INDEX.json\n", gguf.c_str(), dir.c_str());
      return 0;
    }
    const auto g = xenithium::model::GgufModel::open(gguf);
    Model m = load_model(g);
    const k::CsaShape &s = m.s;
    const int NL = static_cast<int>(s.layers.size()), H = s.hidden;
    std::vector<Codes> codes;
    for (int l = 0; l < NL; ++l) codes.push_back(quantise(s, m.w[l], cards));
    std::vector<std::vector<float>> x(NL), ll(NL);
    for (int l = 0; l < NL; ++l) {
      x[l] = read_rows(dir + "/attn_norm-" + std::to_string(l) + ".f32", kTmax, H);
      for (float &v : x[l]) v = bfr(v);
      ll[l] = read_rows(dir + "/attn_out-" + std::to_string(l) + ".f32", kTmax, H);
    }
    std::printf("CSA decode: %s, %d layers, %d card(s), %d q heads per card, %d positions\n", gguf.c_str(), NL, cards, s.heads / cards, kTmax);

    // the reference over positions 0 .. kTmax - 1 (full steps at the checked rows)
    std::vector<std::vector<Rec>> rec(NL, std::vector<Rec>(kTmax));
    k::CsaRefSeq st(NL);
    std::vector<float> out(H);
    for (int t = 0; t < kTmax; ++t)
      for (int l = 0; l < NL; ++l) {
        const float *xt = &x[l][static_cast<size_t>(t) * H];
        k::CsaRefTrace tr;
        if (checked(t)) {
          k::csa_ref_step(s, l, m.w[l], xt, st, out.data(), &tr);
          rec[l][t] = Rec{out, tr.kv, tr.qr, tr.ids};
        } else {
          k::csa_ref_store(s, l, m.w[l], xt, st);
          k::csa_ref_select(s, l, m.w[l], xt, st);
        }
      }
    std::printf("  reference done\n");

    const auto loader = xenithium::l0::Loader::open();
    if (loader.size() < static_cast<size_t>(cards)) throw std::runtime_error(fmt("XEN_CSA_CARDS = %d, but %zu card(s) are visible", cards, loader.size()));
    xenithium::Fabric f(loader, cards == 2 ? std::vector<size_t>{0, 1} : std::vector<size_t>{0});
    const auto rp = k::csa_rope_table(s.rope_plain, kTmax), rc = k::csa_rope_table(s.rope_comp, kTmax);
    std::vector<Card> cs;
    for (int c = 0; c < cards; ++c) cs.push_back(make_card(f, c, cards, s, rp, rc));
    if (cards == 2) {
      cs[0].wire.peer_inbox = cs[1].wire.inbox;
      cs[1].wire.peer_inbox = cs[0].wire.inbox;
    }
    for (int l = 0; l < NL; ++l)
      if (s.layers[l].ratio && s.layers[l].kv_src == l)
        for (int c = 0; c < cards; ++c) upload_kv(f, c, cs[c], l, st.kv[l]);

    for (int l = 0; l < NL; ++l) {
      std::vector<LayerDev> lw;
      for (int c = 0; c < cards; ++c) lw.push_back(upload_layer(f, c, cs[c], s, l, m.w[l], codes[l]));
      for (const int N : kContexts) {
        const int P = N - 1;
        for (const int R : {1, 4, kR}) {
          for (int p0 = std::max(0, P - k::kCsaWin); p0 < P; p0 += kR) step(cs, lw, s, l, x[l], p0, std::min(kR, P - p0), nullptr, false);
          step(cs, lw, s, l, x[l], P, R, &rec[l], true);
          std::vector<std::vector<uint16_t>> outs;
          for (auto &d : cs) outs.push_back(rd16(*d.q, d.out, static_cast<size_t>(R) * H));
          double worst = 0, worst_ll = 0;
          std::vector<float> ov(H);
          for (int j = 0; j < R; ++j) {
            for (int i = 0; i < H; ++i) ov[i] = k::bf16_value(outs[0][static_cast<size_t>(j) * H + i]);
            worst = std::max(worst, rel_l2(ov.data(), rec[l][P + j].out.data(), H));
            worst_ll = std::max(worst_ll, rel_l2(ov.data(), &ll[l][static_cast<size_t>(P + j) * H], H));
          }
          expect(worst <= kOutRel, fmt("layer %d (ratio %d), context %d, %d row(s): out vs reference: max per-row rel L2 %.2e <= %.0e (vs llama.cpp %.2e)", l,
                                       s.layers[l].ratio, N, R, worst, kOutRel, worst_ll));
          if (cards > 1) expect(outs[0] == outs[1], fmt("layer %d, context %d, %d row(s): both cards' out bit-identical", l, N, R));
          if (R != kR) continue;
          for (size_t c = 0; c < cs.size(); ++c) {
            const auto ring = rd16(*cs[c].q, cs[c].win.rows, k::csa_win_elems());
            const auto qr = rd16(*cs[c].q, cs[c].sc.qr, static_cast<size_t>(kR) * s.q_rank);
            UlpCmp cw, cq;
            for (int j = 0; j < kR; ++j) {
              cw.add_row(&ring[static_cast<size_t>((P + j) % k::kCsaRing) * kD], rec[l][P + j].kv.data(), kD);
              cq.add_row(&qr[static_cast<size_t>(j) * s.q_rank], rec[l][P + j].qr.data(), s.q_rank);
            }
            expect(cw.bad == 0 && cq.bad == 0, fmt("layer %d, context %d, card %zu: window rows (worst %d ulps, %zu over) and qr (worst %d ulps, %zu over)",
                                                   l, N, c, cw.worst, cw.bad, cq.worst, cq.bad));
          }
        }
      }
      for (auto &L : lw)
        for (void *p : L.mem) f.release(p);
    }
    for (size_t c = 0; c < cs.size(); ++c) {
      if (cards > 1) {
        const auto e = rd(*cs[c].q, cs[c].wire.error, 1);
        expect(e[0] == 0, fmt("card %zu: wire error word 0 (got %u)", c, e[0]));
      }
      for (void *p : cs[c].mem) f.release(p);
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
