// Gate for MLA + DSA decode (kernels/attention/mla.hpp) against the host reference mla_ref_step with bf16_points.
// Weights: GLM-5.3-Flash layer 3 from $XEN_MLA_WTS (a folder with weights.json + L3/*.f32). When it is not set or the
// folder has no weights.json, the test uses synthetic random weights (scale 1 / sqrt(k)).
// The device weights: Wa, Wqb, Wiqb and Wo int8 per row (XEN_MLA_IQB16=1: Wiqb bf16), Wia bf16, attn_k_b and attn_v_b
// int8 per (head, row). XEN_MLA_KVB16=1: attn_k_b / attn_v_b raw bf16 (the form the GLM-5.3 loader uses).
// The reference uses the same dequantised and bf16 values.
// One sequence. The block input of position p is x = bf16(N(0, 1) attn_norm), from a seed that is a function of p.
// Context N: the first checked row is at position N - 1 (it sees N tokens). N = 100, 2,051 (the last context without a
// selection), 2,052 (the first context with a selection) and 8,192. mla_store fills the cache in 32-row steps. Then
// decode steps of 1, 4 and 32 rows at position N - 1 are compared with the reference:
//   out     per-row relative L2 <= 2e-2 (the test prints each row's value and the max abs difference)
//   cache   latent rows <= 2 bf16 ulps, pooled keys <= 4 (at most 1 in 10^4 over 2), or <= 2^-8 x the row's rms (values near zero)
//           int8 latent: each value code x scale within 1.25 code steps + 2 bf16 ulps of the reference's, each scale
//           within 2 bf16 ulps of the reference's (the device's bf16 latent is within 2 ulps of the reference's)
// The latent is int8 (the default) and the reference runs with lat_i8; XEN_MLA_INT8=0: the bf16 latent, the reference
// without lat_i8 (the bits and the bounds before the int8 latent).
// A fork: mla_copy_pages copies every page to a free physical page and the page table names the copies; the decode at
// position 8,191 must give the bits it gave before.
//   select  device sel vs the reference pools. A pool in only one of the two sets must be a near-tie: its reference
//           score is within 1e-5 relative of the 512th score (scale at least 1e-3 x the largest |score|).
// XEN_MLA_CARDS = 1: one card with all 64 heads. 2 (default): two cards with 32 heads each and the pair wire. Then both
// cards must give bit-identical out and the same sel, also over 1,000 one-row decode steps from position 2,099.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/mla.hpp"
#include "xenithium/kernels/attention/mla_ref.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kH = 4096, kHeads = 64, kQR = 1536;
constexpr int kLat = k::kMlaLat, kQk = k::kMlaQk, kID = k::kMlaIdxDim, kIH = k::kMlaIdxHeads;
constexpr int kR = k::kStepRows32;  // scratch rows (rows_cap)
constexpr int kCap = 8192 + 128;    // tokens of the test cache: 130 logical pages
constexpr double kOutRel = 2e-2;    // bound of out's per-row relative L2
constexpr double kTieRel = 1e-5;    // bound of a near-tie (relative to the 512th reference score)
constexpr int kUlps = 2;            // bound of a cache value (bf16 ulps)

int g_failures = 0;
int g_parity = 0;  // the wire parity: it alternates on each decode call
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
template <typename T>
std::vector<T> rd(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}
std::vector<uint16_t> rd16(sycl::queue &q, const bf16 *p, size_t n) { return rd(q, reinterpret_cast<const uint16_t *>(p), n); }
std::vector<uint16_t> bits(const std::vector<float> &v) {
  std::vector<uint16_t> b(v.size());
  for (size_t i = 0; i < v.size(); ++i) b[i] = k::bf16_bits(v[i]);
  return b;
}
// bf16 bits as an ordered integer: the ulp distance of a and b is |ord(a) - ord(b)|.
int ord16(uint16_t b) { return (b & 0x8000) ? -static_cast<int>(b & 0x7fff) : static_cast<int>(b); }

// ---------------------------------------------------------------- weights
// One layer's weights, fp32, safetensors order ([out][in]).
struct Layer {
  bool real = false;
  std::vector<float> q_a, q_norm, q_b, kv_a, kv_norm, k_b, v_b, o, ik, ik_w, ik_b, gate, ape, proj, iq_b, attn_norm;
};

bool read_f32(const std::string &path, size_t n, std::vector<float> &v) {
  FILE *fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  v.resize(n);
  const size_t got = std::fread(v.data(), 4, n, fp);
  const bool more = std::fgetc(fp) != EOF;
  std::fclose(fp);
  return got == n && !more;
}
// The "file" value of tensor `name` in weights.json ("name": {"file": "...", ...}). Empty when it is absent.
std::string json_file(const std::string &json, const std::string &name) {
  const size_t a = json.find("\"" + name + "\"");
  if (a == std::string::npos) return {};
  const size_t f = json.find("\"file\"", a);
  if (f == std::string::npos) return {};
  const size_t b = json.find('"', json.find(':', f));
  if (b == std::string::npos) return {};
  const size_t e = json.find('"', b + 1);
  return e == std::string::npos ? std::string() : json.substr(b + 1, e - b - 1);
}

Layer load_layer() {
  Layer L;
  struct T {
    const char *name;
    std::vector<float> *v;
    size_t n;
  };
  const std::vector<T> ts = {
      {"attn_q_a.weight", &L.q_a, size_t{kQR} * kH},
      {"attn_q_a_norm.weight", &L.q_norm, size_t{kQR}},
      {"attn_q_b.weight", &L.q_b, size_t{kHeads} * kQk * kQR},
      {"attn_kv_a_mqa.weight", &L.kv_a, size_t{kLat} * kH},
      {"attn_kv_a_norm.weight", &L.kv_norm, size_t{kLat}},
      {"attn_k_b.weight", &L.k_b, size_t{kHeads} * kLat * kQk},
      {"attn_v_b.weight", &L.v_b, size_t{kHeads} * kQk * kLat},
      {"attn_output.weight", &L.o, size_t{kH} * kHeads * kQk},
      {"indexer.attn_k.weight", &L.ik, size_t{kID} * kH},
      {"indexer.k_norm.weight", &L.ik_w, size_t{kID}},
      {"indexer.k_norm.bias", &L.ik_b, size_t{kID}},
      {"indexer_compressor_gate.weight", &L.gate, size_t{kID} * kH},
      {"indexer_compressor_ape.weight", &L.ape, size_t{k::kMlaPool} * kID},
      {"indexer.proj.weight", &L.proj, size_t{kIH} * kH},
      {"indexer.attn_q_b.weight", &L.iq_b, size_t{kIH} * kID * kQR},
      {"attn_norm.weight", &L.attn_norm, size_t{kH}},
  };
  const char *env = std::getenv("XEN_MLA_WTS");
  const std::string dir = env && *env ? env : "";
  std::string json;
  if (FILE *fp = dir.empty() ? nullptr : std::fopen((dir + "/weights.json").c_str(), "rb")) {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) json.append(buf, n);
    std::fclose(fp);
  }
  if (!json.empty()) {
    bool ok = true;
    for (const auto &t : ts) {
      const std::string file = json_file(json, std::string("blk.3.") + t.name);
      if (file.empty() || !read_f32(dir + "/" + file, t.n, *t.v)) {
        std::printf("  weights: %s is missing or has the wrong size\n", t.name);
        ok = false;
        break;
      }
    }
    expect(ok, "real layer-3 weights load from " + dir);
    if (ok) {
      L.real = true;
      return L;
    }
  } else {
    std::printf("[SKIP] real weights: %s, the test uses synthetic weights\n",
                dir.empty() ? "XEN_MLA_WTS is not set" : (dir + "/weights.json is absent").c_str());
  }
  std::mt19937 rng(31);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto fill = [&](const T &t, float sd, float mean) {
    t.v->resize(t.n);
    for (auto &x : *t.v) x = mean + nd(rng) * sd;
  };
  auto isq = [](int kk) { return 1.f / std::sqrt(static_cast<float>(kk)); };
  for (const auto &t : ts) {
    const std::string nm = t.name;
    if (nm == "attn_q_a.weight" || nm == "attn_kv_a_mqa.weight" || nm == "indexer.attn_k.weight" ||
        nm == "indexer_compressor_gate.weight" || nm == "indexer.proj.weight")
      fill(t, isq(kH), 0.f);
    else if (nm == "attn_q_b.weight" || nm == "indexer.attn_q_b.weight") fill(t, isq(kQR), 0.f);
    else if (nm == "attn_k_b.weight") fill(t, isq(kQk), 0.f);
    else if (nm == "attn_v_b.weight") fill(t, isq(kLat), 0.f);
    else if (nm == "attn_output.weight") fill(t, isq(kHeads * kQk), 0.f);
    else if (nm == "indexer.k_norm.bias") fill(t, 0.1f, 0.f);
    else if (nm == "indexer_compressor_ape.weight") fill(t, 0.5f, 0.f);
    else fill(t, 0.1f, 1.f);  // the norm weights
  }
  return L;
}

// Rows of w [n][kk] to int8 codes and one scale per row (quantize_i8_rows of the bf16 values). w gets the dequantised
// values (the reference's).
void quant_rows(float *w, int n, int kk, int8_t *codes, float *scale) {
  const size_t nk = static_cast<size_t>(n) * kk;
  std::vector<uint16_t> b(nk);
  for (size_t i = 0; i < nk; ++i) b[i] = k::bf16_bits(w[i]);
  k::quantize_i8_rows(b.data(), n, kk, codes, scale, 1);
  for (int r = 0; r < n; ++r)
    for (int j = 0; j < kk; ++j) w[static_cast<size_t>(r) * kk + j] = codes[static_cast<size_t>(r) * kk + j] * scale[r];
}
void round_bf16(std::vector<float> &v) {
  for (auto &x : v) x = bfr(x);
}

bool iqb16() {
  static const bool v = std::getenv("XEN_MLA_IQB16") && std::atoi(std::getenv("XEN_MLA_IQB16")) == 1;
  return v;
}
bool kvb16() {
  static const bool v = std::getenv("XEN_MLA_KVB16") && std::atoi(std::getenv("XEN_MLA_KVB16")) == 1;
  return v;
}

// The device weights of every card on the host. prepare() changes L to the values that the device holds.
struct Host {
  std::vector<int8_t> a, qb, kb, vb;  // a [2048][H], qb [64 x 256][QR], kb [64 x 512][256], vb [64 x 256][512]
  std::vector<float> a_s, qb_s, kb_s, vb_s;
  std::vector<uint16_t> ia, iqb;               // ia [288][H], iqb [4096][QR]
  std::vector<uint16_t> kb16, vb16;            // XEN_MLA_KVB16=1: attn_k_b / attn_v_b as raw bf16 (no scale)
  std::vector<int8_t> iqb8;                    // Wiqb int8 per row (the default; XEN_MLA_IQB16=1: bf16 in iqb)
  std::vector<float> iqb8_s;
  std::vector<std::vector<int8_t>> o;          // per card: the k slice [H][o_k]
  std::vector<std::vector<float>> o_s;
};
Host prepare(Layer &L, int cards) {
  Host h;
  const size_t H = kH;
  h.a.resize((kQR + kLat) * H);
  h.a_s.resize(kQR + kLat);
  quant_rows(L.q_a.data(), kQR, kH, h.a.data(), h.a_s.data());
  quant_rows(L.kv_a.data(), kLat, kH, h.a.data() + kQR * H, h.a_s.data() + kQR);
  round_bf16(L.ik);
  round_bf16(L.gate);
  round_bf16(L.proj);
  for (const auto *v : {&L.ik, &L.gate, &L.proj}) {
    const auto b = bits(*v);
    h.ia.insert(h.ia.end(), b.begin(), b.end());
  }
  h.qb.resize(L.q_b.size());
  h.qb_s.resize(kHeads * kQk);
  quant_rows(L.q_b.data(), kHeads * kQk, kQR, h.qb.data(), h.qb_s.data());
  if (iqb16()) {
    round_bf16(L.iq_b);
    h.iqb = bits(L.iq_b);
  } else {
    h.iqb8.resize(L.iq_b.size());
    h.iqb8_s.resize(kIH * kID);
    quant_rows(L.iq_b.data(), kIH * kID, kQR, h.iqb8.data(), h.iqb8_s.data());
  }
  if (kvb16()) {
    round_bf16(L.k_b);
    round_bf16(L.v_b);
    h.kb16 = bits(L.k_b);
    h.vb16 = bits(L.v_b);
  } else {
    h.kb.resize(L.k_b.size());
    h.kb_s.resize(kHeads * kLat);
    quant_rows(L.k_b.data(), kHeads * kLat, kQk, h.kb.data(), h.kb_s.data());
    h.vb.resize(L.v_b.size());
    h.vb_s.resize(kHeads * kQk);
    quant_rows(L.v_b.data(), kHeads * kQk, kLat, h.vb.data(), h.vb_s.data());
  }
  // Wo: each card quantises its own k slice. The reference takes the slices' dequantised values side by side.
  const int ok = kHeads * kQk / cards, OK = kHeads * kQk;
  for (int c = 0; c < cards; ++c) {
    std::vector<float> sl(H * ok);
    for (int n = 0; n < kH; ++n) std::memcpy(&sl[n * ok], &L.o[n * OK + static_cast<size_t>(c) * ok], ok * 4ull);
    h.o.emplace_back(sl.size());
    h.o_s.emplace_back(kH);
    quant_rows(sl.data(), kH, ok, h.o.back().data(), h.o_s.back().data());
    for (int n = 0; n < kH; ++n) std::memcpy(&L.o[n * OK + static_cast<size_t>(c) * ok], &sl[n * ok], ok * 4ull);
  }
  return h;
}

k::MlaRefWeights ref_weights(const Layer &L) {
  k::MlaRefWeights w;
  w.hidden = kH;
  w.heads = kHeads;
  w.q_rank = kQR;
  w.q_a = L.q_a.data();
  w.q_norm = L.q_norm.data();
  w.q_b = L.q_b.data();
  w.kv_a = L.kv_a.data();
  w.kv_norm = L.kv_norm.data();
  w.k_b = L.k_b.data();
  w.v_b = L.v_b.data();
  w.o = L.o.data();
  w.ik = L.ik.data();
  w.ik_w = L.ik_w.data();
  w.ik_b = L.ik_b.data();
  w.gate = L.gate.data();
  w.ape = L.ape.data();
  w.proj = L.proj.data();
  w.iq_b = L.iq_b.data();
  return w;
}

// ---------------------------------------------------------------- cards
struct Card {
  sycl::queue *q = nullptr;
  k::MlaShape s;
  k::MlaWeights w;
  k::MlaCache cache;
  k::MlaScratch sc;
  k::PairWire wire;
  bf16 *x = nullptr, *out = nullptr;
  int32_t *pos = nullptr;
  std::vector<int32_t> pages;  // host copy of the page table
  int pool_pages = 0;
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
k::DenseWeights dense_bf16(xenithium::Fabric &f, int c, const uint16_t *b, int n, int kk, std::vector<void *> &mem) {
  std::vector<uint16_t> packed(k::dense_packed_elems(n, kk));
  k::pack_dense_bf16(b, n, kk, packed.data());
  return k::DenseWeights{upn(f, c, packed.data(), packed.size(), mem), nullptr, k::DenseKind::bf16, n, kk};
}

Card make_card(xenithium::Fabric &f, int c, int cards, const Host &h, const Layer &L) {
  Card d;
  d.q = &f.compute(c);
  d.s.cards = cards;
  d.s.card = c;
  const auto &s = d.s;
  const int hq = s.hq();
  auto &m = d.mem;
  d.w.a = dense_i8(f, c, h.a.data(), h.a_s.data(), s.a_n(), kH, m);
  d.w.ia = dense_bf16(f, c, h.ia.data(), s.ia_n(), kH, m);
  d.w.qb = dense_i8(f, c, h.qb.data() + static_cast<size_t>(c) * s.q_n() * kQR, h.qb_s.data() + static_cast<size_t>(c) * s.q_n(), s.q_n(), kQR, m);
  d.w.iqb = iqb16() ? dense_bf16(f, c, h.iqb.data(), s.iq_n(), kQR, m) : dense_i8(f, c, h.iqb8.data(), h.iqb8_s.data(), s.iq_n(), kQR, m);
  const size_t hk = static_cast<size_t>(hq) * kLat * kQk;  // codes per card of attn_k_b (and of attn_v_b)
  if (kvb16()) {
    d.w.kb = k::MlaHeadWeights{upn(f, c, h.kb16.data() + c * hk, hk, m), nullptr, k::DenseKind::bf16, kLat, kQk};
    d.w.vb = k::MlaHeadWeights{upn(f, c, h.vb16.data() + c * hk, hk, m), nullptr, k::DenseKind::bf16, kQk, kLat};
  } else {
    d.w.kb = k::MlaHeadWeights{upn(f, c, h.kb.data() + c * hk, hk, m), upn(f, c, h.kb_s.data() + static_cast<size_t>(c) * hq * kLat, static_cast<size_t>(hq) * kLat, m),
                               k::DenseKind::i8, kLat, kQk};
    d.w.vb = k::MlaHeadWeights{upn(f, c, h.vb.data() + c * hk, hk, m), upn(f, c, h.vb_s.data() + static_cast<size_t>(c) * hq * kQk, static_cast<size_t>(hq) * kQk, m),
                               k::DenseKind::i8, kQk, kLat};
  }
  d.w.o = dense_i8(f, c, h.o[c].data(), h.o_s[c].data(), kH, s.o_k(), m);
  d.w.q_norm = upn(f, c, L.q_norm.data(), L.q_norm.size(), m);
  d.w.kv_norm = upn(f, c, L.kv_norm.data(), L.kv_norm.size(), m);
  d.w.ik_w = upn(f, c, L.ik_w.data(), L.ik_w.size(), m);
  d.w.ik_b = upn(f, c, L.ik_b.data(), L.ik_b.size(), m);
  d.w.ape = upn(f, c, L.ape.data(), L.ape.size(), m);
  // cache: a random page table into a pool of twice the logical pages. Unused pages keep the poison.
  const int lp = kCap / k::kMlaPage;
  d.pool_pages = 2 * lp;
  std::vector<int32_t> all(d.pool_pages);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), std::mt19937(77 + c));
  d.pages.assign(all.begin(), all.begin() + lp);
  const size_t P = d.pool_pages, ring = static_cast<size_t>(k::kMlaRing) * k::kMlaRingRow;
  const bool i8 = k::mla_int8();
  k::mla_alloc_latent(d.cache, P, i8, [&](size_t bytes) { return dev(f, c, bytes, m); });
  d.cache.kc = static_cast<bf16 *>(dev(f, c, P * k::mla_page_kc_elems() * 2, m));
  d.cache.ring = static_cast<bf16 *>(dev(f, c, ring * 2, m));
  d.cache.pages = upn(f, c, d.pages.data(), d.pages.size(), m);
  d.cache.max_tokens = kCap;
  d.cache.slot_pages = 0;
  if (i8) {
    d.q->memset(d.cache.lat8, 0xA5, P * k::mla_page_lat_bytes(true));
    d.q->memset(d.cache.lscale, 0xA5, P * k::mla_page_scale_bytes(true));
  } else {
    d.q->memset(d.cache.lat, 0xA5, P * k::mla_page_lat_bytes(false));
  }
  d.q->memset(d.cache.kc, 0xA5, P * k::mla_page_kc_elems() * 2);
  d.q->memset(d.cache.ring, 0xA5, ring * 2).wait();
  auto &sc = d.sc;
  const size_t R = kR;
  sc.ya = static_cast<float *>(dev(f, c, R * s.a_n() * 4, m));
  sc.yi = static_cast<float *>(dev(f, c, R * s.ia_n() * 4, m));
  sc.qr = static_cast<bf16 *>(dev(f, c, R * s.q_rank * 2, m));
  sc.yq = static_cast<float *>(dev(f, c, R * s.q_n() * 4, m));
  sc.yiq = static_cast<float *>(dev(f, c, R * s.iq_n() * 4, m));
  sc.qabs = static_cast<bf16 *>(dev(f, c, R * hq * kLat * 2, m));
  sc.kg = static_cast<bf16 *>(dev(f, c, R * k::kMlaRingRow * 2, m));
  sc.iw = static_cast<float *>(dev(f, c, R * kIH * 4, m));
  sc.nblk = static_cast<int32_t *>(dev(f, c, R * 4, m));
  sc.score = static_cast<uint32_t *>(dev(f, c, k::mla_score_words(kCap, kR) * 4, m));
  sc.cand_key = static_cast<uint32_t *>(dev(f, c, R * 16 * 512 * 4, m));
  sc.cand_id = static_cast<int32_t *>(dev(f, c, R * 16 * 512 * 4, m));
  sc.cand_n = static_cast<int32_t *>(dev(f, c, R * 16 * 4, m));
  sc.sel = static_cast<int32_t *>(dev(f, c, R * k::kMlaTopPools * 4, m));
  sc.sel_n = static_cast<int32_t *>(dev(f, c, R * 4, m));
  sc.part = static_cast<float *>(dev(f, c, k::mla_part_floats(s, kR) * 4, m));
  sc.ol = static_cast<bf16 *>(dev(f, c, R * hq * kLat * 2, m));
  sc.attn = static_cast<bf16 *>(dev(f, c, R * s.o_k() * 2, m));
  sc.partial = static_cast<float *>(dev(f, c, R * kH * 4, m));
  d.x = static_cast<bf16 *>(dev(f, c, static_cast<size_t>(k::kMaxShape) * kH * 2, m));
  d.out = static_cast<bf16 *>(dev(f, c, R * kH * 2, m));
  d.pos = static_cast<int32_t *>(dev(f, c, 64, m));
  d.q->memset(d.x, 0, static_cast<size_t>(k::kMaxShape) * kH * 2).wait();
  if (cards > 1) {
    d.wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kH, cards) * 4));
    m.push_back(d.wire.inbox);
    d.wire.error = static_cast<uint32_t *>(dev(f, c, 4096, m));
    k::pair_wire_init(*d.q, kH, d.wire.inbox, cards).wait();
    d.q->memset(d.wire.error, 0, 4).wait();
  }
  return d;
}

// ---------------------------------------------------------------- steps
// x of position p: bf16(N(0, 1) attn_norm[i]) from a seed of p. xb gets the bits, xf the values.
void make_x(const Layer &L, int p, uint16_t *xb, float *xf) {
  std::mt19937 rng(1000003u + static_cast<uint32_t>(p));
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int i = 0; i < kH; ++i) {
    xb[i] = k::bf16_bits(nd(rng) * L.attn_norm[i]);
    xf[i] = k::bf16_value(xb[i]);
  }
}
std::vector<uint16_t> x_rows(const Layer &L, int p0, int rows) {
  std::vector<uint16_t> xb(static_cast<size_t>(rows) * kH);
  std::vector<float> xf(kH);
  for (int r = 0; r < rows; ++r) make_x(L, p0 + r, &xb[static_cast<size_t>(r) * kH], xf.data());
  return xb;
}

// mla_store of positions [from & ~3, to) on every card, 32 rows per step. The start goes back to the pool's first
// position: the ring (16 rows by position % 16) then holds the open pool's members again, also after a 32-row step
// at a later position wrote over them.
void store_range(std::vector<Card> &cs, const Layer &L, int from, int to) {
  for (int p0 = from & ~(k::kMlaPool - 1); p0 < to; p0 += kR) {
    const int rows = std::min(kR, to - p0);
    const auto xb = x_rows(L, p0, rows);
    for (auto &d : cs) {
      d.q->memcpy(d.x, xb.data(), xb.size() * 2);
      d.q->memcpy(d.pos, &p0, 4);
      const k::MlaStep st{d.pos, p0 + rows, 0, 0};
      k::mla_store(*d.q, d.s, rows, d.x, d.w, d.cache, st, d.sc);
    }
    for (auto &d : cs) d.q->wait_and_throw();
  }
}
// mla_decode of `rows` rows at position p0 on every card (each card submits before any card waits: the wire).
void decode(std::vector<Card> &cs, const Layer &L, int p0, int rows) {
  const auto xb = x_rows(L, p0, rows);
  for (auto &d : cs) {
    d.q->memcpy(d.x, xb.data(), xb.size() * 2);
    d.q->memcpy(d.pos, &p0, 4);
    const k::MlaStep st{d.pos, p0 + rows, 0, 0};
    k::mla_decode(*d.q, d.s, rows, d.x, d.w, d.cache, st, d.sc, cs.size() > 1 ? &d.wire : nullptr, g_parity & 1, d.out);
  }
  ++g_parity;
  for (auto &d : cs) d.q->wait_and_throw();
}

// ---------------------------------------------------------------- checks
struct UlpCmp {
  size_t n = 0, u1 = 0, u2 = 0, over2 = 0, bad = 0;
  int worst = 0, bound = kUlps;
  void add_row(const uint16_t *dv, const float *ref, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double floor = std::ldexp(std::sqrt(ss / len), -8);
    for (int i = 0; i < len; ++i) {
      const int u = std::abs(ord16(dv[i]) - ord16(k::bf16_bits(ref[i])));
      ++n;
      worst = std::max(worst, u);
      u1 += u == 1;
      u2 += u == 2;
      over2 += u > 2 && !(std::fabs(static_cast<double>(k::bf16_value(dv[i])) - ref[i]) <= floor);
      if (u > bound && !(std::fabs(static_cast<double>(k::bf16_value(dv[i])) - ref[i]) <= floor)) ++bad;
    }
  }
  std::string text() const {
    return fmt("worst %d ulp(s), %zu at 1 ulp, %zu at 2 ulps, %zu over the bound, of %zu", worst, u1, u2, bad, n);
  }
};

// out of R rows vs the reference rows: per-row relative L2 and max abs. Two cards: both cards' bits.
void check_out(std::vector<Card> &cs, const std::vector<std::vector<float>> &ref, int N, int R) {
  std::vector<std::vector<uint16_t>> outs;
  for (auto &d : cs) outs.push_back(rd16(*d.q, d.out, static_cast<size_t>(R) * kH));
  double worst = 0, sum = 0, max_abs = 0;
  std::string rows;
  for (int j = 0; j < R; ++j) {
    double ss = 0, se = 0;
    for (int i = 0; i < kH; ++i) {
      const double r = ref[j][i], dv = k::bf16_value(outs[0][static_cast<size_t>(j) * kH + i]);
      ss += r * r;
      se += (dv - r) * (dv - r);
      max_abs = std::max(max_abs, std::fabs(dv - r));
    }
    const double rel = std::sqrt(se / std::max(ss, 1e-300));
    if (!(rel <= worst)) worst = rel;
    sum += rel;
    rows += fmt(" %.2e", rel);
  }
  std::printf("  context %d, %d row(s): out rel L2 per row:%s\n", N, R, rows.c_str());
  expect(worst <= kOutRel, fmt("context %d, %d row(s): out per-row relative L2 <= %.0e (max %.2e, mean %.2e, max abs %.3g)", N, R, kOutRel, worst,
                               sum / R, max_abs));
  if (cs.size() > 1) expect(outs[0] == outs[1], fmt("context %d, %d row(s): both cards' out bit-identical", N, R));
}

// sel of the rows with more than 512 complete pools vs the reference pools (near-ties allowed). Two cards: the same sel.
void check_select(std::vector<Card> &cs, const std::vector<k::MlaRefTrace> &tr, int N, int R) {
  const int P = N - 1, T = k::kMlaTopPools;
  std::vector<std::vector<int32_t>> sel, seln;
  for (auto &d : cs) {
    sel.push_back(rd(*d.q, d.sc.sel, static_cast<size_t>(R) * T));
    seln.push_back(rd(*d.q, d.sc.sel_n, static_cast<size_t>(R)));
  }
  int rows_sel = 0, exact = 0, bad_rows = 0;
  size_t diff_pools = 0, bad_pools = 0;
  double worst = 0;
  bool same = true;
  for (int j = 0; j < R; ++j) {
    const int nblk = (P + j + 1) / k::kMlaPool;
    if (nblk <= T) continue;
    ++rows_sel;
    const auto b0 = sel[0].begin() + static_cast<size_t>(j) * T;
    for (size_t c = 1; c < cs.size(); ++c)
      same &= seln[c][j] == seln[0][j] && std::equal(b0, b0 + T, sel[c].begin() + static_cast<size_t>(j) * T);
    if (seln[0][j] != T) {
      std::printf("  context %d row %d: sel_n %d, want %d\n", N, j, seln[0][j], T);
      ++bad_rows;
      continue;
    }
    const std::vector<int> dv(b0, b0 + T);
    bool valid = dv.front() >= 0 && dv.back() < nblk;
    for (int i = 1; i < T; ++i) valid &= dv[i - 1] < dv[i];
    if (!valid) {
      std::printf("  context %d row %d: sel is not ascending or has a pool out of 0 .. %d\n", N, j, nblk - 1);
      ++bad_rows;
      continue;
    }
    const auto &ref = tr[j].pools;
    const auto &score = tr[j].score;
    std::vector<int> diff;
    std::set_symmetric_difference(dv.begin(), dv.end(), ref.begin(), ref.end(), std::back_inserter(diff));
    if (diff.empty()) {
      ++exact;
      continue;
    }
    std::vector<float> srt(score.begin(), score.end());
    std::nth_element(srt.begin(), srt.begin() + (T - 1), srt.end(), std::greater<float>());
    const double kth = srt[T - 1];
    double smax = 0;  // floor of the tie scale: a 512th score near 0 (negative head weights) is no scale
    for (const float v : score) smax = std::max(smax, std::fabs(static_cast<double>(v)));
    diff_pools += diff.size();
    for (const int b : diff) {
      const double rel = std::fabs(score[b] - kth) / std::max(std::fabs(kth), 1e-3 * smax + 1e-30);
      worst = std::max(worst, rel);
      bad_pools += rel > kTieRel;
    }
  }
  if (!rows_sel) return;
  expect(bad_rows == 0 && bad_pools == 0,
         fmt("context %d, %d row(s): sel vs the reference pools: %d row(s) select, %d exact, %zu pool(s) differ (worst %.2e of the 512th score, "
             "bound %.0e), %zu over the bound, %d bad row(s)",
             N, R, rows_sel, exact, diff_pools, worst, kTieRel, bad_pools, bad_rows));
  if (cs.size() > 1) expect(same, fmt("context %d, %d row(s): both cards' sel identical", N, R));
}

// latent rows of positions 0 .. n-1 and the pooled keys of their complete pools vs the reference state, every card
void check_cache(std::vector<Card> &cs, const k::MlaRefState &st, int N) {
  const int n = st.n;
  for (size_t c = 0; c < cs.size(); ++c) {
    auto &d = cs[c];
    const size_t P = d.pool_pages;
    const auto kc = rd16(*d.q, d.cache.kc, P * k::mla_page_kc_elems());
    UlpCmp cl, ck;
    ck.bound = 4;  // a pooled key = softmax-weighted sum of 4 keys: the device exp differs from the host's in the last fp32 bits
    if (d.cache.lat8) {
      const auto codes = rd(*d.q, d.cache.lat8, P * k::mla_page_lat_elems());
      const auto scales = rd(*d.q, reinterpret_cast<const uint16_t *>(d.cache.lscale), P * k::kMlaPage);
      auto h2f = [](uint16_t b) { return static_cast<float>(sycl::bit_cast<sycl::half>(b)); };
      size_t bad = 0, scale_bad = 0, exact = 0;
      for (int p = 0; p < n; ++p) {
        const size_t row = static_cast<size_t>(d.pages[p / k::kMlaPage]) * k::kMlaPage + p % k::kMlaPage, r0 = static_cast<size_t>(p) * kLat;
        const double sd = h2f(scales[row]), sr = h2f(st.lscale[p]);
        scale_bad += !(std::fabs(sd - sr) <= sr / 50);
        bool same = scales[row] == st.lscale[p];
        for (int i = 0; i < kLat; ++i) {
          const double vr = st.lat[r0 + i];
          same &= codes[row * kLat + i] == st.lat8[r0 + i];
          bad += !(std::fabs(codes[row * kLat + i] * sd - vr) <= 1.25 * sr + std::fabs(vr) / 48);
        }
        exact += same;
      }
      expect(bad == 0 && scale_bad == 0,
             fmt("context %d, card %zu: int8 latent rows 0 .. %d: values within 1.25 code steps + 2 bf16 ulps, scales within 2 bf16 ulps of the reference's: "
                 "%zu value(s), %zu scale(s) over the bound; %zu of %d rows have the reference's codes and scale",
                 N, c, n - 1, bad, scale_bad, exact, n));
    } else {
      const auto lat = rd16(*d.q, d.cache.lat, P * k::mla_page_lat_elems());
      for (int p = 0; p < n; ++p) {
        const size_t row = static_cast<size_t>(d.pages[p / k::kMlaPage]) * k::kMlaPage + p % k::kMlaPage;
        cl.add_row(&lat[row * kLat], &st.lat[static_cast<size_t>(p) * kLat], kLat);
      }
      expect(cl.bad == 0, fmt("context %d, card %zu: latent rows 0 .. %d <= %d ulps: %s", N, c, n - 1, kUlps, cl.text().c_str()));
    }
    for (int b = 0; b < n / k::kMlaPool; ++b) {
      const size_t row = static_cast<size_t>(d.pages[b / k::kMlaPagePools]) * k::kMlaPagePools + b % k::kMlaPagePools;
      ck.add_row(&kc[row * kID], &st.pooled[static_cast<size_t>(b) * kID], kID);
    }
    expect(ck.bad == 0 && ck.over2 * 10000 <= ck.n, fmt("context %d, card %zu: pooled keys 0 .. %d <= 4 ulps, at most 1 in 10^4 over 2: %s", N, c,
                                                       n / k::kMlaPool - 1, ck.text().c_str()));
  }
}

// ---------------------------------------------------------------- tests
void test_contexts(std::vector<Card> &cs, const Layer &L) {
  const k::MlaRefWeights rw = ref_weights(L);
  k::MlaRefOpts opt;
  opt.bf16_points = true;
  opt.lat_i8 = k::mla_int8();
  k::MlaRefState st;
  std::vector<uint16_t> xb(kH);
  std::vector<float> xf(kH);
  for (const int N : {100, 2051, 2052, 8192}) {
    const int P = N - 1;  // the first checked row's position
    store_range(cs, L, st.n, P);
    for (int p = st.n; p < P; ++p) {
      make_x(L, p, xb.data(), xf.data());
      k::mla_ref_store(rw, xf.data(), st, opt);
    }
    // the reference rows P .. P + 31 (row j depends only on positions <= P + j: the 1- and 4-row steps use the first ones)
    std::vector<std::vector<float>> ref(kR, std::vector<float>(kH));
    std::vector<k::MlaRefTrace> tr(kR);
    for (int j = 0; j < kR; ++j) {
      make_x(L, P + j, xb.data(), xf.data());
      k::mla_ref_step(rw, xf.data(), st, ref[j].data(), &tr[j], opt);
    }
    for (const int R : {1, 4, kR}) {
      decode(cs, L, P, R);
      check_out(cs, ref, N, R);
      check_select(cs, tr, N, R);
    }
    check_cache(cs, st, N);  // after the 32-row step: positions 0 .. P + 31
    k::mla_ref_truncate(st, P);
  }
}

// A fork's copy: every logical page goes to a free physical page (the pool has twice the logical pages; the free ones
// hold the poison) and the page table names the copies. The 4-row decode at position 8,191 reads the copied latent
// rows (codes and scales with the int8 latent) and pooled keys: the same out bits as before the copy.
void test_fork(std::vector<Card> &cs, const Layer &L) {
  const int p0 = 8191, R = 4;
  store_range(cs, L, p0, p0);  // the open pool's members back in the ring
  decode(cs, L, p0, R);
  std::vector<std::vector<uint16_t>> before;
  for (auto &d : cs) before.push_back(rd16(*d.q, d.out, static_cast<size_t>(R) * kH));
  for (auto &d : cs) {
    std::vector<char> used(d.pool_pages, 0);
    for (const int32_t pg : d.pages) used[pg] = 1;
    std::vector<int32_t> copy;
    for (int pg = 0; pg < d.pool_pages; ++pg)
      if (!used[pg]) copy.push_back(pg);
    for (size_t i = 0; i < d.pages.size(); ++i) k::mla_copy_pages(*d.q, d.cache, static_cast<size_t>(copy[i]), static_cast<size_t>(d.pages[i]), 1);
    d.q->memcpy(const_cast<int32_t *>(d.cache.pages), copy.data(), copy.size() * 4).wait();
    d.pages = copy;
  }
  decode(cs, L, p0, R);
  for (size_t c = 0; c < cs.size(); ++c)
    expect(rd16(*cs[c].q, cs[c].out, static_cast<size_t>(R) * kH) == before[c],
           fmt("card %zu: after mla_copy_pages to other physical pages, the %d-row decode at position %d gives the same out bits", c, R, p0));
}

// Two cards: 1,000 one-row steps from position 2,099. Both cards must select the same pools and give the same out.
void test_steps(std::vector<Card> &cs, const Layer &L) {
  const int p0 = 2099, steps = 1000, T = k::kMlaTopPools;
  store_range(cs, L, p0, p0);  // the open pool's members back in the ring
  int sel_diff = 0, out_diff = 0;
  for (int i = 0; i < steps; ++i) {
    decode(cs, L, p0 + i, 1);
    const auto s0 = rd(*cs[0].q, cs[0].sc.sel, T), s1 = rd(*cs[1].q, cs[1].sc.sel, T);
    const auto n0 = rd(*cs[0].q, cs[0].sc.sel_n, 1), n1 = rd(*cs[1].q, cs[1].sc.sel_n, 1);
    const auto o0 = rd16(*cs[0].q, cs[0].out, kH), o1 = rd16(*cs[1].q, cs[1].out, kH);
    sel_diff += n0 != n1 || s0 != s1;
    out_diff += o0 != o1;
  }
  expect(sel_diff == 0, fmt("two cards, %d one-row steps from position %d: the same sel on both cards (%d step(s) differ)", steps, p0, sel_diff));
  expect(out_diff == 0, fmt("two cards, %d one-row steps from position %d: out bit-identical (%d step(s) differ)", steps, p0, out_diff));
}

}  // namespace

int main() {
  try {
    const char *ce = std::getenv("XEN_MLA_CARDS");
    const int cards = ce && *ce ? std::atoi(ce) : 2;
    if (cards != 1 && cards != 2) throw std::runtime_error("XEN_MLA_CARDS must be 1 or 2");
    const auto loader = xenithium::l0::Loader::open();
    if (loader.size() < static_cast<size_t>(cards))
      throw std::runtime_error(fmt("XEN_MLA_CARDS = %d, but %zu card(s) are visible", cards, loader.size()));
    xenithium::Fabric f(loader, cards == 2 ? std::vector<size_t>{0, 1} : std::vector<size_t>{0});
    Layer L = load_layer();
    std::printf("MLA decode: %s weights, %s latent, %d card(s), %d q heads per card\n", L.real ? "real layer-3" : "synthetic",
                k::mla_int8() ? "int8" : "bf16 (XEN_MLA_INT8=0)", cards, kHeads / cards);
    std::vector<Card> cs;
    {
      const Host h = prepare(L, cards);
      for (int c = 0; c < cards; ++c) cs.push_back(make_card(f, c, cards, h, L));
    }
    if (cards == 2) {
      cs[0].wire.peer_inbox = cs[1].wire.inbox;
      cs[1].wire.peer_inbox = cs[0].wire.inbox;
    }
    test_contexts(cs, L);
    test_fork(cs, L);
    if (cards == 2) {
      test_steps(cs, L);
      for (size_t c = 0; c < cs.size(); ++c) {
        const auto e = rd(*cs[c].q, cs[c].wire.error, 1);
        expect(e[0] == 0, fmt("card %zu: wire error word 0 (got %u)", c, e[0]));
      }
    }
    for (auto &d : cs)
      for (void *p : d.mem) f.release(p);
    cs.clear();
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
