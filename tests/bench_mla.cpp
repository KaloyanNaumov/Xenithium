// xenithium-bench-mla: MLA + DSA decode (mla_decode) on one card, 1 row, the q heads of one card at TP2 (32 heads).
// One device cannot run the two-card wire. The shape is cards 1 with heads 32, and the times do not include the
// two-card pair_reduce (the sum of the Wo partials over the wire). The one-card pair_reduce (fp32 -> bf16) is included.
// Env: XEN_BENCH_CARD = the loader's device index (default 0). ZE_AFFINITY_MASK selects the physical card.
//      XEN_MLA_WTS = the layer-3 weights folder (weights.json + L3/*.f32). Unset or without weights.json: synthetic weights.
//      XEN_MLA_IQB16=1: Wiqb bf16 (default int8 per row). XEN_MLA_KVB16=1: attn_k_b / attn_v_b raw bf16 (default int8).
// Contexts 4,096 and 32,768: the decode row is at position context - 1. mla_store fills the cache in 32-row steps.
// Per context: 20 warm-up calls, then 200 timed calls. The bench prints the wall time per call, the median GPU span
// and the median time of each launch (profiling events), the bytes of one call (weights + cache rows read) and the share
// of the 590 GB/s floor.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/kernels/attention/mla.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kH = 4096, kHeads = 64, kHq = 32, kQR = 1536;
constexpr int kLat = k::kMlaLat, kQk = k::kMlaQk, kID = k::kMlaIdxDim, kIH = k::kMlaIdxHeads;
constexpr int kR = k::kStepRows32;  // scratch rows (rows_cap)
constexpr int kCap = 32768 + 64;    // tokens of the cache: 513 pages
constexpr int kWarm = 20, kReps = 200;
constexpr double kFloorBps = 590e9;  // the bandwidth of the floor

double ev_us(const sycl::event &e, double &start) {
  try {
    const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (a == 0 && b == 0) return -1;
    start = static_cast<double>(a) * 1e-3;
    return static_cast<double>(b - a) * 1e-3;
  } catch (const std::exception &) {
    return -1;  // no profiling info (a launch that did not run)
  }
}
double median(std::vector<double> v) {
  if (v.empty()) return -1;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// ---------------------------------------------------------------- weights (fp32, safetensors order)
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
    float sd, mean;  // of the synthetic weights
  };
  auto isq = [](int kk) { return 1.f / std::sqrt(static_cast<float>(kk)); };
  const std::vector<T> ts = {
      {"attn_q_a.weight", &L.q_a, size_t{kQR} * kH, isq(kH), 0.f},
      {"attn_q_a_norm.weight", &L.q_norm, size_t{kQR}, 0.1f, 1.f},
      {"attn_q_b.weight", &L.q_b, size_t{kHeads} * kQk * kQR, isq(kQR), 0.f},
      {"attn_kv_a_mqa.weight", &L.kv_a, size_t{kLat} * kH, isq(kH), 0.f},
      {"attn_kv_a_norm.weight", &L.kv_norm, size_t{kLat}, 0.1f, 1.f},
      {"attn_k_b.weight", &L.k_b, size_t{kHeads} * kLat * kQk, isq(kQk), 0.f},
      {"attn_v_b.weight", &L.v_b, size_t{kHeads} * kQk * kLat, isq(kLat), 0.f},
      {"attn_output.weight", &L.o, size_t{kH} * kHeads * kQk, isq(kHeads * kQk), 0.f},
      {"indexer.attn_k.weight", &L.ik, size_t{kID} * kH, isq(kH), 0.f},
      {"indexer.k_norm.weight", &L.ik_w, size_t{kID}, 0.1f, 1.f},
      {"indexer.k_norm.bias", &L.ik_b, size_t{kID}, 0.1f, 0.f},
      {"indexer_compressor_gate.weight", &L.gate, size_t{kID} * kH, isq(kH), 0.f},
      {"indexer_compressor_ape.weight", &L.ape, size_t{k::kMlaPool} * kID, 0.5f, 0.f},
      {"indexer.proj.weight", &L.proj, size_t{kIH} * kH, isq(kH), 0.f},
      {"indexer.attn_q_b.weight", &L.iq_b, size_t{kIH} * kID * kQR, isq(kQR), 0.f},
      {"attn_norm.weight", &L.attn_norm, size_t{kH}, 0.1f, 1.f},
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
    for (const auto &t : ts) {
      const std::string file = json_file(json, std::string("blk.3.") + t.name);
      if (file.empty() || !read_f32(dir + "/" + file, t.n, *t.v)) throw std::runtime_error(std::string("weights: ") + t.name + " is missing or has the wrong size");
    }
    L.real = true;
    return L;
  }
  std::mt19937 rng(31);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (const auto &t : ts) {
    t.v->resize(t.n);
    for (auto &x : *t.v) x = t.mean + nd(rng) * t.sd;
  }
  return L;
}

// rows [n][kk] -> int8 codes + one scale per row (of the bf16 values)
void quant_rows(const float *w, int n, int kk, std::vector<int8_t> &codes, std::vector<float> &scale) {
  const size_t nk = static_cast<size_t>(n) * kk;
  std::vector<uint16_t> b(nk);
  for (size_t i = 0; i < nk; ++i) b[i] = k::bf16_bits(w[i]);
  codes.resize(nk);
  scale.resize(n);
  k::quantize_i8_rows(b.data(), n, kk, codes.data(), scale.data(), 1);
}

struct Bench {
  xenithium::Fabric &f;
  sycl::queue &q;
  k::MlaShape s;
  k::MlaWeights w;
  k::MlaCache c;
  k::MlaScratch sc;
  bf16 *x = nullptr, *out = nullptr;
  int32_t *pos = nullptr;
  std::vector<void *> mem;
  std::mt19937 rng{5};
  std::vector<float> norm;  // attn_norm: the scale of the random x

  void *dev(size_t bytes) {
    void *p = f.alloc(0, std::max<size_t>(bytes, 64));
    mem.push_back(p);
    return p;
  }
  template <typename T>
  T *up(const T *v, size_t n) {
    auto *p = static_cast<T *>(dev(n * sizeof(T)));
    q.memcpy(p, v, n * sizeof(T)).wait();
    return p;
  }
  k::DenseWeights dense_i8(const float *wf, int n, int kk) {
    std::vector<int8_t> codes, packed(k::dense_packed_elems(n, kk));
    std::vector<float> scale;
    quant_rows(wf, n, kk, codes, scale);
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
    return k::DenseWeights{up(packed.data(), packed.size()), up(scale.data(), scale.size()), k::DenseKind::i8, n, kk};
  }
  k::DenseWeights dense_bf16(const std::vector<const std::vector<float> *> &parts, int n, int kk) {
    std::vector<uint16_t> b, packed(k::dense_packed_elems(n, kk));
    for (const auto *p : parts)
      for (const float v : *p) b.push_back(k::bf16_bits(v));
    k::pack_dense_bf16(b.data(), n, kk, packed.data());
    return k::DenseWeights{up(packed.data(), packed.size()), nullptr, k::DenseKind::bf16, n, kk};
  }
  k::MlaHeadWeights head_i8(const float *wf, int n, int kk) {
    std::vector<int8_t> codes;
    std::vector<float> scale;
    quant_rows(wf, kHq * n, kk, codes, scale);
    return k::MlaHeadWeights{up(codes.data(), codes.size()), up(scale.data(), scale.size()), k::DenseKind::i8, n, kk};
  }

  k::MlaHeadWeights head_bf16(const float *wf, int n, int kk) {
    std::vector<uint16_t> b(static_cast<size_t>(kHq) * n * kk);
    for (size_t i = 0; i < b.size(); ++i) b[i] = k::bf16_bits(wf[i]);
    return k::MlaHeadWeights{up(b.data(), b.size()), nullptr, k::DenseKind::bf16, n, kk};
  }

  Bench(xenithium::Fabric &fab, const Layer &L) : f(fab), q(fab.compute(0)) {
    s.heads = kHq;  // card 0's half of the 64 heads at TP2
    s.cards = 1;
    s.card = 0;
    norm = L.attn_norm;
    {
      std::vector<float> a(L.q_a);
      a.insert(a.end(), L.kv_a.begin(), L.kv_a.end());
      w.a = dense_i8(a.data(), s.a_n(), kH);
    }
    w.ia = dense_bf16({&L.ik, &L.gate, &L.proj}, s.ia_n(), kH);
    w.qb = dense_i8(L.q_b.data(), s.q_n(), kQR);  // heads 0 .. 31
    // The weight formats mla_decode takes: Wiqb int8 per row (default; XEN_MLA_IQB16=1: bf16, 6.3 MB more);
    // XEN_MLA_KVB16=1 stores attn_k_b / attn_v_b as raw bf16 (the form the GLM-5.3 loader uses)
    const bool iqb8 = !(std::getenv("XEN_MLA_IQB16") && std::atoi(std::getenv("XEN_MLA_IQB16")) == 1);
    const bool kvb16 = std::getenv("XEN_MLA_KVB16") && std::atoi(std::getenv("XEN_MLA_KVB16")) == 1;
    w.iqb = iqb8 ? dense_i8(L.iq_b.data(), s.iq_n(), kQR) : dense_bf16({&L.iq_b}, s.iq_n(), kQR);
    w.kb = kvb16 ? head_bf16(L.k_b.data(), kLat, kQk) : head_i8(L.k_b.data(), kLat, kQk);
    w.vb = kvb16 ? head_bf16(L.v_b.data(), kQk, kLat) : head_i8(L.v_b.data(), kQk, kLat);
    std::printf("weight formats: Wiqb %s, attn_k_b / attn_v_b %s\n", iqb8 ? "int8" : "bf16", kvb16 ? "bf16" : "int8");
    {
      const int ok = s.o_k(), OK = kHeads * kQk;
      std::vector<float> o(static_cast<size_t>(kH) * ok);
      for (int n = 0; n < kH; ++n) std::memcpy(&o[static_cast<size_t>(n) * ok], &L.o[static_cast<size_t>(n) * OK], ok * 4ull);
      w.o = dense_i8(o.data(), kH, ok);
    }
    w.q_norm = up(L.q_norm.data(), L.q_norm.size());
    w.kv_norm = up(L.kv_norm.data(), L.kv_norm.size());
    w.ik_w = up(L.ik_w.data(), L.ik_w.size());
    w.ik_b = up(L.ik_b.data(), L.ik_b.size());
    w.ape = up(L.ape.data(), L.ape.size());
    const int pages = kCap / k::kMlaPage;
    std::vector<int32_t> pt(pages);
    std::iota(pt.begin(), pt.end(), 0);
    const size_t ring = static_cast<size_t>(k::kMlaRing) * k::kMlaRingRow;
    k::mla_alloc_latent(c, pages, k::mla_int8(), [&](size_t bytes) { return dev(bytes); });  // XEN_MLA_INT8=0: the bf16 latent
    c.kc = static_cast<bf16 *>(dev(pages * k::mla_page_kc_elems() * 2));
    c.ring = static_cast<bf16 *>(dev(ring * 2));
    c.pages = up(pt.data(), pt.size());
    c.max_tokens = kCap;
    c.slot_pages = 0;
    const size_t R = kR;
    sc.ya = static_cast<float *>(dev(R * s.a_n() * 4));
    sc.yi = static_cast<float *>(dev(R * s.ia_n() * 4));
    sc.qr = static_cast<bf16 *>(dev(R * s.q_rank * 2));
    sc.yq = static_cast<float *>(dev(R * s.q_n() * 4));
    sc.yiq = static_cast<float *>(dev(R * s.iq_n() * 4));
    sc.qabs = static_cast<bf16 *>(dev(R * kHq * kLat * 2));
    sc.kg = static_cast<bf16 *>(dev(R * k::kMlaRingRow * 2));
    sc.iw = static_cast<float *>(dev(R * kIH * 4));
    sc.nblk = static_cast<int32_t *>(dev(R * 4));
    sc.score = static_cast<uint32_t *>(dev(k::mla_score_words(kCap, kR) * 4));
    sc.cand_key = static_cast<uint32_t *>(dev(R * 16 * 512 * 4));
    sc.cand_id = static_cast<int32_t *>(dev(R * 16 * 512 * 4));
    sc.cand_n = static_cast<int32_t *>(dev(R * 16 * 4));
    sc.sel = static_cast<int32_t *>(dev(R * k::kMlaTopPools * 4));
    sc.sel_n = static_cast<int32_t *>(dev(R * 4));
    sc.part = static_cast<float *>(dev(k::mla_part_floats(s, kR) * 4));
    sc.ol = static_cast<bf16 *>(dev(R * kHq * kLat * 2));
    sc.attn = static_cast<bf16 *>(dev(R * s.o_k() * 2));
    sc.partial = static_cast<float *>(dev(R * kH * 4));
    x = static_cast<bf16 *>(dev(static_cast<size_t>(k::kMaxShape) * kH * 2));
    out = static_cast<bf16 *>(dev(R * kH * 2));
    pos = static_cast<int32_t *>(dev(64));
    q.memset(x, 0, static_cast<size_t>(k::kMaxShape) * kH * 2).wait();
  }
  ~Bench() {
    for (void *p : mem) f.release(p);
  }

  // `rows` rows of random x = bf16(N(0, 1) attn_norm) into the device x
  void put_x(int rows) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> xb(static_cast<size_t>(rows) * kH);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = k::bf16_bits(nd(rng) * norm[i % kH]);
    q.memcpy(x, xb.data(), xb.size() * 2).wait();
  }
  // mla_store of positions [from & ~3, to), 32 rows per step
  void fill(int from, int to) {
    for (int p0 = from & ~(k::kMlaPool - 1); p0 < to; p0 += kR) {
      const int rows = std::min(kR, to - p0);
      put_x(rows);
      q.memcpy(pos, &p0, 4).wait();
      k::mla_store(q, s, rows, x, w, c, k::MlaStep{pos, p0 + rows, 0, 0}, sc);
      q.wait_and_throw();
    }
  }

  size_t weight_bytes() const {
    auto head = [](const k::MlaHeadWeights &h) {
      const size_t nk = static_cast<size_t>(kHq) * h.n * h.k;
      return h.kind == k::DenseKind::i8 ? nk + static_cast<size_t>(kHq) * h.n * 4 : nk * 2;
    };
    return w.a.bytes() + w.ia.bytes() + w.qb.bytes() + w.iqb.bytes() + w.o.bytes() + head(w.kb) + head(w.vb) +
           (static_cast<size_t>(kQR) + kLat + 2 * kID + k::kMlaPool * kID) * 4;
  }
  // cache bytes one row at position p reads: the latent rows it attends, and every pooled key when it selects
  static size_t cache_bytes(int p) {
    const int nblk = (p + 1) / k::kMlaPool;
    const bool sel = nblk > k::kMlaTopPools;
    const int nt = sel ? k::kMlaTopPools * k::kMlaPool + (p + 1 - nblk * k::kMlaPool) : p + 1;
    return static_cast<size_t>(nt) * k::mla_lat_token_bytes(k::mla_int8()) + (sel ? static_cast<size_t>(nblk) * kID * 2 : 0);
  }

  void time(int ctx) {
    const int p = ctx - 1;
    put_x(1);
    q.memcpy(pos, &p, 4).wait();
    const k::MlaStep st{pos, p + 1, 0, 0};
    for (int i = 0; i < kWarm; ++i) k::mla_decode(q, s, 1, x, w, c, st, sc, nullptr, 0, out);
    q.wait_and_throw();
    std::vector<k::MlaEvents> ev(kReps);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kReps; ++i) ev[i] = k::mla_decode(q, s, 1, x, w, c, st, sc, nullptr, 0, out);
    q.wait_and_throw();
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
    using E = sycl::event k::MlaEvents::*;
    const std::pair<const char *, E> stages[] = {
        {"a", &k::MlaEvents::a},           {"ia", &k::MlaEvents::ia},         {"prep", &k::MlaEvents::prep},   {"qb", &k::MlaEvents::qb},
        {"absorb", &k::MlaEvents::absorb}, {"iqb", &k::MlaEvents::iqb},       {"score", &k::MlaEvents::score}, {"select", &k::MlaEvents::select},
        {"attn", &k::MlaEvents::attn},     {"merge", &k::MlaEvents::merge},   {"expand", &k::MlaEvents::expand}, {"o", &k::MlaEvents::o},
        {"reduce", &k::MlaEvents::reduce},
    };
    std::vector<double> span;
    std::string line;
    std::vector<std::vector<double>> per(std::size(stages));
    for (int i = 0; i < kReps; ++i) {
      double lo = 1e300, hi = -1e300;
      for (size_t j = 0; j < std::size(stages); ++j) {
        double start = 0;
        const double us = ev_us(ev[i].*(stages[j].second), start);
        if (us < 0) continue;
        per[j].push_back(us);
        lo = std::min(lo, start);
        hi = std::max(hi, start + us);
      }
      if (hi > lo) span.push_back(hi - lo);
    }
    for (size_t j = 0; j < std::size(stages); ++j) {
      char b[64];
      const double m = median(per[j]);
      if (m < 0) std::snprintf(b, sizeof b, " %s -", stages[j].first);
      else std::snprintf(b, sizeof b, " %s %.1f", stages[j].first, m);
      line += b;
    }
    const double gpu = median(span);
    const size_t wb = weight_bytes(), cb = cache_bytes(p);
    const double floor_us = static_cast<double>(wb + cb) / kFloorBps * 1e6;
    std::printf("context %d (1 row at position %d): %.1f us per call (wall, %d calls), GPU span median %.1f us\n", ctx, p, wall, kReps, gpu);
    std::printf("  bytes per call: weights %.2f MB + cache %.2f MB; 590 GB/s floor %.1f us = %.0f %% of the GPU span, %.0f %% of the wall time\n",
                wb / 1e6, cb / 1e6, floor_us, gpu > 0 ? 100.0 * floor_us / gpu : 0.0, 100.0 * floor_us / wall);
    std::printf("  launch medians (us):%s\n", line.c_str());
  }
};

}  // namespace

int main() {
  const char *ce = std::getenv("XEN_BENCH_CARD");
  const size_t card = ce && *ce ? std::strtoul(ce, nullptr, 10) : 0;
  try {
    const auto loader = xenithium::l0::Loader::open();
    if (card >= loader.size()) throw std::runtime_error("XEN_BENCH_CARD is out of range: " + std::to_string(loader.size()) + " device(s)");
    const auto info = loader.info(card);
    std::printf("device %zu: %s, pci %04x:%02x:%02x.%x\n", card, info.name.c_str(), info.pci_domain, info.pci_bus, info.pci_device, info.pci_function);
    xenithium::Fabric f(loader, {card});
    const Layer L = load_layer();
    std::printf("MLA decode bench: %s weights, %s latent, cards 1 x 32 q heads (the TP2 half), 1 row. The two-card pair_reduce is not included.\n",
                L.real ? "real layer-3" : "synthetic", k::mla_int8() ? "int8" : "bf16 (XEN_MLA_INT8=0)");
    Bench b(f, L);
    std::printf("weights per card: %.2f MB\n", b.weight_bytes() / 1e6);
    int filled = 0;
    for (const int ctx : {4096, 32768}) {
      b.fill(filled, ctx - 1);
      filled = ctx - 1;
      b.time(ctx);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  return 0;
}
