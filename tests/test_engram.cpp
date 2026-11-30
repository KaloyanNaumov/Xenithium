// Gate for the DeepSeek-V4.1 n-gram table block (kernels/embed/engram.hpp) on one card: the int8 kv GEMM and the
// gate-and-add against the host reference, teacher-forced on the device's own kv. Synthetic weights at the model's
// shape (hidden 5120, 4 streams, E 6144) and at a small shape, 1 and 4 rows.
//   kv:  within 2^-7 max(|ref|, row rms) of the int8 GEMM reference (double), <= 1 % of values off its bf16 rounding
//   add: the new streams from the device's kv and the input streams, within 2^-7 max(|ref|, stream rms), <= 1 % off
//   run to run: bit-identical
// Then the time of engram_add for 1 row at the model's shape (the brief's gate: 350 us on card B): the median GPU span
// from the kv GEMM's start to the gate's end over 200 calls, 4 weight copies in turn (628 MB, more than the L2).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/embed/engram.hpp"
#include "xenithium/kernels/embed/engram_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }

struct BoundCmp {
  double scaled = 0, lim = 0;
  size_t off = 0, n = 0, pct = 1;
  BoundCmp(double l, size_t p) : lim(l), pct(p) {}
  template <typename T>
  void add_row(const T *dev, const double *ref, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += ref[i] * ref[i];
    const double rms = std::sqrt(ss / len);
    for (int i = 0; i < len; ++i) {
      ++n;
      off += bfr(static_cast<float>(dev[i])) != bfr(static_cast<float>(ref[i]));
      scaled = std::max(scaled, std::fabs(dev[i] - ref[i]) / std::max({std::fabs(ref[i]), rms, 1e-30}));
    }
  }
  bool ok() const { return scaled <= lim && off * 100 <= n * pct; }
  std::string text() const {
    char b[128];
    std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms), %zu / %zu differ (%.3f %%)", scaled, off, n, 100.0 * off / std::max<size_t>(1, n));
    return b;
  }
};

double ev_us(const sycl::event &a, const sycl::event &b) {
  const auto t0 = a.get_profiling_info<sycl::info::event_profiling::command_start>();
  const auto t1 = b.get_profiling_info<sycl::info::event_profiling::command_end>();
  return static_cast<double>(t1 - t0) * 1e-3;
}

struct Card {
  sycl::queue *q = nullptr;
  k::EngramShape s;
  std::vector<k::EngramWeights> w;  // copies of the same weights (timing)
  std::vector<float> deq;           // dequantised kv [kv_n][E]
  std::vector<float> gate;          // [S][H]
  k::EngramScratch sc;
  bf16 *res = nullptr;
  std::vector<void *> mem;
};

Card make_card(xenithium::Fabric &f, const k::EngramShape &s, int copies, unsigned seed) {
  Card d;
  d.q = &f.compute(0);
  d.s = s;
  const int n = s.kv_n(), E = s.emb;
  std::mt19937 rng(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::vector<uint16_t> wb(static_cast<size_t>(n) * E);
  for (auto &x : wb) x = k::bf16_bits(n01(rng) * 0.02f);
  std::vector<int8_t> codes(wb.size());
  std::vector<float> sc(n);
  k::quantize_i8_rows(wb.data(), n, E, codes.data(), sc.data(), 1);
  d.deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int j = 0; j < E; ++j) d.deq[static_cast<size_t>(r) * E + j] = codes[static_cast<size_t>(r) * E + j] * sc[r];
  std::vector<int8_t> packed(k::dense_packed_elems(n, E));
  k::pack_dense_i8(codes.data(), n, E, packed.data());
  d.gate.resize(static_cast<size_t>(s.width()));
  for (auto &x : d.gate) x = 1.f + 0.3f * n01(rng);
  auto up = [&](const void *src, size_t bytes) {
    void *p = f.alloc(0, bytes);
    d.q->memcpy(p, src, bytes).wait();
    d.mem.push_back(p);
    return p;
  };
  auto zero = [&](size_t bytes) {
    void *p = f.alloc(0, bytes);
    d.q->memset(p, 0, bytes).wait();
    d.mem.push_back(p);
    return p;
  };
  for (int c = 0; c < copies; ++c)
    d.w.push_back(k::EngramWeights{k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(sc.data(), sc.size() * 4)),
                                                   k::DenseKind::i8, n, E},
                                   static_cast<const float *>(up(d.gate.data(), d.gate.size() * 4))});
  d.sc.emb = static_cast<bf16 *>(zero(static_cast<size_t>(k::kMaxRows) * E * 2));
  d.sc.kv = static_cast<float *>(zero(static_cast<size_t>(k::kMaxRows) * n * 4));
  d.res = static_cast<bf16 *>(zero(static_cast<size_t>(k::kMaxRows) * s.width() * 2));
  return d;
}
void free_card(xenithium::Fabric &f, Card &d) {
  for (auto *p : d.mem) f.release(p);
  d.mem.clear();
}

void test_one(xenithium::Fabric &f, const k::EngramShape &s, const char *tag) {
  Card d = make_card(f, s, 1, 11);
  const int C = s.width(), H = s.hidden, S = s.streams, E = s.emb, KV = s.kv_n();
  auto *pinned = static_cast<uint16_t *>(f.alloc_host(static_cast<size_t>(k::kMaxRows) * E * 2));
  std::mt19937 rng(5);
  std::normal_distribution<float> n01(0.f, 1.f);
  for (const int R : {1, 4}) {
    for (size_t i = 0; i < static_cast<size_t>(R) * E; ++i) pinned[i] = k::bf16_bits(n01(rng) * 0.3f);
    std::vector<uint16_t> res0(static_cast<size_t>(R) * C);
    for (auto &x : res0) x = k::bf16_bits(n01(rng) * 0.7f);
    std::vector<uint16_t> out[2];
    std::vector<float> kvd(static_cast<size_t>(R) * KV);
    for (int run = 0; run < 2; ++run) {
      d.q->memcpy(d.res, res0.data(), res0.size() * 2).wait();
      k::engram_add(*d.q, s, R, reinterpret_cast<const bf16 *>(pinned), d.w[0], d.sc, d.res).gate.wait();
      out[run].resize(res0.size());
      d.q->memcpy(out[run].data(), d.res, out[run].size() * 2).wait();
    }
    d.q->memcpy(kvd.data(), d.sc.kv, kvd.size() * 4).wait();
    BoundCmp kc(1.0 / 128, 1), ac(1.0 / 128, 1);
    for (int r = 0; r < R; ++r) {
      std::vector<double> kref(KV);
      for (int o = 0; o < KV; ++o) {
        double acc = 0;
        for (int j = 0; j < E; ++j) acc += static_cast<double>(k::bf16_value(pinned[static_cast<size_t>(r) * E + j])) * d.deq[static_cast<size_t>(o) * E + j];
        kref[o] = acc;
      }
      kc.add_row(kvd.data() + static_cast<size_t>(r) * KV, kref.data(), KV);
      std::vector<double> x(C);
      for (int i = 0; i < C; ++i) x[i] = k::bf16_value(res0[static_cast<size_t>(r) * C + i]);
      const float *kr = kvd.data() + static_cast<size_t>(r) * KV;
      k::engram_ref_add(H, S, kr, kr + C, d.gate.data(), s.eps, x.data(), nullptr);
      std::vector<float> dev(C);
      for (int i = 0; i < C; ++i) dev[i] = k::bf16_value(out[0][static_cast<size_t>(r) * C + i]);
      for (int st = 0; st < S; ++st) ac.add_row(dev.data() + st * H, x.data() + st * H, H);
    }
    char what[256];
    std::snprintf(what, sizeof what, "%s, %d rows: kv GEMM vs the int8 reference: %s", tag, R, kc.text().c_str());
    expect(kc.ok(), what);
    std::snprintf(what, sizeof what, "%s, %d rows: gate and add vs the reference on the device's kv: %s", tag, R, ac.text().c_str());
    expect(ac.ok(), what);
    std::snprintf(what, sizeof what, "%s, %d rows: run to run bit-identical", tag, R);
    expect(out[0] == out[1], what);
  }
  f.release(pinned);
  free_card(f, d);
}

void time_model(xenithium::Fabric &f) {
  const k::EngramShape s;
  constexpr int kCopies = 4, kCalls = 200;
  Card d = make_card(f, s, kCopies, 12);
  std::vector<uint16_t> emb(s.emb, k::bf16_bits(0.1f));
  d.q->memcpy(d.sc.emb, emb.data(), emb.size() * 2).wait();
  std::vector<double> span, kv, gate;
  for (int c = 0; c < kCalls + 8; ++c) {
    const auto ev = k::engram_add(*d.q, s, 1, nullptr, d.w[c % kCopies], d.sc, d.res);
    ev.gate.wait();
    if (c < 8) continue;
    span.push_back(ev_us(ev.kv, ev.gate));
    kv.push_back(ev_us(ev.kv, ev.kv));
    gate.push_back(ev_us(ev.gate, ev.gate));
  }
  auto med = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const double bytes = static_cast<double>(d.w[0].kv.bytes());
  std::printf("[TIME] engram_add, 1 row, model shape (%.1f MB int8 kv): kv GEMM %.1f us (%.0f GB/s), gate and add %.1f us, span %.1f us "
              "(target 290, pass 350)\n",
              bytes / 1e6, med(kv), bytes / (med(kv) * 1e3), med(gate), med(span));
  free_card(f, d);
}

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, {0});
    test_one(f, k::EngramShape{512, 4, 768, 1e-20f}, "small (h 512, E 768)");
    test_one(f, k::EngramShape{}, "model shape (h 5120, E 6144)");
    time_model(f);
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
