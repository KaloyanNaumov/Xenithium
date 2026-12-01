// xenithium-bench-csa-proj: the weight projections of the DeepSeek-V4.1 CSA layer (csa_proj.hpp) on one card, the
// TP2 half (32 q heads). Synthetic int8 weights in 6 copies (6 "layers", used in turn, so that the L2 cache holds no
// matrix between two of its calls). Not a ctest.
//   1. Each dense matrix (Wa 1792 x 5120, Wqb 16384 x 1280, Wob 5120 x 4096) alone through dense_gemm at k split
//      auto, 1, 2, 4, 8, 16, 32: the median time and the read rate (weights + scales).
//   2. The layer's projection chain as csa.cpp calls it: csa_proj_a, csa_proj_q, csa_proj_out (Woa group product, Wob,
//      one-card pair_reduce). Median time of each launch, the median GPU span and the wall time per chain.
// Env: XEN_BENCH_CARD (the loader's device index, default 0; ZE_AFFINITY_MASK selects the card), XEN_BENCH_ROWS
// (default 1), and the switches of csa_proj.cpp (XEN_CSA_KS_A, XEN_CSA_KS_Q, XEN_CSA_KS_OB, XEN_CSA_OA_KS).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "attention/csa_proj.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kH = 5120, kQR = 1280, kHq = 32, kL = 512, kOR = 1024, kNg = kHq / 8;
constexpr int kNL = 6;  // weight copies
constexpr int kWarm = 20, kReps = 200;

double ev_us(const sycl::event &e, double *start = nullptr) {
  try {
    const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (start) *start = static_cast<double>(a) * 1e-3;
    return static_cast<double>(b - a) * 1e-3;
  } catch (const std::exception &) {
    return -1;
  }
}
double median(std::vector<double> v) {
  if (v.empty()) return -1;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Dev {
  xenithium::Fabric &f;
  std::vector<void *> mem;
  explicit Dev(xenithium::Fabric &fab) : f(fab) {}
  ~Dev() {
    for (void *p : mem) f.release(p);
  }
  void *up(const void *src, size_t bytes) {
    void *d = f.alloc(0, bytes);
    mem.push_back(d);
    f.compute(0).memcpy(d, src, bytes).wait();
    return d;
  }
  template <class T>
  T *zeros(size_t n) {
    std::vector<T> z(n, T(0));
    return static_cast<T *>(up(z.data(), n * sizeof(T)));
  }
  k::DenseWeights dense(int n, int kk, std::mt19937 &rng) {
    std::vector<int8_t> codes(static_cast<size_t>(n) * kk);
    std::uniform_int_distribution<int> d(-127, 127);
    for (auto &c : codes) c = static_cast<int8_t>(d(rng));
    std::vector<int8_t> packed(k::dense_packed_elems(n, kk));
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
    std::vector<float> scale(static_cast<size_t>(n));
    std::uniform_real_distribution<float> u(0.5f / 127 / 64, 1.5f / 127 / 64);
    for (auto &s : scale) s = u(rng);
    return k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(scale.data(), scale.size() * sizeof(float))), k::DenseKind::i8, n, kk};
  }
};

double wbytes(const k::DenseWeights &w) { return static_cast<double>(w.n) * w.k + 4.0 * w.n; }

}  // namespace

int main() {
  const char *ce = std::getenv("XEN_BENCH_CARD");
  const size_t card = ce && *ce ? std::strtoul(ce, nullptr, 10) : 0;
  const char *re = std::getenv("XEN_BENCH_ROWS");
  const int rows = re && *re ? std::atoi(re) : 1;
  try {
    if (rows < 1 || rows > k::kStepRows32) throw std::runtime_error("XEN_BENCH_ROWS: 1..32");
    const auto loader = xenithium::l0::Loader::open();
    if (card >= loader.size()) throw std::runtime_error("XEN_BENCH_CARD is out of range");
    const auto info = loader.info(card);
    std::printf("device %zu: %s, pci %04x:%02x:%02x.%x\n", card, info.name.c_str(), info.pci_domain, info.pci_bus, info.pci_device, info.pci_function);
    xenithium::Fabric f(loader, {card});
    sycl::queue &q = f.compute(0);
    Dev d(f);
    std::mt19937 rng(1234);

    k::CsaShape s;
    s.heads = kHq;  // the TP2 half on one card
    k::CsaTp tp;
    tp.cards = 1;
    std::vector<k::CsaWeights> W(kNL);
    for (auto &w : W) {
      w.a = d.dense(kQR + kL, kH, rng);
      w.qb = d.dense(kHq * kL, kQR, rng);
      w.oa = d.dense(kNg * kOR, 8 * kL, rng);
      w.ob = d.dense(kH, kNg * kOR, rng);
    }
    const double per_layer = wbytes(W[0].a) + wbytes(W[0].qb) + wbytes(W[0].oa) + wbytes(W[0].ob);
    std::printf("rows %d; weights per layer and card %.2f MB (Wa %.2f, Wqb %.2f, Woa %.2f, Wob %.2f); %d copies; floor at 590 GB/s %.1f us\n", rows,
                per_layer / 1e6, wbytes(W[0].a) / 1e6, wbytes(W[0].qb) / 1e6, wbytes(W[0].oa) / 1e6, wbytes(W[0].ob) / 1e6, kNL, per_layer / 590e9 * 1e6);

    const int R = k::kStepRows32;
    std::vector<bf16> xh(static_cast<size_t>(R) * kH);
    std::vector<bf16> qrh(static_cast<size_t>(R) * kQR), olh(static_cast<size_t>(R) * kHq * kL);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (auto &v : xh) v = bf16(u(rng));
    for (auto &v : qrh) v = bf16(u(rng));
    for (auto &v : olh) v = bf16(u(rng) * 0.1f);
    const bf16 *x = static_cast<const bf16 *>(d.up(xh.data(), xh.size() * sizeof(bf16)));
    k::CsaScratch sc;
    sc.ya = d.zeros<float>(static_cast<size_t>(R) * (kQR + kL));
    sc.qr = static_cast<bf16 *>(d.up(qrh.data(), qrh.size() * sizeof(bf16)));
    sc.yq = d.zeros<float>(static_cast<size_t>(R) * kHq * kL);
    sc.ol = static_cast<bf16 *>(d.up(olh.data(), olh.size() * sizeof(bf16)));
    sc.oa = d.zeros<bf16>(static_cast<size_t>(R) * kNg * kOR);
    sc.partial = d.zeros<float>(static_cast<size_t>(R) * kH);
    bf16 *out = d.zeros<bf16>(static_cast<size_t>(R) * kH);

    // 1. each dense matrix alone, k split sweep
    struct M {
      const char *name;
      k::DenseWeights k::CsaWeights::*w;
      const bf16 *x;
      float *y;
    };
    const M mats[] = {{"Wa", &k::CsaWeights::a, x, sc.ya}, {"Wqb", &k::CsaWeights::qb, sc.qr, sc.yq}, {"Wob", &k::CsaWeights::ob, sc.oa, sc.partial}};
    for (const M &m : mats) {
      const k::DenseWeights &w0 = W[0].*(m.w);
      std::printf("%-4s %5d x %5d (auto k split %d):", m.name, w0.n, w0.k, k::dense_auto_ksplit(w0.n, w0.k));
      for (const int ks : {0, 1, 2, 4, 8, 16, 32}) {
        std::vector<double> t;
        std::vector<sycl::event> ev;
        for (int i = 0; i < kWarm + kReps; ++i) ev.push_back(k::dense_gemm(q, rows, m.x, W[i % kNL].*(m.w), m.y, ks));
        q.wait_and_throw();
        for (int i = kWarm; i < kWarm + kReps; ++i) t.push_back(ev_us(ev[i]));
        const double us = median(t);
        std::printf("  ks%s%d %.1f us %.0f GB/s", ks ? "" : "=auto/", ks, us, wbytes(w0) / us * 1e-3);
      }
      std::printf("\n");
    }

    // 2. the chain
    std::vector<double> ta, tq, toa, tob, tred, span;
    struct E {
      sycl::event a, q, oa, ob, red;
    };
    std::vector<E> ev(kWarm + kReps);
    const auto t0 = std::chrono::steady_clock::now();
    auto tw = t0;
    for (int i = 0; i < kWarm + kReps; ++i) {
      if (i == kWarm) {
        q.wait_and_throw();
        tw = std::chrono::steady_clock::now();
      }
      const k::CsaWeights &w = W[i % kNL];
      ev[i].a = k::csa_proj_a(q, s, rows, x, w, sc);
      ev[i].q = k::csa_proj_q(q, s, tp, rows, w, sc);
      const k::CsaProjOut o = k::csa_proj_out(q, s, tp, rows, w, sc, nullptr, 0, out);
      ev[i].oa = o.oa;
      ev[i].ob = o.ob;
      ev[i].red = o.reduce;
    }
    q.wait_and_throw();
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw).count() / kReps;
    for (int i = kWarm; i < kWarm + kReps; ++i) {
      double s0 = 0, s1 = 0;
      ta.push_back(ev_us(ev[i].a, &s0));
      tq.push_back(ev_us(ev[i].q));
      toa.push_back(ev_us(ev[i].oa));
      tob.push_back(ev_us(ev[i].ob));
      const double r = ev_us(ev[i].red, &s1);
      tred.push_back(r);
      span.push_back(s1 + r - s0);
    }
    const double sum = median(ta) + median(tq) + median(toa) + median(tob) + median(tred);
    std::printf("chain (XEN_CSA_KS_A/Q/OB %s/%s/%s, XEN_CSA_OA_KS %s): a %.1f  qb %.1f  oa %.1f (%.0f GB/s)  ob %.1f  reduce %.1f us; sum %.1f, "
                "GPU span %.1f, wall %.1f us per chain; %.0f GB/s over the span\n",
                std::getenv("XEN_CSA_KS_A") ? std::getenv("XEN_CSA_KS_A") : "auto", std::getenv("XEN_CSA_KS_Q") ? std::getenv("XEN_CSA_KS_Q") : "auto",
                std::getenv("XEN_CSA_KS_OB") ? std::getenv("XEN_CSA_KS_OB") : "auto", std::getenv("XEN_CSA_OA_KS") ? std::getenv("XEN_CSA_OA_KS") : "16",
                median(ta), median(tq), median(toa), wbytes(W[0].oa) / median(toa) * 1e-3, median(tob), median(tred), sum, median(span), wall,
                per_layer / median(span) * 1e-3);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  return 0;
}
