// Xenithium · xenithium-bench-kda: the KDA decode block (kda_decode) on one card, the TP2 half of a GLM-5.3-Flash
// layer (32 heads, hidden 4096), synthetic weights. xenithium-bench-kda [--rows R] [--layers N] [--reps M] [--prompt 1]
// --prompt 1: kda_rows (the prompt path) with R rows per call instead of kda_decode.
// --w4 1 (decode): also times the qkv and out GEMMs as int4 (w4a16_gemm_rows, random codes) at the same shapes: an
// estimate of the step with W4 qkv and out instead of int8. Timing only, the values are not used.
// N layers chained (distinct weights and state per layer, so the weights do not stay in the cache), M steps. No wire:
// the pair sum runs as its one-card form (the bf16 conversion), so the exchange is not in these numbers.
// Prints the median GPU time of each launch, the step span per layer, the bytes one layer reads and the share of the
// 590 GB/s read floor.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/linear_attention/kda.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

double ev_us(const sycl::event &e) {
  const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
  const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
  return static_cast<double>(b - a) * 1e-3;
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct LayerBufs {
  k::KdaWeights w;
  k::KdaState st;
};

}  // namespace

int main(int argc, char **argv) {
  int rows = 1, NL = 8, reps = 50;
  bool prompt = false, w4 = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--rows") rows = std::atoi(argv[i + 1]);
    else if (a == "--layers") NL = std::atoi(argv[i + 1]);
    else if (a == "--reps") reps = std::atoi(argv[i + 1]);
    else if (a == "--prompt") prompt = std::atoi(argv[i + 1]) != 0;
    else if (a == "--w4") w4 = std::atoi(argv[i + 1]) != 0;
  }
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric f(loader, {0});
  sycl::queue &q = f.compute(0);
  const k::KdaShape s{4096, 32, 128, 4, 128, -5.0f, 1, 0};
  const int H = s.hidden, W = s.width();
  std::vector<void *> mem;
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(0, bytes);
    mem.push_back(p);
    return p;
  };
  auto upload = [&](const void *src, size_t bytes) {
    void *p = dev(bytes);
    q.memcpy(p, src, bytes).wait();
    return p;
  };
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto rnd_bits = [&](size_t n, float sd) {
    std::vector<uint16_t> b(n);
    for (auto &v : b) v = k::bf16_bits(nd(rng) * sd);
    return b;
  };
  auto rnd_f = [&](size_t n, float mean, float sd) {
    std::vector<float> v(n);
    for (auto &x : v) x = mean + nd(rng) * sd;
    return v;
  };
  auto i8 = [&](int n, int kk) {
    const auto wb = rnd_bits(static_cast<size_t>(n) * kk, 0.02f);
    std::vector<int8_t> codes(wb.size()), packed(k::dense_packed_elems(n, kk));
    std::vector<float> sc(n);
    k::quantize_i8_rows(wb.data(), n, kk, codes.data(), sc.data(), 1);
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
    return k::DenseWeights{upload(packed.data(), packed.size()), static_cast<float *>(upload(sc.data(), sc.size() * 4)), k::DenseKind::i8, n, kk};
  };
  std::vector<LayerBufs> L(NL);
  for (auto &l : L) {
    l.w.qkv = i8(s.qkv_n(), H);
    {
      const auto wb = rnd_bits(static_cast<size_t>(s.lr_n()) * H, 0.02f);
      std::vector<uint16_t> packed(k::dense_packed_elems(s.lr_n(), H));
      k::pack_dense_bf16(wb.data(), s.lr_n(), H, packed.data());
      l.w.lr = k::DenseWeights{upload(packed.data(), packed.size() * 2), nullptr, k::DenseKind::bf16, s.lr_n(), H};
    }
    const auto fb = rnd_bits(static_cast<size_t>(W) * s.rank, 0.1f), gb = rnd_bits(static_cast<size_t>(W) * s.rank, 0.1f);
    l.w.fb = static_cast<bf16 *>(upload(fb.data(), fb.size() * 2));
    l.w.gb = static_cast<bf16 *>(upload(gb.data(), gb.size() * 2));
    l.w.out = i8(H, W);
    const auto conv = rnd_f(static_cast<size_t>(s.qkv_n()) * 4, 0.f, 0.3f), a = rnd_f(s.hc(), -4.f, 1.f), dt = rnd_f(W, 0.f, 1.f),
               nw = rnd_f(128, 1.f, 0.1f);
    l.w.conv = static_cast<float *>(upload(conv.data(), conv.size() * 4));
    l.w.a = static_cast<float *>(upload(a.data(), a.size() * 4));
    l.w.dt_bias = static_cast<float *>(upload(dt.data(), dt.size() * 4));
    l.w.norm = static_cast<float *>(upload(nw.data(), nw.size() * 4));
    l.st.S = static_cast<float *>(dev(k::kda_S_elems(s) * 4));
    l.st.win = static_cast<float *>(dev(k::kda_win_elems(s) * 4));
    k::kda_state_reset(q, s, l.st).wait();
  }
  const size_t kR = std::max(rows, k::kStepRows32);
  k::KdaScratch sc;
  sc.proj = static_cast<float *>(dev(kR * s.qkv_n() * 4));
  sc.lr = static_cast<float *>(dev(kR * s.lr_n() * 4));
  sc.core = static_cast<bf16 *>(dev(kR * W * 2));
  sc.partial = static_cast<float *>(dev(kR * H * 4));
  const auto xb = rnd_bits(kR * H, 0.1f);
  auto *x = static_cast<bf16 *>(upload(xb.data(), xb.size() * 2));
  auto *out = static_cast<bf16 *>(dev(kR * H * 2));

  std::vector<double> tq, tl, tc, to, tr, span;
  std::vector<k::KdaEvents> ev(NL);
  for (int r = 0; r < reps + 3; ++r) {
    for (int l = 0; l < NL; ++l)
      ev[l] = prompt ? k::kda_rows(q, s, rows, x, L[l].w, L[l].st, sc, nullptr, 0, out) : k::kda_decode(q, s, rows, x, L[l].w, L[l].st, sc, nullptr, 0, out);
    q.wait_and_throw();
    if (r < 3) continue;  // warm-up
    for (int l = 1; l < NL; ++l) {
      tq.push_back(ev_us(ev[l].qkv));
      tl.push_back(ev_us(ev[l].lr));
      tc.push_back(ev_us(ev[l].core));
      to.push_back(ev_us(ev[l].out));
      tr.push_back(ev_us(ev[l].reduce));
    }
    const auto a = ev[0].reduce.get_profiling_info<sycl::info::event_profiling::command_end>();
    const auto b = ev[NL - 1].reduce.get_profiling_info<sycl::info::event_profiling::command_end>();
    span.push_back(static_cast<double>(b - a) * 1e-3 / (NL - 1));
  }
  const double bytes = static_cast<double>(L[0].w.qkv.bytes() + L[0].w.lr.bytes() + L[0].w.out.bytes()) + 2.0 * W * s.rank * 2 +
                       2.0 * k::kda_S_elems(s) * 4 + 2.0 * k::kda_win_elems(s) * 4;
  const double sp = median(span), floor_us = bytes / 590e9 * 1e6;
  std::printf("%s, TP2 half (32 heads, hidden 4096), %d row(s), %d layers, %d reps (median us)\n", prompt ? "kda_rows" : "kda_decode", rows, NL, reps);
  std::printf("  qkv %.1f  lr %.1f  core %.1f  out %.1f  reduce %.1f  | sum %.1f  span/layer %.1f\n", median(tq), median(tl), median(tc), median(to),
              median(tr), median(tq) + median(tl) + median(tc) + median(to) + median(tr), sp);
  std::printf("  bytes/layer %.2f MB, 590 GB/s floor %.1f us, share of floor %.0f %%\n", bytes / 1e6, floor_us, 100.0 * floor_us / sp);
  if (w4 && !prompt) {
    struct W4L {
      k::W4Mat qkv, out;
    };
    auto w4mat = [&](int n, int kk) {
      std::vector<uint8_t> codes(static_cast<size_t>(n) * kk / 2);
      for (auto &c : codes) c = static_cast<uint8_t>(rng());
      std::vector<sycl::half> sc4(static_cast<size_t>(kk / k::kW4Group) * n, sycl::half(0.01f));
      return k::W4Mat{static_cast<uint8_t *>(upload(codes.data(), codes.size())),
                      static_cast<sycl::half *>(upload(sc4.data(), sc4.size() * 2)), n, kk};
    };
    std::vector<W4L> L4(NL);
    for (auto &l : L4) l = W4L{w4mat(s.qkv_n(), H), w4mat(H, W)};
    std::vector<double> t4q, t4o;
    std::vector<sycl::event> eq(NL), eo(NL);
    for (int r = 0; r < reps + 3; ++r) {
      for (int l = 0; l < NL; ++l) {
        eq[l] = k::w4a16_gemm_rows(q, rows, x, L4[l].qkv.w, L4[l].qkv.scales, sc.proj, s.qkv_n(), H);
        eo[l] = k::w4a16_gemm_rows(q, rows, sc.core, L4[l].out.w, L4[l].out.scales, sc.partial, H, W);
      }
      q.wait_and_throw();
      if (r < 3) continue;
      for (int l = 1; l < NL; ++l) {
        t4q.push_back(ev_us(eq[l]));
        t4o.push_back(ev_us(eo[l]));
      }
    }
    const double b4 = static_cast<double>(L4[0].qkv.bytes() + L4[0].out.bytes());
    std::printf("  W4 estimate: qkv %.1f  out %.1f (us; %.2f MB, %.0f GB/s); span/layer with W4 qkv and out about %.1f\n", median(t4q), median(t4o),
                b4 / 1e6, b4 / ((median(t4q) + median(t4o)) * 1e-6) / 1e9, sp - median(tq) - median(to) + median(t4q) + median(t4o));
  }
  for (void *p : mem) f.release(p);
  return 0;
}
