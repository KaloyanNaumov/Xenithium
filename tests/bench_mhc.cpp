// Xenithium · xenithium-bench-mhc: the GLM-5.3 mHC pair (mhc_pre with the norm + mhc_post) on one card, GLM shape
// (hidden 4096), synthetic weights, 90 calls chained (45 layers x 2, distinct fn per call: 71 MB, more than the L2).
// Prints the median GPU time of each launch, the span per pair with host submission and with a recorded graph, and the
// share of the read floor (590 GB/s). Target: 13 us for the pair, pass at 20 us.
// --ds 1: DeepSeek-V4.1 (hidden 5120, eps 1e-6, norm_eps 1e-20, lag_pre with prev = the mix buffer); target 15 us, pass 22 us.
// Usage: xenithium-bench-mhc [--rows N] [--reps R] [--ds 1]   (pick the card with ZE_AFFINITY_MASK)
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <sycl/ext/oneapi/experimental/graph.hpp>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
namespace sx = sycl::ext::oneapi::experimental;

double ev_us(const sycl::event &e) {
  const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
  const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
  return static_cast<double>(b - a) * 1e-3;
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char **argv) {
  int rows = 1, reps = 20, ds = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--rows") rows = std::stoi(v);
    else if (a == "--reps") reps = std::stoi(v);
    else if (a == "--ds") ds = std::stoi(v);
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  constexpr int NC = 90;
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, {0});
    auto &q = f.compute(0);
    k::MhcShape s;
    s.rows_cap = std::max(rows, 32);
    if (ds) s.hidden = 5120, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;
    const double target = ds ? 15.0 : 13.0, pass = ds ? 22.0 : 20.0;
    const int H = s.hidden, K = s.width();
    std::mt19937 rng(7);
    std::normal_distribution<float> n01(0.f, 1.f);
    std::vector<void *> mem;
    auto up = [&](const void *src, size_t bytes) {
      void *p = f.alloc(0, bytes);
      q.memcpy(p, src, bytes).wait();
      mem.push_back(p);
      return p;
    };
    std::vector<uint16_t> fn(static_cast<size_t>(k::kMhcMixes) * K);
    std::vector<float> base(k::kMhcMixes), scale = {0.06f, 0.045f, 0.09f}, nw(H, 1.f);
    for (auto &b : base) b = n01(rng);
    std::vector<k::MhcWeights> w(NC);
    for (auto &wi : w) {
      for (auto &v : fn) v = k::bf16_bits(n01(rng) * 0.03f);
      wi = {static_cast<const k::mhc_bf16 *>(up(fn.data(), fn.size() * 2)), static_cast<const float *>(up(base.data(), base.size() * 4)),
            static_cast<const float *>(up(scale.data(), 12))};
    }
    const float *nwd = static_cast<const float *>(up(nw.data(), nw.size() * 4));
    std::vector<uint16_t> res(static_cast<size_t>(rows) * K), block(static_cast<size_t>(rows) * H);
    for (auto &v : res) v = k::bf16_bits(n01(rng));
    for (auto &v : block) v = k::bf16_bits(n01(rng) * 0.1f);
    auto *resd = static_cast<k::mhc_bf16 *>(up(res.data(), res.size() * 2));
    auto *blockd = static_cast<const k::mhc_bf16 *>(up(block.data(), block.size() * 2));
    auto *xd = static_cast<k::mhc_bf16 *>(f.alloc(0, static_cast<size_t>(rows) * H * 2));
    auto *mixd = static_cast<k::MhcMix *>(f.alloc(0, rows * sizeof(k::MhcMix)));
    k::MhcScratch sc{static_cast<float *>(f.alloc(0, k::mhc_part_floats(s) * 4)), static_cast<uint32_t *>(f.alloc(0, k::mhc_count_words(s) * 4))};
    mem.insert(mem.end(), {xd, mixd, sc.part, sc.count});
    q.memset(sc.count, 0, k::mhc_count_words(s) * 4).wait();

    auto chain = [&](std::vector<sycl::event> *pre, std::vector<sycl::event> *post) {
      for (int c = 0; c < NC; ++c) {
        sycl::event a = k::mhc_pre(q, s, rows, resd, w[c], sc, nwd, xd, mixd, mixd).done;
        sycl::event b = k::mhc_post(q, s, rows, resd, blockd, mixd);
        if (pre) pre->push_back(a);
        if (post) post->push_back(b);
      }
    };
    // the decode step's sequence with the fused launch: pre, post_pre x (NC - 1), post
    auto fused = [&](std::vector<sycl::event> *ev) {
      sycl::event e = k::mhc_pre(q, s, rows, resd, w[0], sc, nwd, xd, mixd, mixd).done;
      if (ev) ev->push_back(e);
      for (int c = 1; c < NC; ++c) {
        e = k::mhc_post_pre(q, s, rows, resd, blockd, w[c], sc, nwd, xd, mixd, mixd).done;
        if (ev) ev->push_back(e);
      }
      e = k::mhc_post(q, s, rows, resd, blockd, mixd);
      if (ev) ev->push_back(e);
    };
    chain(nullptr, nullptr);
    fused(nullptr);
    q.wait();
    std::vector<double> tfused;
    for (int r = 0; r < reps; ++r) {
      std::vector<sycl::event> e;
      fused(&e);
      q.wait();
      for (int c = 1; c < NC; ++c) tfused.push_back(ev_us(e[c]));
    }
    std::vector<double> tpre, tpost, span;
    for (int r = 0; r < reps; ++r) {
      std::vector<sycl::event> a, b;
      chain(&a, &b);
      q.wait();
      for (int c = 0; c < NC; ++c) {
        tpre.push_back(ev_us(a[c]));
        tpost.push_back(ev_us(b[c]));
      }
      const auto t0 = b[0].get_profiling_info<sycl::info::event_profiling::command_end>();
      const auto t1 = b[NC - 1].get_profiling_info<sycl::info::event_profiling::command_end>();
      span.push_back(static_cast<double>(t1 - t0) * 1e-3 / (NC - 1));
    }
    // the same chain as one recorded graph (how a decode step runs)
    sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
    g.begin_recording(q);
    chain(nullptr, nullptr);
    g.end_recording();
    auto exec = g.finalize({sx::property::graph::enable_profiling{}});
    q.ext_oneapi_graph(exec).wait();
    std::vector<double> gspan;
    for (int r = 0; r < reps; ++r) gspan.push_back(ev_us(q.ext_oneapi_graph(exec)) / NC);
    q.wait();
    sx::command_graph<sx::graph_state::modifiable> g2(q.get_context(), q.get_device());
    g2.begin_recording(q);
    fused(nullptr);
    g2.end_recording();
    auto exec2 = g2.finalize({sx::property::graph::enable_profiling{}});
    q.ext_oneapi_graph(exec2).wait();
    std::vector<double> fspan;
    for (int r = 0; r < reps; ++r) fspan.push_back(ev_us(q.ext_oneapi_graph(exec2)) / NC);
    q.wait();

    const double mp = median(tpre), mq = median(tpost);
    const double floor_us = (static_cast<double>(k::kMhcMixes) * K * 2 + rows * (2.0 * K * 2 + H * 2) + rows * (2.0 * K * 2 + H * 2)) / 590e3;
    std::printf("mhc rows %d, hidden %d, %d calls chained, %d reps\n", rows, H, NC, reps);
    std::printf("pre %.2f us  post %.2f us  (sum %.2f) | span per pair: host-submitted %.2f us, graph %.2f us | read floor %.2f us (%.0f %% of the "
                "pair's kernel time)\n",
                mp, mq, mp + mq, median(span), median(gspan), floor_us, 100.0 * floor_us / (mp + mq));
    std::printf("fused: post_pre %.2f us | graph span per mixer (pre, post_pre x %d, post) %.2f us\n", median(tfused), NC - 1, median(fspan));
    const double best = std::min(median(gspan), median(fspan));
    std::printf("%starget %.0f us, pass %.0f us (graph span per pair, best of the two sequences: %.2f us): %s\n", ds ? "ds41 lag: " : "", target, pass, best,
                best <= pass ? "PASS" : "FAIL");
    for (auto *p : mem) f.release(p);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  return 0;
}
