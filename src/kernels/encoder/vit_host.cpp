// Xenithium · the vision tower on the host CPU (xenithium/kernels/encoder/vit_host.hpp): oneDNN's CPU engine (matmul + softmax
// primitives, post-ops for bias / gelu / residual) and TBB loops for the norms, the rope and the position grid, all fp32.
#include "xenithium/kernels/encoder/vit_host.hpp"

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <unordered_map>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <vector>

#include "oneapi/dnnl/dnnl.hpp"

namespace xenithium::kernels {

namespace {

using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

constexpr float kLnEps = 1e-6f;

float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

uint16_t f32_to_bf16(float f) {  // round to nearest even; NaN stays NaN
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

struct FreeDel {
  void operator()(void *p) const { std::free(p); }
};
// 64-byte aligned fp32 array, uninitialised
struct Buf {
  std::unique_ptr<float, FreeDel> p;
  size_t n = 0;
  Buf() = default;
  explicit Buf(size_t count) : p(static_cast<float *>(std::aligned_alloc(64, (count * 4 + 63) / 64 * 64))), n(count) {
    if (!p) throw std::bad_alloc();
  }
  [[nodiscard]] float *get() const { return p.get(); }
  void need(size_t count) {
    if (count > n) *this = Buf(count);
  }
};

enum class Act : int { none = 0, gelu_tanh = 1, gelu_erf = 2 };

// oneDNN lists a matmul's implementations best-guess first; on AVX2 that is brg_matmul:avx2, and the classic jit sgemm (gemm:jit:f32) runs the tower's
// shapes 1.2-2.9x faster (tests/test_vision_tower_cpu.cpp, XEN_VIT_HOST_IMPLS: 386 against 259 GFLOPS on the linears, 363 against 128 on the attention's
// p . v, on 12 threads of a Broadwell guest). Take it when the descriptor offers it, else the first.
template <class PD, class... Args>
PD pick_gemm(const dnnl::engine &eng, const Args &...args) {
  PD pd(eng, args...);
  while (!std::string_view(pd.impl_info_str()).starts_with("gemm:jit"))
    if (!pd.next_impl()) return PD(eng, args...);  // not offered: the first
  return pd;
}

}  // namespace

struct VitHostTower::Impl {
  struct LinW {
    Buf w, b;  // w [n][k] row-major (the checkpoint's layout), b [n]
  };
  struct BlockW {
    Buf n1g, n1b, n2g, n2b;
    LinW qkv, proj, fc1, fc2;
  };

  VitHostShape s;
  int threads = 1;
  dnnl::engine eng;
  dnnl::stream strm;
  oneapi::tbb::task_arena arena;
  VitHostTimes times;
  double weights_ms = 0;
  size_t weight_bytes = 0;
  double build_ms_acc = 0;
  double lin_ms_acc = 0, attn_ms_acc = 0;
  int attn_rows = 0;

  LinW patch;
  Buf pos;  // [num_pos][hidden]
  std::vector<BlockW> blocks;
  Buf mn_g, mn_b;
  LinW m1, m2;

  // scratch, sized to the largest image seen
  Buf a_in, x, xn, qkv, o, y, h, sc;

  // ---- primitives -------------------------------------------------------------------------------------------------
  struct LinPrim {
    dnnl::matmul prim;
    dnnl::memory::desc src, wei, bias, dst, res;
    bool has_res = false;
  };
  std::map<std::tuple<int, int, int, int, bool>, std::unique_ptr<LinPrim>> lin_cache;  // M, N, K, act, residual
  struct AttnPrim {
    dnnl::matmul qk, pv;
    dnnl::softmax_forward sm;
    dnnl::memory::desc q, kt, s, p, v, o;
  };
  std::map<std::pair<int, int>, std::unique_ptr<AttnPrim>> attn_cache;  // N, query rows

  Impl(const VitHostShape &shape, int nthreads)
      : s(shape), threads(std::max(1, nthreads)), eng(dnnl::engine::kind::cpu, 0), strm(eng), arena(std::max(1, nthreads)) {}

  void convert(Buf &dst, const VitHostTensor &t, int64_t n) {
    dst = Buf(static_cast<size_t>(n));
    float *d = dst.get();
    weight_bytes += static_cast<size_t>(n) * 4;
    if (t.f32) {
      std::memcpy(d, t.f32, static_cast<size_t>(n) * 4);
    } else if (t.bf16) {
      const uint16_t *src = t.bf16;
      oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int64_t>(0, n, 1 << 16), [&](const oneapi::tbb::blocked_range<int64_t> &r) {
        for (int64_t i = r.begin(); i < r.end(); ++i) d[i] = bf16_to_f32(src[i]);
      });
    } else {
      throw std::runtime_error("vision tower on the host: a tensor with no data");
    }
  }

  void load(const VitHostWeights &get) {
    const int64_t H = s.hidden, I = s.inter, M = s.merged_dim(), O = s.out_hidden;
    auto tensor = [&](const std::string &name, int64_t n) {
      VitHostTensor t = get(name, n);
      if (!t.bf16 && !t.f32) throw std::runtime_error("vision tower on the host: no tensor " + name);
      return t;
    };
    auto lin = [&](LinW &l, const std::string &base, int64_t n, int64_t k) {
      convert(l.w, tensor(base + ".weight", n * k), n * k);
      convert(l.b, tensor(base + ".bias", n), n);
    };
    arena.execute([&] {
      lin(patch, "patch_embed.proj", H, s.patch_dim);
      convert(pos, tensor("pos_embed.weight", static_cast<int64_t>(s.num_pos) * H), static_cast<int64_t>(s.num_pos) * H);
      blocks.resize(static_cast<size_t>(s.depth));
      for (int b = 0; b < s.depth; ++b) {
        const std::string p = "blocks." + std::to_string(b) + ".";
        BlockW &B = blocks[static_cast<size_t>(b)];
        convert(B.n1g, tensor(p + "norm1.weight", H), H), convert(B.n1b, tensor(p + "norm1.bias", H), H);
        lin(B.qkv, p + "attn.qkv", 3 * H, H);
        lin(B.proj, p + "attn.proj", H, H);
        convert(B.n2g, tensor(p + "norm2.weight", H), H), convert(B.n2b, tensor(p + "norm2.bias", H), H);
        lin(B.fc1, p + "mlp.linear_fc1", I, H);
        lin(B.fc2, p + "mlp.linear_fc2", H, I);
      }
      convert(mn_g, tensor("merger.norm.weight", H), H), convert(mn_b, tensor("merger.norm.bias", H), H);
      lin(m1, "merger.linear_fc1", M, M);
      lin(m2, "merger.linear_fc2", O, M);
    });
  }

  // out [m][n] = act(a [m][k] . w^T + b) [+ res]; w [n][k]
  LinPrim &lin_prim(int m, int n, int k, Act act, bool residual) {
    const auto key = std::make_tuple(m, n, k, static_cast<int>(act), residual);
    if (const auto it = lin_cache.find(key); it != lin_cache.end()) return *it->second;
    const auto t0 = Clock::now();
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    auto p = std::make_unique<LinPrim>();
    p->src = dnnl::memory::desc({m, k}, dt::f32, tag::ab);
    p->wei = dnnl::memory::desc({k, n}, dt::f32, tag::ba);  // the checkpoint's [n][k] rows read as a k x n column-major matrix
    p->bias = dnnl::memory::desc({1, n}, dt::f32, tag::ab);
    p->dst = dnnl::memory::desc({m, n}, dt::f32, tag::ab);
    dnnl::post_ops po;
    if (act == Act::gelu_tanh) po.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.f, 0.f);
    if (act == Act::gelu_erf) po.append_eltwise(dnnl::algorithm::eltwise_gelu_erf, 0.f, 0.f);
    if (residual) {
      p->res = dnnl::memory::desc({m, n}, dt::f32, tag::ab);
      po.append_binary(dnnl::algorithm::binary_add, p->res);
      p->has_res = true;
    }
    dnnl::primitive_attr attr;
    attr.set_post_ops(po);
    const auto pd = pick_gemm<dnnl::matmul::primitive_desc>(eng, p->src, p->wei, p->bias, p->dst, attr);
    p->prim = dnnl::matmul(pd);
    build_ms_acc += ms_between(t0, Clock::now());
    return *lin_cache.emplace(key, std::move(p)).first->second;
  }

  void linear(int m, int n, int k, Act act, const float *a, const LinW &L, const float *res, float *out) {
    LinPrim &p = lin_prim(m, n, k, act, res != nullptr);
    const auto t0 = Clock::now();
    std::unordered_map<int, dnnl::memory> args;
    args.emplace(DNNL_ARG_SRC, dnnl::memory(p.src, eng, const_cast<float *>(a)));
    args.emplace(DNNL_ARG_WEIGHTS, dnnl::memory(p.wei, eng, L.w.get()));
    args.emplace(DNNL_ARG_BIAS, dnnl::memory(p.bias, eng, L.b.get()));
    args.emplace(DNNL_ARG_DST, dnnl::memory(p.dst, eng, out));
    if (res) args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(act == Act::none ? 0 : 1) | DNNL_ARG_SRC_1, dnnl::memory(p.res, eng, const_cast<float *>(res)));
    p.prim.execute(strm, args);
    strm.wait();
    lin_ms_acc += ms_between(t0, Clock::now());
  }

  // ---- loops ------------------------------------------------------------------------------------------------------
  template <class F>
  void rows_parallel(int rows, F &&f) {
    oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, rows, 8), [&](const oneapi::tbb::blocked_range<int> &r) {
      for (int i = r.begin(); i < r.end(); ++i) f(i);
    });
  }

  // y = (x - mean) rstd gamma + beta per row, two passes (mean, then the mean of (x - mean)^2), double sums
  void layer_norm(int rows, int n, const float *x, const float *g, const float *b, float *y) {
    rows_parallel(rows, [&](int r) {
      const float *xr = x + static_cast<size_t>(r) * n;
      float *yr = y + static_cast<size_t>(r) * n;
      double sum = 0;
      for (int c = 0; c < n; ++c) sum += xr[c];
      const float mean = static_cast<float>(sum / n);
      double ss = 0;
      for (int c = 0; c < n; ++c) {
        const float d = xr[c] - mean;
        ss += static_cast<double>(d) * d;
      }
      const float rstd = 1.f / std::sqrt(static_cast<float>(ss / n) + kLnEps);
      for (int c = 0; c < n; ++c) yr[c] = (xr[c] - mean) * rstd * g[c] + b[c];
    });
  }

  // the q and k heads of qkv rows [n][3][heads][hd], rotated in place (NeoX halves over the whole head)
  void rope(int n, const float *cs, const float *sn, float *qkv_rows) {
    const int hd = s.head_dim(), half = hd / 2, heads = s.heads;
    rows_parallel(n, [&](int p) {
      float *row = qkv_rows + static_cast<size_t>(p) * 3 * heads * hd;
      const float *c = cs + static_cast<size_t>(p) * half, *si = sn + static_cast<size_t>(p) * half;
      for (int h = 0; h < 2 * heads; ++h) {
        float *b = row + static_cast<size_t>(h) * hd;
        for (int i = 0; i < half; ++i) {
          const float x1 = b[i], x2 = b[i + half];
          b[i] = x1 * c[i] - x2 * si[i];
          b[i + half] = x2 * c[i] + x1 * si[i];
        }
      }
    });
  }

  // ---- attention: per block of query rows, S = scale q . k^T, P = softmax(S), O = P . v ---------------------------------------
  AttnPrim &attn_prim(int n, int qrows) {
    const auto key = std::make_pair(n, qrows);
    if (const auto it = attn_cache.find(key); it != attn_cache.end()) return *it->second;
    const auto t0 = Clock::now();
    using dt = dnnl::memory::data_type;
    using md = dnnl::memory::desc;
    const int heads = s.heads, hd = s.head_dim(), H = s.hidden;
    const dnnl::memory::dim row3 = 3LL * H;
    auto p = std::make_unique<AttnPrim>();
    p->q = md({heads, qrows, hd}, dt::f32, {static_cast<dnnl::memory::dim>(hd), row3, 1});
    p->kt = md({heads, hd, n}, dt::f32, {static_cast<dnnl::memory::dim>(hd), 1, row3});
    p->s = md({heads, qrows, n}, dt::f32, dnnl::memory::format_tag::abc);
    p->p = p->s;
    p->v = md({heads, n, hd}, dt::f32, {static_cast<dnnl::memory::dim>(hd), row3, 1});
    p->o = md({heads, qrows, hd}, dt::f32, {static_cast<dnnl::memory::dim>(hd), static_cast<dnnl::memory::dim>(H), 1});
    dnnl::post_ops po;
    po.append_eltwise(dnnl::algorithm::eltwise_linear, 1.f / std::sqrt(static_cast<float>(hd)), 0.f);
    dnnl::primitive_attr attr;
    attr.set_post_ops(po);
    p->qk = dnnl::matmul(pick_gemm<dnnl::matmul::primitive_desc>(eng, p->q, p->kt, p->s, attr));
    p->sm = dnnl::softmax_forward(dnnl::softmax_forward::primitive_desc(eng, dnnl::prop_kind::forward_inference, dnnl::algorithm::softmax_accurate, p->s, p->p, 2));
    p->pv = dnnl::matmul(pick_gemm<dnnl::matmul::primitive_desc>(eng, p->p, p->v, p->o));
    build_ms_acc += ms_between(t0, Clock::now());
    return *attn_cache.emplace(key, std::move(p)).first->second;
  }

  void attention(int n, const float *qkv_rows, float *out) {
    const int heads = s.heads, H = s.hidden;
    const int qb = attn_rows > 0 ? attn_rows : std::clamp(8 * 1024 * 1024 / std::max(1, heads * n), 16, 512);
    sc.need(static_cast<size_t>(heads) * std::min(qb, n) * n);
    const auto t0 = Clock::now();
    for (int r0 = 0; r0 < n; r0 += qb) {
      const int rows = std::min(qb, n - r0);
      AttnPrim &p = attn_prim(n, rows);
      float *q = const_cast<float *>(qkv_rows) + static_cast<size_t>(r0) * 3 * H;
      float *k = const_cast<float *>(qkv_rows) + H, *v = const_cast<float *>(qkv_rows) + 2 * H;
      dnnl::memory qm(p.q, eng, q), km(p.kt, eng, k), sm(p.s, eng, sc.get()), vm(p.v, eng, v), om(p.o, eng, out + static_cast<size_t>(r0) * H);
      p.qk.execute(strm, {{DNNL_ARG_SRC, qm}, {DNNL_ARG_WEIGHTS, km}, {DNNL_ARG_DST, sm}});
      p.sm.execute(strm, {{DNNL_ARG_SRC, sm}, {DNNL_ARG_DST, sm}});
      p.pv.execute(strm, {{DNNL_ARG_SRC, sm}, {DNNL_ARG_WEIGHTS, vm}, {DNNL_ARG_DST, om}});
      strm.wait();
    }
    attn_ms_acc += ms_between(t0, Clock::now());
  }

  // ---- the tower ----------------------------------------------------------------------------------------------------
  bool run(const VitHostInput &in, float *out, const std::atomic<bool> *cancel) {
    const auto t0 = Clock::now();
    build_ms_acc = lin_ms_acc = attn_ms_acc = 0;
    const int N = in.n, H = s.hidden, I = s.inter, PD = s.patch_dim, G = s.merge * s.merge, T = N / G, M = s.merged_dim();
    if (N <= 0 || N % G) throw std::invalid_argument("vision tower on the host: " + std::to_string(N) + " patches (a multiple of " + std::to_string(G) + " expected)");
    a_in.need(static_cast<size_t>(N) * PD);
    x.need(static_cast<size_t>(N) * H), xn.need(static_cast<size_t>(N) * H), o.need(static_cast<size_t>(N) * H), y.need(static_cast<size_t>(N) * H);
    qkv.need(static_cast<size_t>(N) * 3 * H);
    h.need(static_cast<size_t>(N) * std::max<size_t>(I, static_cast<size_t>(M)));
    bool done = true;
    arena.execute([&] {
      oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int64_t>(0, static_cast<int64_t>(N) * PD, 1 << 16), [&](const oneapi::tbb::blocked_range<int64_t> &r) {
        for (int64_t i = r.begin(); i < r.end(); ++i) a_in.get()[i] = bf16_to_f32(in.patches[i]);
      });
      linear(N, H, PD, Act::none, a_in.get(), patch, nullptr, x.get());
      // the learned position grid, sampled bilinearly: 4 table rows and their weights per patch
      rows_parallel(N, [&](int p) {
        float *xr = x.get() + static_cast<size_t>(p) * H;
        float w4[4];
        const float *t4[4];
        for (int j = 0; j < 4; ++j) {
          w4[j] = bf16_to_f32(in.pos_w[static_cast<size_t>(p) * 4 + j]);
          t4[j] = pos.get() + static_cast<size_t>(in.pos_idx[static_cast<size_t>(p) * 4 + j]) * H;
        }
        for (int c = 0; c < H; ++c) xr[c] += ((t4[0][c] * w4[0] + t4[1][c] * w4[1]) + t4[2][c] * w4[2]) + t4[3][c] * w4[3];
      });
      for (int b = 0; b < s.depth && done; ++b) {
        if (cancel && cancel->load(std::memory_order_relaxed)) {
          done = false;
          break;
        }
        const BlockW &B = blocks[static_cast<size_t>(b)];
        layer_norm(N, H, x.get(), B.n1g.get(), B.n1b.get(), xn.get());
        linear(N, 3 * H, H, Act::none, xn.get(), B.qkv, nullptr, qkv.get());
        rope(N, in.rope_cos, in.rope_sin, qkv.get());
        attention(N, qkv.get(), o.get());
        linear(N, H, H, Act::none, o.get(), B.proj, x.get(), y.get());  // y = x + proj(o)
        layer_norm(N, H, y.get(), B.n2g.get(), B.n2b.get(), xn.get());
        linear(N, I, H, Act::gelu_tanh, xn.get(), B.fc1, nullptr, h.get());
        linear(N, H, I, Act::none, h.get(), B.fc2, y.get(), x.get());  // x = y + fc2(gelu(fc1(norm(y))))
      }
      if (!done) return;
      layer_norm(N, H, x.get(), mn_g.get(), mn_b.get(), xn.get());  // per patch, then read as [T][merge^2 x hidden]
      linear(T, M, M, Act::gelu_erf, xn.get(), m1, nullptr, h.get());
      linear(T, s.out_hidden, M, Act::none, h.get(), m2, nullptr, out);
    });
    times.total_ms = ms_between(t0, Clock::now());
    times.build_ms = build_ms_acc;
    times.linear_ms = lin_ms_acc, times.attention_ms = attn_ms_acc;
    times.other_ms = times.total_ms - lin_ms_acc - attn_ms_acc;
    times.threads = threads;
    return done;
  }
};

std::string VitHostTower::probe() {
  try {
    if (dnnl::engine::get_count(dnnl::engine::kind::cpu) == 0)
      return "oneDNN has no CPU engine in this process: its CPU runtime is SYCL and no SYCL CPU device was found (the OpenCL CPU runtime of the oneAPI compiler, "
             "libintelocl.so, must be reachable through an ICD file in /etc/OpenCL/vendors or OCL_ICD_FILENAMES)";
    dnnl::engine e(dnnl::engine::kind::cpu, 0);
  } catch (const std::exception &e) {
    return std::string("oneDNN's CPU engine cannot be made: ") + e.what();
  }
  return {};
}

VitHostTower::VitHostTower(const VitHostShape &shape, int threads, VitHostWeights weights) {
  if (shape.depth < 1 || shape.heads < 1 || shape.hidden % shape.heads || shape.head_dim() % 4) throw std::invalid_argument("vision tower on the host: unusable tower shape");
  try {
    p_ = std::make_unique<Impl>(shape, threads);
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("vision tower on the host: oneDNN's CPU engine cannot be made: ") + e.what() + " (" + probe() + ")");
  }
  const auto t0 = Clock::now();
  p_->load(weights);
  p_->weights_ms = ms_between(t0, Clock::now());
}

VitHostTower::~VitHostTower() = default;

bool VitHostTower::encode_f32(const VitHostInput &in, float *out, const std::atomic<bool> *cancel) { return p_->run(in, out, cancel); }

bool VitHostTower::encode(const VitHostInput &in, uint16_t *out, const std::atomic<bool> *cancel) {
  const int T = in.n / p_->s.merge / p_->s.merge;
  std::vector<float> f(static_cast<size_t>(std::max(T, 0)) * p_->s.out_hidden);
  if (!p_->run(in, f.data(), cancel)) return false;
  for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16(f[i]);
  return true;
}

void VitHostTower::set_attention_rows(int rows) { p_->attn_rows = std::max(rows, 0); }
const VitHostTimes &VitHostTower::last() const { return p_->times; }
size_t VitHostTower::weight_bytes() const { return p_->weight_bytes; }
double VitHostTower::weights_ms() const { return p_->weights_ms; }
int VitHostTower::threads() const { return p_->threads; }

}  // namespace xenithium::kernels
