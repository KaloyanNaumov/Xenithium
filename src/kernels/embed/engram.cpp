#include "xenithium/kernels/embed/engram.hpp"

#include <stdexcept>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

constexpr int kMaxPer = 16;  // H / items held in registers
// Items of the work-group (one per (row, stream)): H / 4 when it fits, else the widest split that does.
int gate_items(int H) {
  for (const int per : {4, 5, 2, 8, 10, 16, 1}) {
    const int items = H / per;
    if (H % per == 0 && items <= 1024 && items % 16 == 0) return items;
  }
  return 0;
}

class EngramGate;

}  // namespace

EngramEvents engram_add(sycl::queue &q, const EngramShape &s, int rows, const engram_bf16 *emb_host, const EngramWeights &w,
                        const EngramScratch &sc, engram_bf16 *res, int kv_ks) {
  const int S = s.streams, H = s.hidden, C = s.width(), KV = s.kv_n();
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("engram_add: rows must be 1..kMaxRows");
  const int items = gate_items(H);
  if (!items) throw std::invalid_argument("engram_add: no work-group shape for this hidden size");
  if (!w.kv.valid() || w.kv.n != KV || w.kv.k != s.emb || !w.gate) throw std::invalid_argument("engram_add: weights do not match the shape");
  EngramEvents ev;
  if (emb_host) ev.up = q.memcpy(sc.emb, emb_host, static_cast<size_t>(rows) * s.emb * sizeof(engram_bf16));
  ev.kv = dense_gemm(q, rows, sc.emb, w.kv, sc.kv, kv_ks);
  const float eps = s.eps, inv_sqrt_h = 1.f / sycl::sqrt(static_cast<float>(H));
  const float *kv = sc.kv, *gate = w.gate;
  ev.gate = q.parallel_for<EngramGate>(sycl::nd_range<1>(static_cast<size_t>(rows) * S * items, items), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), row = g / S, st = g % S, lid = static_cast<int>(it.get_local_id(0));
    const int per = H / items;
    const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
    const float *vrow = kv + static_cast<size_t>(row) * KV + C;
    const float *grow = gate + static_cast<size_t>(st) * H;
    engram_bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;
    float kk[kMaxPer], xx[kMaxPer];
    float sk = 0.f, sx = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) {
        const int i = lid + j * items;
        kk[j] = krow[i];
        xx[j] = static_cast<float>(xrow[i]);
        sk += kk[j] * kk[j];
        sx += xx[j] * xx[j];
      }
    sk = sycl::reduce_over_group(it.get_group(), sk, sycl::plus<float>());
    sx = sycl::reduce_over_group(it.get_group(), sx, sycl::plus<float>());
    const float rk = sycl::rsqrt(sk / static_cast<float>(H) + eps), rx = sycl::rsqrt(sx / static_cast<float>(H) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) dot += (xx[j] * rx) * (kk[j] * rk) * grow[lid + j * items];
    dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>()) * inv_sqrt_h;
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
    const float gt = 1.f / (1.f + sycl::exp(dot < 0.f ? mag : -mag));
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) {
        const int i = lid + j * items;
        xrow[i] = engram_bf16(xx[j] + vrow[i] * gt);
      }
  });
  return ev;
}

}  // namespace xenithium::kernels
