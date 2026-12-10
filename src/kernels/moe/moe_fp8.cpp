// Xenithium · FP8 E4M3 routed experts (moe_fp8.hpp): the decode slot pair and the moe_rows segment pair.
#include "xenithium/kernels/moe/moe_fp8.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "w8_rows.hpp"
#include "xenithium/kernels/tile/fp8_tile.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

using w8::a_rows;
using w8::by_row_tier;
using w8::Geo;
using w8::geo_of;
using w8::kGroup;
using w8::kR;
using w8::kW;
using w8::mask_rows;
using w8::seg_rows;
using w8::sigmoid_v;
constexpr int kAcc = kR * kW;
constexpr int kSeg = kMoeSegRows;
constexpr float kWiden = fp8t::kWidenScale;  // widen gives w x 2^-8

template <int KS>
class Fp8GateUpK;
class Fp8DownK;
class Fp8RowsGateUpK;
class Fp8RowsDownK;

void check(const MoeShape &s, const char *who) {
  if (!s.tp || s.hidden % kGroup || s.inter_local() % kGroup || s.rot || s.a8)
    throw std::invalid_argument(std::string(who) + ": FP8 experts need the TP layout, 128-multiple hidden and per-card inter, no rot / a8");
}

// ---- decode gate_up: a work-group per (slot, 8-row block, tile), KS items over the k groups -------------------
template <int KS>
sycl::event gate_up_dec(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const Geo gm = geo_of(s);
  const int nb = (shape + kR - 1) / kR;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  const MoeBlobLayout lay = w.blob;
  return q.parallel_for<Fp8GateUpK<KS>>(
      sycl::nd_range<2>({static_cast<size_t>(live) * nb, static_cast<size_t>(gm.TI) * KS}, {1, static_cast<size_t>(KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * KS * kAcc * sizeof(float)>();
        const int g0 = static_cast<int>(it.get_group(0)), u = g0 / nb, b = g0 % nb;
        const int j = static_cast<int>(it.get_group(1)), part = static_cast<int>(it.get_local_id(1));
        if (u >= rt->count) return;  // every exit is uniform per work-group
        const uint8_t *blob = rt->blob[u];
        if (!blob) return;
        const uint32_t mask = rt->mask[u];
        const int n = __builtin_popcount(mask) - b * kR;  // this block's rows and those after it
        if (n <= 0) return;
        const uint8_t *codes = blob + lay.gu_codes;
        const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
        const int cb = j * kW / kGroup;
        // The block on its row tier (uniform per work-group): M rows per DPAS call, the same sums per row.
        by_row_tier(n, [&]<int M>() SYCL_ESIMD_FUNCTION {
          constexpr int kA = M * kW;
          int rows[M];
          mask_rows<M>(mask, b * kR, rows);
          esimd::simd<float, kA> ag(0.f), au(0.f);
          for (int g = part * gm.G / KS; g < (part + 1) * gm.G / KS; ++g) {
            const esimd::simd<bf16, M * kGroup> a = a_rows<M>(x + static_cast<size_t>(g) * kGroup, gm.H, rows);
            const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kFp8TileBytes;
            const float sg = scl[g * 2 * gm.CB + cb] * kWiden, su = scl[g * 2 * gm.CB + gm.CB + cb] * kWiden;
            ag += fp8t::dot<M>(bg, a) * sg;
            au += fp8t::dot<M>(bg + static_cast<size_t>(gm.TI) * kFp8TileBytes, a) * su;
          }
          if constexpr (KS > 1) {
            esimd::slm_block_store<float, kA>(static_cast<uint32_t>(2 * part * kAcc * sizeof(float)), ag);
            esimd::slm_block_store<float, kA>(static_cast<uint32_t>((2 * part + 1) * kAcc * sizeof(float)), au);
            esimd::barrier();
            if (part != 0) return;
            ag = esimd::simd<float, kA>(0.f), au = esimd::simd<float, kA>(0.f);
#pragma unroll
            for (int p = 0; p < KS; ++p) {
              ag += esimd::slm_block_load<float, kA>(static_cast<uint32_t>(2 * p * kAcc * sizeof(float)));
              au += esimd::slm_block_load<float, kA>(static_cast<uint32_t>((2 * p + 1) * kAcc * sizeof(float)));
            }
          }
          const esimd::simd<float, kA> gb = esimd::simd<bf16, kA>(ag);
          const esimd::simd<float, kA> ub = esimd::simd<bf16, kA>(au);
          esimd::simd<bf16, kA> hv = gb * sigmoid_v<kA>(gb) * ub;
          bf16 *hp = hbuf + static_cast<size_t>(u) * shape * gm.HW + j * kW;
#pragma unroll
          for (int r = 0; r < M; ++r) {
            if (r >= n) break;
            const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
            v.copy_to(hp + static_cast<size_t>(rows[r]) * gm.HW);
          }
        });
      });
}

// ---- decode down: an item per (slot, 8-row block, output tile) ----------------------------------------------------
sycl::event down_dec(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc) {
  const Geo gm = geo_of(s);
  const int nb = (shape + kR - 1) / kR;
  const MoeRoute *rt = sc.route;
  const bf16 *hbuf = sc.h;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const bool round_y = s.down_bf16;
  constexpr int kWg = 16;
  const size_t tiles = static_cast<size_t>((gm.T + kWg - 1) / kWg * kWg);
  return q.parallel_for<Fp8DownK>(sycl::nd_range<2>({static_cast<size_t>(live) * nb, tiles}, {1, kWg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int g0 = static_cast<int>(it.get_group(0)), u = g0 / nb, b = g0 % nb;
    const int t = static_cast<int>(it.get_global_id(1));
    if (t >= gm.T || u >= rt->count) return;
    const uint8_t *blob = rt->blob[u];
    if (!blob) return;
    const uint32_t mask = rt->mask[u];
    const int n = __builtin_popcount(mask) - b * kR;
    if (n <= 0) return;
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    const bf16 *hp = hbuf + static_cast<size_t>(u) * shape * gm.HW;
    const int cb = t * kW / kGroup;
    by_row_tier(n, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int rows[M];
      mask_rows<M>(mask, b * kR, rows);
      esimd::simd<float, kA> acc(0.f);
      for (int g = 0; g < gm.CB; ++g) {
        const esimd::simd<bf16, M * kGroup> a = a_rows<M>(hp + static_cast<size_t>(g) * kGroup, gm.HW, rows);
        acc += fp8t::dot<M>(codes + (static_cast<size_t>(g) * gm.T + t) * kFp8TileBytes, a) * (scl[g * gm.HB + cb] * kWiden);
      }
      if (round_y) acc = esimd::simd<bf16, kA>(acc);
      float *pp = part + static_cast<size_t>(u) * shape * gm.H + t * kW;
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= n) break;
        const esimd::simd<float, kW> v = acc.template select<kW, 1>(r * kW);
        v.copy_to(pp + static_cast<size_t>(rows[r]) * gm.H);
      }
    });
  });
}

}  // namespace

MoeBlobLayout moe_fp8_blob(int hidden, int inter, int cards, size_t *stride) {
  const Fp8ExpertLayout l = fp8_expert_layout(hidden, inter, cards);
  MoeBlobLayout b;
  b.gu_codes = l.gu_codes, b.dn_codes = l.dn_codes, b.gu_scales = l.gu_scales, b.dn_scales = l.dn_scales;
  if (stride) *stride = l.stride;
  return b;
}

sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ksplit) {
  check(s, "moe_fp8_gate_up");
  if (shape < 1 || shape > kStepRows32 || live < 0) throw std::invalid_argument("moe_fp8_gate_up: shape 1..32 rows");
  if (live == 0) return sycl::event{};
  return ksplit >= 8   ? gate_up_dec<8>(q, s, shape, live, x, w, sc)
         : ksplit >= 4 ? gate_up_dec<4>(q, s, shape, live, x, w, sc)
         : ksplit >= 2 ? gate_up_dec<2>(q, s, shape, live, x, w, sc)
                       : gate_up_dec<1>(q, s, shape, live, x, w, sc);
}

sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc) {
  check(s, "moe_fp8_down");
  if (shape < 1 || shape > kStepRows32 || live < 0) throw std::invalid_argument("moe_fp8_down: shape 1..32 rows");
  if (live == 0) return sycl::event{};
  return down_dec(q, s, shape, live, w, sc);
}

// ---- moe_rows: an item per (segment, 8-row half, tile) --------------------------------------------------------
sycl::event moe_rows_fp8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_fp8_gate_up");
  static_assert(kSeg == 2 * kR, "a segment is two 8-row halves");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  const size_t per_seg = 2 * static_cast<size_t>(gm.TI), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<Fp8RowsGateUpK>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int sid = static_cast<int>(gid / per_seg), hb = static_cast<int>(gid % per_seg) / gm.TI, j = static_cast<int>(gid % gm.TI);
    if (sid >= seg_n[0]) return;
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;  // this half's rows and those after it
    if (m <= 0) return;
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
    const int cb = j * kW / kGroup;
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M], rows[M];
      seg_rows<M>(p0, n, hb, pos);
#pragma unroll
      for (int r = 0; r < M; ++r) rows[r] = row[pos[r]];
      esimd::simd<float, kA> ag(0.f), au(0.f);
      for (int g = 0; g < gm.G; ++g) {
        const esimd::simd<bf16, M * kGroup> a = a_rows<M>(x + static_cast<size_t>(g) * kGroup, gm.H, rows);
        const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kFp8TileBytes;
        ag += fp8t::dot<M>(bg, a) * (scl[g * 2 * gm.CB + cb] * kWiden);
        au += fp8t::dot<M>(bg + static_cast<size_t>(gm.TI) * kFp8TileBytes, a) * (scl[g * 2 * gm.CB + gm.CB + cb] * kWiden);
      }
      const esimd::simd<float, kA> gb = esimd::simd<bf16, kA>(ag);
      const esimd::simd<float, kA> ub = esimd::simd<bf16, kA>(au);
      esimd::simd<bf16, kA> hv = gb * sigmoid_v<kA>(gb) * ub;
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(pos[r]) * gm.I + j * kW);
      }
    });
  });
}

sycl::event moe_rows_fp8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_fp8_down");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  const size_t per_seg = 2 * static_cast<size_t>(gm.T), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<Fp8RowsDownK>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int sid = static_cast<int>(gid / per_seg), hb = static_cast<int>(gid % per_seg) / gm.T, t = static_cast<int>(gid % gm.T);
    if (sid >= seg_n[0]) return;
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;
    if (m <= 0) return;
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    const int cb = t * kW / kGroup;
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M];
      seg_rows<M>(p0, n, hb, pos);
      esimd::simd<float, kA> acc(0.f);
      for (int g = 0; g < gm.CB; ++g) {
        const esimd::simd<bf16, M * kGroup> a = a_rows<M>(hbuf + static_cast<size_t>(g) * kGroup, gm.I, pos);
        acc += fp8t::dot<M>(codes + (static_cast<size_t>(g) * gm.T + t) * kFp8TileBytes, a) * (scl[g * gm.HB + cb] * kWiden);
      }
      esimd::simd<bf16, kA> yb = acc;  // y in bf16, as the int4 rows path
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = yb.template select<kW, 1>(r * kW);
        v.copy_to(y + static_cast<size_t>(pos[r]) * gm.H + t * kW);
      }
    });
  });
}

}  // namespace xenithium::kernels
