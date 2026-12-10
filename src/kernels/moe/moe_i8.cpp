// Xenithium · signed int8 routed experts (moe_i8.hpp): the decode slot pair, the moe_rows segment pair on W8A16 and
// the moe_rows segment pair on W8A8. Compiled with -fp-model=precise (src/kernels/CMakeLists.txt).
#include "xenithium/kernels/moe/moe_i8.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "w8_rows.hpp"
#include "xenithium/kernels/tile/i8_tile.hpp"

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
using w8::per_row;
using w8::seg_rows;
using w8::sigmoid_v;
constexpr int kAcc = kR * kW;
constexpr int kSeg = kMoeSegRows;
constexpr int kHalfK = kI8HGroup;  // k per h scale under W8A8
constexpr int kTile = kFp8TileBytes;
static_assert(kI8XGroup == kGroup && 2 * kI8HGroup == kGroup, "W8A8: one x scale and two h scales per 128-k block");
static_assert(kSeg == 2 * kR, "a segment is two 8-row halves");

template <int KS>
class I8GateUpK;
class I8DownK;
class I8RowsGateUpK;
class I8RowsDownK;
class I8RowsGateUpA8K;
class I8RowsDownA8K;

void check(const MoeShape &s, const char *who) {
  if (!s.tp || s.hidden % kGroup || s.inter_local() % kGroup || s.rot)
    throw std::invalid_argument(std::string(who) + ": int8 experts need the TP layout, 128-multiple hidden and per-card inter, no rot");
}

// acc = fma(a, b, acc): llvm.fma is neither reassociated nor re-fused (moe_rows_gu.cpp's fma_acc).
template <int N>
inline esimd::simd<float, N> fma_acc(esimd::simd<float, N> acc, esimd::simd<float, N> a, esimd::simd<float, N> b) SYCL_ESIMD_FUNCTION {
  return esimd::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), acc.data()));
}

// h = bf16(bf16 g * sigmoid(bf16 g) * bf16 u), left to right: one expression for every launch and tier.
template <int N>
inline esimd::simd<bf16, N> silu_mul(esimd::simd<float, N> g, esimd::simd<float, N> u) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, N> gb = esimd::simd<bf16, N>(g);
  const esimd::simd<float, N> ub = esimd::simd<bf16, N>(u);
  const esimd::simd<float, N> gs = gb * sigmoid_v<N>(gb);
  const esimd::simd<float, N> h = gs * ub;
  return h;
}

// Gate and up of fixed k part p for M rows of tile j: one DPAS chain each, from zero.
template <int M>
inline void part_chains(const Geo &gm, const bf16 *x, const int (&rows)[M], const uint8_t *codes, int j, int p, esimd::simd<float, M * kW> &cg,
                        esimd::simd<float, M * kW> &cu) SYCL_ESIMD_FUNCTION {
  cg = esimd::simd<float, M * kW>(0.f), cu = esimd::simd<float, M * kW>(0.f);
  for (int g = i8_part_begin(gm.G, p); g < i8_part_begin(gm.G, p + 1); ++g) {
    const esimd::simd<bf16, M * kGroup> a = a_rows<M>(x + static_cast<size_t>(g) * kGroup, gm.H, rows);
    const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kTile;
    cg = i8t::chain<M>(cg, bg, a);
    cu = i8t::chain<M>(cu, bg + static_cast<size_t>(gm.TI) * kTile, a);
  }
}

// ---- decode gate_up: a work-group per (slot, 8-row block, tile), KS items over the fixed k parts -----------------
template <int KS>
sycl::event gate_up_dec(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  static_assert(kI8Parts % KS == 0, "the k split divides the fixed parts");
  const Geo gm = geo_of(s);
  const int nb = (shape + kR - 1) / kR;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  const MoeBlobLayout lay = w.blob;
  return q.parallel_for<I8GateUpK<KS>>(
      sycl::nd_range<2>({static_cast<size_t>(live) * nb, static_cast<size_t>(gm.TI) * KS}, {1, static_cast<size_t>(KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * kI8Parts * kAcc * sizeof(float)>();  // a slot per (fixed part, gate | up)
        const int g0 = static_cast<int>(it.get_group(0)), u = g0 / nb, b = g0 % nb;
        const int j = static_cast<int>(it.get_group(1)), item = static_cast<int>(it.get_local_id(1));
        if (u >= rt->count) return;  // every exit is uniform per work-group
        const uint8_t *blob = rt->blob[u];
        if (!blob) return;
        const uint32_t mask = rt->mask[u];
        const int n = __builtin_popcount(mask) - b * kR;  // this block's rows and those after it
        if (n <= 0) return;
        const uint8_t *codes = blob + lay.gu_codes;
        const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
        // The block on its row tier (uniform per work-group): M rows per DPAS call, the same sums per row.
        by_row_tier(n, [&]<int M>() SYCL_ESIMD_FUNCTION {
          constexpr int kA = M * kW;
          int rows[M];
          mask_rows<M>(mask, b * kR, rows);
          esimd::simd<float, kA> tg(0.f), tu(0.f);
          for (int p = item * (kI8Parts / KS); p < (item + 1) * (kI8Parts / KS); ++p) {
            esimd::simd<float, kA> cg, cu;
            part_chains<M>(gm, x, rows, codes, j, p, cg, cu);
            if constexpr (KS > 1) {
              esimd::slm_block_store<float, kA>(static_cast<uint32_t>(2 * p * kAcc * sizeof(float)), cg);
              esimd::slm_block_store<float, kA>(static_cast<uint32_t>((2 * p + 1) * kAcc * sizeof(float)), cu);
            } else {
              tg = tg + cg, tu = tu + cu;
            }
          }
          if constexpr (KS > 1) {
            esimd::barrier();
            if (item != 0) return;
            for (int p = 0; p < kI8Parts; ++p) {  // the same order as the one-item sum above
              tg = tg + esimd::slm_block_load<float, kA>(static_cast<uint32_t>(2 * p * kAcc * sizeof(float)));
              tu = tu + esimd::slm_block_load<float, kA>(static_cast<uint32_t>((2 * p + 1) * kAcc * sizeof(float)));
            }
          }
          const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scl + j * kW);
          const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scl + gm.I + j * kW);
          esimd::simd<bf16, kA> hv = silu_mul<kA>(tg * per_row<M>(sg), tu * per_row<M>(su));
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
  return q.parallel_for<I8DownK>(sycl::nd_range<2>({static_cast<size_t>(live) * nb, tiles}, {1, kWg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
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
    by_row_tier(n, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int rows[M];
      mask_rows<M>(mask, b * kR, rows);
      esimd::simd<float, kA> acc(0.f);
      for (int g = 0; g < gm.CB; ++g)
        acc = i8t::chain<M>(acc, codes + (static_cast<size_t>(g) * gm.T + t) * kTile, a_rows<M>(hp + static_cast<size_t>(g) * kGroup, gm.HW, rows));
      acc = acc * per_row<M>(esimd::block_load<float, kW>(scl + t * kW));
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

// 8 rows x 128 k of an int8 matrix (row r at p + rows[r] * ld) and each row's scale of this group, a value per column.
inline esimd::simd<int8_t, kR * kGroup> q_rows(const int8_t *p, size_t ld, const int (&rows)[kR]) SYCL_ESIMD_FUNCTION {
  esimd::simd<int8_t, kR * kGroup> a;
#pragma unroll
  for (int r = 0; r < kR; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<int8_t, kGroup>(p + static_cast<size_t>(rows[r]) * ld);
  return a;
}
inline esimd::simd<float, kAcc> q_scales(const float *p, size_t ld, const int (&rows)[kR]) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kAcc> v;
#pragma unroll
  for (int r = 0; r < kR; ++r) v.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(p[static_cast<size_t>(rows[r]) * ld]);
  return v;
}

}  // namespace

MoeBlobLayout moe_i8_blob(int hidden, int inter, int cards, size_t *stride) {
  const I8ExpertLayout l = i8_expert_layout(hidden, inter, cards);
  MoeBlobLayout b;
  b.gu_codes = l.gu_codes, b.dn_codes = l.dn_codes, b.gu_scales = l.gu_scales, b.dn_scales = l.dn_scales;
  if (stride) *stride = l.stride;
  return b;
}

sycl::event moe_i8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ksplit) {
  check(s, "moe_i8_gate_up");
  if (s.a8) throw std::invalid_argument("moe_i8_gate_up: decode runs W8A16 (no a8)");
  if (shape < 1 || shape > kStepRows32 || live < 0) throw std::invalid_argument("moe_i8_gate_up: shape 1..32 rows");
  if (live == 0) return sycl::event{};
  return ksplit >= 8   ? gate_up_dec<8>(q, s, shape, live, x, w, sc)
         : ksplit >= 4 ? gate_up_dec<4>(q, s, shape, live, x, w, sc)
         : ksplit >= 2 ? gate_up_dec<2>(q, s, shape, live, x, w, sc)
                       : gate_up_dec<1>(q, s, shape, live, x, w, sc);
}

sycl::event moe_i8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc) {
  check(s, "moe_i8_down");
  if (s.a8) throw std::invalid_argument("moe_i8_down: decode runs W8A16 (no a8)");
  if (shape < 1 || shape > kStepRows32 || live < 0) throw std::invalid_argument("moe_i8_down: shape 1..32 rows");
  if (live == 0) return sycl::event{};
  return down_dec(q, s, shape, live, w, sc);
}

// ---- moe_rows, W8A16: an item per (segment, 8-row half, tile) ---------------------------------------------------
sycl::event moe_rows_i8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_gate_up");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  const size_t per_seg = 2 * static_cast<size_t>(gm.TI), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<I8RowsGateUpK>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M], rows[M];
      seg_rows<M>(p0, n, hb, pos);
#pragma unroll
      for (int r = 0; r < M; ++r) rows[r] = row[pos[r]];
      esimd::simd<float, kA> tg(0.f), tu(0.f);
      for (int p = 0; p < kI8Parts; ++p) {  // the decode kernel's parts and order
        esimd::simd<float, kA> cg, cu;
        part_chains<M>(gm, x, rows, codes, j, p, cg, cu);
        tg = tg + cg, tu = tu + cu;
      }
      const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scl + j * kW);
      const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scl + gm.I + j * kW);
      esimd::simd<bf16, kA> hv = silu_mul<kA>(tg * per_row<M>(sg), tu * per_row<M>(su));
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(pos[r]) * gm.I + j * kW);
      }
    });
  });
}

sycl::event moe_rows_i8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_down");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  const size_t per_seg = 2 * static_cast<size_t>(gm.T), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<I8RowsDownK>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M];
      seg_rows<M>(p0, n, hb, pos);
      esimd::simd<float, kA> acc(0.f);
      for (int g = 0; g < gm.CB; ++g)
        acc = i8t::chain<M>(acc, codes + (static_cast<size_t>(g) * gm.T + t) * kTile, a_rows<M>(hbuf + static_cast<size_t>(g) * kGroup, gm.I, pos));
      acc = acc * per_row<M>(esimd::block_load<float, kW>(scl + t * kW));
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

// ---- moe_rows, W8A8: an item per (segment, 8-row half, tile), s8 x s8 DPAS on 8 rows --------------------------
sycl::event moe_rows_i8_gate_up_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_gate_up_a8");
  if (!sc.xq || !sc.xs) throw std::invalid_argument("moe_rows_i8_gate_up_a8: no xq / xs scratch");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  const int8_t *xq = sc.xq;
  const float *xs = sc.xs;
  bf16 *hbuf = sc.h;
  const size_t per_seg = 2 * static_cast<size_t>(gm.TI), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<I8RowsGateUpA8K>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int sid = static_cast<int>(gid / per_seg), hb = static_cast<int>(gid % per_seg) / gm.TI, j = static_cast<int>(gid % gm.TI);
    if (sid >= seg_n[0]) return;
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;
    if (m <= 0) return;
    int pos[kR], rows[kR];
    seg_rows<kR>(p0, n, hb, pos);
#pragma unroll
    for (int r = 0; r < kR; ++r) rows[r] = row[pos[r]];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
    esimd::simd<float, kAcc> ag(0.f), au(0.f);
    for (int g = 0; g < gm.G; ++g) {
      const esimd::simd<int8_t, kR * kGroup> a = q_rows(xq + static_cast<size_t>(g) * kGroup, gm.H, rows);
      const esimd::simd<float, kAcc> sa = q_scales(xs + g, gm.G, rows);
      const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kTile;
      const esimd::simd<float, kAcc> dg = i8t::dot_s8<i8t::kCalls8>(bg, 0, a);
      ag = fma_acc<kAcc>(ag, dg, sa);
      const esimd::simd<float, kAcc> du = i8t::dot_s8<i8t::kCalls8>(bg + static_cast<size_t>(gm.TI) * kTile, 0, a);
      au = fma_acc<kAcc>(au, du, sa);
    }
    const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scl + j * kW);
    const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scl + gm.I + j * kW);
    esimd::simd<bf16, kAcc> hv = silu_mul<kAcc>(ag * per_row<kR>(sg), au * per_row<kR>(su));
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (r >= m) break;
      const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
      v.copy_to(hbuf + static_cast<size_t>(pos[r]) * gm.I + j * kW);
    }
  });
}

sycl::event moe_rows_i8_down_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_down_a8");
  if (!sc.hq || !sc.hs) throw std::invalid_argument("moe_rows_i8_down_a8: no hq / hs scratch");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const int8_t *hq = sc.hq;
  const float *hs = sc.hs;
  bf16 *y = sc.y;
  const int NH = gm.I / kHalfK;  // h scales per list row
  const size_t per_seg = 2 * static_cast<size_t>(gm.T), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<I8RowsDownA8K>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int sid = static_cast<int>(gid / per_seg), hb = static_cast<int>(gid % per_seg) / gm.T, t = static_cast<int>(gid % gm.T);
    if (sid >= seg_n[0]) return;
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;
    if (m <= 0) return;
    int pos[kR];
    seg_rows<kR>(p0, n, hb, pos);
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    esimd::simd<float, kAcc> acc(0.f);
    for (int g = 0; g < gm.CB; ++g) {
      const uint8_t *bd = codes + (static_cast<size_t>(g) * gm.T + t) * kTile;
#pragma unroll
      for (int hh = 0; hh < kGroup / kHalfK; ++hh) {  // one h scale per 64 k: two s8 calls
        esimd::simd<int8_t, kR * kHalfK> a;
#pragma unroll
        for (int r = 0; r < kR; ++r)
          a.template select<kHalfK, 1>(r * kHalfK) =
              esimd::block_load<int8_t, kHalfK>(hq + static_cast<size_t>(pos[r]) * gm.I + static_cast<size_t>(g) * kGroup + hh * kHalfK);
        const esimd::simd<float, kAcc> sa = q_scales(hs + 2 * g + hh, NH, pos);
        const esimd::simd<float, kAcc> d = i8t::dot_s8<kHalfK / i8t::kK8>(bd, hh * (kHalfK / i8t::kK8), a);
        acc = fma_acc<kAcc>(acc, d, sa);
      }
    }
    acc = acc * per_row<kR>(esimd::block_load<float, kW>(scl + t * kW));
    esimd::simd<bf16, kAcc> yb = acc;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (r >= m) break;
      const esimd::simd<bf16, kW> v = yb.template select<kW, 1>(r * kW);
      v.copy_to(y + static_cast<size_t>(pos[r]) * gm.H + t * kW);
    }
  });
}

}  // namespace xenithium::kernels
