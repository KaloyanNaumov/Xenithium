// Xenithium · DeepSeek-V4.1 CSA part A2 on the device: compressor, indexer, selection (see csa_index.hpp).
#include "xenithium/kernels/attention/csa_index.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/qsa.hpp"  // qsa_select: the chunked exact top-512 (more than 16,384 rows)
#include "topk_wg.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = csa_bf16;

constexpr int kL = kCsaLat, kID = kCsaIdxDim, kIH = kCsaIdxHeads, kBS = kCsaBlock;
constexpr int kStoreItems = 512;            // store work-group: one item per latent dim
constexpr int kDirectMax = 16384;           // rows a one-work-group select takes (topk_wg: counts < 32,768)
constexpr int kOpenRow = 2 * kL;            // floats per open entry: v | g

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
};

struct Role {
  int ratio = 0;
  bool kv = false, idx = false, cand_src = false, cand_use = false;
  int xv = -1, xg = -1, xw = -1;  // columns of v, g, w in yx (-1: none)
};
Role role_of(const CsaShape &s, int layer) {
  const CsaLayer &L = s.layers[layer];
  Role r;
  r.ratio = L.ratio;
  if (L.ratio == 0) return r;
  r.kv = L.kv_src == layer;
  r.idx = L.topk_src == layer;
  r.cand_src = r.idx && layer == s.cand_src;
  r.cand_use = r.idx && s.cand_src >= 0 && s.cand_src < layer;
  int col = 0;
  if (r.kv) {
    r.xv = 0;
    col = kL;
    if (L.ratio == 2) r.xg = col, col += kL;
  }
  if (r.idx) r.xw = col;
  return r;
}

inline int phys_row(const int32_t *pages, int row) { return pages[row / kCsaPage] * kCsaPage + row % kCsaPage; }

// ---- store: the compressor of a kv source (SIMT; one work-group of 512 items per row, one item per latent dim) -------
// A ratio-2 row at an even position keeps its v | g in the open ring; a row that closes a block pools it (the first
// member from the step's previous row when that row is in the step, else from the ring: no work-group reads an entry
// that another one writes in this launch, because a step of <= 32 rows writes entries of blocks b0 + 1 .. b0 + 16 only),
// normalises, makes the index key (sub-group s: outputs 4s .. 4s + 3, coalesced bf16 pairs) and stores both roped
// values as bf16.
class CsaStoreK;
sycl::event store(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const SegW &sw,
                  const CsaIndexScratch &sc) {
  const float *yx = sc.yx, *cn = w.c_norm, *ikn = w.ik_norm, *rope = w.rope;
  const uint32_t *wik = reinterpret_cast<const uint32_t *>(w.ik);  // bf16 pairs
  bf16 *lat = kv.lat, *ikc = kv.ik;
  float *open = kv.open;
  const int32_t *pages0 = kv.pages, *rec = sw.rec;
  const int slot_pages = kv.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, xn = w.x.n, xg = ro.xg;
  const float eps = s.eps;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> cs(sycl::range<1>(kL), h);
    sycl::local_accessor<float, 1> kr(sycl::range<1>(kID), h);
    sycl::local_accessor<float, 1> ks(sycl::range<1>(kID), h);
    h.parallel_for<CsaStoreK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kStoreItems, kStoreItems),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
      const auto g = it.get_group();
      const auto sg = it.get_sub_group();
      const SegRow srw = seg_row(rec, rstride, seg_rows, r);
      const int p = srw.pos;
      const float *y = yx + static_cast<size_t>(r) * xn;
      if (R == 2 && p % 2 == 0) {
        float *o = open + (static_cast<size_t>(srw.slot) * kCsaOpen + (p / 2) % kCsaOpen) * kOpenRow;
        o[i] = y[i];
        o[kL + i] = y[xg + i];
      }
      if ((p + 1) % R) return;  // the whole work-group: one row
      float a;
      if (R == 1) {
        a = y[i];
      } else {
        float v0, g0;
        if (srw.j >= 1) {
          const float *y0 = y - xn;
          v0 = y0[i];
          g0 = y0[xg + i];
        } else {
          const float *o = open + (static_cast<size_t>(srw.slot) * kCsaOpen + ((p - 1) / 2) % kCsaOpen) * kOpenRow;
          v0 = o[i];
          g0 = o[kL + i];
        }
        const float v1 = y[i], g1 = y[xg + i];
        const float mx = sycl::fmax(g0, g1);
        const float e0 = sycl::exp(g0 - mx), e1 = sycl::exp(g1 - mx);
        a = (e0 * v0 + e1 * v1) / (e0 + e1);
      }
      const float ss = sycl::reduce_over_group(g, a * a, sycl::plus<float>());
      cs[i] = a * sycl::rsqrt(ss / kL + eps) * cn[i];
      sycl::group_barrier(g);
      const int sgi = static_cast<int>(sg.get_group_linear_id()), ln = static_cast<int>(sg.get_local_linear_id());
#pragma unroll
      for (int jj = 0; jj < kID / (kStoreItems / 16); ++jj) {
        const int j = sgi * (kID / (kStoreItems / 16)) + jj;
        const uint32_t *wr = wik + static_cast<size_t>(j) * (kL / 2);
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < kL / 32; ++t) {
          const int qd = ln + 16 * t;
          const uint32_t w2 = wr[qd];
          acc += sycl::bit_cast<float>(w2 << 16) * cs[2 * qd] + sycl::bit_cast<float>(w2 & 0xFFFF0000u) * cs[2 * qd + 1];
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (ln == 0) kr[j] = acc;
      }
      sycl::group_barrier(g);
      const float kv0 = i < kID ? kr[i] : 0.f;
      const float kss = sycl::reduce_over_group(g, kv0 * kv0, sycl::plus<float>());
      if (i < kID) ks[i] = kv0 * sycl::rsqrt(kss / kID + eps) * ikn[i];
      sycl::group_barrier(g);
      // rope at the block's first position, then bf16 stores (item i: latent dim i; index-key dim i for i < 128)
      const int b = p / R;
      const float *cr = rope + static_cast<size_t>(b * R) * kCsaRot;
      const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
      const size_t pr = static_cast<size_t>(phys_row(pages, b));
      auto roped = [&](const float *v, int d, int r0) {  // dim d of a vector whose rotary dims start at r0
        if (d < r0) return v[d];
        const int m = (d - r0) / 2;
        const float x0 = v[d & ~1], x1 = v[d | 1], c = cr[m], sn = cr[kCsaRot / 2 + m];
        return (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
      };
      lat[pr * kL + i] = bf16(roped(&cs[0], i, kL - kCsaRot));
      if (i < kID) ikc[pr * kID + i] = bf16(roped(&ks[0], i, kID - kCsaRot));
    });
  });
}

// ---- score: the scored rows of each row (ESIMD, DPAS; one thread per (row, 16 scored rows)) ------------------------
// C [8 heads][16 rows] per head block (4 blocks) over the 8 chunks of 16 dims: A = iq (fp32 GEMM output, the rope on the
// last 4 chunks, then bf16), B = the 16 rows' index keys. score = sum_h relu(C[h]) iw[h] in head order, stored as an
// order key. Scored row e is row e (full) or the e-th row of the candidate blocks (cand_use). The e == 0 thread writes
// the row's count. A row with 512 or fewer scored rows needs no score (the select takes them all).
class CsaScoreK;
sycl::event score(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand, const SegW &sw,
                  int bound, const CsaIndexScratch &sc) {
  const float *yiq = sc.yiq, *yx = sc.yx, *rope = w.rope;
  const bf16 *ikc = kv.ik;
  const int32_t *pages0 = kv.pages, *rec = sw.rec;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  uint32_t *out = sc.score;
  int32_t *cnt_out = sc.cnt;
  const int slot_pages = kv.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, xn = w.x.n, xw = ro.xw;
  const int stride = sc.score_stride, cbs = s.cand_blocks;  // CsaSel::blocks: [rows][cand_blocks]
  const int nchunk = (bound + 15) / 16;
  return q.parallel_for<CsaScoreK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nchunk)}, {1, 1}),
                                   [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), e0 = static_cast<int>(it.get_global_id(1)) * 16;
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    const int p = srw.pos, nv = (p + 1) / R;
    const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
    int cnt = nv;
    if (bl) {
      const int nb = cnb[r];
      cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
    }
    if (e0 == 0) cnt_out[r] = cnt;
    if (cnt <= kCsaTopK || e0 >= cnt) return;
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    uint32_t roff[16];  // element offsets of the 16 rows' index keys
#pragma unroll
    for (int pp = 0; pp < 16; ++pp) {
      int e = e0 + pp;
      e = e < cnt ? e : cnt - 1;
      const int row = bl ? bl[e / kBS] * kBS + e % kBS : e;
      roff[pp] = static_cast<uint32_t>(phys_row(pages, row) * kID);
    }
    const float *qrow = yiq + static_cast<size_t>(r) * kIH * kID;
    const float *cr = rope + static_cast<size_t>(p) * kCsaRot;
    esimd::simd<float, 128> c0(0.f), c1(0.f), c2(0.f), c3(0.f);
#pragma unroll 1
    for (int kq = 0; kq < kID / 16; ++kq) {
      esimd::simd<bf16, 256> kt;  // [16 rows][16 dims]
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) kt.template select<16, 1>(pp * 16) = esimd::block_load<bf16, 16>(ikc + roff[pp] + kq * 16);
      esimd::simd<uint32_t, 128> bd;
      {
        esimd::simd<uint32_t, 128> kd = kt.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
      }
      const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
      const bool rot = kq >= (kID - kCsaRot) / 16;
      esimd::simd<float, 8> rc(1.f), rs(0.f);
      if (rot) {
        const int m0 = kq * 8 - (kID - kCsaRot) / 2;
        rc = esimd::block_load<float, 8>(cr + m0);
        rs = esimd::block_load<float, 8>(cr + kCsaRot / 2 + m0);
      }
      auto a_of = [&](int hb) SYCL_ESIMD_FUNCTION {
        esimd::simd<bf16, 128> a;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          esimd::simd<float, 16> v = esimd::block_load<float, 16>(qrow + (hb * 8 + rr) * kID + kq * 16);
          if (rot) {
            const esimd::simd<float, 8> x0 = v.template select<8, 2>(0), x1 = v.template select<8, 2>(1);
            v.template select<8, 2>(0) = x0 * rc - x1 * rs;
            v.template select<8, 2>(1) = x0 * rs + x1 * rc;
          }
          a.template select<16, 1>(rr * 16) = v;
        }
        return a;
      };
      c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, bk, a_of(0));
      c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, bk, a_of(1));
      c2 = xmx::dpas<8, 8, float, float, bf16, bf16>(c2, bk, a_of(2));
      c3 = xmx::dpas<8, 8, float, float, bf16, bf16>(c3, bk, a_of(3));
    }
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * kCsaIdxScale;
    esimd::simd<float, 16> acc(0.f);
    auto add = [&](esimd::simd<float, 128> cc, int hb) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
        v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
        acc += v * static_cast<float>(wv[hb * 8 + rr]);
      }
    };
    add(c0, 0);
    add(c1, 1);
    add(c2, 2);
    add(c3, 3);
    const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
    key.merge(~bits, (bits & 0x80000000u) != 0u);
    const esimd::simd<uint32_t, 16> idx(0u, 1u);
    uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
    if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
    else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
  });
}

// ---- score, fast form (A1b): one work-group of NT threads per (row, 16 scored rows); thread t computes the head blocks
// t 4 / NT .. (t + 1) 4 / NT. Each thread reads the 16 key rows in two halves of 64 dims (16 x 128 B block loads, the
// VNNI order built in registers) and runs the same DPAS chain per head block as score() (8 chunks of 16 dims in order),
// so C is the same. relu(C) of each block goes to SLM; thread 0 forms sum_h relu(C[h]) iw[h] in head order as score()
// does: the same bits. score_any() below chooses the form.
template <int NT>
class CsaScoreFastK;
template <int NT>
sycl::event score_fast(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand,
                       const SegW &sw, int bound, const CsaIndexScratch &sc) {
  constexpr int HPT = 4 / NT;  // head blocks (of 8 heads) per thread
  const float *yiq = sc.yiq, *yx = sc.yx, *rope = w.rope;
  const bf16 *ikc = kv.ik;
  const int32_t *pages0 = kv.pages, *rec = sw.rec;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  uint32_t *out = sc.score;
  int32_t *cnt_out = sc.cnt;
  const int slot_pages = kv.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, xn = w.x.n, xw = ro.xw;
  const int stride = sc.score_stride, cbs = s.cand_blocks;
  const int nchunk = (bound + 15) / 16;
  return q.parallel_for<CsaScoreFastK<NT>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nchunk) * NT}, {1, NT}),
                                           [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    if constexpr (NT > 1) esimd::slm_init<4 * 128 * 4>();
    const int r = static_cast<int>(it.get_global_id(0)), e0 = static_cast<int>(it.get_group(1)) * 16, t = static_cast<int>(it.get_local_id(1));
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    const int p = srw.pos, nv = (p + 1) / R;
    const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
    int cnt = nv;
    if (bl) {
      const int nb = cnb[r];
      cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
    }
    if (e0 == 0 && t == 0) cnt_out[r] = cnt;
    if (cnt <= kCsaTopK || e0 >= cnt) return;  // the same for every thread of the work-group
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    uint32_t roff[16];
#pragma unroll
    for (int pp = 0; pp < 16; ++pp) {
      int e = e0 + pp;
      e = e < cnt ? e : cnt - 1;
      const int row = bl ? bl[e / kBS] * kBS + e % kBS : e;
      roff[pp] = static_cast<uint32_t>(phys_row(pages, row) * kID);
    }
    const float *qrow = yiq + static_cast<size_t>(r) * kIH * kID;
    const float *cr = rope + static_cast<size_t>(p) * kCsaRot;
    esimd::simd<float, 128 * HPT> c(0.f);
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      esimd::simd<bf16, 1024> kt;  // [16 rows][64 dims]
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) kt.template select<64, 1>(pp * 64) = esimd::block_load<bf16, 64>(ikc + roff[pp] + h * 64);
      esimd::simd<uint32_t, 512> kd = kt.template bit_cast_view<uint32_t>();  // [16 rows][32 dim pairs]
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kq = h * 4 + j;
        esimd::simd<uint32_t, 128> bd;
#pragma unroll
        for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 32>(j * 8 + pp);
        const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
        const bool rot = kq >= (kID - kCsaRot) / 16;
        esimd::simd<float, 8> rc(1.f), rs(0.f);
        if (rot) {
          const int m0 = kq * 8 - (kID - kCsaRot) / 2;
          rc = esimd::block_load<float, 8>(cr + m0);
          rs = esimd::block_load<float, 8>(cr + kCsaRot / 2 + m0);
        }
#pragma unroll
        for (int hh = 0; hh < HPT; ++hh) {
          const int hb = t * HPT + hh;
          esimd::simd<bf16, 128> a;
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) {
            esimd::simd<float, 16> v = esimd::block_load<float, 16>(qrow + (hb * 8 + rr) * kID + kq * 16);
            if (rot) {
              const esimd::simd<float, 8> x0 = v.template select<8, 2>(0), x1 = v.template select<8, 2>(1);
              v.template select<8, 2>(0) = x0 * rc - x1 * rs;
              v.template select<8, 2>(1) = x0 * rs + x1 * rc;
            }
            a.template select<16, 1>(rr * 16) = v;
          }
          esimd::simd<float, 128> cc = c.template select<128, 1>(hh * 128);
          cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, a);
          c.template select<128, 1>(hh * 128) = cc;
        }
      }
    }
    if constexpr (NT > 1) {
#pragma unroll
      for (int hh = 0; hh < HPT; ++hh)
        esimd::slm_block_store<float, 128>(static_cast<uint32_t>((t * HPT + hh) * 128 * 4), c.template select<128, 1>(hh * 128));
      esimd::barrier();
      if (t != 0) return;
    }
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * kCsaIdxScale;
    esimd::simd<float, 16> acc(0.f);
#pragma unroll
    for (int hb = 0; hb < 4; ++hb) {
      esimd::simd<float, 128> cc;
      if constexpr (NT > 1) cc = esimd::slm_block_load<float, 128>(static_cast<uint32_t>(hb * 128 * 4));
      else cc = c.template select<128, 1>(hb * 128);
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
        v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
        acc += v * static_cast<float>(wv[hb * 8 + rr]);
      }
    }
    const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
    key.merge(~bits, (bits & 0x80000000u) != 0u);
    const esimd::simd<uint32_t, 16> idx(0u, 1u);
    uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
    if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
    else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
  });
}

// ---- score_mt (A1b): score() for long rows. score() forms A (the 32 q heads, fp32 -> rope -> bf16) again in every
// thread, 16 KB of fp32 reads and the rope per 16 scored rows, 4 times the key bytes. Here the W threads of a work-group
// form A once into SLM (8 KB bf16, each (head block, chunk) as the 128-value DPAS operand), then each thread scores MT
// tiles of 16 rows (tile = (group x MT + m) x W + t) with all 4 head blocks, as score_fast<1> does: the same A values,
// the same DPAS chain per head block, the same head-order sum: the same bits.
template <int W>
class CsaScoreMtK;
template <int W>
sycl::event score_mt(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand,
                     const SegW &sw, int bound, int MT, const CsaIndexScratch &sc) {
  static_assert(32 % W == 0, "score_mt: the 32 A pieces split evenly over the threads");
  constexpr int PPT = 32 / W;  // A pieces (head block, chunk) per thread
  const float *yiq = sc.yiq, *yx = sc.yx, *rope = w.rope;
  const bf16 *ikc = kv.ik;
  const int32_t *pages0 = kv.pages, *rec = sw.rec;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  uint32_t *out = sc.score;
  int32_t *cnt_out = sc.cnt;
  const int slot_pages = kv.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, xn = w.x.n, xw = ro.xw;
  const int stride = sc.score_stride, cbs = s.cand_blocks;
  const int nchunk = (bound + 15) / 16, ngrp = (nchunk + W * MT - 1) / (W * MT);
  return q.parallel_for<CsaScoreMtK<W>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(ngrp) * W}, {1, W}),
                                        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<32 * 256>();
    const int r = static_cast<int>(it.get_global_id(0)), g = static_cast<int>(it.get_group(1)), t = static_cast<int>(it.get_local_id(1));
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    const int p = srw.pos, nv = (p + 1) / R;
    const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
    int cnt = nv;
    if (bl) {
      const int nb = cnb[r];
      cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
    }
    if (g == 0 && t == 0) cnt_out[r] = cnt;
    if (cnt <= kCsaTopK || g * W * MT * 16 >= cnt) return;  // the same for every thread of the work-group
    const float *qrow = yiq + static_cast<size_t>(r) * kIH * kID;
    const float *cr = rope + static_cast<size_t>(p) * kCsaRot;
    // A into SLM: piece pc = hb * 8 + kq, formed as score_fast forms a
#pragma unroll
    for (int pi = 0; pi < PPT; ++pi) {
      const int pc = t * PPT + pi, hb = pc / 8, kq = pc % 8;
      const bool rot = kq >= (kID - kCsaRot) / 16;
      esimd::simd<float, 8> rc(1.f), rs(0.f);
      if (rot) {
        const int m0 = kq * 8 - (kID - kCsaRot) / 2;
        rc = esimd::block_load<float, 8>(cr + m0);
        rs = esimd::block_load<float, 8>(cr + kCsaRot / 2 + m0);
      }
      esimd::simd<bf16, 128> a;
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        esimd::simd<float, 16> v = esimd::block_load<float, 16>(qrow + (hb * 8 + rr) * kID + kq * 16);
        if (rot) {
          const esimd::simd<float, 8> x0 = v.template select<8, 2>(0), x1 = v.template select<8, 2>(1);
          v.template select<8, 2>(0) = x0 * rc - x1 * rs;
          v.template select<8, 2>(1) = x0 * rs + x1 * rc;
        }
        a.template select<16, 1>(rr * 16) = v;
      }
      esimd::simd<uint32_t, 64> au = a.template bit_cast_view<uint32_t>();
      esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(pc * 256), au);
    }
    esimd::barrier();
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * kCsaIdxScale;
#pragma unroll 1
    for (int m = 0; m < MT; ++m) {
      const int e0 = ((g * MT + m) * W + t) * 16;
      if (e0 >= cnt) break;
      uint32_t roff[16];
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) {
        int e = e0 + pp;
        e = e < cnt ? e : cnt - 1;
        const int row = bl ? bl[e / kBS] * kBS + e % kBS : e;
        roff[pp] = static_cast<uint32_t>(phys_row(pages, row) * kID);
      }
      esimd::simd<float, 512> c(0.f);
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        esimd::simd<bf16, 1024> kt;  // [16 rows][64 dims]
#pragma unroll
        for (int pp = 0; pp < 16; ++pp) kt.template select<64, 1>(pp * 64) = esimd::block_load<bf16, 64>(ikc + roff[pp] + h * 64);
        esimd::simd<uint32_t, 512> kd = kt.template bit_cast_view<uint32_t>();  // [16 rows][32 dim pairs]
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kq = h * 4 + j;
          esimd::simd<uint32_t, 128> bd;
#pragma unroll
          for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 32>(j * 8 + pp);
          const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
#pragma unroll
          for (int hb = 0; hb < 4; ++hb) {
            esimd::simd<uint32_t, 64> au = esimd::slm_block_load<uint32_t, 64>(static_cast<uint32_t>((hb * 8 + kq) * 256));
            const esimd::simd<bf16, 128> a = au.template bit_cast_view<bf16>();
            esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
            cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, a);
            c.template select<128, 1>(hb * 128) = cc;
          }
        }
      }
      esimd::simd<float, 16> acc(0.f);
#pragma unroll
      for (int hb = 0; hb < 4; ++hb) {
        esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
          v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
          acc += v * static_cast<float>(wv[hb * 8 + rr]);
        }
      }
      const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
      esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
      key.merge(~bits, (bits & 0x80000000u) != 0u);
      const esimd::simd<uint32_t, 16> idx(0u, 1u);
      uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
      if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
      else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
    }
  });
}

int env_int(const char *name, int dflt) {
  const char *e = std::getenv(name);
  return e && *e ? std::atoi(e) : dflt;
}

// The score form by the launch's work-groups, rows x 16-row chunks (all forms give the same bits). Card B, 2026-12-01
// 05:56, 1 row, device us: 128-256 chunks: NT 4 7.1-7.7, NT 2 10.4-12.5, score() 14.4-18.1; 1024: NT 4 16.6, NT 2 13.8,
// score() 15.4; 2188-4375: NT 4 35.4-62.0, NT 2 31.6-53.3, score() 30.3-52.3. NT 4 fills the card at short context; at
// long context its extra key reads cost more than the extra threads give. XEN_CSA_SCORE_OLD=1 or XEN_CSA_SCORE_NT
// (1, 2, 4) fix the form.
constexpr long kScoreNt4Max = 512, kScoreNt2Max = 1536;  // work-groups
constexpr long kScoreMtThreads = 2048;  // score_mt: the threads it aims at (8 per XVE at 128 GRF, 32 Xe cores)
sycl::event score_any(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand,
                      const SegW &sw, int bound, const CsaIndexScratch &sc) {
  static const bool old = env_int("XEN_CSA_SCORE_OLD", 0) != 0;
  static const int nt_env = env_int("XEN_CSA_SCORE_NT", 0);
  const long wg = static_cast<long>(rows) * ((bound + 15) / 16);
  if (old) return score(q, s, ro, rows, w, kv, cand, sw, bound, sc);
  // A1b: score_mt in place of score(); MT tiles per thread for about kScoreMtThreads threads (8 per work-group).
  // XEN_CSA_SCORE_MT: 2 (default) = above kScoreNt4Max (in place of NT 2 and score()), 1 = above kScoreNt2Max only,
  // 0 = score(). Card B, 2026-12-01 07:32, 1 row, device us: 70K layer 3 (4375 chunks) score() 50.7, score_mt 28.7
  // (MT 1: 34.2, MT 4: 29.7); layer 1 (2188) 30.0 -> 15.3; layer 4 (1024) NT 2 14.1, score_mt 8.6.
  static const int mt_mode = env_int("XEN_CSA_SCORE_MT", 2);
  if (!nt_env && wg > (mt_mode >= 2 ? kScoreNt4Max : kScoreNt2Max)) {
    if (mt_mode == 0) return score(q, s, ro, rows, w, kv, cand, sw, bound, sc);
    static const int mt_env = env_int("XEN_CSA_SCORE_MTN", 0);  // > 0: fix MT (A/B)
    const int mt = mt_env > 0 ? mt_env : static_cast<int>(std::min<long>(16, std::max<long>(1, (wg + kScoreMtThreads - 1) / kScoreMtThreads)));
    return score_mt<8>(q, s, ro, rows, w, kv, cand, sw, bound, mt, sc);
  }
  const int nt = nt_env ? nt_env : wg <= kScoreNt4Max ? 4 : 2;
  if (nt == 1) return score_fast<1>(q, s, ro, rows, w, kv, cand, sw, bound, sc);
  if (nt == 2) return score_fast<2>(q, s, ro, rows, w, kv, cand, sw, bound, sc);
  return score_fast<4>(q, s, ro, rows, w, kv, cand, sw, bound, sc);
}

// ---- topk_l: topk_wg (topk_wg.hpp) with the work-group size L as a parameter (A1b), for the select below. The same
// algorithm and the same result (exact top K, ties to the lowest index, ascending) for any L; a smaller work-group has
// cheaper group barriers and scans. Keep the body in step with topk_wg.
template <int L, class Valid, class Key, class Id>
void topk_l(sycl::nd_item<1> it, const topk::SelSlm &m, int N, Valid valid, Key key, Id id, int K, int32_t *out, int32_t *out_n) {
  const auto grp = it.get_group();
  const int li = static_cast<int>(it.get_local_id(0));
  int nv = 0;
  uint32_t kmax = 0, kmin = 0xFFFFFFFFu;
  for (int i = li; i < N; i += L)
    if (valid(i)) {
      ++nv;
      const uint32_t k = key(i);
      kmax = k > kmax ? k : kmax;
      kmin = k < kmin ? k : kmin;
    }
  nv = sycl::reduce_over_group(grp, nv, sycl::plus<int>());
  bool all = nv <= K;
  uint32_t T = 0;
  int need = 0;
  if (!all) {
    kmax = sycl::reduce_over_group(grp, kmax, sycl::maximum<uint32_t>());
    kmin = sycl::reduce_over_group(grp, kmin, sycl::minimum<uint32_t>());
    const uint32_t diff = kmax ^ kmin;
    need = K;
    if (diff == 0) {
      T = kmax;
    } else {
      int left = 32 - sycl::clz(diff);  // bits below and including the highest differing bit
      uint32_t prefix = left == 32 ? 0u : (kmax >> left) << left;
      for (int i = li; i < 512; i += L) m.hist[i] = 0;
      sycl::group_barrier(grp);
      int buf = 0;
      bool stop = false;
      while (left > 0) {
        const int wdt = left < 8 ? left : 8, shift = left - wdt;
        const uint32_t dmask = (1u << wdt) - 1u;
        const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
        uint32_t *H = m.hist + buf * 256, *Hn = m.hist + (buf ^ 1) * 256;
        int32_t *S = m.sh + buf * 4;
        for (int i = li; i < N; i += L)
          if (valid(i)) {
            const uint32_t k = key(i);
            if ((k & himask) == prefix)
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                  H[(k >> shift) & dmask])
                  .fetch_add(1u);
          }
        sycl::group_barrier(grp);
        {
          // the digit: sub-group 0 scans the bins from the top (lane j: a run of bins per lane); the
          // other items clear the next pass's buffer (sub-groups are <= 32 items)
          const auto sg = it.get_sub_group();
          if (sg.get_group_linear_id() == 0) {
            const int SG = static_cast<int>(sg.get_local_linear_range()), ln = static_cast<int>(sg.get_local_linear_id());
            const int nb = static_cast<int>(dmask) + 1, run = (nb + SG - 1) / SG;
            int part = 0;
            for (int j = 0; j < run; ++j) {
              const int dg = static_cast<int>(dmask) - (ln * run + j);
              part += dg >= 0 ? static_cast<int>(H[dg]) : 0;
            }
            const int cum = sycl::inclusive_scan_over_group(sg, part, sycl::plus<int>());
            if (cum >= need && cum - part < need) {
              int c = cum - part;
              for (int j = 0; j < run; ++j) {
                const int dg = static_cast<int>(dmask) - (ln * run + j);
                const int h = dg >= 0 ? static_cast<int>(H[dg]) : 0;
                if (c + h >= need) {
                  S[0] = dg;
                  S[1] = c;
                  S[2] = c + h == need;
                  break;
                }
                c += h;
              }
            }
          } else {
            for (int i = li - 32; i >= 0 && i < 256; i += L - 32) Hn[i] = 0;
          }
        }
        sycl::group_barrier(grp);
        need -= S[1];
        prefix |= static_cast<uint32_t>(S[0]) << shift;
        left = shift;
        stop = S[2] != 0;
        buf ^= 1;
        if (stop) break;
      }
      if (stop && left > 0) {
        T = prefix - 1u;  // prefix > 0: a zero floor would take every key, more than K
        need = 0;
      } else {
        T = prefix;
      }
    }
  }
  // ordered compaction: one scan of (keys == T, keys > T) packed in 16-bit halves (counts per
  // group <= 32,768); taken before an item = gt_before + min(eq_before, need).
  const int per = (N + L - 1) / L, i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
  int ceq = 0, cgt = 0;
  for (int i = i0; i < i1; ++i) {
    if (!valid(i)) continue;
    if (all) {
      ++cgt;
      continue;
    }
    const uint32_t k = key(i);
    cgt += k > T;
    ceq += k == T;
  }
  const int packed = sycl::exclusive_scan_over_group(grp, (ceq << 16) | cgt, sycl::plus<int>());
  const int eq_before = packed >> 16, gt_before = packed & 0xFFFF;
  int o = gt_before + (eq_before < need ? eq_before : need);
  {
    int e = eq_before;
    for (int i = i0; i < i1; ++i) {
      if (!valid(i)) continue;
      bool take = all;
      if (!all) {
        const uint32_t k = key(i);
        take = k > T || (k == T && e++ < need);
      }
      if (take) out[o++] = id(i);
    }
  }
  if (li == 0) *out_n = all ? nv : K;
}

// ---- topk_f: topk_l with fewer group-wide steps (A1b), the same result. (1) No valid count: every key is valid.
// (2) One 64-bit OR reduction gives the OR and the AND of the keys. The highest bit where they differ is the highest bit
// where kmax and kmin differ, and every key has the same bits above it, so the start prefix is the same. The caller
// forms the item's part v (its keys i = li, li + L, ...) while it fills the SLM keys. (3) One barrier per radix pass:
// every sub-group finds the digit itself (no shared digit), with three histogram buffers H3 (3 x 256; pass p clears the
// buffer of pass p + 2, which the scans of pass p - 1 read before this pass's barrier).
template <int L, bool AGG, class Key, class Id>
void topk_f(sycl::nd_item<1> it, uint32_t *H3, int N, uint64_t v, Key key, Id id, int K, int32_t *out, int32_t *out_n, int reps = 1) {
  const auto grp = it.get_group();
  const auto sg = it.get_sub_group();
  const int li = static_cast<int>(it.get_local_id(0));
  const bool all = N <= K;
  uint32_t T = 0;
  int need = 0;
  if (!all) {
    v = sycl::reduce_over_group(grp, v, sycl::bit_or<uint64_t>());
    const uint32_t kor = static_cast<uint32_t>(v >> 32), kand = ~static_cast<uint32_t>(v);
    const uint32_t diff = kor ^ kand;
    need = K;
    for (int i = li; i < 512; i += L) H3[i] = 0;
    sycl::group_barrier(grp);  // the SLM keys and the cleared buffers 0 and 1
    if (diff == 0) {
      T = kor;
    } else {
      const int left0 = 32 - sycl::clz(diff);
      const uint32_t prefix0 = left0 == 32 ? 0u : (kor >> left0) << left0;
      int left = left0;
      uint32_t prefix = prefix0;
      const int SG = static_cast<int>(sg.get_local_linear_range()), ln = static_cast<int>(sg.get_local_linear_id());
      bool stop = false;
      for (int rep = 0; rep < reps; ++rep) {
      if (rep > 0) {  // timing only (XEN_CSA_SEL_REP > 1): the same passes again from a clean start, the same result
        sycl::group_barrier(grp);
        for (int i = li; i < 768; i += L) H3[i] = 0;
        sycl::group_barrier(grp);
        left = left0, prefix = prefix0, need = K, stop = false;
      }
      for (int p = 0; left > 0; ++p) {
        const int wdt = left < 8 ? left : 8, shift = left - wdt;
        const uint32_t dmask = (1u << wdt) - 1u;
        const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
        uint32_t *H = H3 + (p % 3) * 256;
        using slm_add = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
        if constexpr (AGG) {
          // The keys share their top bits, so in the first pass most keys hit one or two bins, and the SLM adds to one
          // bin wait for each other. Each sub-group first adds up its lanes of the same digit (two rounds: the largest
          // remaining digit, one add by lane 0), and the lanes still left add 1 each. The same histogram.
          for (int b0 = 0; b0 < N; b0 += L) {
            const int i = b0 + li;
            int d = -1;
            if (i < N) {
              const uint32_t k = key(i);
              if ((k & himask) == prefix) d = static_cast<int>((k >> shift) & dmask);
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
              const int ld = sycl::reduce_over_group(sg, d, sycl::maximum<int>());
              if (ld < 0) break;
              const bool mine = d == ld;
              const int c = sycl::reduce_over_group(sg, mine ? 1 : 0, sycl::plus<int>());
              if (ln == 0) slm_add(H[ld]).fetch_add(static_cast<uint32_t>(c));
              if (mine) d = -1;
            }
            if (d >= 0) slm_add(H[d]).fetch_add(1u);
          }
        } else {
          for (int i = li; i < N; i += L) {
            const uint32_t k = key(i);
            if ((k & himask) == prefix) slm_add(H[(k >> shift) & dmask]).fetch_add(1u);
          }
        }
        sycl::group_barrier(grp);
        // the digit: the bins from the top, SG at a time, to the bin where the count reaches need (one lane, h > 0)
        const int nbin = static_cast<int>(dmask) + 1;
        int base = 0, dsel = 0, csel = 0, esel = 0;
        for (int j0 = 0; j0 < nbin; j0 += SG) {
          const int dg = static_cast<int>(dmask) - (j0 + ln);
          const int h = dg >= 0 ? static_cast<int>(H[dg]) : 0;
          const int cum = base + sycl::inclusive_scan_over_group(sg, h, sycl::plus<int>());
          const int hl = sycl::reduce_over_group(sg, cum >= need && cum - h < need ? ln : SG, sycl::minimum<int>());
          if (hl < SG) {
            dsel = sycl::select_from_group(sg, dg, hl);
            csel = sycl::select_from_group(sg, cum - h, hl);
            esel = sycl::select_from_group(sg, cum == need ? 1 : 0, hl);
            break;
          }
          base = sycl::select_from_group(sg, cum, SG - 1);
        }
        uint32_t *Hc = H3 + ((p + 2) % 3) * 256;
        for (int i = li; i < 256; i += L) Hc[i] = 0;
        need -= csel;
        prefix |= static_cast<uint32_t>(dsel) << shift;
        left = shift;
        stop = esel != 0;
        if (stop) break;
      }
      }
      if (stop && left > 0) {
        T = prefix - 1u;  // prefix > 0: a zero floor would take every key, more than K
        need = 0;
      } else {
        T = prefix;
      }
    }
  }
  // ordered compaction as in topk_l
  const int per = (N + L - 1) / L, i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
  int ceq = 0, cgt = 0;
  for (int i = i0; i < i1; ++i) {
    if (all) {
      ++cgt;
      continue;
    }
    const uint32_t k = key(i);
    cgt += k > T;
    ceq += k == T;
  }
  const int packed = sycl::exclusive_scan_over_group(grp, (ceq << 16) | cgt, sycl::plus<int>());
  const int eq_before = packed >> 16, gt_before = packed & 0xFFFF;
  int o = gt_before + (eq_before < need ? eq_before : need);
  {
    int e = eq_before;
    for (int i = i0; i < i1; ++i) {
      bool take = all;
      if (!all) {
        const uint32_t k = key(i);
        take = k > T || (k == T && e++ < need);
      }
      if (take) out[o++] = id(i);
    }
  }
  if (li == 0) *out_n = all ? N : K;
}

inline uint64_t orand_part(uint32_t k) { return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(~k); }

// ---- select: one work-group of 1024 items per (row, job). Job rows: the top 512 of the row's scored rows (every one
// when there are 512 or fewer), mapped to row ids. Job blocks (candidate source): the top cand_blocks blocks by their
// best key, the newest block pinned above all. Both: exact, ties to the lowest index, ascending (topk_wg).
template <int L, int FAST>
class CsaSelectK;
template <int L, int FAST>
sycl::event select_l(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, bool do_rows, bool do_blocks, const CsaSel &out,
                   const CsaSel *cand, const SegW &sw, const CsaIndexScratch &sc) {
  const uint32_t *keys0 = sc.score;
  const int32_t *rec = sw.rec;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  int32_t *ids = out.ids, *nids = out.n, *blk = out.blocks, *nblk = out.nblocks;
  const int rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, stride = sc.score_stride, KB = s.cand_blocks, cbs = KB;
  const int jobs = (do_rows ? 1 : 0) + (do_blocks ? 1 : 0);
  // A1b: the job's keys (rows: the score keys; blocks: the block maxima) go to SLM once when they fit, so that the radix
  // passes read SLM (and a block key is not formed again from 8 keys in every pass). The same keys: the same selection.
  // XEN_CSA_SEL_SLM=0: off.
  static const int slm_keys_host = [&] {
    if (env_int("XEN_CSA_SEL_SLM", 1) == 0) return 0;
    const size_t lm = q.get_device().get_info<sycl::info::device::local_mem_size>();
    const long cap = (static_cast<long>(lm) - 8192) / 4;
    return static_cast<int>(std::max(0L, std::min(16384L, cap)));
  }();
  const int slm_keys = slm_keys_host;  // a copy the kernel captures
  static const int sel_reps_host = std::max(1, env_int("XEN_CSA_SEL_REP", 1));  // timing only: radix passes run N times
  const int sel_reps = sel_reps_host;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(768), h);  // topk_l: 2 x 256, topk_f: 3 x 256
    sycl::local_accessor<int32_t, 1> sh(sycl::range<1>(8), h);
    sycl::local_accessor<uint32_t, 1> sk(sycl::range<1>(std::max(1, slm_keys)), h);
    h.parallel_for<CsaSelectK<L, FAST>>(sycl::nd_range<1>(static_cast<size_t>(rows) * jobs * L, L),
                               [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), r = g / jobs, job = g % jobs, li = static_cast<int>(it.get_local_id(0));
      const bool rows_job = do_rows && job == 0;
      const SegRow srw = seg_row(rec, rstride, seg_rows, r);
      const int nv = (srw.pos + 1) / R;
      const uint32_t *keys = keys0 + static_cast<size_t>(r) * stride;
      topk::SelSlm m{&hist[0], &sh[0]};
      if (rows_job) {
        const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
        int cnt = nv;
        if (bl) {
          const int nb = cnb[r];
          cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
        }
        const bool big = cnt > kCsaTopK, in_slm = big && cnt <= slm_keys;  // the same for the whole work-group
        auto rkey = [&](int i) { return in_slm ? static_cast<uint32_t>(sk[i]) : big ? keys[i] : 0u; };
        auto rid = [&](int i) { return bl ? bl[i / kBS] * kBS + i % kBS : i; };
        if constexpr (FAST != 0) {
          uint64_t v = 0;
          if (big)
            for (int i = li; i < cnt; i += L) {
              const uint32_t k = keys[i];
              if (in_slm) sk[i] = k;
              v |= orand_part(k);
            }
          topk_f<L, FAST == 2>(it, &hist[0], cnt, v, rkey, rid, kCsaTopK, ids + static_cast<size_t>(r) * kCsaTopK, nids + r, sel_reps);
        } else {
          if (in_slm) {
            for (int i = li; i < cnt; i += L) sk[i] = keys[i];
            sycl::group_barrier(it.get_group());
          }
          topk_l<L>(it, m, cnt, [](int) { return true; }, rkey, rid, kCsaTopK, ids + static_cast<size_t>(r) * kCsaTopK, nids + r);
        }
      } else {
        const int nb = (nv + kBS - 1) / kBS;
        const bool big = nb > KB;
        auto bkey = [&](int b) {
          if (!big) return 0u;
          if (b == nb - 1) return 0xFFFFFFFFu;  // the newest block: llama.cpp adds 1e30 to its score
          uint32_t k = keys[b * kBS];
#pragma unroll
          for (int j = 1; j < kBS; ++j) k = sycl::max(k, keys[b * kBS + j]);  // full blocks: only the newest is short
          return k;
        };
        const bool in_slm = big && nb <= slm_keys;
        auto skey = [&](int b) { return in_slm ? static_cast<uint32_t>(sk[b]) : bkey(b); };
        if constexpr (FAST != 0) {
          uint64_t v = 0;
          if (big)
            for (int b = li; b < nb; b += L) {
              const uint32_t k = bkey(b);
              if (in_slm) sk[b] = k;
              v |= orand_part(k);
            }
          topk_f<L, FAST == 2>(it, &hist[0], nb, v, skey, [](int b) { return b; }, KB, blk + static_cast<size_t>(r) * cbs, nblk + r, sel_reps);
        } else {
          if (in_slm) {
            for (int b = li; b < nb; b += L) sk[b] = bkey(b);
            sycl::group_barrier(it.get_group());
          }
          topk_l<L>(it, m, nb, [](int) { return true; }, skey, [](int b) { return b; }, KB, blk + static_cast<size_t>(r) * cbs, nblk + r);
        }
      }
    });
  });
}

// XEN_CSA_SEL_ITEMS = 256, 512 or 1024 (default 1024): the select work-group size (the same selection). At 1024,
// XEN_CSA_SEL_FAST: 2 (default) = topk_f with sub-group aggregated histogram adds, 1 = topk_f, 0 = topk_l (the same
// selection in all three).
sycl::event select(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, bool do_rows, bool do_blocks, const CsaSel &out,
                   const CsaSel *cand, const SegW &sw, const CsaIndexScratch &sc) {
  static const int items = env_int("XEN_CSA_SEL_ITEMS", 1024);
  static const int fast = env_int("XEN_CSA_SEL_FAST", 2);
  if (items <= 256) return select_l<256, 0>(q, s, ro, rows, do_rows, do_blocks, out, cand, sw, sc);
  if (items <= 512) return select_l<512, 0>(q, s, ro, rows, do_rows, do_blocks, out, cand, sw, sc);
  if (fast >= 2) return select_l<1024, 2>(q, s, ro, rows, do_rows, do_blocks, out, cand, sw, sc);
  if (fast == 1) return select_l<1024, 1>(q, s, ro, rows, do_rows, do_blocks, out, cand, sw, sc);
  return select_l<1024, 0>(q, s, ro, rows, do_rows, do_blocks, out, cand, sw, sc);
}

void check(const CsaShape &s, int layer, int rows, const Role &ro, const CsaIndexWeights &w, const CsaKv *kv, const CsaSel *sel,
           const CsaStep &step, const CsaIndexScratch &sc) {
  const std::string n = "csa_index: layer " + std::to_string(layer) + ": ";
  if (rows < 1 || rows > kStepRows32) throw std::invalid_argument(n + "rows 1..32");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows != 0 && step.stride < kSegRec) || !step.pos || step.pos_bound < rows)
    throw std::invalid_argument(n + "bad step (segments need records, pos_bound >= rows)");
  if (s.top_k != kCsaTopK || s.cand_block != kBS || s.cand_blocks < 1 || s.cand_blocks > kCsaMaxCandBlocks ||
      s.cand_blocks * kBS < s.top_k + kBS - 1)
    throw std::invalid_argument(n + "the kernels need top_k 512, blocks of 8, cand_blocks <= 2048 with cand_blocks x 8 >= 519");
  if (w.x.n != csa_index_x_rows(s, layer) || !w.x.valid() || !w.rope || w.rope_positions < step.pos_bound || !sc.yx)
    throw std::invalid_argument(n + "x weights, rope table or yx do not match the role");
  const CsaLayer &L = s.layers[layer];
  const CsaKv &k = kv[L.kv_src];
  if (!k.lat || !k.ik || !k.pages || k.max_rows % kCsaPage || step.pos_bound / ro.ratio > k.max_rows || (ro.kv && ro.ratio == 2 && !k.open))
    throw std::invalid_argument(n + "kv cache missing or smaller than pos_bound / ratio");
  if (ro.kv && (!w.ik || !w.c_norm || !w.ik_norm)) throw std::invalid_argument(n + "compressor weights missing");
  if (ro.idx) {
    const CsaSel &o = sel[layer];
    if (w.iqb.n != kIH * kID || w.iqb.k != s.q_rank || !w.iqb.valid() || !sc.yiq || !sc.score || !sc.cnt || sc.score_stride < k.max_rows)
      throw std::invalid_argument(n + "iqb weights or score scratch do not match");
    if (!o.ids || !o.n || (ro.cand_src && (!o.blocks || !o.nblocks)))
      throw std::invalid_argument(n + "selection buffers missing");
    if (ro.cand_use && (!sel[s.cand_src].blocks || !sel[s.cand_src].nblocks))
      throw std::invalid_argument(n + "the candidate source's blocks are missing");
    if (ro.cand_src && (step.pos_bound / ro.ratio + kBS - 1) / kBS >= 32768)
      throw std::invalid_argument(n + "more than 32,767 candidate blocks");
  }
}

}  // namespace

int csa_index_x_rows(const CsaShape &s, int layer) {
  const Role ro = role_of(s, layer);
  return (ro.kv ? kL * ro.ratio : 0) + (ro.idx ? kIH : 0);
}

int csa_score_stride(int max_rows) { return (max_rows + 63) / 64 * 64; }

CsaIndexEvents csa_index(sycl::queue &q, const CsaShape &s, int layer, int rows, const csa_bf16 *x, const csa_bf16 *qr,
                         const CsaIndexWeights &w, CsaKv *kv, CsaSel *sel, const CsaStep &step, const CsaIndexScratch &sc) {
  if (layer < 0 || layer >= static_cast<int>(s.layers.size())) throw std::invalid_argument("csa_index: layer out of range");
  const Role ro = role_of(s, layer);
  CsaIndexEvents e;
  if (!ro.kv && !ro.idx) return e;
  check(s, layer, rows, ro, w, kv, sel, step, sc);
  const SegW sw{step.pos, step.stride, step.seg_rows};
  const CsaKv &k = kv[s.layers[layer].kv_src];
  // a row scores only when it can see more than 512 rows; below that bound its selection is every visible row
  const int nv_bound = step.pos_bound / ro.ratio;
  const bool scored = ro.idx && nv_bound > kCsaTopK;
  if (ro.kv || scored) e.x = dense_gemm(q, rows, x, w.x, sc.yx);
  if (ro.kv) e.store = store(q, s, ro, rows, w, k, sw, sc);
  if (!ro.idx) return e;
  const CsaSel *cand = ro.cand_use ? &sel[s.cand_src] : nullptr;
  const int bound = ro.cand_use ? std::min(nv_bound, s.cand_blocks * kBS) : nv_bound;
  if (scored) {
    e.iqb = dense_gemm(q, rows, qr, w.iqb, sc.yiq);
    e.score = score_any(q, s, ro, rows, w, k, cand, sw, bound, sc);
  }
  const bool chunked = bound > kDirectMax;  // only full scoring reaches it (candidates <= 2048 x 8)
  if (!chunked || ro.cand_src) e.select = select(q, s, ro, rows, !chunked, ro.cand_src, sel[layer], cand, sw, sc);
  if (chunked) {
    QsaScratch qs;
    qs.cand_key = sc.cand_key;
    qs.cand_id = sc.cand_id;
    qs.cand_n = sc.cand_n;
    qs.sel = sel[layer].ids;
    qs.sel_n = sel[layer].n;
    e.chunked = qsa_select(q, rows, sc.score, sc.score_stride, sc.cnt, bound, qs);
  }
  return e;
}

}  // namespace xenithium::kernels
