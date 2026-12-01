// Xenithium · DeepSeek-V4.1 CSA part A2 on the device: compressor, indexer, selection (see csa_index.hpp).
#include "xenithium/kernels/attention/csa_index.hpp"

#include <algorithm>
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

// ---- select: one work-group of 1024 items per (row, job). Job rows: the top 512 of the row's scored rows (every one
// when there are 512 or fewer), mapped to row ids. Job blocks (candidate source): the top cand_blocks blocks by their
// best key, the newest block pinned above all. Both: exact, ties to the lowest index, ascending (topk_wg).
class CsaSelectK;
sycl::event select(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, bool do_rows, bool do_blocks, const CsaSel &out,
                   const CsaSel *cand, const SegW &sw, const CsaIndexScratch &sc) {
  const uint32_t *keys0 = sc.score;
  const int32_t *rec = sw.rec;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  int32_t *ids = out.ids, *nids = out.n, *blk = out.blocks, *nblk = out.nblocks;
  const int rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, stride = sc.score_stride, KB = s.cand_blocks, cbs = KB;
  const int jobs = (do_rows ? 1 : 0) + (do_blocks ? 1 : 0);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(512), h);
    sycl::local_accessor<int32_t, 1> sh(sycl::range<1>(8), h);
    h.parallel_for<CsaSelectK>(sycl::nd_range<1>(static_cast<size_t>(rows) * jobs * topk::kSelItems, topk::kSelItems),
                               [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), r = g / jobs, job = g % jobs;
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
        const bool big = cnt > kCsaTopK;
        topk::topk_wg(
            it, m, cnt, [](int) { return true; }, [&](int i) { return big ? keys[i] : 0u; },
            [&](int i) { return bl ? bl[i / kBS] * kBS + i % kBS : i; }, kCsaTopK, ids + static_cast<size_t>(r) * kCsaTopK, nids + r);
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
        topk::topk_wg(
            it, m, nb, [](int) { return true; }, bkey, [](int b) { return b; }, KB, blk + static_cast<size_t>(r) * cbs,
            nblk + r);
      }
    });
  });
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
    e.score = score(q, s, ro, rows, w, k, cand, sw, bound, sc);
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
