// Xenithium · the decode MoE's routed experts over GGUF IQ card blobs (MoeShape::iq, spec 6): gate_up and down.
// Decoders after llama.cpp's ESIMD MoE GEMV v2 (session 17afe2f6, ggml-sycl/moe-gemv-v2.cpp): one work-item computes R
// weight rows over NB super-blocks of k, decodes in registers and uses dp4a on int8 activations (the Q8 rule of
// llama.cpp's quantize_q8_1: one scale per 32 values). Grid types put the signs on the weight bytes with
// (g ^ m) + (m & 1): grid values are never 0, so no carry crosses a byte.
// Each work-item quantises the activations of its own k range (x for gate_up, h for down) for every row it computes,
// so no extra launch runs. A slot's rows (its route mask) run in passes of MR rows: every pass decodes the weights
// again and reuses them for MR rows.
// gate_up work-group = one tile of R h columns of one slot: S work-items along k for the gate rows, S for the up rows;
// item 0 sums the parts through SLM and stores h. down work-group = G row groups of R output rows x S items along k.
#include "moe/moe_iq_launch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "moe/moe_iq_dec.hpp"

namespace xenithium::kernels {

IqConfig iq_config_from_env(const char *name, IqConfig def) {
  const char *e = std::getenv(name);
  if (!e || !*e) return def;
  IqConfig c = def;
  std::sscanf(e, "%d,%d,%d,%d,%d", &c.lookup, &c.signs, &c.rows, &c.nb, &c.groups);
  return c;
}

namespace {

using namespace iqk;
namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kIqSMax = 16;  // gate_up: work-items along k of gate or up, at most (SLM sizing)
constexpr int kIqDnItems = 32;  // down: work-items of a work-group (groups x k items), at most (SLM sizing)

// acc [MR][R][8] (per 32-group partial sums) += block b of weight row r against the pass's MR activation rows.
template <typename DEC, int NB, int R, int MR>
inline void iq_dot(const simd<int32_t, 64> &w, const simd<float, DEC::NS> &sc, simd<int32_t, MR * NB * 64> &aq, simd<float, MR * NB * 8> &ad, int r,
                   int b, simd<float, MR * R * 8> &acc) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const simd<int32_t, 64> a = aq.template select<64, 1>((m * NB + b) * 64);
    simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), w, a);
    simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
    simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
    simd<float, 8> dy = ad.template select<8, 1>((m * NB + b) * 8);
    if constexpr (DEC::NS == 16) {
      simd<float, 16> t = simd<float, 16>(p4) * sc * dy.template replicate_vs_w_hs<8, 1, 2, 0>(0);
      acc.template select<8, 1>((m * R + r) * 8) += t.template select<8, 2>(0) + t.template select<8, 2>(1);
    } else {
      const simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
      acc.template select<8, 1>((m * R + r) * 8) += simd<float, 8>(p8) * sc * dy;
    }
  }
}

// The next MR rows of a slot's mask (ascending); entries past the last row repeat it (computed, not stored).
template <int MR>
inline void iq_next_rows(uint32_t &mm, int (&row)[MR]) SYCL_ESIMD_FUNCTION {
  int last = 0;
#pragma unroll
  for (int i = 0; i < MR; ++i) {
    last = mm ? __builtin_ctz(mm) : last;
    row[i] = last;
    mm &= mm - 1u;  // 0 stays 0
  }
}

// R weight rows x NB blocks (row stride rb) against MR activation rows -> sums [MR][R].
template <typename DEC, int LK, int SG, int NB, int R, int MR>
inline simd<float, MR * R> iq_rows(simd<uint32_t, NB * DEC::BX / 4> (&raw)[R], IqCtx &c, simd<int32_t, MR * NB * 64> &aq, simd<float, MR * NB * 8> &ad)
    SYCL_ESIMD_FUNCTION {
  simd<float, MR * R * 8> acc(0.f);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    auto x8 = raw[r].template bit_cast_view<uint8_t>();
    auto x16 = raw[r].template bit_cast_view<uint16_t>();
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      simd<int32_t, 64> w;
      simd<float, DEC::NS> sc;
      DEC::template weights<LK, SG>(x8, x16, b * DEC::BX, c, w, sc);
      iq_dot<DEC, NB, R, MR>(w, sc, aq, ad, r, b, acc);
    }
  }
  return half_sum<MR * R, 2>(half_sum<MR * R, 4>(half_sum<MR * R, 8>(acc)));
}

template <int N>
inline simd<float, N> iq_sigmoid(simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(simd<float, N>(1.f) + esimd::exp(-x));
}

// ---- gate_up ---------------------------------------------------------------------------------------------------------
// Two row sources. Decode (LIST false): work-group row 0 = slot u of the route record, rows = its mask, h at
// (u kM + row) HW, down's out = fp32 partial at (u kM + row) H. List (LIST true, moe_rows): work-group row 0 = segment
// u of moe_rows' expert list (expert, first list position, <= 16 rows), x row = rowmap[position], h at position x HW
// (HW = inter_local), down's out = bf16 y at position x H.
struct IqGuArgs {
  const MoeRoute *rt;
  const uint8_t *const *blobs;  // list: the layer's blob table
  const int32_t *seg, *seg_n, *rowmap;  // list
  const bf16 *x;
  bf16 *h;
  int H, HW, kM, S;
  uint32_t row_bytes, gate_off, up_off;
  float clamp;
};

// The work-group's rows: blob, row count and (decode) the mask. False = no work.
template <bool LIST>
inline bool iq_wg_rows(const MoeRoute *rt, const uint8_t *const *blobs, const int32_t *seg, const int32_t *seg_n, int u, const uint8_t *&blob,
                       uint32_t &mm, int &first, int &n) SYCL_ESIMD_FUNCTION {
  if constexpr (LIST) {
    if (u >= seg_n[0]) return false;
    const simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(u) * 4);
    blob = blobs[sp[0]], first = sp[1], n = sp[2], mm = 0;
  } else {
    if (u >= rt->count) return false;
    blob = rt->blob[u], mm = rt->mask[u], first = 0, n = __builtin_popcount(mm);
  }
  return blob != nullptr && n > 0;  // null = a host-pool expert (decode) or the other pass of a split call (list)
}
// The pass's MR rows: idx = the h / out row index (decode: the row; list: the list position), xr = the x row.
// Entries past the last row repeat it (computed, not stored).
template <bool LIST, int MR>
inline void iq_pass_rows(const int32_t *rowmap, uint32_t &mm, int first, int n, int p0, int (&idx)[MR], int (&xr)[MR]) SYCL_ESIMD_FUNCTION {
  if constexpr (LIST) {
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      idx[m] = first + (p0 + m < n ? p0 + m : n - 1);
      xr[m] = rowmap ? rowmap[idx[m]] : idx[m];
    }
  } else {
    iq_next_rows<MR>(mm, idx);
#pragma unroll
    for (int m = 0; m < MR; ++m) xr[m] = idx[m];
  }
}

template <int T, int LK, int SG, int NB, int R, int MR, bool LIST>
class IqGateUpK;

template <typename DEC, int LK, int SG, int NB, int R, int MR, bool LIST = false>
sycl::event iq_gate_up(sycl::queue &q, const IqGuArgs a, int nl, int tiles) {
  constexpr int kTab = LK == 3 ? DEC::kTableBytes : 0;
  constexpr int kRed = 2 * kIqSMax * MR * R * static_cast<int>(sizeof(float));
  constexpr int NW = NB * DEC::BX / 4;
  static_assert(NB * DEC::BX % 4 == 0, "a work-item's row segment must be whole dwords");
  const int items = 2 * a.S;
  return q.parallel_for<IqGateUpK<static_cast<int>(DEC::kType), LK, SG, NB, R, MR, LIST>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int u = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        const uint8_t *blob = nullptr;
        uint32_t mm = 0;
        int first = 0, n = 0;
        if (!iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, blob, mm, first, n)) return;  // uniform per work-group
        if constexpr (LK == 3) iq_slm_table<DEC>(lid, items);
        const int g = lid >= a.S ? 1 : 0, s = lid - g * a.S;
        const uint8_t *wp = blob + (g ? a.up_off : a.gate_off) + static_cast<size_t>(j) * R * a.row_bytes + s * (NB * DEC::BX);
        simd<uint32_t, NW> raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + static_cast<size_t>(r) * a.row_bytes));
        IqCtx c = iq_ctx<DEC::kIL>();
        const size_t hbase = LIST ? 0 : static_cast<size_t>(u) * a.kM;
        for (int p0 = 0; p0 < n; p0 += MR) {
          int idx[MR], xr[MR];
          iq_pass_rows<LIST, MR>(a.rowmap, mm, first, n, p0, idx, xr);
          simd<int32_t, MR * NB * 64> aq;
          simd<float, MR * NB * 8> ad;
#pragma unroll
          for (int m = 0; m < MR; ++m) {
            simd<int32_t, NB * 64> qm;
            simd<float, NB * 8> dm;
            iq_quant<NB, DEC::kIL>(a.x + static_cast<size_t>(xr[m]) * a.H + s * NB * kQK, qm, dm);
            aq.template select<NB * 64, 1>(m * NB * 64) = qm;
            ad.template select<NB * 8, 1>(m * NB * 8) = dm;
          }
          const simd<float, MR * R> sums = iq_rows<DEC, LK, SG, NB, R, MR>(raw, c, aq, ad);
          esimd::slm_block_store<float, MR * R>(kTab + lid * MR * R * 4, sums);
          esimd::barrier();
          if (lid == 0) {
            simd<float, MR * R> gs(0.f), us(0.f);
            for (int p = 0; p < a.S; ++p) {
              gs += esimd::slm_block_load<float, MR * R>(kTab + p * MR * R * 4);
              us += esimd::slm_block_load<float, MR * R>(kTab + (a.S + p) * MR * R * 4);
            }
            simd<float, MR * R> gb = simd<bf16, MR * R>(gs), ub = simd<bf16, MR * R>(us);
            if (a.clamp > 0.f) {
              gb = esimd::min<float>(gb, simd<float, MR * R>(a.clamp));
              ub = esimd::max<float>(esimd::min<float>(ub, simd<float, MR * R>(a.clamp)), simd<float, MR * R>(-a.clamp));
            }
            simd<bf16, MR * R> hv = gb * iq_sigmoid<MR * R>(gb) * ub;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
              if (p0 + m >= n) break;
              bf16 *hp = a.h + (hbase + idx[m]) * a.HW + j * R;
              simd<bf16, R> hr = hv.template select<R, 1>(m * R);
              esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(hp), hr.template bit_cast_view<uint32_t>().read());
            }
          }
          esimd::barrier();  // the SLM sums are free again
        }
      });
}

// ---- down ------------------------------------------------------------------------------------------------------------
struct IqDnArgs {
  const MoeRoute *rt;
  const uint8_t *const *blobs;
  const int32_t *seg, *seg_n;
  const bf16 *h;
  float *partial;  // decode
  bf16 *y;  // list
  int H, HW, kM, S, G;
  uint32_t row_bytes, down_off;
};

template <int T, int LK, int SG, int NB, int R, int MR, bool LIST>
class IqDownK;

template <typename DEC, int LK, int SG, int NB, int R, int MR, bool LIST = false>
sycl::event iq_down(sycl::queue &q, const IqDnArgs a, int nl) {
  constexpr int kTab = LK == 3 ? DEC::kTableBytes : 0;
  constexpr int kRed = kIqDnItems * MR * R * static_cast<int>(sizeof(float));
  constexpr int NW = NB * DEC::BX / 4;
  static_assert(NB * DEC::BX % 4 == 0, "a work-item's row segment must be whole dwords");
  const int items = a.G * a.S, tiles = a.H / (R * a.G);
  return q.parallel_for<IqDownK<static_cast<int>(DEC::kType), LK, SG, NB, R, MR, LIST>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int u = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        const uint8_t *blob = nullptr;
        uint32_t mm = 0;
        int first = 0, n = 0;
        if (!iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, blob, mm, first, n)) return;
        if constexpr (LK == 3) iq_slm_table<DEC>(lid, items);
        const int g = lid / a.S, s = lid - g * a.S;
        const int n0 = (j * a.G + g) * R;
        const uint8_t *wp = blob + a.down_off + static_cast<size_t>(n0) * a.row_bytes + s * (NB * DEC::BX);
        simd<uint32_t, NW> raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + static_cast<size_t>(r) * a.row_bytes));
        IqCtx c = iq_ctx<DEC::kIL>();
        const size_t hbase = LIST ? 0 : static_cast<size_t>(u) * a.kM;
        const bf16 *hs = a.h + s * NB * kQK;
        for (int p0 = 0; p0 < n; p0 += MR) {
          int idx[MR], xr[MR];
          iq_pass_rows<LIST, MR>(nullptr, mm, first, n, p0, idx, xr);  // (xr unused: no row map read)
          simd<int32_t, MR * NB * 64> aq;
          simd<float, MR * NB * 8> ad;
#pragma unroll
          for (int m = 0; m < MR; ++m) {
            simd<int32_t, NB * 64> qm;
            simd<float, NB * 8> dm;
            iq_quant<NB, DEC::kIL>(hs + (hbase + idx[m]) * a.HW, qm, dm);
            aq.template select<NB * 64, 1>(m * NB * 64) = qm;
            ad.template select<NB * 8, 1>(m * NB * 8) = dm;
          }
          simd<float, MR * R> sums = iq_rows<DEC, LK, SG, NB, R, MR>(raw, c, aq, ad);
          if (a.S > 1) {
            esimd::slm_block_store<float, MR * R>(kTab + lid * MR * R * 4, sums);
            esimd::barrier();
            if (s == 0) {
              for (int p = 1; p < a.S; ++p) sums += esimd::slm_block_load<float, MR * R>(kTab + (lid + p) * MR * R * 4);
            }
          }
          if (s == 0) {
#pragma unroll
            for (int m = 0; m < MR; ++m) {
              if (p0 + m >= n) break;
              const simd<float, R> v = sums.template select<R, 1>(m * R);
              if constexpr (LIST) {
                simd<bf16, R> yb = v;
                esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(a.y + static_cast<size_t>(idx[m]) * a.H + n0),
                                                    yb.template bit_cast_view<uint32_t>().read());
              } else {
                esimd::block_store<float, R>(a.partial + (hbase + idx[m]) * a.H + n0, v);
              }
            }
          }
          if (a.S > 1) esimd::barrier();
        }
      });
}

// ---- dispatch --------------------------------------------------------------------------------------------------------
void iq_check(const MoeShape &s, const MoeWeights &w, int kM) {
  const IqBlobLayout &l = w.iq;
  if (!s.iq || !s.tp || s.rot || s.a8 || s.down_bf16 || kM > kStepRows32 || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards ||
      s.hidden % 512 || s.hidden / 512 > kIqSMax || l.inter_c() % 512)
    throw std::invalid_argument("moe_iq: needs MoeShape iq + tp (no rot / a8 / down_bf16), steps of up to 32 rows, MoeWeights::iq of this shape, hidden and inter / cards multiples of 512");
}

template <typename DEC, int NB, int R, int MR>
sycl::event gu_by_variant(sycl::queue &q, const IqGuArgs &a, int nl, int tiles, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecIq2xxs>) {  // the common layers' gate_up: every lookup and sign variant for the sweep
    if (c.lookup == 2 && c.signs == 1) return iq_gate_up<DEC, 2, 1, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 2 && c.signs == 2) return iq_gate_up<DEC, 2, 2, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 3 && c.signs == 1) return iq_gate_up<DEC, 3, 1, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 3 && c.signs == 2) return iq_gate_up<DEC, 3, 2, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 1 && c.signs == 2) return iq_gate_up<DEC, 1, 2, NB, R, MR>(q, a, nl, tiles);
  }
  return iq_gate_up<DEC, 1, 1, NB, R, MR>(q, a, nl, tiles);
}
template <typename DEC, int NB, int R, int MR>
sycl::event dn_by_variant(sycl::queue &q, const IqDnArgs &a, int nl, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecIq3xxs>) {
    if (c.lookup == 3 && c.signs == 1) return iq_down<DEC, 3, 1, NB, R, MR>(q, a, nl);
    if (c.lookup == 3 && c.signs == 2) return iq_down<DEC, 3, 2, NB, R, MR>(q, a, nl);
    if (c.lookup == 1 && c.signs == 2) return iq_down<DEC, 1, 2, NB, R, MR>(q, a, nl);
  }
  return iq_down<DEC, 1, 1, NB, R, MR>(q, a, nl);
}

template <typename DEC>
sycl::event gu_by_type(sycl::queue &q, const IqGuArgs &a, int nl, int inter_c, int rows, IqConfig c) {
  if (c.rows == 16) {  // the default lookup and signs only
    if (rows == 1) return iq_gate_up<DEC, 1, 1, 2, 16, 1>(q, a, nl, inter_c / 16);
    return iq_gate_up<DEC, 1, 1, 2, 16, 4>(q, a, nl, inter_c / 16);
  }
  if (rows == 1) return gu_by_variant<DEC, 2, 8, 1>(q, a, nl, inter_c / 8, c);
  return gu_by_variant<DEC, 2, 8, 4>(q, a, nl, inter_c / 8, c);
}
template <typename DEC>
sycl::event dn_by_type(sycl::queue &q, IqDnArgs a, int nl, int inter_c, int rows, IqConfig c) {
  if (c.nb == 4 && rows == 1 && inter_c % (4 * kQK) == 0) {  // 1-row steps only (4 rows x 4 blocks spill)
    a.S = inter_c / (4 * kQK);
    return dn_by_variant<DEC, 4, 8, 1>(q, a, nl, c);
  }
  a.S = inter_c / (2 * kQK);
  if (rows == 1) return dn_by_variant<DEC, 2, 8, 1>(q, a, nl, c);
  return dn_by_variant<DEC, 2, 8, 4>(q, a, nl, c);
}

// moe_rows (list rows): <= 16 rows per segment, passes of 4 rows, the default lookup and signs.
template <typename DEC>
sycl::event gu_list(sycl::queue &q, const IqGuArgs &a, int segs, int inter_c) {
  return iq_gate_up<DEC, 1, 1, 2, 8, 4, true>(q, a, segs, inter_c / 8);
}
template <typename DEC>
sycl::event dn_list(sycl::queue &q, IqDnArgs a, int segs, int inter_c) {
  a.S = inter_c / (2 * kQK);
  return iq_down<DEC, 1, 1, 2, 8, 4, true>(q, a, segs);
}

// XEN_IQ_ROWS=dp4a: moe_rows takes the decode kernels' list form (tests and timing compare the two paths).
bool iq_rows_dp4a() {
  const char *e = std::getenv("XEN_IQ_ROWS");
  return e && std::string(e) == "dp4a";
}

void iq_rows_check(const MoeShape &s, const MoeWeights &w, const MoeRowsScratch &sc) {
  const IqBlobLayout &l = w.iq;
  if (!s.iq || !s.tp || s.rot || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards || s.hidden % 512 || s.hidden / 512 > kIqSMax ||
      l.inter_c() % 512 || 4 * (l.inter_c() / 512) > kIqDnItems || !w.blobs || !sc.seg || !sc.seg_n || !sc.row || !sc.h || !sc.y)
    throw std::invalid_argument("moe_iq_rows: needs MoeShape iq + tp (no rot), MoeWeights::iq of this shape and blobs, the segment list, h and y");
}

}  // namespace

sycl::event moe_iq_rows_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                int max_blks) {
  iq_rows_check(s, w, sc);
  if (!iq_rows_dp4a()) {
    const bool blocks = max_blks > 0 && sc.blk && sc.blk_n;
    return moe_iq_rows_gate_up_dpas(q, s, blocks ? max_blks : max_segs, x, w, sc, blocks);
  }
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.blobs = w.blobs, a.seg = sc.seg, a.seg_n = sc.seg_n, a.rowmap = sc.row, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = s.inter_local(), a.kM = 0, a.S = s.hidden / (2 * kQK);
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  switch (l.gu) {
    case IqType::iq2_xxs: return gu_list<DecIq2xxs>(q, a, max_segs, l.inter_c());
    case IqType::iq2_s: return gu_list<DecIq2s>(q, a, max_segs, l.inter_c());
    default: throw std::invalid_argument("moe_iq_rows_gate_up: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_s)");
  }
}

sycl::event moe_iq_rows_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc, int max_blks) {
  iq_rows_check(s, w, sc);
  if (!iq_rows_dp4a()) {
    const bool blocks = max_blks > 0 && sc.blk && sc.blk_n;
    return moe_iq_rows_down_dpas(q, s, blocks ? max_blks : max_segs, w, sc, blocks);
  }
  const IqBlobLayout &l = w.iq;
  IqDnArgs a{};
  a.blobs = w.blobs, a.seg = sc.seg, a.seg_n = sc.seg_n, a.h = sc.h, a.y = sc.y;
  a.H = s.hidden, a.HW = s.inter_local(), a.kM = 0, a.G = 4;
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  switch (l.dn) {
    case IqType::iq3_xxs: return dn_list<DecIq3xxs>(q, a, max_segs, l.inter_c());
    case IqType::iq4_xs: return dn_list<DecIq4xs>(q, a, max_segs, l.inter_c());
    default: throw std::invalid_argument("moe_iq_rows_down: down type " + std::to_string(static_cast<int>(l.dn)) + " has no kernel (iq3_xxs, iq4_xs)");
  }
}

sycl::event moe_iq_gate_up(sycl::queue &q, const MoeShape &s, int kM, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, int live,
                           IqConfig cfg) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.rt = sc.route, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.S = s.hidden / (2 * kQK);
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  const IqConfig c = iq_config_from_env("XEN_IQ_GU", cfg);
  switch (l.gu) {
    case IqType::iq2_xxs: return gu_by_type<DecIq2xxs>(q, a, nl, l.inter_c(), rows, c);
    case IqType::iq2_s: return gu_by_type<DecIq2s>(q, a, nl, l.inter_c(), rows, c);
    default: throw std::invalid_argument("moe_iq_gate_up: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_s)");
  }
}

sycl::event moe_iq_down(sycl::queue &q, const MoeShape &s, int kM, int rows, const MoeWeights &w, const MoeScratch &sc, int live, IqConfig cfg) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  const IqConfig c = iq_config_from_env("XEN_IQ_DN", cfg);
  IqDnArgs a{};
  a.rt = sc.route, a.h = sc.h, a.partial = sc.partial;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.G = c.groups > 0 ? c.groups : 4;
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  if (s.hidden % (8 * a.G) || a.G * (l.inter_c() / (2 * kQK)) > kIqDnItems)
    throw std::invalid_argument("moe_iq_down: hidden must be a multiple of 8 x groups, and groups x k items at most 32");
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  switch (l.dn) {
    case IqType::iq3_xxs: return dn_by_type<DecIq3xxs>(q, a, nl, l.inter_c(), rows, c);
    case IqType::iq4_xs: return dn_by_type<DecIq4xs>(q, a, nl, l.inter_c(), rows, c);
    default: throw std::invalid_argument("moe_iq_down: down type " + std::to_string(static_cast<int>(l.dn)) + " has no kernel (iq3_xxs, iq4_xs)");
  }
}

}  // namespace xenithium::kernels
