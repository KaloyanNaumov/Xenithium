// Xenithium · KDA decode block (semantics: kda.hpp).
#include "xenithium/kernels/linear_attention/kda.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/gemm/pf_dense.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = kda_bf16;

constexpr int kD = kKdaDim;       // 128
constexpr int kVR = 4;            // value rows of S (and channels of q, k, v) per work-item
constexpr int kItems = kD / kVR;  // 32 work-items per head
// SLM (floats), two copies by row parity: q | k conv outputs (2 x 128), exp(g) (128), o (128).
constexpr int kQkF = 2 * kD, kEF = kD, kOF = kD, kRowF = kQkF + kEF + kOF;
constexpr int kSlm = 2 * kRowF * static_cast<int>(sizeof(float));

class KdaCoreK;

// XEN_KDA_SEG_GRID (default 1): a kda_decode of several segments launches one work-group per (segment, head) instead of
// one per head (4 sequences on a TP4 card: 64 work-groups instead of 16). A work-group loads its segment's slot state
// once, runs the segment's 1..3 rows in order and stores the state once, so a head's segments run side by side and no
// work-group stores and loads a state between two segments. The rows' expressions, their order and their SLM copies are
// the same, so every row keeps its bits. It needs what KdaSegs asks for: no two segments of a call on one state slot.
// 0: one work-group per head, the segments one after the other. That grid stays in any case for a call of one segment,
// kda_replay and kda_rows. KdaSegs::grid sets it for one call (the gate compares the two grids).
bool seg_grid_env() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_KDA_SEG_GRID");
    return !(e && e[0] == '0' && e[1] == 0);
  }();
  return on;
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
inline float rsqrt_ieee(float v) SYCL_ESIMD_FUNCTION {
  return esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(esimd::simd<float, 1>(v)))[0];
}
// 4 dot products of 128: rows r0..r3 of a bf16 [.][128] matrix with an fp32 vector.
inline esimd::simd<float, kVR> dot4(const bf16 *rows, const esimd::simd<float, kD> &v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kVR> r;
#pragma unroll
  for (int j = 0; j < kVR; ++j) {
    const esimd::simd<float, kD> m = esimd::block_load<bf16, kD>(rows + j * kD);
    r[j] = esimd::reduce<float>(m * v, std::plus<>());
  }
  return r;
}

// One work-group per head of this card; item i owns value rows [4i, 4i + 4) of S, channels [4i, 4i + 4) of the head's
// q, k and v (their conv taps and tail), key dims [4i, 4i + 4) of the decay and value dims [4i, 4i + 4) of the gate.
// Per row: conv and silu of the own channels; the own decay and gate dots (f_b, g_b rows); q, k and exp(g) through SLM
// (one barrier); l2 norms (every item, the same values), recurrence of the own S rows, o through SLM (a second barrier);
// gated norm, y. S and the conv tail stay in registers over the rows and are stored once after the last row.
// rows: any count (kda_decode up to 32, kda_rows a prompt chunk); proj [rows][qkv_n], lr [rows][lr_n] fp32 in, y [rows][width] out.
// sg (kda_decode's segments): a row that starts a segment stores the state of the segment before it and loads its own
// slot's copy; one segment on slot 0 (the default) loads once before row 0 and stores once after the last row, as before.
// The (segment, head) grid (XEN_KDA_SEG_GRID): work-group g hc + h runs segment g's rows of head h, so it meets one
// segment start (its first row) and stores once. One kernel for both grids: a work-group's rows are [t0, t1).
// sn, snap (kda.hpp KdaSnap): snap 1 = a segment start also writes the state it loaded to the slot's snapshot copy (the
// state before the call: every work-item writes its own S rows and tail channels, so the copy is whole); snap 2 = a
// segment start loads from the slot's snapshot copy, and the stores go to the live state as always.
sycl::event core(sycl::queue &q, const KdaShape &s, int rows, const KdaWeights &w, const KdaState &st, const KdaScratch &sc, const KdaSegs &sg = {},
                 const KdaSnap &sn = {}, int snap = 0) {
  const int W = s.width(), CC = s.qkv_n(), R = s.rank, ldp = w.qkv.n, ldl = w.lr.n;
  const float lb = s.gate_lower_bound, scale = 1.f / std::sqrt(static_cast<float>(kD));
  const float *proj = sc.proj, *lrp = sc.lr, *conv = w.conv, *av = w.a, *dtb = w.dt_bias, *nw = w.norm;
  const bf16 *fb = w.fb, *gb = w.gb;
  float *S = st.S, *win = st.win;
  bf16 *core_out = sc.core;
  const bool segs = sg.rec != nullptr && sg.stride >= kSegRec;
  const int32_t *rec = sg.rec;
  const int rstride = sg.stride, seg_rows = segs ? sg.seg_rows : 0;
  const size_t s_el = kda_S_elems(s), w_el = kda_win_elems(s);
  const int hc = s.hc(), n_seg = seg_rows > 0 ? (rows + seg_rows - 1) / seg_rows : 1;
  const bool grid = n_seg > 1 && (sg.grid < 0 ? seg_grid_env() : sg.grid != 0);
  const int grp_rows = grid ? seg_rows : rows;  // the rows of one work-group
  const size_t groups = static_cast<size_t>(grid ? n_seg : 1) * hc;
  float *zS = sn.S, *zW = sn.win;
  const size_t z_el = sn.stride;
  return q.parallel_for<KdaCoreK>(sycl::nd_range<1>(groups * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int grp = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const int h = grp % hc, t0 = grp / hc * grp_rows, t1 = t0 + grp_rows < rows ? t0 + grp_rows : rows;  // (one work-group per head: all rows)
    auto slm_off = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * sizeof(float)); };
    const int c0 = h * kD + i * kVR;  // own channel / key dim / value dim in this card's width
    const int ch[3] = {c0, W + c0, 2 * W + c0};

    // ---- every load that does not depend on a row ----
    float *Sp = nullptr, *wp = nullptr;  // the current segment's state copy: this item's S rows, the conv tail
    esimd::simd<float, kVR * kD> Sb(0.f);
    esimd::simd<float, kVR * kKdaTaps> wt[3];
    esimd::simd<float, kVR> tail[3][3];
#pragma unroll
    for (int G = 0; G < 3; ++G) wt[G] = esimd::block_load<float, kVR * kKdaTaps>(conv + static_cast<size_t>(ch[G]) * kKdaTaps);
    const esimd::simd<float, kVR> dt4 = esimd::block_load<float, kVR>(dtb + c0), nw4 = esimd::block_load<float, kVR>(nw + i * kVR);
    const float ah = av[h];

    for (int t = t0; t < t1; ++t) {
      if (t == t0 || (seg_rows > 0 && t % seg_rows == 0)) {  // a segment starts: the state of the one before, then its own
        if (t != t0) {
#pragma unroll
          for (int j = 0; j < kVR; ++j) esimd::block_store<float, kD>(Sp + j * kD, Sb.template select<kD, 1>(j * kD));
#pragma unroll
          for (int G = 0; G < 3; ++G)
#pragma unroll
            for (int j = 0; j < 3; ++j) esimd::block_store<float, kVR>(wp + static_cast<size_t>(j) * CC + ch[G], tail[G][j]);
        }
        const size_t slot = segs ? static_cast<size_t>(rec[static_cast<size_t>(seg_rows > 0 ? t / seg_rows : 0) * rstride + kSegSlot]) : 0;
        Sp = S + slot * s_el + static_cast<size_t>(c0) * kD;
        wp = win + slot * w_el;
        const float *Sl = Sp, *wl = wp;      // the load's source: the live state, or the slot's snapshot copy (snap 2)
        float *Sz = nullptr, *wz = nullptr;  // the slot's snapshot copy: this item's S rows, the conv tail
        if (snap != 0) {
          Sz = zS + slot * z_el + static_cast<size_t>(c0) * kD;
          wz = zW + slot * z_el;
          if (snap == 2) Sl = Sz, wl = wz;
        }
#pragma unroll
        for (int j = 0; j < kVR; ++j) Sb.template select<kD, 1>(j * kD) = esimd::block_load<float, kD>(Sl + j * kD);
#pragma unroll
        for (int G = 0; G < 3; ++G)
#pragma unroll
          for (int j = 0; j < 3; ++j) tail[G][j] = esimd::block_load<float, kVR>(wl + static_cast<size_t>(j) * CC + ch[G]);
        if (snap == 1) {  // the state before the call -> the snapshot
#pragma unroll
          for (int j = 0; j < kVR; ++j) esimd::block_store<float, kD>(Sz + j * kD, Sb.template select<kD, 1>(j * kD));
#pragma unroll
          for (int G = 0; G < 3; ++G)
#pragma unroll
            for (int j = 0; j < 3; ++j) esimd::block_store<float, kVR>(wz + static_cast<size_t>(j) * CC + ch[G], tail[G][j]);
        }
      }
      const int pb = (t & 1) * kRowF;  // this row's SLM copy
      const float *pr = proj + static_cast<size_t>(t) * ldp, *lr = lrp + static_cast<size_t>(t) * ldl;
      // conv (taps oldest first) and silu of the own channels; the tail moves by one
      esimd::simd<float, kVR> cv[3];
#pragma unroll
      for (int G = 0; G < 3; ++G) {
        const esimd::simd<float, kVR> u = esimd::block_load<float, kVR>(pr + ch[G]);
        const esimd::simd<float, kVR> w0 = wt[G].template select<kVR, kKdaTaps>(0), w1 = wt[G].template select<kVR, kKdaTaps>(1),
                                      w2 = wt[G].template select<kVR, kKdaTaps>(2), w3 = wt[G].template select<kVR, kKdaTaps>(3);
        const esimd::simd<float, kVR> c = w0 * tail[G][0] + w1 * tail[G][1] + w2 * tail[G][2] + w3 * u;
        cv[G] = c * sigmoid_v<kVR>(c);
        tail[G][0] = tail[G][1];
        tail[G][1] = tail[G][2];
        tail[G][2] = u;
      }
      esimd::slm_block_store<float, kVR>(slm_off(pb + i * kVR), cv[0]);
      esimd::slm_block_store<float, kVR>(slm_off(pb + kD + i * kVR), cv[1]);
      // decay of the own key dims: g = lb sigmoid(-a (fb . fa + dt_bias)); exp(g) to SLM
      {
        const esimd::simd<float, kD> fa = esimd::simd<bf16, kD>(esimd::block_load<float, kD>(lr));  // bf16, as kda_rows
        const esimd::simd<float, kVR> g1 = (dot4(fb + static_cast<size_t>(c0) * R, fa) + dt4) * ah;
        esimd::slm_block_store<float, kVR>(slm_off(pb + kQkF + i * kVR), esimd::exp(sigmoid_v<kVR>(-g1) * lb));
      }
      // gate of the own value dims
      const esimd::simd<float, kD> ga = esimd::simd<bf16, kD>(esimd::block_load<float, kD>(lr + R));
      const esimd::simd<float, kVR> gate = sigmoid_v<kVR>(dot4(gb + static_cast<size_t>(c0) * R, ga));
      const float bl = lr[2 * R + h];
      const float bt = esimd::inv(esimd::simd<float, 1>(1.f) + esimd::exp(esimd::simd<float, 1>(-bl)))[0];
      esimd::barrier();

      // l2 norms, then the recurrence of the own S rows
      const esimd::simd<float, kD> qr = esimd::slm_block_load<float, kD>(slm_off(pb)), kr = esimd::slm_block_load<float, kD>(slm_off(pb + kD));
      const esimd::simd<float, kD> kn = kr * rsqrt_ieee(esimd::reduce<float>(kr * kr, std::plus<>()) + kKdaL2Eps);
      const esimd::simd<float, kD> qn = qr * (rsqrt_ieee(esimd::reduce<float>(qr * qr, std::plus<>()) + kKdaL2Eps) * scale);
      const esimd::simd<float, kD> ev = esimd::slm_block_load<float, kD>(slm_off(pb + kQkF));
      esimd::simd<float, kVR> ov;
#pragma unroll
      for (int j = 0; j < kVR; ++j) {
        esimd::simd<float, kD> row = Sb.template select<kD, 1>(j * kD) * ev;
        const float d = (cv[2][j] - esimd::reduce<float>(row * kn, std::plus<>())) * bt;
        row = kn * d + row;
        Sb.template select<kD, 1>(j * kD) = row;
        ov[j] = esimd::reduce<float>(row * qn, std::plus<>());
      }
      esimd::slm_block_store<float, kVR>(slm_off(pb + kQkF + kEF + i * kVR), ov);
      esimd::barrier();

      // gated RMSNorm of the head's o
      const esimd::simd<float, kD> of = esimd::slm_block_load<float, kD>(slm_off(pb + kQkF + kEF));
      const float rr = rsqrt_ieee(esimd::reduce<float>(of * of, std::plus<>()) / static_cast<float>(kD) + kKdaNormEps);
      const esimd::simd<float, kVR> y = ov * rr * nw4 * gate;
      esimd::block_store<bf16, kVR>(core_out + static_cast<size_t>(t) * W + c0, esimd::simd<bf16, kVR>(y));
    }

    // ---- the state after the last row ----
#pragma unroll
    for (int j = 0; j < kVR; ++j) esimd::block_store<float, kD>(Sp + j * kD, Sb.template select<kD, 1>(j * kD));
#pragma unroll
    for (int G = 0; G < 3; ++G)
#pragma unroll
      for (int j = 0; j < 3; ++j) esimd::block_store<float, kVR>(wp + static_cast<size_t>(j) * CC + ch[G], tail[G][j]);
  });
}

}  // namespace

sycl::event kda_state_reset(sycl::queue &q, const KdaShape &s, const KdaState &st, int slot) {
  q.memset(st.S + static_cast<size_t>(slot) * kda_S_elems(s), 0, kda_S_elems(s) * sizeof(float));
  return q.memset(st.win + static_cast<size_t>(slot) * kda_win_elems(s), 0, kda_win_elems(s) * sizeof(float));
}

namespace {
void check_args(const char *fn, const KdaShape &s, const KdaWeights &w, const KdaState &st, const KdaScratch &sc, bool has_wire) {
  const std::string f(fn);
  if (s.dim != kD || s.rank != kKdaRank || s.taps != kKdaTaps || s.cards < 1 || s.heads % s.cards || s.hidden % 64)
    throw std::invalid_argument(f + ": head size 128, rank 128, 4 taps, heads must split over the cards, hidden % 64 == 0");
  if (w.qkv.kind != DenseKind::i8 || w.qkv.n != s.qkv_n() || w.qkv.k != s.hidden || w.lr.kind != DenseKind::bf16 || w.lr.n != s.lr_n() ||
      w.lr.k != s.hidden || w.out.kind != DenseKind::i8 || w.out.n != s.hidden || w.out.k != s.width() || !w.fb || !w.gb || !w.conv || !w.a ||
      !w.dt_bias || !w.norm)
    throw std::invalid_argument(f + ": weight shapes do not match the shape");
  if (!st.S || !st.win || !sc.proj || !sc.lr || !sc.core || !sc.partial) throw std::invalid_argument(f + ": a state or scratch buffer is null");
  if ((s.cards > 1) != has_wire) throw std::invalid_argument(f + ": a wire is needed exactly with more than one card");
}
}  // namespace

KdaEvents kda_decode(sycl::queue &q, const KdaShape &s, int rows, const bf16 *x, const KdaWeights &w, const KdaState &st, const KdaScratch &sc,
                     const PairWire *wire, int wire_parity, bf16 *out, const KdaSegs &segs, const KdaSnap &save) {
  if (rows < 1 || rows > s.rows_cap || rows > kStepRows32) throw std::invalid_argument("kda_decode: rows 1..rows_cap (at most 32)");
  check_args("kda_decode", s, w, st, sc, wire != nullptr);
  if (segs.seg_rows < 0 || segs.seg_rows > rows || (segs.seg_rows != 0 && (!segs.rec || segs.stride < kSegRec)))
    throw std::invalid_argument("kda_decode: segments of 1..rows rows need records (stride >= kSegRec)");
  if (save.S && (!save.win || (save.stride == 0 && segs.seg_rows != 0 && segs.seg_rows < rows)))
    throw std::invalid_argument("kda_decode: a snapshot needs both buffers, and a copy per slot for more than one segment");
  KdaEvents e;
  e.qkv = dense_gemm(q, rows, x, w.qkv, sc.proj);
  e.lr = dense_gemm(q, rows, x, w.lr, sc.lr);
  e.core = core(q, s, rows, w, st, sc, segs, save, save.S ? 1 : 0);
  e.out = dense_gemm(q, rows, sc.core, w.out, sc.partial);
  e.reduce = pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

sycl::event kda_replay(sycl::queue &q, const KdaShape &s, int rows, const KdaWeights &w, const KdaState &st, const KdaScratch &sc, const KdaSegs &segs,
                       const KdaSnap &from) {
  if (rows < 1 || rows > s.rows_cap || rows > kStepRows32) throw std::invalid_argument("kda_replay: rows 1..rows_cap (at most 32)");
  check_args("kda_replay", s, w, st, sc, s.cards > 1);
  if (segs.seg_rows != 0) throw std::invalid_argument("kda_replay: the rows of one sequence");
  if (from.S && !from.win) throw std::invalid_argument("kda_replay: a snapshot needs both buffers");
  return core(q, s, rows, w, st, sc, segs, from, from.S ? 2 : 0);
}

KdaEvents kda_rows(sycl::queue &q, const KdaShape &s, int m, const bf16 *x, const KdaWeights &w, const KdaState &st, const KdaScratch &sc,
                   const PairRowsWire *wire, int wire_parity, bf16 *out) {
  if (m < 1) throw std::invalid_argument("kda_rows: rows");
  check_args("kda_rows", s, w, st, sc, wire != nullptr);
  if (wire && wire->split) throw std::invalid_argument("kda_rows: no split sum");
  KdaEvents e;
  e.qkv = pf_dense(q, m, w.qkv, x, s.hidden, PfOut{sc.proj, nullptr, 0});
  e.lr = pf_dense(q, m, w.lr, x, s.hidden, PfOut{sc.lr, nullptr, 0});
  e.core = core(q, s, m, w, st, sc);
  e.out = pf_dense(q, m, w.out, sc.core, s.width(), PfOut{sc.partial, nullptr, 0});
  e.reduce = pair_reduce_rows(q, m, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

}  // namespace xenithium::kernels
