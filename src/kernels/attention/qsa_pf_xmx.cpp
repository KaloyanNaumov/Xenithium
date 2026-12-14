// Xenithium · the QSA prefill attention on integer XMX (qsa_pf_xmx.hpp) for int8-v4 KV at 6, 8 or 12 q heads per kv head.
//
// The SIMD prefill kernel (qsa.cpp attn) widens every int8 K code and int4 V code to bf16 before its multiplies. This
// one keeps the codes as stored and puts q and P into integer codes instead.
//
// A work-group = (row, kv head, 512-token tile group), four items; item i owns dims [64 i, 64 i + 64) of o and heads
// H i .. H i + H - 1 of the softmax state (H = qsa_pf_xmx_item_heads(G): 2 at G = 6 and 8, 3 at G = 12). The group's tokens go 64 per step, three phases a step:
//  A. scores: item i takes tokens 16 i .. 16 i + 15 of the step for all G heads. q (bf16) is a 24-bit code per head,
//     Q = rne(q 65536 / s), s = the smallest power of two >= amax / 127, split Q = hi 2^16 + mid 2^8 + lo (balanced
//     int8 digits, made once per (row, kv head) by qcodes() into QsaScratch::xmx_qcodes): hi, mid and lo against the
//     tokens' int8 K codes on s8 x s8 DPAS, chained over the 8 dim groups in int32 (|hi . k| << 8 + mid . k < 2^31;
//     int8 K has one scale per token), so score = ((hi . k << 8 + mid . k) 256 + lo . k) x the token's K scale x s /
//     65536 / 16. The code is q within amax 2^-24 (exact for every element >= amax 2^-15): bf16 q's own bits survive
//     next to a 64x outlier dim, where a 16-bit code did not. K comes in by one LSC gather per dim group (16 lanes =
//     the item's tokens, 8 dwords each: element-major order is the B operand's [dword row][token]). Scores -> SLM.
//  B. softmax: item i, heads 2 i and 2 i + 1, over the 64 scores: the running max / sum, P = exp(s - max) -> SLM, the
//     heads' rescale of o -> SLM.
//  C. P V: every item over its 64 dims, 32 tokens at a time: P' = P x the V scale as a 24-bit unsigned code per
//     (head, 32-dim group) against S = a power of two >= the 32 tokens' largest P' (bytes hi | mid | lo), V's int4
//     codes as stored, 8 tokens' nibbles of a dim per dword (an 8 x 8 nibble transpose by three delta swaps), as the
//     s4 operand of u8 x s4 DPAS: (hi . v << 8) + mid . v exact in int32 (< 2^25), lo . v apart, o += (hm 256 + lo) x
//     S / 2^24.
// The next step's token slots and K scales are found during this step. The kernels are built in the 256-GRF library:
// at 128 GRF phase A's K operand spilled. Partials as attn<KV, G, kQsaPfTiles>'s (o unnormalised, max, sum per q
// head): merge folds them unchanged.
// The q heads ride in lane groups of 8 DPAS lanes (qsa_shape.hpp): head h is lane h % 8 of group h / 8, and every group
// has its own q-code record, accumulators and P codes while the K operand (gathered once per dim group) and the V
// operand feed them all. G = 6 (Flash-Next on four cards) is one group with lanes 6 and 7 zero (codes and scales; a
// lane's sums do not depend on the other lanes), the q rows and the partials 6 heads wide, every loop over heads stops
// at G, and item 3 owns no head's softmax state but meets every barrier. G = 12 (Flash-Next on one or two cards) is two
// groups, 8 heads and 4 (lanes 4 to 7 zero), and three softmax heads per item. Each head's numerics are the G = 8
// kernel's: lanes do not interact and a head's reductions run over the same operands in the same order.
#include "attention/qsa_pf_xmx.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/vrot.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kD = kQsaDim;                          // 256
constexpr int kG = kQsaPfXmxLanes;                   // q head lanes of a DPAS call (G of them hold a q head)
constexpr int kGrp = 32;                             // dims per DPAS K step / V scale
constexpr int kNGrp = kD / kGrp;                     // 8
constexpr int kTPW = kQsaPfTiles;                    // tiles per work-group (the prefill's partial per 8 tiles)
constexpr int kTG = qsa_part_slots(kTPW);            // tile groups per (row, kv head): one partial slot each
constexpr int kPartStride = kD + 16;                 // qsa.cpp's: o[256] | max, sum
constexpr int kDQ = kQsaPfXmxItems;                  // items per work-group
constexpr int kDims = kD / kDQ;                      // 64 dims of o per item
constexpr int kNT = kDims / 16;                      // 16-dim P V tiles per item
constexpr int kStep = 16 * kDQ;                      // tokens per step
constexpr int kKDw = kD / 4;                         // 64 dwords of a token's K
constexpr int kVRow = kD / 2;                        // V code bytes per token
constexpr int kVDw = kDims / 8;                      // 8 dwords of an item's V quarter
constexpr int kScDw = kQsaV4Scales / 2;              // 4 dwords of bf16 V scale pairs per token
static_assert(kNGrp == kQsaV4Scales && kGrp == kQsaV4Group, "a bf16 V scale per 32 dims");
static_assert((kTPW * kQsaTile) % kStep == 0, "whole steps per tile group");

// q's codes of one (row, kv head) in global memory (QsaScratch::xmx_qcodes), bytes
constexpr int kQcPart = kNGrp * kG * kGrp;           // 2,048: one digit's codes [dim group 8][lane 8][32] int8
constexpr int kQsOff = 3 * kQcPart;                  // the lanes' q scales [8] (s / 65536 / 16), after the three digits
static_assert(kQsOff + kG * 4 <= kQsaPfXmxQcodeBytes, "a (row, kv head)'s codes and scales");
// SLM, bytes, of an instance with G q heads (NL lane groups of 8 rows each)
template <int G>
struct Slm {
  static constexpr int NL = qsa_pf_xmx_groups(G), GP = NL * kG;  // lane groups, padded heads
  static constexpr int ts = 0;                                   // token slots [2 parities][64]
  static constexpr int sc = ts + 2 * kStep * 4;                  // scores [GP][64]
  static constexpr int p = sc + GP * kStep * 4;                  // P [GP][64]
  static constexpr int al = p + GP * kStep * 4;                  // o's rescale [GP]
  static constexpr int total = al + (GP > 16 ? GP : 16) * 4;     // 4,672 at G <= 8
};

// G: the q heads per kv head on the card (qsa_pf_xmx_heads)
template <int G, int QD, int PD>
class QsaPfXmxK;
template <int G>
class QsaPfXmxQCodeK;

// a q head (qh: its 256 values) as the 24-bit code's three int8 digits and its scale s / 65536 / 16, into lane h of its
// (row, kv head)'s codes
inline void q_code_head(const qsa_bf16 *qh, int h, uint8_t *dst) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kD> qf = esimd::block_load<qsa_bf16, kD>(qh);
  const float am = esimd::hmax<float>(esimd::abs<float>(qf));
  const float s0 = am > 1e-30f ? am / 127.f : 1.f;  // (tinier heads: every code 0)
  const float s = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(s0) + 0x007FFFFFu) & 0x7F800000u);
  const esimd::simd<int32_t, kD> Q = esimd::rnde<float>(qf * (65536.f / s));
  // balanced base-256 digits, each in [-128, 127] (|Q| <= 127 2^16: hi in [-127, 127])
  const esimd::simd<int32_t, kD> lo = ((Q + 128) & 255) - 128;
  const esimd::simd<int32_t, kD> q1 = (Q - lo) >> 8;
  const esimd::simd<int32_t, kD> mid = ((q1 + 128) & 255) - 128;
  const esimd::simd<int32_t, kD> hi = (q1 - mid) >> 8;
  esimd::simd<int8_t, kD> digit[3];
  digit[0] = hi;
  digit[1] = mid;
  digit[2] = lo;
#pragma unroll
  for (int pt = 0; pt < 3; ++pt)
#pragma unroll
    for (int g = 0; g < kNGrp; ++g) {
      esimd::simd<int8_t, kGrp> cg = digit[pt].template select<kGrp, 1>(g * kGrp);
      esimd::block_store<uint32_t, kGrp / 4>(reinterpret_cast<uint32_t *>(dst + pt * kQcPart + (g * kG + h) * kGrp), cg.template bit_cast_view<uint32_t>().read());
    }
  *reinterpret_cast<float *>(dst + kQsOff + h * 4) = s * (1.f / 1048576.f);  // s / 65536 / 16
}

// lane h of a (row, kv head)'s codes without a q head (G < 8): zero codes and a zero scale
inline void q_code_pad(int h, uint8_t *dst) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int pt = 0; pt < 3; ++pt)
#pragma unroll
    for (int g = 0; g < kNGrp; ++g)
      esimd::block_store<uint32_t, kGrp / 4>(reinterpret_cast<uint32_t *>(dst + pt * kQcPart + (g * kG + h) * kGrp), esimd::simd<uint32_t, kGrp / 4>(0u));
  *reinterpret_cast<float *>(dst + kQsOff + h * 4) = 0.f;
}

// q's codes of every (row, kv head) of the batch (qrows: [rows][hkv x G][256]): an item per lane of every lane group
// (item L = head L, in group L / 8, lane L % 8), so a lane past G reads no q
template <int G>
sycl::event qcodes(sycl::queue &q, int rows, int hkv, const qsa_bf16 *qrows, uint8_t *codes) {
  constexpr int NL = qsa_pf_xmx_groups(G);
  return q.parallel_for<QsaPfXmxQCodeK<G>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kG * NL)}, {1, 1, static_cast<size_t>(kG * NL)}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), hq = static_cast<int>(it.get_local_id(2));
        const int lg = qsa_pf_xmx_group_of(hq), h = qsa_pf_xmx_lane_of(hq);
        const size_t rk = static_cast<size_t>(r) * hkv + kvh;
        uint8_t *dst = codes + (rk * NL + lg) * kQsaPfXmxQcodeBytes;
        if constexpr (G < kG * NL)
          if (hq >= G) {
            q_code_pad(h, dst);
            return;
          }
        q_code_head(qrows + (rk * G + hq) * kD, h, dst);
      });
}

// the bf16 scale of group g (two per dword: the even group in the low half) of each lane's dword, as fp32
template <int N>
inline esimd::simd<float, N> scale_of(esimd::simd<uint32_t, N> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}

// the 8 x 8 nibble transpose, lane-wise over 32 lanes: r(i) = t[32 i, 32 i + 32); r(i) nibble j -> r(j) nibble i
inline void nib_transpose8(esimd::simd<uint32_t, 256> &t) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 4));
    const esimd::simd<uint32_t, 32> x = ((a >> 16) ^ b) & 0x0000FFFFu;
    t.template select<32, 1>(32 * (i + 4)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 16);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = (k & 1) + (k & 2) * 2;  // 0, 1, 4, 5
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 2));
    const esimd::simd<uint32_t, 32> x = ((a >> 8) ^ b) & 0x00FF00FFu;
    t.template select<32, 1>(32 * (i + 2)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 8);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = 2 * k;  // 0, 2, 4, 6
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 1));
    const esimd::simd<uint32_t, 32> x = ((a >> 4) ^ b) & 0x0F0F0F0Fu;
    t.template select<32, 1>(32 * (i + 1)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 4);
  }
}

// QD, PD: digits of q's code (phase A) and of P's code (phase C), 3 (the 24-bit codes above), 2 (16-bit) or 1 (8-bit: one pass). q keeps
// the most significant digits of the three-digit code (a truncation of the 24-bit code, within half a step of the kept grid); P's code is
// rounded to the digits kept. One digit of q is not offered: the head's scale is one power of two for 256 dims, so outlier dims leave the
// rest on a grid of a few steps (the host model: 5 % to 35 % error of o).
template <int G, int QD = 3, int PD = QD>
sycl::event attend(sycl::queue &q, int rows, int hkv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, const int32_t *sel,
                   const int32_t *sel_n, const uint8_t *codes, float *part) {
  static_assert(qsa_pf_xmx_heads(G), "6, 8 or 12 heads in lane groups of 8 DPAS lanes");
  static_assert(QD >= 2 && QD <= 3 && PD >= 1 && PD <= 3, "q: 2 or 3 digits, P: 1 to 3");
  constexpr int NL = qsa_pf_xmx_groups(G);           // lane groups
  constexpr int GP = NL * kG;                        // heads padded to whole lane groups
  constexpr int HPI = qsa_pf_xmx_item_heads(G);      // softmax heads per item
  constexpr int kTsOff = Slm<G>::ts, kScOff = Slm<G>::sc, kPOff = Slm<G>::p, kAlOff = Slm<G>::al;
  static_assert(HPI * kDQ >= G && (HPI - 1) * kDQ < G, "every head's softmax state with one item");
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaPfXmxK<G, QD, PD>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kDQ}, {1, 1, kDQ}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<Slm<G>::total>();
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
        const int dq = static_cast<int>(it.get_local_id(2)), d0 = dq * kDims;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;
        const int ntok = nsel * kQsaCompress + tail;
        const int t_lo = tg * kTPW * kQsaTile;
        if (t_lo >= ntok) return;  // (every item alike: merge reads the partials of the row's tiles only)
        const int t_hi = ntok < t_lo + kTPW * kQsaTile ? ntok : t_lo + kTPW * kQsaTile;
        const esimd::simd<int32_t, 16> lane(0, 1);
        // this (row, kv head)'s q codes (L1-resident: 6 KB a lane group), phase A's operand rows (lane group lg, digit pt, dim group g)
        const uint32_t *qsrc = reinterpret_cast<const uint32_t *>(codes + (static_cast<size_t>(r) * hkv + kvh) * NL * kQsaPfXmxQcodeBytes);
        auto qcode = [&](int lg, int pt, int g) SYCL_ESIMD_FUNCTION {
          return esimd::block_load<uint32_t, 64>(qsrc + (lg * kQsaPfXmxQcodeBytes + pt * kQcPart + g * kG * kGrp) / 4);
        };

        // this item's 16 tokens of the step at t0: slots (tokens past t_hi repeat the last token)
        auto slots_at = [&](int t0) SYCL_ESIMD_FUNCTION {
          esimd::simd<int32_t, 16> lt = lane + (t0 + 16 * dq);
          lt.merge(esimd::simd<int32_t, 16>(t_hi - 1), lt >= t_hi);
          esimd::simd<int32_t, 16> tok;
          if (every) {
            tok = lt;
          } else {
            const esimd::simd<int32_t, 16> bi = lt / kQsaCompress;
            esimd::simd<int32_t, 16> bc = bi;
            bc.merge(esimd::simd<int32_t, 16>(nsel - 1 > 0 ? nsel - 1 : 0), bi >= nsel);
            const esimd::simd<uint32_t, 16> so = esimd::simd<uint32_t, 16>(bc) * 4u;
            const esimd::simd<int32_t, 16> sb = esimd::gather<int32_t, 16>(sel + static_cast<size_t>(r) * kQsaTopBlocks, so);
            tok = sb * kQsaCompress + (lt % kQsaCompress);
            tok.merge(nblk * kQsaCompress + (lt - nsel * kQsaCompress), bi >= nsel);
          }
          const esimd::simd<uint32_t, 16> po = esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u;
          const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, po);
          return esimd::simd<int32_t, 16>((pg * hkv + kvh) * kQsaPage + (tok % kQsaPage));
        };

        // ---- prologue: the first step's slots ----
        esimd::simd<int32_t, 16> slot = slots_at(t_lo);
        esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
        esimd::slm_block_store<int32_t, 16>(kTsOff + (16 * dq) * 4, slot);
        esimd::barrier();
        esimd::simd<float, kG> qsc[NL];  // the lane groups' q scales
#pragma unroll
        for (int lg = 0; lg < NL; ++lg) qsc[lg] = esimd::block_load<float, kG>(reinterpret_cast<const float *>(qsrc) + (lg * kQsaPfXmxQcodeBytes + kQsOff) / 4);

        esimd::simd<float, kNT * G * 16> o(0.f);  // [dim tile][head][16 dims]
        float mrun[HPI], lrun[HPI];  // heads HPI dq .. HPI dq + HPI - 1 (those below G)
#pragma unroll
        for (int hh = 0; hh < HPI; ++hh) mrun[hh] = -INFINITY, lrun[hh] = 0.f;

#pragma unroll 1
        for (int t0 = t_lo, st = 0; t0 < t_hi; t0 += kStep, ++st) {
          const int b = st & 1;
          // the next step's slots and K scales now
          esimd::simd<int32_t, 16> nslot;
          esimd::simd<float, 16> nkst;
          const bool more = t0 + kStep < t_hi;
          if (more) {
            nslot = slots_at(t0 + kStep);
            nkst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(nslot) * 4u);  // (the slots go to SLM after A's barrier)
          }

          // ---- A: scores of this item's 16 tokens, every head ----
          const int my0 = t0 + 16 * dq;
          esimd::simd<float, G * 16> sc(-INFINITY);  // [head][token]
          if (my0 < t_hi) {
            esimd::simd<int32_t, 128> ah[NL], amd[NL], alo[NL];
#pragma unroll
            for (int lg = 0; lg < NL; ++lg) ah[lg] = 0, amd[lg] = 0, alo[lg] = 0;
            // per dim group g one gather: lane t = token t's 8 dwords of dims 32 g ..; element-major = [dword row][token]
            const esimd::simd<uint32_t, 16> kofs = esimd::simd<uint32_t, 16>(slot) * static_cast<uint32_t>(kKDw * 4);
#pragma unroll
            for (int g = 0; g < kNGrp; ++g) {
              esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * (kGrp / 4), kofs);
              const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
#pragma unroll
              for (int lg = 0; lg < NL; ++lg) {
                esimd::simd<uint32_t, 64> a0 = qcode(lg, 0, g);
                ah[lg] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    ah[lg], bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
                {
                  esimd::simd<uint32_t, 64> a1 = qcode(lg, 1, g);
                  amd[lg] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                      amd[lg], bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
                }
                if constexpr (QD >= 3) {
                  esimd::simd<uint32_t, 64> a2 = qcode(lg, 2, g);
                  alo[lg] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                      alo[lg], bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
                }
              }
            }
            const esimd::simd_mask<16> dead = (lane + my0) >= t_hi;
#pragma unroll
            for (int lg = 0; lg < NL; ++lg) {
              // the code's kept digits as a float: QD = 3 hi 2^16 + mid 2^8 + lo; QD = 2 (hi 2^8 + mid) 2^8
              esimd::simd<float, 128> f;
              if constexpr (QD == 3) {
                const esimd::simd<int32_t, 128> hm = (ah[lg] << 8) + amd[lg];
                f = esimd::simd<float, 128>(hm) * 256.f + esimd::simd<float, 128>(alo[lg]);
              } else {
                const esimd::simd<int32_t, 128> hm = (ah[lg] << 8) + amd[lg];
                f = esimd::simd<float, 128>(hm) * 256.f;
              }
#pragma unroll
              for (int hl = 0; hl < kG; ++hl) {
                const int h = lg * kG + hl;
                if (h < G) {
                  esimd::simd<float, 16> v = f.template select<16, 1>(hl * 16) * (kst * static_cast<float>(qsc[lg][hl]));
                  v.merge(esimd::simd<float, 16>(-INFINITY), dead);
                  sc.template select<16, 1>(h * 16) = v;
                }
              }
            }
          }
#pragma unroll
          for (int h = 0; h < G; ++h) esimd::slm_block_store<float, 16>(kScOff + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
          esimd::barrier();
          // The next step's slots into parity b ^ 1 only now: until this barrier another item may still be in the previous
          // step's C, which reads all four items' slots of that parity (a store before it races those reads: wrong V rows)
          if (more) esimd::slm_block_store<int32_t, 16>(kTsOff + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);

          // ---- B: the softmax of heads HPI dq .. HPI dq + HPI - 1 (those below G) over the step's 64 scores ----
#pragma unroll
          for (int hh = 0; hh < HPI; ++hh) {
            const int h = HPI * dq + hh;
            if (h < G) {
              const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(kScOff + h * kStep * 4);
              const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
              const float mn = mo > mx ? mo : mx;
              esimd::simd<float, 2> d2;
              d2[0] = mo - mn;
              d2[1] = 0.f;
              const esimd::simd<float, 2> e2 = esimd::exp(d2);
              const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
              lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
              mrun[hh] = mn;
              esimd::slm_block_store<float, kStep>(kPOff + h * kStep * 4, pv);
              esimd::slm_scalar_store<float>(kAlOff + h * 4, e2[0]);
            }
          }
          esimd::barrier();

          // ---- C: P V over this item's 64 dims, 32 tokens at a time ----
          const esimd::simd<float, GP> al = esimd::slm_block_load<float, GP>(kAlOff);
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < G; ++h) o.template select<16, 1>((nt * G + h) * 16) *= static_cast<float>(al[h]);
#pragma unroll 1
          for (int c2 = 0; c2 < 2; ++c2) {
            if (t0 + 32 * c2 >= t_hi) break;
            const esimd::simd<int32_t, 32> sl = esimd::slm_block_load<int32_t, 32>(kTsOff + (b * kStep + 32 * c2) * 4);
            const esimd::simd<uint32_t, 32> vsd = esimd::gather<uint32_t, 32>(vsp, (esimd::simd<uint32_t, 32>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
            // V: r(i) lane tq 8 + w = token 8 tq + i's dword w of this item's dims; transposed, r(j) lane tq 8 + w = tokens
            // 8 tq .. 8 tq + 7's nibbles (token i at nibble i) of dim d0 + 8 w + j
            esimd::simd<uint32_t, 256> tv;
#pragma unroll
            for (int t = 0; t < 32; ++t)
              tv.template select<kVDw, 1>(32 * (t % 8) + 8 * (t / 8)) = esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
            nib_transpose8(tv);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
              const int g = 2 * dq + gg;
              const esimd::simd<float, 32> vsg = scale_of<32>(vsd, g);
              esimd::simd<float, G * 32> pw;  // [head][token]
#pragma unroll
              for (int h = 0; h < G; ++h) pw.template select<32, 1>(h * 32) = esimd::slm_block_load<float, 32>(kPOff + (h * kStep + 32 * c2) * 4) * vsg;
              // per lane group, per head: S = max(the power of two >= max P', 2^-100); 2^24 / S and S / 2^24 from S's exponent (exact)
              esimd::simd<float, kG> sh[NL];                   // S / 2^24
              esimd::simd<uint8_t, kG * 32> ahi[NL], amd[NL], alo[NL];  // P's three bytes [lane][token]
#pragma unroll
              for (int lg = 0; lg < NL; ++lg) {
                esimd::simd<float, kG> mx(0.f);  // (a lane past G: no P)
#pragma unroll
                for (int hl = 0; hl < kG; ++hl)
                  if (lg * kG + hl < G) mx[hl] = esimd::hmax<float>(pw.template select<32, 1>((lg * kG + hl) * 32).read());
                esimd::simd<uint32_t, kG> se = (mx.template bit_cast_view<uint32_t>() + 0x007FFFFFu) & 0x7F800000u;
                se.merge(esimd::simd<uint32_t, kG>(27u << 23), se < (27u << 23));
                esimd::simd<uint32_t, kG> ie = (esimd::simd<uint32_t, kG>((254u + 8u * PD) << 23) - se);  // 2^(8 PD) / S
                esimd::simd<uint32_t, kG> oe = se - ((8u * PD) << 23);                                     // S / 2^(8 PD)
                const esimd::simd<float, kG> inv = ie.template bit_cast_view<float>();
                sh[lg] = oe.template bit_cast_view<float>();
                esimd::simd<int32_t, kG * 32> Q(0);  // (a lane past G: zero codes)
#pragma unroll
                for (int hl = 0; hl < kG; ++hl)
                  if (lg * kG + hl < G) {
                    const esimd::simd<float, 32> qf = esimd::rnde<float>(pw.template select<32, 1>((lg * kG + hl) * 32) * static_cast<float>(inv[hl]));
                    Q.template select<32, 1>(hl * 32) = esimd::simd<int32_t, 32>(qf);
                  }
                Q = esimd::min<int32_t>(Q, esimd::simd<int32_t, kG * 32>((1 << (8 * PD)) - 1));
                ahi[lg] = Q >> (8 * (PD - 1));
                if constexpr (PD == 3) amd[lg] = (Q >> 8) & 255, alo[lg] = Q & 255;
                if constexpr (PD == 2) amd[lg] = Q & 255;
              }
#pragma unroll
              for (int tt = 0; tt < 2; ++tt) {
                const int nt = 2 * gg + tt, w0 = 4 * gg + 2 * tt;  // dims d0 + 16 nt .. + 15: dwords w0, w0 + 1
                // B dword (tq, n) = tokens 8 tq .. + 7 of dim d0 + 16 nt + n: r(n % 8) lane tq 8 + w0 + n / 8
                esimd::simd<uint32_t, 64> bd;
#pragma unroll
                for (int tq = 0; tq < 4; ++tq)
#pragma unroll
                  for (int hh = 0; hh < 2; ++hh) bd.template select<8, 1>(tq * 16 + hh * 8) = tv.template select<8, 32>(tq * 8 + w0 + hh);
                const esimd::simd<uint8_t, 256> bb = bd.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int lg = 0; lg < NL; ++lg) {
                  esimd::simd<int32_t, 128> acc(0), acl(0);
                  acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, ahi[lg]);
                  if constexpr (PD >= 2) {
                    acc = acc << 8;
                    acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, amd[lg]);
                  }
                  if constexpr (PD >= 3)
                    acl = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acl, bb, alo[lg]);
                  esimd::simd<float, 128> f = PD == 3 ? esimd::simd<float, 128>(acc) * 256.f + esimd::simd<float, 128>(acl) : esimd::simd<float, 128>(acc);
#pragma unroll
                  for (int hl = 0; hl < kG; ++hl)
                    if (lg * kG + hl < G) o.template select<16, 1>((nt * G + lg * kG + hl) * 16) += f.template select<16, 1>(hl * 16) * static_cast<float>(sh[lg][hl]);
                }
              }
            }
          }
          if (more) {
            slot = nslot;
            kst = nkst;
          }
        }

        // ---- the partials: this item's dims of every head's o; heads HPI dq ..'s max and sum ----
#pragma unroll
        for (int h = 0; h < G; ++h) {
          float *ph = part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + h) * kPartStride;
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) esimd::block_store<float, 16>(ph + d0 + nt * 16, o.template select<16, 1>((nt * G + h) * 16).read());
          if (h / HPI == dq) {
            esimd::simd<float, 2> ml;
            ml[0] = mrun[h % HPI];
            ml[1] = lrun[h % HPI];
            esimd::block_store<float, 2>(ph + kD, ml);
          }
        }
      });
}

// ---- the row form: one work-group per (row, kv head), 8 q heads (Niluthon/Xenithium 27a73a62) ------------------------------
// A work-group walks every selected token of its row and ends the row itself (o / l rotated back, bf16, gated): no partials and
// no merge launch. The attend<G> instances above keep the tile-group form with partials for 6, 8 and 12 heads (the QSA lane
// groups); this one is taken for 8 only (qsa_attn_pf_xmx_row), where it was measured. q's codes are the same records
// qcodes<8> writes, staged in SLM once per work-group.
static_assert(kG == 8 && kQsaPfXmxItems == 4, "the row form is the 8-head, 4-item kernel");
constexpr int kRTs = 0;                              // token slots [2 parities][64]
constexpr int kRSc = kRTs + 2 * kStep * 4;           // scores [8][64]
constexpr int kRP = kRSc + kG * kStep * 4;           // P [8][64]
constexpr int kRAl = kRP + kG * kStep * 4;           // o's rescale [8]
constexpr int kRL = kRAl + kG * 4;                   // the finish: every head's sum [8]
constexpr int kRQc = kRL + kG * 4;                   // the (row, kv head)'s three digits of q's codes [3][2,048]
constexpr int kRSlm = kRQc + 3 * kQcPart;            // 10,816
// q's digits go global -> SLM once per work-group, 256-byte pieces, each item a quarter: phase A reads its 24 operand
// rows a step from SLM (from global memory, L1 hits, they cost 1 / 13 of the attention)
constexpr int kRQcPiece = 256;
constexpr int kRQcPiecesPerItem = 3 * kQcPart / (kDQ * kRQcPiece);  // 6
static_assert(kRQcPiecesPerItem * kDQ * kRQcPiece == 3 * kQcPart, "the items' pieces cover the three digits");
class QsaPfXmxRowK;

// The row form for 8 q heads per kv head (Niluthon/Xenithium 27a73a62): the attention of `rows` rows, each finished into out ([rows][aq][256] bf16, gated by y's gate columns: head h's at
// y[r ldy + 512 h + 256 ..], the qkv projection's layout)
sycl::event attend_row(sycl::queue &q, int rows, int hkv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, const int32_t *sel,
                   const int32_t *sel_n, const uint8_t *codes, const float *y, int ldy, qsa_bf16 *out) {
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaPfXmxRowK>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kDQ)}, {1, 1, kDQ}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kRSlm>();
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1));
        const int dq = static_cast<int>(it.get_local_id(2)), d0 = dq * kDims;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;
        const int ntok = nsel * kQsaCompress + tail;  // (>= 1: a row attends at least to itself)
        const esimd::simd<int32_t, 16> lane(0, 1);
        // this (row, kv head)'s q codes: the digits into SLM (visible after the prologue's barrier), phase A's operand
        // rows (digit pt, dim group g) from there; the scales from global memory
        const uint32_t *qsrc = reinterpret_cast<const uint32_t *>(codes + (static_cast<size_t>(r) * hkv + kvh) * kQsaPfXmxQcodeBytes);
#pragma unroll
        for (int i = 0; i < kRQcPiecesPerItem; ++i) {
          const int off = (dq * kRQcPiecesPerItem + i) * kRQcPiece;
          esimd::slm_block_store<uint32_t, kRQcPiece / 4>(kRQc + off, esimd::block_load<uint32_t, kRQcPiece / 4>(qsrc + off / 4));
        }
        auto qcode = [&](int pt, int g) SYCL_ESIMD_FUNCTION { return esimd::slm_block_load<uint32_t, 64>(kRQc + pt * kQcPart + g * kG * kGrp); };

        // this item's 16 tokens of the step at t0: slots (tokens past ntok repeat the last token)
        auto slots_at = [&](int t0) SYCL_ESIMD_FUNCTION {
          esimd::simd<int32_t, 16> lt = lane + (t0 + 16 * dq);
          lt.merge(esimd::simd<int32_t, 16>(ntok - 1), lt >= ntok);
          esimd::simd<int32_t, 16> tok;
          if (every) {
            tok = lt;
          } else {
            const esimd::simd<int32_t, 16> bi = lt / kQsaCompress;
            esimd::simd<int32_t, 16> bc = bi;
            bc.merge(esimd::simd<int32_t, 16>(nsel - 1 > 0 ? nsel - 1 : 0), bi >= nsel);
            const esimd::simd<uint32_t, 16> so = esimd::simd<uint32_t, 16>(bc) * 4u;
            const esimd::simd<int32_t, 16> sb = esimd::gather<int32_t, 16>(sel + static_cast<size_t>(r) * kQsaTopBlocks, so);
            tok = sb * kQsaCompress + (lt % kQsaCompress);
            tok.merge(nblk * kQsaCompress + (lt - nsel * kQsaCompress), bi >= nsel);
          }
          const esimd::simd<uint32_t, 16> po = esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u;
          const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, po);
          return esimd::simd<int32_t, 16>((pg * hkv + kvh) * kQsaPage + (tok % kQsaPage));
        };

        // ---- prologue: the first step's slots ----
        esimd::simd<int32_t, 16> slot = slots_at(0);
        esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
        esimd::slm_block_store<int32_t, 16>(kRTs + (16 * dq) * 4, slot);
        esimd::barrier();
        const esimd::simd<float, kG> qsc = esimd::block_load<float, kG>(reinterpret_cast<const float *>(qsrc) + kQsOff / 4);

        esimd::simd<float, kNT * kG * 16> o(0.f);  // [dim tile][head][16 columns] (a tile's columns: phase C's B order)
        float mrun[2] = {-INFINITY, -INFINITY}, lrun[2] = {0.f, 0.f};  // heads 2 dq, 2 dq + 1

#pragma unroll 1
        for (int t0 = 0, st = 0; t0 < ntok; t0 += kStep, ++st) {
          const int b = st & 1;
          // the next step's slots and K scales now
          esimd::simd<int32_t, 16> nslot;
          esimd::simd<float, 16> nkst;
          const bool more = t0 + kStep < ntok;
          if (more) {
            nslot = slots_at(t0 + kStep);
            nkst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(nslot) * 4u);  // (the slots go to SLM after A's barrier)
          }

          // ---- A: scores of this item's 16 tokens, every head ----
          const int my0 = t0 + 16 * dq;
          esimd::simd<float, kG * 16> sc(-INFINITY);  // [head][token]
          if (my0 < ntok) {
            esimd::simd<int32_t, 128> ah(0), amd(0), alo(0);
            // per dim group g one gather: lane t = token t's 8 dwords of dims 32 g ..; element-major = [dword row][token]
            const esimd::simd<uint32_t, 16> kofs = esimd::simd<uint32_t, 16>(slot) * static_cast<uint32_t>(kKDw * 4);
#pragma unroll
            for (int g = 0; g < kNGrp; ++g) {
              esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * (kGrp / 4), kofs);
              const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
              esimd::simd<uint32_t, 64> a0 = qcode(0, g);
              esimd::simd<uint32_t, 64> a1 = qcode(1, g);
              esimd::simd<uint32_t, 64> a2 = qcode(2, g);
              ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  ah, bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
              amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  amd, bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
              alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  alo, bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
            }
            const esimd::simd<int32_t, 128> hm = (ah << 8) + amd;
            esimd::simd<float, 128> f = esimd::simd<float, 128>(hm) * 256.f + esimd::simd<float, 128>(alo);
            const esimd::simd_mask<16> dead = (lane + my0) >= ntok;
#pragma unroll
            for (int h = 0; h < kG; ++h) {
              esimd::simd<float, 16> v = f.template select<16, 1>(h * 16) * (kst * static_cast<float>(qsc[h]));
              v.merge(esimd::simd<float, 16>(-INFINITY), dead);
              sc.template select<16, 1>(h * 16) = v;
            }
          }
#pragma unroll
          for (int h = 0; h < kG; ++h) esimd::slm_block_store<float, 16>(kRSc + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
          esimd::barrier();
          // The next step's slots into parity b ^ 1 only now: until this barrier another item may still be in the previous
          // step's C, which reads all four items' slots of that parity (a store before it races those reads: wrong V rows)
          if (more) esimd::slm_block_store<int32_t, 16>(kRTs + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);

          // ---- B: the softmax of heads 2 dq, 2 dq + 1 over the step's 64 scores ----
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * dq + hh;
            const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(kRSc + h * kStep * 4);
            const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
            const float mn = mo > mx ? mo : mx;
            esimd::simd<float, 2> d2;
            d2[0] = mo - mn;
            d2[1] = 0.f;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
            lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
            mrun[hh] = mn;
            esimd::slm_block_store<float, kStep>(kRP + h * kStep * 4, pv);
            esimd::slm_scalar_store<float>(kRAl + h * 4, e2[0]);
          }
          esimd::barrier();

          // ---- C: P V over this item's 64 dims, 32 tokens at a time ----
          const esimd::simd<float, kG> al = esimd::slm_block_load<float, kG>(kRAl);
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) *= static_cast<float>(al[h]);
#pragma unroll 1
          for (int c2 = 0; c2 < 2; ++c2) {
            if (t0 + 32 * c2 >= ntok) break;
            const esimd::simd<int32_t, 32> sl = esimd::slm_block_load<int32_t, 32>(kRTs + (b * kStep + 32 * c2) * 4);
            const esimd::simd<uint32_t, 32> vsd = esimd::gather<uint32_t, 32>(vsp, (esimd::simd<uint32_t, 32>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
            // V: r(i) lane tq 8 + w = token 8 tq + i's dword w of this item's dims; transposed, r(j) lane tq 8 + w = tokens
            // 8 tq .. 8 tq + 7's nibbles (token i at nibble i) of dim d0 + 8 w + j
            esimd::simd<uint32_t, 256> tv;
#pragma unroll
            for (int t = 0; t < 32; ++t)
              tv.template select<kVDw, 1>(32 * (t % 8) + 8 * (t / 8)) = esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
            nib_transpose8(tv);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
              const int g = 2 * dq + gg;
              const esimd::simd<float, 32> vsg = scale_of<32>(vsd, g);
              esimd::simd<float, kG * 32> pw;  // [head][token]
#pragma unroll
              for (int h = 0; h < kG; ++h) pw.template select<32, 1>(h * 32) = esimd::slm_block_load<float, 32>(kRP + (h * kStep + 32 * c2) * 4) * vsg;
              // per head: S = max(the power of two >= max P', 2^-100); 2^24 / S and S / 2^24 from S's exponent (exact)
              esimd::simd<float, kG> mx;
#pragma unroll
              for (int h = 0; h < kG; ++h) mx[h] = esimd::hmax<float>(pw.template select<32, 1>(h * 32).read());
              esimd::simd<uint32_t, kG> se = (mx.template bit_cast_view<uint32_t>() + 0x007FFFFFu) & 0x7F800000u;
              se.merge(esimd::simd<uint32_t, kG>(27u << 23), se < (27u << 23));
              esimd::simd<uint32_t, kG> ie = (esimd::simd<uint32_t, kG>(278u << 23) - se);  // 2^24 / S
              esimd::simd<uint32_t, kG> oe = se - (24u << 23);                                // S / 2^24
              const esimd::simd<float, kG> inv = ie.template bit_cast_view<float>(), sh = oe.template bit_cast_view<float>();
              esimd::simd<int32_t, kG * 32> Q;
#pragma unroll
              for (int h = 0; h < kG; ++h) {
                const esimd::simd<float, 32> qf = esimd::rnde<float>(pw.template select<32, 1>(h * 32) * static_cast<float>(inv[h]));
                Q.template select<32, 1>(h * 32) = esimd::simd<int32_t, 32>(qf);
              }
              Q = esimd::min<int32_t>(Q, esimd::simd<int32_t, kG * 32>(16777215));
              const esimd::simd<uint8_t, kG * 32> ahi = Q >> 16, amd = (Q >> 8) & 255, alo = Q & 255;
#pragma unroll
              for (int tt = 0; tt < 2; ++tt) {
                const int nt = 2 * gg + tt;
                // tile nt's column n = 4 jj + w' is dim d0 + 32 gg + 8 w' + 4 tt + jj (dword 4 gg + w', nibble 4 tt + jj):
                // B dword (tq, n) = r(4 tt + jj) lane tq 8 + 4 gg + w', four contiguous dwords per (tq, jj). (Columns in
                // dim order took one strided move per dword, 1 / 12 of the attention; the finish puts the dims in order.)
                esimd::simd<uint32_t, 64> bd;
#pragma unroll
                for (int tq = 0; tq < 4; ++tq)
#pragma unroll
                  for (int jj = 0; jj < 4; ++jj) bd.template select<4, 1>(tq * 16 + jj * 4) = tv.template select<4, 1>(32 * (4 * tt + jj) + tq * 8 + 4 * gg);
                const esimd::simd<uint8_t, 256> bb = bd.template bit_cast_view<uint8_t>();
                esimd::simd<int32_t, 128> acc(0), acl(0);
                acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, ahi);
                acc = acc << 8;
                acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, amd);
                acl = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acl, bb, alo);
                esimd::simd<float, 128> f = esimd::simd<float, 128>(acc) * 256.f + esimd::simd<float, 128>(acl);
#pragma unroll
                for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) += f.template select<16, 1>(h * 16) * static_cast<float>(sh[h]);
              }
            }
          }
          if (more) {
            slot = nslot;
            kst = nkst;
          }
        }

        // ---- the finish: every head's sum to SLM (heads 2 dq, 2 dq + 1 from this item), then this item's dims of
        // every head: o / l rotated back, bf16, gated ----
        {
          esimd::simd<float, 2> l2;
          l2[0] = lrun[0];
          l2[1] = lrun[1];
          esimd::slm_block_store<float, 2>(kRL + 2 * dq * 4, l2);
        }
        esimd::barrier();
        const esimd::simd<float, kG> lsum = esimd::slm_block_load<float, kG>(kRL);
#pragma unroll
        for (int h = 0; h < kG; ++h) {
          const int hg = kvh * kG + h;  // the card's q head
          const float *gate = y + static_cast<size_t>(r) * ldy + static_cast<size_t>(hg) * 2 * kD + kD + d0;
          qsa_bf16 *orow = out + (static_cast<size_t>(r) * hkv * kG + hg) * kD + d0;
#pragma unroll
          for (int gg = 0; gg < kDims / kVRotBlock; ++gg) {  // the item's two rotated blocks: o tiles 2 gg, 2 gg + 1
            // tile 2 gg + tt's column 4 jj + w' = the block's dim 8 w' + 4 tt + jj (phase C's B order)
            esimd::simd<float, kVRotBlock> x;
#pragma unroll
            for (int tt = 0; tt < 2; ++tt)
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) x.template select<4, 8>(4 * tt + jj) = o.template select<4, 1>(((2 * gg + tt) * kG + h) * 16 + jj * 4);
            vrot_finish_gated(x, lsum[h], gate + gg * kVRotBlock, orow + gg * kVRotBlock);
          }
        }
      });
}

}  // namespace

sycl::event qsa_attn_pf_xmx(sycl::queue &q, int rows, int hkv, int grp, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes_buf, float *part, int form) {
  if (form < 0 || form > 2 || (form != 0 && grp != 12))
    throw std::invalid_argument("qsa_attn_pf_xmx: form " + std::to_string(form) + " at " + std::to_string(grp) +
                                " q heads per kv head (0 = 24-bit codes everywhere; 1 (16-bit q and P) and 2 (16-bit q, 8-bit P) at 12)");
  if (rows < 1 || hkv < 1 || !qsa_pf_xmx_heads(grp) || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !qcodes_buf || !part)
    throw std::invalid_argument("qsa_attn_pf_xmx: rows, 6, 8 or 12 q heads per kv head (" + std::to_string(grp) + ", hkv " + std::to_string(hkv) +
                                "), the int8-v4 cache with its scales, q, its codes' buffer and the partials");
  auto launch = [&]<int G>(std::integral_constant<int, G>) {
    qcodes<G>(q, rows, hkv, qrows, qcodes_buf);  // (in order on q: the attention reads them; the next batch's waits for this one)
    return attend<G>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, qcodes_buf, part);
  };
  if (form != 0) {  // the lower-digit forms: QFN at two cards
    qcodes<12>(q, rows, hkv, qrows, qcodes_buf);
    return form == 1 ? attend<12, 2, 2>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, qcodes_buf, part)
                     : attend<12, 2, 1>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, qcodes_buf, part);
  }
  switch (grp) {
    case 6: return launch(std::integral_constant<int, 6>{});
    case 12: return launch(std::integral_constant<int, 12>{});
    default: return launch(std::integral_constant<int, kG>{});
  }
}

sycl::event qsa_attn_pf_xmx_row(sycl::queue &q, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                                const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes_buf, const float *y, int ldy,
                                qsa_bf16 *out) {
  if (rows < 1 || hkv < 1 || aq != hkv * kG || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !qcodes_buf || !y || ldy < 2 * kD * aq || !out)
    throw std::invalid_argument("qsa_attn_pf_xmx_row: rows, 8 q heads per kv head (aq " + std::to_string(aq) + ", hkv " + std::to_string(hkv) +
                                "), the int8-v4 cache with its scales, q, its codes' buffer, the gates (ldy " + std::to_string(ldy) +
                                " >= 512 aq) and the output");
  qcodes<kG>(q, rows, hkv, qrows, qcodes_buf);  // (in order on q: the attention reads them; the next batch's waits for this one)
  return attend_row(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, qcodes_buf, y, ldy, out);
}

}  // namespace xenithium::kernels
