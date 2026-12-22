// Xenithium · the prompt's QSA indexer score in 2-D tiles (qsa_score_xl.hpp), in the 256-GRF device library: an item holds
// its 8 query rows' 4 x 128 indexer dims in registers (128 GRF of them) and scores 256 pooled keys a work-group against
// them, so a row's queries are loaded once per 256 keys instead of once per 8. The keys are score<false>'s (qsa.cpp):
// per indexer head relu(q . k) on the same bf16 DPAS over the same 16-dim steps, the heads summed in order, / sqrt(128),
// the sign bit cleared. With tm it also writes each 16-key tile's largest key, which the tile-pruned select reads.
// From b-line (nxtlvlyt, f7577af5, qsa_pf2.cpp's qsa_score_rows_xl), on this tree's cache and row layout.
#include "attention/qsa_score_xl.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

class QsaScoreRowsXlK;

}  // namespace

sycl::event qsa_score_rows_xl(sycl::queue &q, int rows, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, int blk_bound,
                              const qsa_bf16 *iq0, int stride, uint32_t *out0, uint32_t *tm0, int tm_stride) {
  constexpr int kID = kQsaIdxDim;        // 128
  constexpr int kIH = kQsaIdxHeads;      // 4
  constexpr int kWgItems = 8;            // 8 items x 8 rows = 64 query rows per work-group
  constexpr int kWgRows = kWgItems * 8;  // 64
  constexpr int kKTile = 16;             // 16 pooled keys = one page (kQsaPageBlocks)
  constexpr int kKTiles = 16;            // 256 pooled keys per work-group
  constexpr int kWgKeys = kKTile * kKTiles;
  static_assert(kQsaPageBlocks == 16 && kID == 128 && kIH == 4, "qsa_score_rows_xl expects 16 blocks a page, a 4 x 128 indexer");
  if (rows < 1 || blk_bound < 1 || !c.kc || !c.pages || c.index_i8() || !iq0 || !out0 || (tm0 && tm_stride * kKTile < blk_bound))
    throw std::invalid_argument("qsa_score_rows_xl: rows, bf16 indexer keys with their pages, the queries, the keys' rows and the tiles' maxima");
  const int sr_rows = seg_size(rows, seg_rows);
  const int nseg = seg_count(rows, seg_rows);
  const int rgps = (sr_rows + kWgRows - 1) / kWgRows;
  const int kwgs = std::max(1, (blk_bound + kWgKeys - 1) / kWgKeys);
  const qsa_bf16 *kc = c.kc;
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaScoreRowsXlK>(
      sycl::nd_range<3>({static_cast<size_t>(nseg), static_cast<size_t>(rgps), static_cast<size_t>(kwgs) * kWgItems}, {1, 1, kWgItems}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<8192>();  // [0, 4096): 16 raw keys x 128 bf16; [4096, 8192): the DPAS B operand packed [8][8 x 16 u32]
        const int sg = static_cast<int>(it.get_group(0));
        const int gi = static_cast<int>(it.get_group(1));
        const int kwg = static_cast<int>(it.get_group(2));
        const int tid = static_cast<int>(it.get_local_id(2));
        int sg0 = 0, seg_n = 0;
        seg_span(seg_rows, rows, sg, sg0, seg_n);
        const int seg_end = sg0 + seg_n;
        const int r_wg = sg0 + gi * kWgRows;
        const int rows_wg = seg_end - r_wg < kWgRows ? seg_end - r_wg : kWgRows;
        if (rows_wg <= 0) return;  // (uniform over the work-group: no barrier is skipped by part of it)
        const SegRow srw = seg_row(rec, rstride, seg_rows, r_wg);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        int nmax_wg = (srw.pos + rows_wg) / kQsaCompress;
        if (nmax_wg > blk_bound) nmax_wg = blk_bound;
        const int b_wg = kwg * kWgKeys;
        if (b_wg >= nmax_wg) return;

        // this item's 8 query rows x 4 heads x 128 dims in registers (8 KB), loaded once for the work-group's 256 keys
        const int r_item = r_wg + tid * 8;
        esimd::simd<qsa_bf16, 8 * kIH * kID> iq_reg;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const int rr = r_item + m < seg_end ? r_item + m : seg_end - 1;
          const qsa_bf16 *src = iq0 + static_cast<size_t>(rr) * (kIH * kID);
#pragma unroll
          for (int c4 = 0; c4 < 4; ++c4)
            iq_reg.template select<128, 1>((m * kIH + c4) * kID) = esimd::block_load<qsa_bf16, 128>(src + c4 * kID);
        }

        const float inv = 1.f / sycl::sqrt(static_cast<float>(kID));
        const esimd::simd<int32_t, 16> lane16(0, 1);

        for (int kt = 0; kt < kKTiles; ++kt) {
          const int bg = b_wg + kt * kKTile;
          if (bg >= nmax_wg) break;
          if (kt > 0) esimd::barrier();
          // the 16 keys of page pages[bg / 16] into SLM, two keys an item
          const size_t page_row = static_cast<size_t>(pages[bg / kQsaPageBlocks]) * kQsaPageBlocks;
          const uint32_t *ksrc = reinterpret_cast<const uint32_t *>(kc + (page_row + static_cast<size_t>(tid) * 2) * kID);
          esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(tid * 512), esimd::block_load<uint32_t, 64>(ksrc));
          esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(tid * 512 + 256), esimd::block_load<uint32_t, 64>(ksrc + 64));
          esimd::barrier();

          // the B operand packed cooperatively: item tid packs dim group tid (16 keys x 8 dwords -> [8 k2][16 n])
          esimd::simd<uint32_t, 128> bpack;
#pragma unroll
          for (int n = 0; n < 16; ++n) {
            const esimd::simd<uint32_t, 8> kn = esimd::slm_block_load<uint32_t, 8>(static_cast<uint32_t>(n * 256 + tid * 32));
            bpack.template select<8, 16>(n) = kn;
          }
          esimd::slm_block_store<uint32_t, 128>(static_cast<uint32_t>(4096 + tid * 512), bpack);
          esimd::barrier();

          // each dim group's B from SLM once, for all 4 indexer heads
          esimd::simd<float, 128> acc0(0.f), acc1(0.f), acc2(0.f), acc3(0.f);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            esimd::simd<uint32_t, 128> bj = esimd::slm_block_load<uint32_t, 128>(static_cast<uint32_t>(4096 + j * 512));
            const esimd::simd<qsa_bf16, 256> b = bj.template bit_cast_view<qsa_bf16>();
            auto run_h = [&](esimd::simd<float, 128> &acc, int h) SYCL_ESIMD_FUNCTION {
              esimd::simd<qsa_bf16, 128> a;
#pragma unroll
              for (int m = 0; m < 8; ++m) a.template select<16, 1>(m * 16) = iq_reg.template select<16, 1>((m * kIH + h) * kID + j * 16);
              acc = xmx::dpas<8, 8, float, float, qsa_bf16, qsa_bf16>(acc, b, a);
            };
            run_h(acc0, 0);
            run_h(acc1, 1);
            run_h(acc2, 2);
            run_h(acc3, 3);
          }
          acc0.merge(esimd::simd<float, 128>(0.f), acc0 < 0.f);
          acc1.merge(esimd::simd<float, 128>(0.f), acc1 < 0.f);
          acc2.merge(esimd::simd<float, 128>(0.f), acc2 < 0.f);
          acc3.merge(esimd::simd<float, 128>(0.f), acc3 < 0.f);
          esimd::simd<float, 128> acc_sum = acc0 + acc1 + acc2 + acc3;
          acc_sum *= inv;
          esimd::simd<uint32_t, 128> keys = acc_sum.template bit_cast_view<uint32_t>() & 0x7FFFFFFFu;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            const int r = r_item + m;
            if (r >= seg_end) break;
            const esimd::simd<uint32_t, 16> kr = keys.template select<16, 1>(m * 16);
            uint32_t *dst = out0 + static_cast<size_t>(r) * stride + bg;
            if (bg + 16 <= stride) {
              esimd::block_store<uint32_t, 16>(dst, kr);
            } else {
              for (int k = 0; k < 16 && bg + k < stride; ++k) dst[k] = kr[k];
            }
            if (tm0) {
              esimd::simd<uint32_t, 16> km = kr;
              km.merge(esimd::simd<uint32_t, 16>(0u), (bg + lane16) >= blk_bound);
              tm0[static_cast<size_t>(r) * tm_stride + (bg / kKTile)] = esimd::hmax<uint32_t>(km);
            }
          }
        }
      });
}

}  // namespace xenithium::kernels
