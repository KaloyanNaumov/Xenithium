// Xenithium · the tile form of the QSA prefill attention on integer XMX (qsa_pf_xmx_tiles.cpp), for int8-v4 KV at 6, 8
// or 12 q heads per kv head. qsa.cpp's attn_tpw routes the prefill's tiling here (kQsaPfTiles per work-group, no tree,
// no split by tokens) when QsaScratch::prefill_attn is xmx and qsa_rows did not take the row form (qsa_pf_xmx.hpp); the
// decode keeps its own instance and bits. The partials are attn<KV, grp, kQsaPfTiles>'s (sc.part: o, max, sum per
// (row, kv head, tile group, q head)), so merge folds them unchanged.
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// rows: the batch's rows; hkv: kv heads on this card; grp: q heads per kv head on this card (qsa_pf_xmx_heads: 8, or 6
// in the kernel's 8 lanes); rec / rstride / seg_rows: the rows' positions and slots (rows.hpp seg_row); qrows:
// [rows][hkv x grp][256] (rotated, as the K codes); sel / sel_n: the rows' selected blocks; qcodes:
// [rows][hkv][kQsaPfXmxQcodeBytes] scratch (QsaScratch::xmx_qcodes); part: the partials, grp per tile group. Launches
// q's codes, then the attention, in order on q.
sycl::event qsa_attn_pf_xmx_tiles(sycl::queue &q, int rows, int hkv, int grp, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                                  const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes, float *part, int form = 0);
// form: 0 the 24-bit codes of q and P (the default kernel); at 12 q heads per kv head also 1 (16-bit codes of q and P: two s8 x s8 passes and
// two u8 x s4 passes) and 2 (16-bit q, 8-bit P: two s8 x s8 passes, one u8 x s4 pass). The codes keep the most significant digits of the 24-bit
// ones, P's rounded to them (qsa_pf_xmx_form of QsaPrefillAttn).

}  // namespace xenithium::kernels
