// Xenithium · the decode MoE's routed-expert launches over GGUF IQ card blobs (MoeShape::iq; moe_iq.cpp).
// Private to the moe family: moe.cpp calls them from moe_decode, the tests and the bench call them alone.
#pragma once

#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {

// One configuration of the IQ launches. 0 = the default. The tests sweep them.
// lookup: grid-table reads, 1 = global 32-bit gathers, 2 = global 64-bit gathers, 3 = the table in SLM,
// 4 = the table in SLM with 64-bit gathers (gate_up only), 5 = the table in registers (iq2_xxs gate_up, iq3_xxs down).
// Default: gate_up 2,2 (iq3_s 5,2); down iq3_xxs 3,2 (iq4_xs has one form).
// signs: 1 = 16-entry register table, 2 = multiply / mask arithmetic.
// rows: weight rows per work-item (gate_up 8 or 16; DeepSeek's 5-block down 2, 4 or 8). nb: super-blocks per
// work-item along k (down: 2 or 4). groups: row groups per down work-group (iq_dn_groups: 16 on GLM's 512-column card
// shard, else 4; XEN_IQ_DN=0,0,0,0,4 = the 4-group grid there).
// hot: 1 = the route record holds MoeRoute::hot (moe_decode's route launch wrote it): the launches may take the 6R grid
// (XEN_IQ_GRID6). Not read from the env.
struct IqConfig {
  int lookup = 0, signs = 0, rows = 0, nb = 0, groups = 0, hot = 0;
};
// def with the fields that env `name` gives ("lookup,signs,rows,nb,groups"): moe_iq_gate_up reads XEN_IQ_GU, moe_iq_down XEN_IQ_DN.
IqConfig iq_config_from_env(const char *name, IqConfig def);

// gate_up of the routed slots [0, live) of the route record: h[slot][row][0, inter_c) = bf16(silu(min(g, c)) clamp(u, -c, c)),
// rows packed by the slot's mask. The shared slot is not computed. kM: the step's row shape (h layout [slot][kM][HW]).
// x bf16 [kM][hidden].
// Default: x is pre-quantised by a small launch first (into the shared slot's sc.partial rows: the shared down writes them later);
// XEN_IQ_PREQ=0: every work-item quantises its own range (tests). pre (optional): the first launch's event (timing).
// XEN_IQ_HPQ=1 (default off; GLM's h rows, iq_h_pq_fused): the epilogue also writes each h row's pre-quantised record, so
// moe_iq_down launches no pre-quant: a moe_iq_down that runs with XEN_IQ_HPQ on needs the h rows of a moe_iq_gate_up
// that ran with it on, unchanged.
sycl::event moe_iq_gate_up(sycl::queue &q, const MoeShape &s, int kM, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, int live,
                           IqConfig cfg = {}, sycl::event *pre = nullptr);
// down of the routed slots [0, live): partial[slot][row][0, hidden) = h . W_down over this card's k range (fp32).
// Default: h is pre-quantised into the unused columns of its h rows (when HW >= 1.5625 inter_c): by moe_iq_gate_up's
// epilogue (XEN_IQ_HPQ), else by a small launch first.
sycl::event moe_iq_down(sycl::queue &q, const MoeShape &s, int kM, int rows, const MoeWeights &w, const MoeScratch &sc, int live, IqConfig cfg = {},
                        sycl::event *pre = nullptr);

// moe_rows (prompts): gate_up and down of every entry of the call's expert list (MoeRowsScratch seg / seg_n / row: at
// most max_segs segments; with max_blks > 0 and sc.blk / blk_n set, the block list: at most max_blks blocks).
// h bf16 [list position][inter_local]; y bf16 [list position][hidden] = this card's partial of y_e (rounded to bf16, as
// moe_rows' int4 path). An expert with a null blob in w.blobs is skipped.
// Default: the DPAS kernels (moe_iq_rows.cpp, bf16 activations), a work-group per block, else per segment.
// XEN_IQ_ROWS=dp4a: the decode kernels' list form (int8 activations, segments only).
sycl::event moe_iq_rows_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                int max_blks = 0);
sycl::event moe_iq_rows_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc, int max_blks = 0);
// The DPAS kernels (xenithium_kernels_xl): max_lst entries of the block list (blocks) or the segment list.
// blk_rows: the block list's most rows per block, 32 (kMoeBlkRows) or 64 (moe_rows_picks' large blocks).
sycl::event moe_iq_rows_gate_up_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                     bool blocks, int blk_rows = kMoeBlkRows);
sycl::event moe_iq_rows_down_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const MoeWeights &w, const MoeRowsScratch &sc, bool blocks,
                                  int blk_rows = kMoeBlkRows);

}  // namespace xenithium::kernels
