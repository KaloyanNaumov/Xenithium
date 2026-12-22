// Xenithium · the prompt's QSA indexer score in 2-D tiles from the 256-GRF device library (qsa_score_xl.cpp), with the
// per-16-key tile maxima the tile-pruned exact select reads (qsa.cpp, XEN_QSA_PF_SCORE_XL). From b-line (nxtlvlyt,
// f7577af5: qsa_score_rows_xl). Private to src/kernels.
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// The keys of `rows` prompt rows (layout rec / rstride / seg_rows, rows.hpp) over blocks [0, blk_bound): one work-group =
// 64 query rows (8 items x 8 rows, the indexer queries in registers) x 256 pooled keys (16 pages' worth of 16 keys,
// staged in SLM). Each key is score's own: per indexer head relu(q . k), the heads summed in order, / sqrt(128), the
// sign bit cleared, from the same bf16 DPAS over the same 16-dim steps. out: [rows][stride] as score<false>'s.
// tm (optional): tm[r][t] = the largest key of row r's 16-key tile t (keys at or past blk_bound count 0), tm_stride
// >= ceil(blk_bound / 16). bf16 indexer keys only (QsaCache::kc; not index_i8()).
sycl::event qsa_score_rows_xl(sycl::queue &q, int rows, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, int blk_bound,
                              const qsa_bf16 *iq, int stride, uint32_t *out, uint32_t *tm, int tm_stride);

}  // namespace xenithium::kernels
