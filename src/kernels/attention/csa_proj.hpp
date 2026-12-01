// Xenithium · DeepSeek-V4.1 CSA: the weight projections of csa_prep and csa_decode (csa.hpp), internal to the kernels
// library. csa.cpp (the window ring, the norms, the rope, the attention, the merge) calls them in this order:
//   csa_prep:   csa_proj_a, then prep (norms, rope, window write)
//   csa_decode: csa_proj_q, then attention and merge (-> sc.ol), then csa_proj_out
// Each call checks its own weights. The results must be the same bits on both cards where csa.hpp says so (out).
#pragma once

#include "xenithium/kernels/attention/csa.hpp"

namespace xenithium::kernels {

// sc.ya [rows][q_rank + 512] fp32 = x . Wa^T (w.a: [q_a | kv] x hidden).
sycl::event csa_proj_a(sycl::queue &q, const CsaShape &s, int rows, const csa_bf16 *x, const CsaWeights &w, const CsaScratch &sc);

// sc.yq [rows][hq x 512] fp32 = sc.qr . Wqb^T (w.qb: this card's heads).
sycl::event csa_proj_q(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int rows, const CsaWeights &w, const CsaScratch &sc);

// sc.oa [rows][ng x o_rank] bf16 = per group g: Woa rows g o_rank .. . sc.ol[r][g 4096 ..] (the 8 heads of g);
// sc.partial [rows][hidden] fp32 = sc.oa . Wob^T; out bf16 = the pair sum of the partials (wire null: one card).
struct CsaProjOut {
  sycl::event oa, ob, reduce;
};
CsaProjOut csa_proj_out(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int rows, const CsaWeights &w, const CsaScratch &sc,
                        const PairWire *wire, int wire_parity, csa_bf16 *out);

}  // namespace xenithium::kernels
