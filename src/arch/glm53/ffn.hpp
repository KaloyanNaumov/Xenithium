// Xenithium · glm53 dense SwiGLU FFN (layers 0-2), one card's half of the inner columns, decode rows.
// Semantics (llama.cpp glm5-next, ggml_swiglu_clamp with limit c = swiglu_clamp):
//   [g | u] = x . [Wgate_c | Wup_c]^T              int8 dense_gemm, this card's inter / 2 columns of each
//   h       = bf16(silu(min(g', c)) x clamp(u', -c, c)), g' = bf16(g), u' = bf16(u)    (fp32 math)
//   part    = h . Wdown_c^T                         int8 dense_gemm on this card's k slice -> fp32 partial
//   out     = bf16(part_0 + part_1)                 pair_reduce: both cards hold the same out
#pragma once

#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::glm53 {

struct FfnWeights {
  kernels::DenseWeights gu;    // [gate_c | up_c][hidden]: n = 2 inter_c
  kernels::DenseWeights down;  // [hidden][inter_c]: this card's k slice
};

// row_shape(rows) rows each (the GEMMs read and write that many).
struct FfnScratch {
  float *gu = nullptr;                          // [rows][2 inter_c]
  sycl::ext::oneapi::bfloat16 *h = nullptr;     // [rows][inter_c]
  float *partial = nullptr;                     // [rows][hidden]
};

struct FfnSet {
  int inter_c = 0;  // inner columns per card
  float act_clamp = 0;
  std::vector<std::vector<FfnWeights>> w;  // [card][layer], set at the dense-FFN layers only
  static FfnSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

// x bf16 [row_shape(rows)][hidden]; out bf16 [rows][hidden]. wire: the two-card sum; parity alternates per call on it.
sycl::event ffn_decode(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const FfnWeights &w, int inter_c, float act_clamp,
                       const FfnScratch &sc, const kernels::PairWire *wire, int parity, sycl::ext::oneapi::bfloat16 *out);

}  // namespace xenithium::arch::glm53
