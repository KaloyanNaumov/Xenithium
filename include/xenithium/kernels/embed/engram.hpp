// Xenithium · DeepSeek-V4.1 n-gram table ("Engram") decode block: adds the table rows to the 4 residual streams before the
// attention mix of a table layer (1 and 14). Every card runs it on its own copy (the residual streams are replicated).
//
// Semantics (llama.cpp deepseek41.cpp build_engram), per token, the residual's S streams of H:
//   e        = the token's 24 table rows of this layer (24 x 256 = E), bf16 (host: arch::deepseek41::EngramTable)
//   [key|v]  = e . Wkv^T                                   key: S x H, v: H (one value for every stream), fp32
//   per s:   d = sum_i(rms(x_s)_i rms(key_s)_i gate_s,i) / sqrt(H)      rms(y) = y / sqrt(mean(y^2) + eps), no weight
//            g = sigmoid(sign(d) sqrt(max(|d|, 1e-6)))                  sign(0) = +1 (copysign)
//            x_s = bf16(x_s + v g)
// Everything after the rows is fp32 up to the store of x_s. The host reference is engram_ref.hpp.
//
// Launches: kv GEMM (int8, dense_gemm), gate-and-add (one work-group per (row, stream)). The step's rows come from the
// host (pinned) first; for the decode step use kernels::ple_wait_rows (ple.hpp: it spins on the step's number, then copies
// the rows) and pass emb_host = null.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::kernels {

using engram_bf16 = sycl::ext::oneapi::bfloat16;

struct EngramShape {
  int hidden = 5120, streams = 4, emb = 6144;
  float eps = 1e-20f;
  int width() const { return streams * hidden; }  // residual channels
  int kv_n() const { return width() + hidden; }    // key rows of each stream, then value rows
};

struct EngramWeights {
  DenseWeights kv;              // [S*H + H][E] (engram_kv: keys of stream 0..S-1, then the value)
  const float *gate = nullptr;  // [S][H] (engram_gate)
};

struct EngramScratch {
  engram_bf16 *emb = nullptr;  // [row_shape(rows)][E] the step's rows (device)
  float *kv = nullptr;         // [row_shape(rows)][kv_n]
};

struct EngramEvents {
  sycl::event up, kv, gate;
};

// emb_host: the rows (pinned host bf16 [rows][E]), copied into sc.emb first; null = sc.emb holds them already.
// res: the residual streams bf16 [rows][S][H], updated in place. rows 1..kMaxRows.
EngramEvents engram_add(sycl::queue &q, const EngramShape &s, int rows, const engram_bf16 *emb_host, const EngramWeights &w,
                        const EngramScratch &sc, engram_bf16 *res, int kv_ks = 0);

}  // namespace xenithium::kernels
