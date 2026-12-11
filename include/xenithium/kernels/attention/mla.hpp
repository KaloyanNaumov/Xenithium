// Xenithium · MLA + DSA (GLM-5.3-Flash's attention layers 3, 7, ..., 43): multi-head latent attention over the tokens a
// pooled-key indexer selects, decode (rows 1..rows_cap of one or more sequences), one card's q heads.
//
// Semantics (llama.cpp glm5-next build_dsa_layer / build_kpool_select), per token at position p (rows r = 0..R-1 sit at
// their segment's position + j, rows.hpp). x is the block input (attn_norm already applied). bf16() = round to nearest
// even; the host reference mla_ref_step with bf16_points rounds at the same places (mla_ref.hpp).
//   [qa | kv]   = x . Wa^T                                     (q_a 1536 | kv_a 512; replicated)
//   qr          = bf16(rmsnorm(qa) q_norm)                     eps 1e-5, fp32 math
//   lat         = bf16(rmsnorm(kv) kv_norm)                    the token's latent: key and value of every head
//   [ik|g|w]    = x . Wia^T                                    (indexer key 128 | pool gate 128 | head weights 32)
//   key         = bf16(layernorm(ik) ik_w + ik_b)              eps 1e-6;  gate = bf16(g);  iw = w / 64 (fp32)
//   pool b      tokens 4b .. 4b+3, complete at p = 4b + 3:  kc[b][d] = bf16(sum_j softmax_j(gate_j[d] + ape[j][d]) key_j[d])
//   q_h         = bf16(qr . Wqb_h^T)                           this card's heads h (256 values each)
//   qabs_h      = bf16(Wkb_h . q_h)                            512 values: q in the latent space (attn_k_b)
//   iq          = bf16(qr . Wiqb^T)                            32 heads x 128 (replicated)
//   score(b)    = sum_h max(iq_h . kc[b], 0) iw_h              fp32, the complete pools b < nblk = (p + 1) / 4
//   select      the top 512 pools by score (ties: lowest pool; all of them when nblk <= 512), then the open pool's
//               tail 4 nblk .. p: <= 2,051 tokens. Below 2,052 positions that is every token 0 .. p.
//   attn        ol_h = bf16(softmax(qabs_h . lat_t / 16) . lat_t) over the selected tokens t (fp32)
//   out_h       = bf16(Wvb_h . ol_h)                           256 values (attn_v_b)
//   out         = [out_h] . Wo^T: per card a k slice -> fp32 partial, two-card sum (wire.hpp)
// Both cards compute the indexer and the selection from replicated weights in a fixed order: the same bits.
//
// Cache (one layer, one card; every card holds every token): pages of 64 tokens named by a per-slot device page table
// (logical page -> physical page). One page id names the latent rows [64][512] bf16 and the pooled keys [16][128] bf16 of
// its 64 tokens. With MlaCache::lat8 (XEN_MLA_INT8, the default; the format is in mla_ref.hpp) the latent rows are int8
// codes [64][512] with one fp16 scale per token [64]: prep rounds the latent to bf16 as before, then stores its codes
// and scale; the attention widens 16 codes x scale into the bf16 tile that serves the scores and P V. The ring holds the raw [key | gate] rows of each slot's last 16 positions (by position % 16): a pool
// reads its first members from it when they are older than the step. A row reads only positions <= its own, all
// written before they are read (prep runs first). A rejected speculative row's state is rewritten when the real token at
// its position comes. The ring is right for a step that starts at position p only when no earlier write reached
// position (p & ~3) + 16 or later (a step that starts inside a longer earlier step, e.g. after rejected speculative rows):
// else call mla_store from p & ~3 first.
//
// Launches: Wa GEMM (int8), Wia GEMM (bf16), prep (norms, cache writes, pooling), Wqb GEMM, absorb (q_h -> qabs_h),
// Wiqb GEMM + score (iq rounds to bf16 there) + select (only when a row can have more than 512 complete pools), attn
// (64-token tiles x 8 or 16 heads, DPAS), merge (LSE over tiles; also the ring copy of the step's key | gate rows),
// expand (Wvb), Wo GEMM, pair_reduce.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/mla_ref.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {

using mla_bf16 = sycl::ext::oneapi::bfloat16;

struct MlaShape {
  int hidden = 4096, heads = 64, q_rank = 1536, latent = 512, qk_dim = 256;
  int idx_heads = 32, idx_dim = 128, idx_topk = 2048, idx_pool = 4;
  int cards = 2, card = 0;
  int rows_cap = kStepRows32;
  float eps = 1e-5f, idx_eps = 1e-6f;  // the RMSNorms, the indexer key's LayerNorm
  int hq() const { return heads / cards; }                  // this card's q heads
  int a_n() const { return q_rank + latent; }               // Wa rows: q_a | kv_a
  int ia_n() const { return 2 * idx_dim + idx_heads; }      // Wia rows: key | gate | head weights
  int q_n() const { return hq() * qk_dim; }                 // Wqb rows (this card)
  int iq_n() const { return idx_heads * idx_dim; }          // Wiqb rows
  int o_k() const { return hq() * qk_dim; }                 // Wo columns (this card)
};

// Per-head matrices [hq][n][k], row-major (the safetensors layout of attn_k_b / attn_v_b, this card's heads):
// int8 codes with one fp32 scale per (head, row) in scale[h * n + row], or bf16 (scale null).
struct MlaHeadWeights {
  const void *w = nullptr;
  const float *scale = nullptr;
  DenseKind kind = DenseKind::i8;
  int n = 0, k = 0;
};

struct MlaWeights {
  DenseWeights a;     // [q_a 1536 | kv_a 512] x hidden (replicated)
  DenseWeights ia;    // [indexer key 128 | pool gate 128 | head weights 32] x hidden (replicated)
  DenseWeights qb;    // [hq x 256] x q_rank: this card's heads of attn_q_b
  DenseWeights iqb;   // [32 x 128] x q_rank: indexer.attn_q_b (replicated)
  MlaHeadWeights kb;  // [hq][512][256] attn_k_b
  MlaHeadWeights vb;  // [hq][256][512] attn_v_b
  DenseWeights o;     // [hidden][hq x 256]: this card's k slice of attn_output
  const float *q_norm = nullptr, *kv_norm = nullptr;  // [1536], [512]
  const float *ik_w = nullptr, *ik_b = nullptr;       // [128] indexer.k_norm weight, bias
  const float *ape = nullptr;                         // [4][128] indexer_compressor_ape
};

// The sequences' state for one layer on this card. Pools are indexed by physical page and shared by every slot; each
// slot (rows.hpp) has its own page table row and ring.
struct MlaCache {
  mla_bf16 *lat = nullptr;          // [pages][64][512] the bf16 latent; null with lat8
  int8_t *lat8 = nullptr;           // [pages][64][512] the int8 latent's codes; null with lat
  sycl::half *lscale = nullptr;     // [pages][64] the codes' scale per token (with lat8)
  mla_bf16 *kc = nullptr;          // [pages][16][128] pooled keys: pool b at page b / 16, row b % 16
  mla_bf16 *ring = nullptr;         // [slots][16][256] raw key | gate, row position % 16
  const int32_t *pages = nullptr;   // [slots][slot_pages]: logical page -> physical page (device)
  int max_tokens = 0;               // capacity per slot: logical pages x 64
  int slot_pages = 0;               // page table ints per slot (0: one slot)
};
size_t mla_page_lat_elems();  // 64 x 512
size_t mla_page_kc_elems();   // 16 x 128
// The latent buffers of a cache of `pages` pages from alloc(bytes): codes and scales (int8), or bf16 values.
template <typename Alloc>
void mla_alloc_latent(MlaCache &c, size_t pages, bool int8, Alloc &&alloc) {
  if (int8) {
    c.lat8 = static_cast<int8_t *>(alloc(pages * mla_page_lat_bytes(true)));
    c.lscale = static_cast<sycl::half *>(alloc(pages * mla_page_scale_bytes(true)));
  } else {
    c.lat = static_cast<mla_bf16 *>(alloc(pages * mla_page_lat_bytes(false)));
  }
}
// Pages [dst, dst + n) get the latent rows (bf16, or codes and scales) and the pooled keys of pages [src, src + n).
void mla_copy_pages(sycl::queue &q, const MlaCache &c, size_t dst, size_t src, size_t n);

// Decode scratch for R = rows_cap rows (the GEMM outputs hold row_shape(rows) rows).
struct MlaScratch {
  float *ya = nullptr;        // [R][a_n]
  float *yi = nullptr;        // [R][ia_n]
  mla_bf16 *qr = nullptr;     // [R][q_rank]
  float *yq = nullptr;        // [R][q_n]
  float *yiq = nullptr;       // [R][iq_n]
  mla_bf16 *qabs = nullptr;   // [R][hq][512]
  mla_bf16 *kg = nullptr;     // [R][256] the step rows' key | gate (copied to the ring after prep)
  float *iw = nullptr;        // [R][32]
  int32_t *nblk = nullptr;    // [R] complete pools per row
  uint32_t *score = nullptr;  // [R][mla_score_words(max_tokens) / R] order keys (mla_score_key)
  uint32_t *cand_key = nullptr;  // [R][16][512] chunk candidates (contexts above 16,384 pools x 4 tokens / 16)
  int32_t *cand_id = nullptr;    // [R][16][512]
  int32_t *cand_n = nullptr;     // [R][16]
  int32_t *sel = nullptr;     // [R][512] selected pools, ascending
  int32_t *sel_n = nullptr;   // [R]
  float *part = nullptr;      // mla_part_floats(s, R): per (row, head group, tile) o[8][512] | max[8] | sum[8]
  mla_bf16 *ol = nullptr;     // [R][hq][512] attended latents
  mla_bf16 *attn = nullptr;   // [R][o_k] head outputs = Wo input
  float *partial = nullptr;   // [R][hidden]
};
size_t mla_score_words(int max_tokens, int rows);
size_t mla_part_floats(const MlaShape &s, int rows);

struct MlaStep {
  const int32_t *pos = nullptr;  // device word: position of row 0; or segment records (rows.hpp)
  int pos_bound = 0;             // host bound: every row's position < pos_bound <= cache.max_tokens (grid sizes)
  int stride = 0;                // ints between segment records (kSegRec), 0 = a bare position word
  int seg_rows = 0;              // rows per segment (0 = one segment)
};

struct MlaEvents {
  sycl::event a, ia, prep, qb, iqb, absorb, score, select, attn, merge, expand, o, reduce;
};

// x bf16 [row_shape(rows)][hidden]; out bf16 [rows][hidden] (both cards get the same bits). rows 1..rows_cap.
// wire: null with one card. Each row computes what a step of its own sequence alone computes for it, bit for bit.
MlaEvents mla_decode(sycl::queue &q, const MlaShape &s, int rows, const mla_bf16 *x, const MlaWeights &w, const MlaCache &c,
                     const MlaStep &step, const MlaScratch &sc, const PairWire *wire, int wire_parity, mla_bf16 *out);
// mla_decode's cache writes only (the Wa / Wia GEMMs and prep), bit for bit what mla_decode stores for these rows.
MlaEvents mla_store(sycl::queue &q, const MlaShape &s, int rows, const mla_bf16 *x, const MlaWeights &w, const MlaCache &c,
                    const MlaStep &step, const MlaScratch &sc);

}  // namespace xenithium::kernels
