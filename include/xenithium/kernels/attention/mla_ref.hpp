// Xenithium · MLA + DSA constants and the host reference (host-only: no SYCL). The semantics are in mla.hpp.
// Built with precise floating point (xenithium_pack).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

// Kernel constants (GLM-5.3-Flash; mla_decode refuses other shapes).
inline constexpr int kMlaLat = 512;        // latent values per token (key = value)
inline constexpr int kMlaQk = 256;         // q head dim before the absorb, head output dim after the expand
inline constexpr int kMlaIdxHeads = 32;    // indexer q heads
inline constexpr int kMlaIdxDim = 128;     // indexer head dim
inline constexpr int kMlaPool = 4;         // tokens per pooled index key
inline constexpr int kMlaTopPools = 512;   // index_topk / pool
inline constexpr int kMlaMaxSel = kMlaTopPools * kMlaPool + kMlaPool - 1;  // 2,051 tokens
inline constexpr int kMlaPage = 64;        // tokens per cache page
inline constexpr int kMlaPagePools = kMlaPage / kMlaPool;  // 16 pooled keys per page
inline constexpr int kMlaRing = 16;        // raw [key | gate] rows kept per slot (by position % 16)
inline constexpr int kMlaRingRow = 2 * kMlaIdxDim;  // bf16 per ring row: key | gate
inline constexpr int kMlaTile = 64;        // attention tokens per work-group
inline constexpr int kMlaTiles = (kMlaMaxSel + kMlaTile - 1) / kMlaTile;  // 33
inline constexpr int kMlaHeadGroup = 8;    // q heads per attention work-group (one DPAS row block)
inline constexpr float kMlaIdxScale = 0.015625f;  // 1 / sqrt(idx_heads x idx_dim): the head weights' scale

// Order-preserving key of an fp32 score (larger score = larger key; the select takes the largest keys).
inline uint32_t mla_score_key(uint32_t bits) { return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u); }

// ---- the latent's format in the cache --------------------------------------------------------------
// XEN_MLA_INT8 (default 1): a token's 512 latent values are int8 codes with one fp16 scale (514 B per token and layer in
// place of the 1,024 B of bf16). 0: bf16 values. The codes of a token come from its bf16 latent b (mla.hpp):
//   scale = fp16(amax x kMlaI8Inv)                 amax = the largest |b|; fp16() rounds to nearest even
//   code  = clip(rne(b x (1 / scale)), -127, 127)  fp32 math; a zero scale (a zero row, or amax below fp16's range)
//                                                  gives zero codes
//   the attention reads bf16(code x scale) as the key and as the value (code x scale is exact in fp32).
// A value is within half a code step of b while the scale is a normal fp16 (amax >= 0.0078; below, the top codes clip).
// The pooled index keys and the ring stay bf16.
inline bool mla_int8() { return !util::env_text("XEN_MLA_INT8").value_or("").starts_with('0'); }
inline constexpr float kMlaI8Inv = 1.f / 127.f;
// Bytes of one page's latent rows, of its scales (none with bf16), and of one token's latent with its scale.
constexpr size_t mla_page_lat_bytes(bool int8) { return static_cast<size_t>(kMlaPage) * kMlaLat * (int8 ? 1 : 2); }
constexpr size_t mla_page_scale_bytes(bool int8) { return int8 ? static_cast<size_t>(kMlaPage) * 2 : 0; }
constexpr size_t mla_lat_token_bytes(bool int8) { return (mla_page_lat_bytes(int8) + mla_page_scale_bytes(int8)) / kMlaPage; }
// b [512] bf16 values -> codes [512]; returns the scale's fp16 bits.
uint16_t mla_lat_quant(const float *b, int8_t *codes);
// bf16(code x scale): the value the attention reads.
float mla_lat_value(int8_t code, uint16_t scale_bits);

// ---- host reference ------------------------------------------------------------------------------
// One layer's weights as fp32 values, all heads, in the safetensors order ([out][in]; GGUF dims reversed).
struct MlaRefWeights {
  int hidden = 4096, heads = 64, q_rank = 1536;
  float eps = 1e-5f, idx_eps = 1e-6f;
  const float *q_a = nullptr;      // [q_rank][hidden]            attn_q_a
  const float *q_norm = nullptr;   // [q_rank]                    attn_q_a_norm
  const float *q_b = nullptr;      // [heads x 256][q_rank]       attn_q_b
  const float *kv_a = nullptr;     // [512][hidden]               attn_kv_a_mqa
  const float *kv_norm = nullptr;  // [512]                       attn_kv_a_norm
  const float *k_b = nullptr;      // [heads][512][256]           attn_k_b
  const float *v_b = nullptr;      // [heads][256][512]           attn_v_b
  const float *o = nullptr;        // [hidden][heads x 256]       attn_output
  const float *ik = nullptr;       // [128][hidden]               indexer.attn_k
  const float *ik_w = nullptr;     // [128]                       indexer.k_norm.weight
  const float *ik_b = nullptr;     // [128]                       indexer.k_norm.bias
  const float *gate = nullptr;     // [128][hidden]               indexer_compressor_gate
  const float *ape = nullptr;      // [4][128]                    indexer_compressor_ape
  const float *proj = nullptr;     // [32][hidden]                indexer.proj
  const float *iq_b = nullptr;     // [32 x 128][q_rank]          indexer.attn_q_b
};

// The cache of one sequence, filled position by position by mla_ref_step.
struct MlaRefState {
  std::vector<float> lat;     // [positions][512] (lat_i8: the values the attention reads, mla_lat_value of the codes)
  std::vector<int8_t> lat8;   // [positions][512] int8 codes (lat_i8 only)
  std::vector<uint16_t> lscale;  // [positions] fp16 scale bits (lat_i8 only)
  std::vector<float> key;     // [positions][128] indexer keys after the LayerNorm
  std::vector<float> gate;    // [positions][128] pool gate logits
  std::vector<float> pooled;  // [pools][128] pooled keys of the complete pools
  int n = 0;                  // positions stored
};

// Intermediate values of one step (for tests against llama.cpp dumps and the device kernel).
struct MlaRefTrace {
  std::vector<float> q_resid;    // [q_rank] rmsnorm(q_a x) w        (llama.cpp q_resid)
  std::vector<float> kv_cmpr;    // [512]                           (kv_cmpr)
  std::vector<float> iw;         // [32] scaled head weights        (indexer_weights)
  std::vector<float> score;      // [nblk] pool scores              (indexer_score, visible pools)
  std::vector<int> pools;        // selected pools, ascending
  std::vector<int> tokens;       // attended positions, ascending
  std::vector<float> kqv;        // [heads x 256] head outputs      (kqv_out)
  std::vector<float> out;        // [hidden]                        (attn_out)
};

// Options of the reference.
//   bf16_points: round to bf16 where mla_decode rounds (mla.hpp); false = plain fp32 (llama.cpp's f32 graph).
//   lat_i8: with bf16_points, the int8 latent of a cache with MlaCache::lat8 (the format above).
//   head0, nheads: the q heads whose output enters `out` (a card's half: hq c, hq); all others still run the indexer.
//   lc_cpu: llama.cpp's CPU rounding instead (the golden dumps; GLM-5.3-Flash UD-IQ2_XXS types): the activations of the
//     Q5_K matrices (q_a, o) round to Q8_K, those of the Q8_0 matrices (kv_a, indexer k / gate / q_b, q_b, k_b, v_b)
//     to Q8_0, proj (F32) none; the f16 cache rounds latents, index keys, gates and pooled keys to f16; flash attention
//     rounds q_absorbed to f16.
struct MlaRefOpts {
  bool bf16_points = false;
  bool lat_i8 = false;
  bool lc_cpu = false;
  int head0 = 0, nheads = -1;  // -1 = all heads
};

// One token at position st.n: stores its latent and index rows, completes its pool when (p + 1) % 4 == 0, selects and
// attends, writes out[hidden] (the attention block output before the residual). trace may be null.
void mla_ref_step(const MlaRefWeights &w, const float *x, MlaRefState &st, float *out, MlaRefTrace *trace = nullptr,
                  const MlaRefOpts &opt = {});

// The cache writes of mla_ref_step only (latent, index rows, the pool it completes): the state a step needs from
// earlier positions.
void mla_ref_store(const MlaRefWeights &w, const float *x, MlaRefState &st, const MlaRefOpts &opt = {});
// Keeps positions [0, n): what a fork at n copies, and the state before the real tokens overwrite rejected rows.
void mla_ref_truncate(MlaRefState &st, int n);

// Top-k of scores (ties: lowest index), ascending ids; all of them when n <= k.
std::vector<int> mla_ref_select(const float *score, int n, int k);
// Attended positions of a row at position p from its selected pools (nblk = (p + 1) / 4): the pools' 4 tokens each, then
// the open pool's tail 4 nblk .. p.
std::vector<int> mla_ref_tokens(const std::vector<int> &pools, int p);

}  // namespace xenithium::kernels
