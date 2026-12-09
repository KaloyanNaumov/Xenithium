// Xenithium · DeepSeek-V4.1 CSA attention: constants, layer roles and the fp32 host reference (host-only: no SYCL).
// The math follows llama.cpp's deepseek41 graph (LC 66f88db0f, src/models/deepseek41.cpp build_attention41):
//   q  = rope(wq_b . rmsnorm(wq_a x) w)              [heads][512], rope on the last 64 dims (adjacent pairs)
//   kv = rope(rmsnorm(wkv x) w)                      [512], the window key and value of position p
//   a kv-source layer adds one compressed row when (p + 1) % ratio == 0:
//     comp = rmsnorm(sum_j v_j softmax_j(s_j)) w      v = comp_wkv x, s = comp_wgate x (ratio 2) or 0 (ratio 1)
//     ik   = rmsnorm(indexer_attn_k . comp) w         from comp before the rope
//     row  = [rope(comp) | rope(ik)] at the block's first position (640 values)
//   an index-source layer scores the visible rows: sum_h max(ik . iq_h, 0) iw_h, iq = rope(idx_q_b . qr) [32][128],
//     iw = proj x / 64, and keeps the top 512 (the candidate source first keeps the top blocks of 8 rows by their best
//     score, with the newest block pinned; later index sources score inside those blocks only)
//   attention: keys = window positions p-127 .. p + the selected rows' latents, key = value, scale 1/sqrt(512), one
//     sink logit per head in the softmax denominator; then the inverse rope, wo_a per group of 8 heads, wo_b.
#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::kernels {

inline constexpr int kCsaLat = 512;                    // head dim; key = value; latent of a compressed row
inline constexpr int kCsaRot = 64;                     // rotary dims, the last 64 of a head or of an index key
inline constexpr int kCsaIdxHeads = 32;                // indexer q heads
inline constexpr int kCsaIdxDim = 128;                 // indexer head dim
inline constexpr int kCsaRow = kCsaLat + kCsaIdxDim;   // 640 values per compressed row: [latent | index key]
inline constexpr int kCsaWin = 128;                    // window: a key at q is visible to p when p - q < 128
inline constexpr int kCsaHeadGroup = 8;                // q heads per wo_a group

// ggml's rope parameters of one layer (ggml_rope_ext). Ratio-0 layers: plain rope. Others: YaRN with the compress base.
struct CsaRope {
  float base = 10000.f, freq_scale = 1.f, ext_factor = 0.f, attn_factor = 1.f, beta_fast = 0.f, beta_slow = 0.f;
  int n_ctx_orig = 0;
};
CsaRope csa_rope_plain(float base);
// attn_factor cancels YaRN's magnitude scale (llama.cpp dsv4_rope_attn_factor), so cos^2 + sin^2 = 1 up to rounding.
CsaRope csa_rope_yarn(float base, float factor, float beta_fast, float beta_slow, int n_ctx_orig);
// cos and sin (fp32) of the 32 rotary pairs at position pos, computed as ggml's CPU rope computes them.
void csa_rope_cs(const CsaRope &r, int pos, float *cos32, float *sin32);

// The role of one layer (llama.cpp hparams dsv41_kv_src / dsv41_topk_src).
struct CsaLayer {
  int ratio = 0;      // 0 = window only; 1 or 2 = tokens per compressed row
  int kv_src = -1;    // the layer whose compressed rows this layer reads (itself: it writes them)
  int topk_src = -1;  // the layer whose selection this layer uses (itself: it scores the rows)
};
// The roles from the GGUF arrays: each compressed layer uses the latest kv and index source at or before it.
// Throws on the cases llama.cpp's loader refuses.
std::vector<CsaLayer> csa_layers(const std::vector<int> &ratios, const std::vector<int> &kv_sources, const std::vector<int> &index_sources);

struct CsaShape {
  int hidden = 5120, heads = 64, q_rank = 1280, groups = 8, o_rank = 1024;
  int top_k = 512;          // rows per selection
  int cand_src = -1;        // candidate source layer, -1 = none
  int cand_blocks = 2048;   // candidate blocks kept
  int cand_block = 8;       // rows per candidate block
  float eps = 1e-20f;       // every rmsnorm of the attention block
  CsaRope rope_plain, rope_comp;  // ratio-0 layers, compressed layers
  std::vector<CsaLayer> layers;
};

// One layer's weights as fp32 values in the [out][in] order (GGUF dims reversed). Null where the role has none.
struct CsaRefWeights {
  const float *q_a = nullptr;      // [q_rank][hidden]          attn_q_a
  const float *q_norm = nullptr;   // [q_rank]                  attn_q_a_norm
  const float *q_b = nullptr;      // [heads x 512][q_rank]     attn_q_b
  const float *kv = nullptr;       // [512][hidden]             attn_kv
  const float *kv_norm = nullptr;  // [512]                     attn_kv_a_norm
  const float *sinks = nullptr;    // [heads]                   attn_sinks
  const float *o_a = nullptr;      // [groups x o_rank][8 x 512] attn_output_a (group g = rows g o_rank ..)
  const float *o_b = nullptr;      // [hidden][groups x o_rank] attn_output_b
  const float *c_kv = nullptr;     // [512][hidden]             attn_compressor_kv     (kv sources)
  const float *c_gate = nullptr;   // [512][hidden]             attn_compressor_gate   (kv sources of ratio 2)
  const float *c_norm = nullptr;   // [512]                     attn_compressor_norm   (kv sources)
  const float *ik = nullptr;       // [128][512]                indexer.attn_k         (kv sources)
  const float *ik_norm = nullptr;  // [128]                     indexer.k_norm         (kv sources)
  const float *iq_b = nullptr;     // [32 x 128][q_rank]        indexer.attn_q_b       (index sources)
  const float *proj = nullptr;     // [32][hidden]              indexer.proj           (index sources)
};

// The window of one layer: the roped kv rows of the last 128 positions, by position % 128.
struct CsaRefWin {
  std::vector<float> rows = std::vector<float>(static_cast<size_t>(kCsaWin) * kCsaLat);
  int n = 0;  // positions stored
};
// The compressed rows of a kv-source layer and its open block.
struct CsaRefKv {
  std::vector<float> rows;        // [n_rows][640] roped [latent | index key]; row i stands for positions i ratio ..
  int n_rows = 0;
  std::vector<float> open_v, open_s;  // [ratio][512] values and gate logits of the open block's positions
  int n_open = 0;
};
// The selection of an index-source layer at its latest position.
struct CsaRefSel {
  std::vector<int> ids;     // selected rows, ascending
  std::vector<int> blocks;  // the candidate source's kept blocks, ascending (empty in other layers)
  int pos = -1;             // the position of this selection
};
// The states of one sequence, one entry per layer (CsaRefKv used by kv sources, CsaRefSel by index sources).
struct CsaRefSeq {
  std::vector<CsaRefWin> win;
  std::vector<CsaRefKv> kv;
  std::vector<CsaRefSel> sel;
  explicit CsaRefSeq(int layers) : win(layers), kv(layers), sel(layers) {}
};

// Intermediate values of one layer at one position (llama.cpp callback names in brackets).
struct CsaRefTrace {
  std::vector<float> qr;      // [q_rank]       (qr_norm)
  std::vector<float> kv;      // [512] roped    (kv)
  std::vector<float> comp;    // [512] the row this position closed, before the rope; empty if none  (comp_latent)
  std::vector<float> score;   // [visible rows] index scores before the candidate mask  (idx_score, index sources)
  std::vector<float> bscore;  // [visible blocks] best score per block, + 1e30 on the newest  (cand_block_score)
  std::vector<int> ids;       // attended rows, ascending
  std::vector<float> out;     // [hidden]       (attn_out; empty after csa_ref_select)
};

// head0, nheads: the q heads whose output enters `out` (a card's half); multiples of 8. The selection runs in full.
// bf16_points: round to bf16 where the device kernels round (csa.hpp, csa_index.hpp): qr; the window row and the
// compressed latent and index key after the rope; iq after the rope; q_h after the rope; the attended o after the
// inverse rope; wo_a's output; out when all heads run. false = plain fp32 (llama.cpp's f32 graph).
struct CsaRefOpts {
  int head0 = 0, nheads = -1;  // -1 = all heads
  bool bf16_points = false;
};

// The cache writes of one layer at position st.win[layer].n: the window row; on kv sources the compressor and, when
// the block closes, the compressed row. Call it for every layer in order at each position, or call csa_ref_step.
void csa_ref_store(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, CsaRefSeq &st, CsaRefTrace *trace = nullptr,
                   const CsaRefOpts &opt = {});
// After csa_ref_store of this layer at this position: the selection of an index source (st.sel[layer]). No-op on
// other layers. The candidate source must run before the later index sources at the same position.
void csa_ref_select(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, CsaRefSeq &st, CsaRefTrace *trace = nullptr,
                    const CsaRefOpts &opt = {});
// csa_ref_store + csa_ref_select + attention: out[hidden] is the attention block output before the residual.
void csa_ref_step(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, CsaRefSeq &st, float *out,
                  CsaRefTrace *trace = nullptr, const CsaRefOpts &opt = {});

// Top-k of scores (ties: lowest index), ascending ids; all of them when n <= k.
std::vector<int> csa_ref_topk(const float *score, int n, int k);

}  // namespace xenithium::kernels
