// Xenithium · qwen38 MTP drafter, host side: its dense plan and its routed experts.
//
// The drafter's weights live in their own checkpoint directory (one MTP layer + its front and final mixer; routed
// experts in one of the MtpExpertFormat forms), or in the target's own checkpoint (--mtp self). Its embedding and
// lm_head are the target's (byte-identical in the snapshot), so they are not loaded.
//
// Placement follows the target's: dense matrices int8 per row (the
// router bf16), attention heads split over the cards as the target's QSA layers, the mixers and
// the front replicated; routed experts as int4 g128 (or FP8) in the target's blob layout, so
// the target's MoE kernel (and its expert TP split) runs them unchanged.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::qwen38 {

inline constexpr const char *kMtpPrefix = "mtp.";
inline constexpr const char *kMtpLayer = "mtp.layers.0.";
inline constexpr const char *kMtpDraftHeadCodes = "mtp.draft_head.codes";  // the optional int2 draft head's codes

// Every non-expert tensor of the drafter with its placement (the DenseStore input). kv_by_tokens: the KV split by
// tokens (TP4, kernels/attention/qsa.hpp): its q_proj slices carry the partner's q heads too.
std::vector<model::DenseSpec> mtp_dense_plan(const model::Checkpoint &ck, bool kv_by_tokens = false);

// One int4 matrix [n][k]: codes in [-8, 7] and one scale per (row, group of G).
struct W4Rows {
  int n = 0, k = 0, G = 32;
  std::vector<int8_t> q;   // [n][k]
  std::vector<float> s;    // [n][k / G]
};
// compressed-tensors pack-quantized: int32 [n][k / 8], nibble j = column 8 i + j, stored q + 8;
// scales bf16 [n][k / 32].
W4Rows mtp_unpack_g32(const uint8_t *packed, const uint16_t *scale_bf16, int n, int k);
// Re-quantise to groups of 128 (the target's expert format: symmetric int4): per group the scale
// with the least squared error among bf16(amax / 7 x {1, 0.98 .. 0.80}), codes clamped to [-8, 7].
// xenithium-mtp-ref uses this same function, so the drafter on the cards and its reference run the
// same codes.
W4Rows mtp_requant_g128(const W4Rows &a);
// The full blob (ExpertLayout: GPTQ tiles, fp16 scales) of one expert from its g128 matrices
// (gate, up [inter][hidden], down [hidden][inter]). Returns how many scales are not exact in fp16.
int64_t mtp_pack_expert(const ExpertLayout &lay, const W4Rows &gate, const W4Rows &up, const W4Rows &down, uint8_t *out);
// fp16 bits of a float (round to nearest even; overflow -> inf).
uint16_t fp16_bits(float v);
float fp16_value(uint16_t h);

std::string mtp_expert_name(int expert, const char *proj, const char *part);
// The MTP layer's routed experts' tensor-name prefix ("...mlp.experts."; mtp_expert_name's names start with it).
std::string mtp_experts_prefix();

// How a drafter checkpoint stores the MTP layer's routed experts (one tensor per expert and projection).
enum class MtpExpertFormat {
  int4_g32,   // compressed-tensors pack-quantized: weight_packed + bf16 weight_scale (re-quantised to g128 at load)
  int4_g128,  // a baked drafter (xenithium-bake mtp): the target's GPTQ layout, qweight + fp16 scales
  fp8,        // weight + weight_scale_inv, the FP8 target's format
  int8,       // I8 weight + weight_scale, the int8 target's format
  bf16,       // BF16 weight: an int4 export that left the MTP layer unquantised (Intel's AutoRound Flash-Next export,
              // --mtp self); quantised at load by mtp_rtn_g128
};
// Read from expert 0's gate_proj tensors; throws naming the tensors looked for when none is there.
[[nodiscard]] MtpExpertFormat mtp_expert_format(const model::Checkpoint &ck);

// The MTP layer's routed experts as one set, checked before any of them is read: `experts` is the target's expert
// count, because the drafter runs on the target's expert kernels and blob layout. Returns the block's format. Throws
// naming the first expert and projection the checkpoint does not carry in it, with how many experts the block holds
// whole and the way out: a block that leaves some experts in another form, or stops short of the target's count, is
// otherwise noticed part-way through the load as one missing tensor name.
[[nodiscard]] MtpExpertFormat mtp_check_experts(const model::Checkpoint &ck, int experts);

// One BF16 matrix [n][k] (k % 128 == 0) -> int4 g128 by AutoRound's symmetric round to nearest: per group of 128 the
// larger of -min(0, w) and max(0, w) goes on code -8 (a tie goes to the negative side), s = fp16(that extreme / 8)
// with the extreme's sign flipped, q = clamp(rne(w / s), -8, 7); a group whose scale is 0 in fp16 takes the smallest
// fp16 scale. These are xenithium-bake mtp's RTN experts (quant::rtn_expert) code for code, so --mtp self on a BF16
// MTP layer runs the drafter that bake writes (test_quant_host checks the two agree).
[[nodiscard]] W4Rows mtp_rtn_g128(std::span<const uint16_t> bf16, int n, int k);

}  // namespace xenithium::arch::qwen38
