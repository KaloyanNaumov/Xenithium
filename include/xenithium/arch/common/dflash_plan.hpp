// Xenithium · host-side placement of a DFlash 2 / DSpine drafter's tensors (no SYCL).
// A compressed-tensors int8 Linear (I8 `.weight` + `.weight_scale`, DenseSpec::ct_i8) is stored as it is, at dense_bytes 1 only.
// dflash_dense_plan is shared by the loader and the host tests: a bf16 `.weight` Linear keeps the
// existing path (int8 / bf16, or RTN int4 for q / o / gate | up / down at dense_bytes 4); a GPTQ
// int4 Linear (`.qweight` / `.scales` / `.qzeros`, sym, group 128, no act order: DFlashConfig::load checks the
// checkpoint's quantization_config) reuses the 27B body's layout (kept int4 where the drafter would RTN, otherwise
// dequantised to the dense precision).
#pragma once

#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch {

// What a drafter's config.json `quantization_config` declares (dflash_quant_config).
struct DFlashQuant {
  enum class Kind : uint8_t { none, gptq, ct_int8 };
  Kind kind = Kind::none;
  // ct_int8: the checkpoint's input_activations are int8, symmetric, dynamic, per token (what it was calibrated for;
  // DFlashOptions::int8_act runs it so). False without input_activations.
  bool act_int8 = false;
};
// Reads `quantization_config` of a drafter's config.json (the root object) and refuses what the loader does not serve,
// naming it: GPTQ int4 (bits 4, group 128, sym, no act order) and compressed-tensors `int-quantized` int8 weights (per
// channel, symmetric, static; int8 per-token dynamic symmetric activations or none). Throws std::runtime_error
// "dflash config.json: quantization_config: ...".
[[nodiscard]] DFlashQuant dflash_quant_config(const json::Value &root);

// layers = DFlashConfig::layers; dspine = Kind::dspine (no convolution / selector).
// dense_bytes 1 = int8 per row, 2 = bf16, 4 = int4 by RTN (q, o, gate | up, down; the rest int8).
std::vector<model::DenseSpec> dflash_dense_plan(const model::Checkpoint &ck, int layers, int dense_bytes, bool dspine = false);

// The first of the 128 special-token rows a draft vocabulary keeps: the target's first eos id rounded down to 64.
// Throws when the target names no eos.
[[nodiscard]] int64_t dflash_specials_row(const std::vector<int64_t> &eos);

// The target's lm_head rows a draft vocabulary keeps on the cards: ids [0, vocab) and the 128 rows from `specials`
// (the first eos rounded down to 64), split by rows; int4 rows from a GPTQ head (head_w4), an affine int4 head's own
// rows (arch flint), else int8 / bf16 by dense_bytes. Throws when the target has no such head.
model::DenseSpec dflash_head_spec(const model::Checkpoint &target, int64_t vocab, int64_t specials, bool head_w4, int dense_bytes);

// The rows of each drafter layer's KV ring per slot: the window plus a block's and a verify's rows (no slot read is
// rewritten in a pass), the target's widest step at least the 64-row shape's, in whole 128-row tiles.
[[nodiscard]] int dflash_ring_rows(int window, int step_rows);

}  // namespace xenithium::arch
