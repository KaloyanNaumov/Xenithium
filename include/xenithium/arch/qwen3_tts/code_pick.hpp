// Xenithium · the code predictor's picks on the card: code `group` of every sequence from its pass's logits, by the
// sequence's draw (sampling.hpp: CodeDraw), written into the frames' codes where the next pass's gather reads it, so
// the passes of a step run with no host round trip between them. One work-group a row; bit for bit the host's
// pick_code_ref (the shared arithmetic: pick_math.hpp).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/arch/qwen3_tts/sampling.hpp"

namespace xenithium::arch::qwen3_tts {

inline constexpr int kMaxPickIds = 2048;  // a row's ids at most: the codebook size (sorted whole in local memory)

// logits fp32 [rows][n]; draws [rows] (device); codes int32 [rows][frame_width] (device): codes[r][group] = the pick.
sycl::event pick_codes(sycl::queue &q, int rows, int n, const float *logits, const CodeDraw *draws, int group, int32_t *codes, int frame_width);

}  // namespace xenithium::arch::qwen3_tts
