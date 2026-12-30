// Xenithium · the Qwen3-TTS card ops of its own (the shared GEMM, norm, SwiGLU and attention are src/kernels'):
// a Linear's bias and the bf16 rounding of its output, row gathers, and the talker's frame input. Each has a host
// reference over bf16 bits with the same operations; tests/test_qwen3_tts_model.cpp gates them bit for bit.
#pragma once

#include <cstdint>
#include <span>
#include <sycl/sycl.hpp>

namespace xenithium::arch::qwen3_tts {

using tts_bf16 = sycl::ext::oneapi::bfloat16;

// out[r][i] = bf16(y[r][i] + bias[i]) (a bf16 Linear with a bias: one rounding of the fp32 sum), then with a SiLU
// table (kernels::swiglu_table: silu(g) for every bf16 g, by its bits) bf16(silu_tab[bits(out)]). y fp32 [rows][n].
sycl::event bias_round(sycl::queue &q, int rows, int n, const float *y, const tts_bf16 *bias, const float *silu_tab, tts_bf16 *out);
void bias_round_ref(int rows, int n, const float *y, const uint16_t *bias, const float *silu_tab, uint16_t *out);

// Where a gather reads its ids and puts its rows: ids[r x id_stride], output row r x out_stride + out_offset.
struct GatherLayout {
  int id_stride = 1;
  int out_stride = 1;
  int out_offset = 0;
};
// out[r x out_stride + out_offset][:] = table[ids[r x id_stride]][:], `width` bf16 values a row.
sycl::event gather_rows(sycl::queue &q, int rows, int width, const tts_bf16 *table, const int32_t *ids, GatherLayout at, tts_bf16 *out);

// The tables a frame's codes read: code 0 the talker's codec embedding, code g (1 ..) the code predictor's embedding
// g - 1; each [ids][hidden] bf16.
inline constexpr int kMaxCodeGroups = 32;
struct FrameTables {
  const tts_bf16 *table[kMaxCodeGroups] = {};
  int groups = 0;
};
// The talker's input for a frame: out[r] = bf16(bf16(sum over g ascending of table_g[codes[r][g]], fp32) + pad) - the
// reference sums the frame's code embeddings in one reduction and adds the text track's row (tts_pad's projection).
// codes int32 [rows][groups] (device), pad bf16 [hidden].
sycl::event frame_input(sycl::queue &q, int rows, int hidden, const FrameTables &t, const int32_t *codes, const tts_bf16 *pad, tts_bf16 *out);
// The same over host tables (bf16 bits, [groups] pointers).
void frame_input_ref(int rows, int hidden, std::span<const uint16_t *const> tables, const int32_t *codes, const uint16_t *pad, uint16_t *out);

// A prompt row's input: out[r] = bf16(text[text_row[r]] + codec_table[codec_id[r]]) with both tracks, the one present
// as it is with one (-1 = the track is absent; never both absent). text bf16 [*][width] (the text projection's rows),
// codec_table bf16 [ids][width]; text_row and codec_id int32 [rows] (device).
sycl::event prompt_input(sycl::queue &q, int rows, int width, const tts_bf16 *text, const int32_t *text_row, const tts_bf16 *codec_table,
                         const int32_t *codec_id, tts_bf16 *out);
void prompt_input_ref(int rows, int width, const uint16_t *text, const int32_t *text_row, const uint16_t *codec_table, const int32_t *codec_id,
                      uint16_t *out);

}  // namespace xenithium::arch::qwen3_tts
