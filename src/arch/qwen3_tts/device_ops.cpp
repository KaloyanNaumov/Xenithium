// Xenithium · the Qwen3-TTS card ops (device_ops.hpp) and their host references. bf16 rounding is to nearest even on
// both sides (sycl's bfloat16 conversion, bf16_bits below); every sum is fp32 in the stated order.
#include "xenithium/arch/qwen3_tts/device_ops.hpp"

#include <bit>
#include <cstring>

// No contraction on either side: a plain `a * b + c` rounds twice on the card as on the host.
#pragma clang fp contract(off)

namespace xenithium::arch::qwen3_tts {

namespace {

uint16_t bf16_bits(float v) {
  uint32_t b = std::bit_cast<uint32_t>(v);
  if ((b & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((b | 0x00400000u) >> 16);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}
float widen(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }
uint16_t bits_of(tts_bf16 v) { return sycl::bit_cast<uint16_t>(v); }

}  // namespace

sycl::event bias_round(sycl::queue &q, int rows, int n, const float *y, const tts_bf16 *bias, const float *silu_tab, tts_bf16 *out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(n)), [=](sycl::id<2> id) {
    const size_t at = id[0] * static_cast<size_t>(n) + id[1];
    tts_bf16 v(y[at] + static_cast<float>(bias[id[1]]));
    if (silu_tab) v = tts_bf16(silu_tab[bits_of(v)]);
    out[at] = v;
  });
}

void bias_round_ref(int rows, int n, const float *y, const uint16_t *bias, const float *silu_tab, uint16_t *out) {
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < n; ++i) {
      const size_t at = static_cast<size_t>(r) * n + i;
      uint16_t v = bf16_bits(y[at] + widen(bias[i]));
      if (silu_tab) v = bf16_bits(silu_tab[v]);
      out[at] = v;
    }
}

sycl::event gather_rows(sycl::queue &q, int rows, int width, const tts_bf16 *table, const int32_t *ids, GatherLayout at, tts_bf16 *out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(width)), [=](sycl::id<2> id) {
    const size_t r = id[0], i = id[1];
    out[(r * at.out_stride + at.out_offset) * width + i] = table[static_cast<size_t>(ids[r * at.id_stride]) * width + i];
  });
}

sycl::event frame_input(sycl::queue &q, int rows, int hidden, const FrameTables &t, const int32_t *codes, const tts_bf16 *pad, tts_bf16 *out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const size_t r = id[0], i = id[1];
    float sum = 0.f;
    for (int g = 0; g < t.groups; ++g) sum += static_cast<float>(t.table[g][static_cast<size_t>(codes[r * t.groups + g]) * hidden + i]);
    out[r * hidden + i] = tts_bf16(static_cast<float>(tts_bf16(sum)) + static_cast<float>(pad[i]));
  });
}

void frame_input_ref(int rows, int hidden, std::span<const uint16_t *const> tables, const int32_t *codes, const uint16_t *pad, uint16_t *out) {
  const int groups = static_cast<int>(tables.size());
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < hidden; ++i) {
      float sum = 0.f;
      for (int g = 0; g < groups; ++g) sum += widen(tables[static_cast<size_t>(g)][static_cast<size_t>(codes[r * groups + g]) * hidden + i]);
      out[static_cast<size_t>(r) * hidden + i] = bf16_bits(widen(bf16_bits(sum)) + widen(pad[i]));
    }
}

sycl::event prompt_input(sycl::queue &q, int rows, int width, const tts_bf16 *text, const int32_t *text_row, const tts_bf16 *codec_table,
                         const int32_t *codec_id, tts_bf16 *out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(width)), [=](sycl::id<2> id) {
    const size_t r = id[0], i = id[1];
    const int32_t t = text_row[r], c = codec_id[r];
    tts_bf16 v;
    if (t >= 0 && c >= 0)
      v = tts_bf16(static_cast<float>(text[static_cast<size_t>(t) * width + i]) + static_cast<float>(codec_table[static_cast<size_t>(c) * width + i]));
    else if (t >= 0)
      v = text[static_cast<size_t>(t) * width + i];
    else
      v = codec_table[static_cast<size_t>(c) * width + i];
    out[r * width + i] = v;
  });
}

void prompt_input_ref(int rows, int width, const uint16_t *text, const int32_t *text_row, const uint16_t *codec_table, const int32_t *codec_id,
                      uint16_t *out) {
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < width; ++i) {
      const int32_t t = text_row[r], c = codec_id[r];
      const uint16_t tv = t >= 0 ? text[static_cast<size_t>(t) * width + i] : 0, cv = c >= 0 ? codec_table[static_cast<size_t>(c) * width + i] : 0;
      out[static_cast<size_t>(r) * width + i] = t >= 0 && c >= 0 ? bf16_bits(widen(tv) + widen(cv)) : (t >= 0 ? tv : cv);
    }
}

}  // namespace xenithium::arch::qwen3_tts
