#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::glm53 {

inline constexpr int kDefaultPromptGroupRows = 4096;
inline constexpr int kDefaultPromptGroupMiB = 400;
inline constexpr int kDefaultPromptRingSlots = 7;
inline constexpr size_t kPromptGroupStateBytes = 4096;

// Base device bytes for one full prompt chunk. The route record belongs to the layer.
constexpr size_t prompt_chunk_bytes(int rows, int hidden, size_t width) {
  const size_t per_row = (width + 2 * static_cast<size_t>(hidden)) * sizeof(uint16_t) + sizeof(kernels::MhcMix);
  return static_cast<size_t>(rows) * per_row + kernels::kSegRec * sizeof(int32_t);
}

constexpr size_t prompt_stream_fixed_bytes(size_t rows, int hidden, int experts, int layers, int topk, size_t scratch,
                                           bool expert_passes) {
  const size_t picks = rows * topk * 2 * sizeof(int32_t);
  const size_t pass_tables = expert_passes ? picks + static_cast<size_t>(experts) * 2 * sizeof(int32_t) : 0;
  return rows * (hidden + 1) * sizeof(float) + picks + scratch + static_cast<size_t>(layers) * experts * sizeof(void *) + pass_tables;
}

constexpr size_t prompt_ring_bytes(int experts, int slots, size_t stride) {
  const int pieces = (experts + slots - 1) / slots;
  return 2 * static_cast<size_t>(slots) * stride + static_cast<size_t>(pieces) * experts * sizeof(void *);
}

// A stream uses two halves and the device pointer table for every piece.
constexpr int prompt_ring_slots(size_t room, int experts, size_t stride, int limit) {
  if (stride == 0) return 0;
  int slots = static_cast<int>(std::min<size_t>(room / (2 * stride), limit));
  while (slots >= 4 && prompt_ring_bytes(experts, slots, stride) > room) --slots;
  return slots >= 4 ? slots : 0;
}

}  // namespace xenithium::arch::glm53
