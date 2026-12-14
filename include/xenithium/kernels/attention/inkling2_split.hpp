#pragma once

namespace xenithium::kernels {

// The active softmax pieces of one causal row. Graph replay reserves the largest row's grid at record time
// and uses this same partition for every actual position, including a position reused after rejection.
inline constexpr int kI2AttnMaxSplits = 32, kI2AttnSplitKeys = 512, kI2DecodePieceKeys = 32;
struct I2AttnSplit {
  int first, end, count;
  constexpr int begin(int piece) const { return first + piece * ((end - first + count - 1) / count); }
};
constexpr I2AttnSplit i2_attn_split(int end, int window, bool global, int piece_keys = kI2AttnSplitKeys) {
  const int keys = global || end < window ? end : window;
  const int n = (keys + piece_keys - 1) / piece_keys;
  return {end - keys, end, n < kI2AttnMaxSplits ? n : kI2AttnMaxSplits};
}

}  // namespace xenithium::kernels
