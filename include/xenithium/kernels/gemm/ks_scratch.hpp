// Xenithium · the W8A8 per-row GEMM's k-split parts scratch: when the direct body splits over k, how many ints it needs, and the
// growth rule. Host-testable (no SYCL): pf_dense.cpp's dispatch and ks_scratch take their decisions from here.
//
// A growth waits the queue (the previous launch may still read the old scratch), then frees and allocates. A queue that is
// recording a command graph cannot be waited on ("wait cannot be called for a queue which is recording to a command graph"):
// a first call of a split shape inside a graph capture (the drafter's warm-up pass) used to grow the scratch there and crash
// the boot. The scratch is therefore sized to its largest possible need before any capture (pf_dense_reserve), and a growth
// that is still asked for while the queue records is refused with a message that names the cause.
#pragma once

#include <algorithm>
#include <cstddef>

namespace xenithium::kernels {

inline constexpr int kPfA8rKs = 4;         // k parts of the split direct per-row body
inline constexpr int kPfKsMaxRows = 32;    // the direct body takes m <= 32 (kPfDirectRows)
inline constexpr int kPfKsMaxItems = 256;  // it splits only where (tile, row block) items are fewer than this (kPfDirectItems)
inline constexpr int kPfKsRowBlock = 16;   // rows of a direct item (kMbA8)
inline constexpr int kPfKsTileCols = 16;   // columns of a tile (kW)

// Parts the direct per-row body splits an m-row call of an n-column matrix with `groups` 128-k groups into; 0 = not split.
inline constexpr int pf_a8r_ks_parts(int m, int n, int groups) {
  if (m < 1 || m > kPfKsMaxRows || n < kPfKsTileCols || n % kPfKsTileCols != 0) return 0;
  const int items = (n / kPfKsTileCols) * ((m + kPfKsRowBlock - 1) / kPfKsRowBlock);
  const int ks = std::min(kPfA8rKs, groups);
  return ks >= 2 && items < kPfKsMaxItems ? ks : 0;
}

// ints of parts scratch the split call needs (0 = no scratch)
inline constexpr size_t pf_a8r_ks_ints(int m, int n, int groups) {
  const int ks = pf_a8r_ks_parts(m, n, groups);
  return static_cast<size_t>(ks) * static_cast<size_t>(m) * static_cast<size_t>(n);
}

// The most any split call needs: items = tiles x row blocks < 256, so 255 tiles at <= 16 rows (ks x 16 x 4,080) and 127 tiles
// at 32 rows (ks x 32 x 2,032) are the two maxima (the test sweeps every shape).
inline constexpr size_t kPfKsReserveInts = static_cast<size_t>(kPfA8rKs) * kPfKsRowBlock * (kPfKsMaxItems - 1) * kPfKsTileCols;

enum class KsPlan { reuse, grow, refuse_recording };

// What ks_scratch does for `want` ints with `have` held, the queue recording a graph or not.
inline constexpr KsPlan pf_ks_plan(size_t have, size_t want, bool recording) {
  if (have >= want) return KsPlan::reuse;
  return recording ? KsPlan::refuse_recording : KsPlan::grow;
}

}  // namespace xenithium::kernels
