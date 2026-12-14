// Xenithium · the W4A8 decode gate_up's epilogue form (moe.cpp gate_up8g) as plain integer code: how many of a slot's
// 8-row blocks share the shared local memory at a time, and where a part sum lives in it. The kernel and the host gate
// (moe-a8-split-host) call the same functions.
//
// A work-group of gate_up8g is one h scale group: 64 columns (kTiles tiles) or, at TP4's 160 columns a card, 32
// (kTilesQuarter tiles); tiles x (gate | up) x ks k parts, one item each. Every item
// leaves its parts' fp32 [kAcc = 8 rows x 16] sum per computed block in SLM, then one item per tile adds the ks parts in
// part order (the same adds, in the same order, as gate_up's epilogue: the bits of the separate launch). With `blocks`
// 8-row blocks (2 on the 16-row shape, 4 on the 32-row shape) the sums take items x blocks x kAcc x 4 bytes: 64 KiB at
// 16 rows and k split 8, 128 KiB at 32 rows. Added to the group's h (kTiles x blocks x kAcc x 4) the 32-row shape did
// not fit a work-group's 128 KiB. So the blocks go through SLM in passes of `per_pass` blocks: each block's sum still
// adds its parts in part order, so every bit is the single pass's; a pass's sums are consumed (barrier) before the next
// pass overwrites them.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xenithium::kernels::a8split {

inline constexpr int kTiles = 4;                    // 16-column tiles per 64-column group
inline constexpr uint32_t kSlmMax = 128u * 1024u;   // a work-group's shared local memory (Xe2)

inline constexpr int kTilesQuarter = 2;            // 16-column tiles per 32-column group (TP4's 160 columns a card: 5 groups)

struct Plan {
  int blocks = 0;     // 8-row blocks the body computes (1, 2 or 4)
  int ks = 0;         // k parts per (tile, gate | up)
  int per_pass = 0;   // blocks through SLM at a time
  int passes = 0;
  uint32_t acc = 0;   // fp32 per block: rows x 16
  int tiles = kTiles; // tiles a work-group covers: kTiles (64-column group) or kTilesQuarter (32-column group)
  [[nodiscard]] constexpr int items() const { return tiles * 2 * ks; }
  [[nodiscard]] constexpr uint32_t sums_bytes() const { return static_cast<uint32_t>(items()) * static_cast<uint32_t>(per_pass) * acc * 4u; }
  [[nodiscard]] constexpr uint32_t h_bytes() const { return static_cast<uint32_t>(tiles * blocks) * acc * 4u; }  // the group's h, all blocks
  [[nodiscard]] constexpr uint32_t total_bytes() const { return sums_bytes() + h_bytes(); }
  // The part sum of item `lid` (tile x 2 ks + (gate: part, up: ks + part)) for block `b` of the pass, in bytes.
  [[nodiscard]] constexpr uint32_t sum_at(int lid, int b) const { return (static_cast<uint32_t>(lid) * static_cast<uint32_t>(per_pass) + static_cast<uint32_t>(b)) * acc * 4u; }
  // The group's h for tile tt, block hh (after the sums' region).
  [[nodiscard]] constexpr uint32_t h_at(int tt, int hh) const { return sums_bytes() + (static_cast<uint32_t>(tt) * static_cast<uint32_t>(blocks) + static_cast<uint32_t>(hh)) * acc * 4u; }
  [[nodiscard]] constexpr uint32_t pass_mask() const { return (1u << per_pass) - 1u; }
};

// The widest pass (a divisor of `blocks`, so every pass is whole) whose sums and h fit `limit` bytes. rows_per_block is 8
// at 16 and 32 rows. A shape that fits as before keeps one pass: the 16-row shape's code is unchanged.
[[nodiscard]] constexpr Plan plan(int blocks, int ks, int rows_per_block = 8, uint32_t limit = kSlmMax, int tiles = kTiles) {
  Plan p;
  p.blocks = blocks, p.ks = ks, p.acc = static_cast<uint32_t>(rows_per_block) * 16u, p.tiles = tiles;
  for (int per = blocks; per >= 1; --per) {
    if (blocks % per != 0) continue;
    p.per_pass = per, p.passes = blocks / per;
    if (p.total_bytes() <= limit) return p;
  }
  p.per_pass = 1, p.passes = blocks;  // does not fit even one block at a time: the caller's static_assert says so
  return p;
}

}  // namespace xenithium::kernels::a8split
