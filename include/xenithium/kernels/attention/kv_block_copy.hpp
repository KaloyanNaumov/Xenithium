// Xenithium · VRAM copies of single blocks of a KV pool in host memory (kernels::QsaTier's cache).
//
// A round of fills: the blocks' bytes arrive in one staging buffer on the card, then one launch writes each block's rows to
// its place in the pool, points its entry there and points the block that had the place back at its host copy. The launch
// runs between two steps on the compute queue, so a step sees the entries of the round before or after it, never a mix.
// A block in staging: for every buffer of the layer (KvBlockLayout::row_bytes in order), for every kv head, its rows.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

inline constexpr int kKvBlockBufs = 4;  // K, V, K's scales, V's scales

// The rows of one 4-token block on a card, alike for every layer of one shape.
struct KvBlockLayout {
  std::array<int, kKvBlockBufs> row_bytes{};  // per token and kv head; 0: the KV format has no such buffer
  int hkv = 0;
  int page_rows = 0;   // tokens of a page this card stores
  int block_rows = 0;  // and of a block

  [[nodiscard]] constexpr size_t buf_bytes(int buf) const { return static_cast<size_t>(hkv) * block_rows * row_bytes[static_cast<size_t>(buf)]; }
  [[nodiscard]] constexpr size_t block_bytes() const {
    size_t n = 0;
    for (int i = 0; i < kKvBlockBufs; ++i) n += buf_bytes(i);
    return n;
  }
  // where kv head h's rows of the block at `place` (page x kQsaPageBlocks + block of the page) start in buffer `buf`
  [[nodiscard]] constexpr size_t offset(int buf, int place, int h) const {
    const size_t page = static_cast<size_t>(place / kQsaPageBlocks), block = static_cast<size_t>(place % kQsaPageBlocks);
    return ((page * hkv + h) * page_rows + block * block_rows) * row_bytes[static_cast<size_t>(buf)];
  }
};
[[nodiscard]] KvBlockLayout kv_block_layout(const QsaShape &s);

// One layer's buffers in one memory (the pool's, or the host copy's), in KvBlockLayout's order.
struct KvBlockBufs {
  std::array<uint8_t *, kKvBlockBufs> base{};
};
[[nodiscard]] KvBlockBufs kv_block_bufs(const QsaCache &c);

// One layer on the card: where the fills go.
struct KvBlockLayer {
  KvBlockBufs pool;
  int32_t *blocks = nullptr;  // QsaTier::blocks
};

struct KvBlockFill {
  int32_t layer = 0;    // of the KvBlockLayer array
  int32_t entry = 0;    // the block's entry, also its place in the host copy
  int32_t place = 0;    // its place in the pool
  int32_t evicted = -1;  // the entry that named this place (-1: none)
};

// A fill whose bytes are still in the pool: its page is about to leave.
struct KvBlockMove {
  KvBlockFill to;
  int32_t from = 0;  // the block's place in the pool now, never a place a move of the same launch writes
};

// The host side of a round: fill i's rows from the host copy into staging + i x block_bytes().
void kv_block_gather(const KvBlockLayout &y, const KvBlockBufs &host, int32_t entry, uint8_t *staged);

// The card's side: staged blocks to their places, then the entries. fills / layers: memory the card reads (pinned or its
// own) that stays unchanged until the launch ended; no place and no entry twice in a round.
sycl::event kv_block_fill(sycl::queue &q, const KvBlockLayout &y, const KvBlockLayer *layers, const KvBlockFill *fills, int n, const uint8_t *staged);
// The same from the pool itself, no staging; `moves` under the same rules as `fills`.
sycl::event kv_block_move(sycl::queue &q, const KvBlockLayout &y, const KvBlockLayer *layers, const KvBlockMove *moves, int n);

}  // namespace xenithium::kernels
