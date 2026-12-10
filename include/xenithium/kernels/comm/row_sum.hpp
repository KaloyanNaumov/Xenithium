// Xenithium · the decode mailbox sums' slot layout, and the plan of a consumer kernel that runs a sum inside its own
// launch (the mixer's combine + norm: hc_pair_sum_combine_norm, moe_combine_norm), as pure functions. The sums' own
// launches (pair_reduce, the MoE combine), the consumer kernels, the arch layer's choice of the form and the host gate
// read the same rules. Host-only (no SYCL).
#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {

inline constexpr int kPairRows = kMaxRows;  // rows a decode step can carry (rows.hpp): the inbox layout

// The columns one work-item of pair_reduce / pair_reduce_rows exchanges: its slot bytes grow with the rows (64 columns
// at 1-2 rows, 512 B at 3-5, 1 KiB from 6; halved while n is not a multiple). Both cards compute it from the same
// (rows, n, wire): their items line up.
constexpr int pair_cols(int rows, int n, bool bf16) {
  if (rows <= 2) return 64;  // (128 B bf16, 256 B fp32)
  int cols = (rows <= 5 ? 512 : 1024) / (bf16 ? 2 : 4);  // slot bytes per item
  while (cols > 64 && n % cols) cols /= 2;
  return cols;
}
// The first word of the slot of (parity, row, column c0) in an inbox of n-column rows (pair_reduce's layout; the bf16
// wire uses the slot's first half). Four cards: hop 1's slot, hop 2's is pair_hop_words(n) words further.
constexpr size_t pair_slot_at(int parity, int row, int n, int c0) { return (static_cast<size_t>(parity) * kPairRows + static_cast<size_t>(row)) * static_cast<size_t>(n) + static_cast<size_t>(c0); }
constexpr size_t pair_hop_words(int n) { return 2ull * kPairRows * static_cast<size_t>(n); }

// ---- a sum inside its consumer's launch -------------------------------------------------------------------------------
// The mixer's combine + norm launch that also runs the sum has one work-group a row, of the mixer's 4 streams x 8 norm
// parts. Item `lid` first does the sum's own work-item for the row's chunks lid, lid + kRowSumItems, ...
// (row_sum_chunks(lid, chunks) of them, the i-th row_sum_chunk(lid, i); chunks = the row's columns / the columns per
// message): the same slot, columns and words as the sum's own launch, so a peer card may run either form.
inline constexpr int kRowSumItems = 32;
constexpr int row_sum_chunks(int lid, int chunks) { return lid < chunks ? (chunks - lid + kRowSumItems - 1) / kRowSumItems : 0; }
constexpr int row_sum_chunk(int lid, int i) { return lid + i * kRowSumItems; }

// A sum's wire by the exchange its own launch runs on it.
enum class SumWire : uint8_t {
  none,       // one card: no exchange
  pair,       // two cards, fp32 words
  pair_bf16,  // two cards, the bf16 wire
  pair_i8,    // two cards, the int8 wire
  quad,       // four cards, two hops of fp32 words
  quad_bf16,  // four cards, hop 1 bf16
  owner,      // four cards, each row summed by its owner only
};
// The mixers whose launch takes a sum: norm_reg's shapes, a row's values in the items' registers (Qwen4-35B-A3B's 4
// streams of 2048, Flash-Next's of 2560).
constexpr bool row_sum_mixer(int streams, int hidden) { return streams == 4 && (hidden == 2048 || hidden == 2560); }
// The attention's sum (pair_reduce's) inside the MLP mixer's launch: the fp32 mailbox of two or four cards, every row
// count of a step. The wires qwen38's decode does not run (bf16, int8) and the owner sum keep pair_reduce.
constexpr bool pair_sum_in_mixer(int streams, int hidden, SumWire w) { return row_sum_mixer(streams, hidden) && (w == SumWire::pair || w == SumWire::quad); }
// The decode MoE's combine inside the next layer's mixer's launch: the same wires, on the shapes whose partials lie by
// slot (the wider steps' ranked scratch keeps the combine).
constexpr bool moe_sum_in_mixer(int streams, int hidden, int rows, SumWire w) {
  return row_sum_mixer(streams, hidden) && rows >= 1 && rows <= kStepRows32 && (w == SumWire::pair || w == SumWire::quad);
}

}  // namespace xenithium::kernels
