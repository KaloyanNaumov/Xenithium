// Xenithium · the index keys split by blocks (qsa.hpp, QsaShape::index): the cards' candidate lists meet and one card's
// or every card's merge takes a row's selection from them. Private to src/kernels.
#pragma once

#include <array>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// What a card's lists are made from: its selection among its own blocks (places, ascending) and those blocks' keys.
struct IndexListSource {
  const int32_t *sel = nullptr;     // [rows][512]
  const uint32_t *score = nullptr;  // [rows][stride]
  int stride = 0;
};

// This card's lists of `rows` rows into lists [rows][kQsaListWords] (the prompt lanes: sent by index_lists_to_owner).
sycl::event index_lists_write(sycl::queue &q, const QsaShape &s, int rows, const IndexListSource &src, uint32_t *lists);

// The prompt lanes' exchange and merge: this card's lists of the call's m rows go to the rows' owners as copies
// (pair_split_send), then the owner merges its rows into sel [m][512] / sel_n [m] at their places. nblk: the m rows'
// complete blocks. Returns the merge.
sycl::event index_lists_to_owner(sycl::queue &q, const QsaShape &s, int m, const uint32_t *lists, const PairSplitSend &send, const int32_t *nblk,
                                 int32_t *sel, int32_t *sel_n);

// Sends this card's list of every row (keys and global block ids) through x.mail and takes the other cards' into
// x.lists [ways][rows][kQsaListWords], this card's own included. to_owner (four cards): a row's lists go to its owner only
// (comm/wire.hpp, row_owner) and the other rows of x.lists stay unwritten; else every card gets every row's.
sycl::event index_lists_exchange(sycl::queue &q, const QsaShape &s, int rows, const IndexListSource &src, const QsaIndexScratch &x, bool to_owner);

// The selection of `rows` rows from their lists (lists[w] = card w's, at the first of the rows): sel [rows][512], sel_n
// [rows]. nblk: the rows' complete blocks. The same selection, ascending and with ties to the lowest block, as a select
// over all the row's blocks.
sycl::event index_lists_merge(sycl::queue &q, int ways, int rows, const std::array<const uint32_t *, kWireCardsMax> &lists, const int32_t *nblk,
                              int32_t *sel, int32_t *sel_n);

}  // namespace xenithium::kernels
