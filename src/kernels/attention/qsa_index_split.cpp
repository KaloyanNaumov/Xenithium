// Xenithium · the index keys split by blocks: the exchange of the cards' candidate lists and their merge
// (qsa_index_split.hpp; the layout and why the selection keeps its bits: qsa.hpp).
#include "attention/qsa_index_split.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "attention/topk_wg.hpp"
#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;

constexpr int kTop = kQsaTopBlocks;
constexpr int kEntries = 64;  // list entries per exchange item: their keys and ids fill one 512-byte mailbox message
constexpr uint32_t kKeyMask = 0x7FFFFFFFu;  // a score key's sign bit is clear, so no list word is the mailbox's empty pattern

// The mailbox slot of (parity, sending card, row), in words.
constexpr size_t mail_slot(int ways, int rows_max, int parity, int from, int row) {
  return ((static_cast<size_t>(parity) * ways + from) * rows_max + row) * kQsaListWords;
}

// Entries [e0, e0 + kEntries) of this card's list of row r: [keys | block ids]. The places past the selection's count are
// stale words: clamped into the row here, dropped by the merge's counts. (IndexListSource's fields one by one: from a
// captured struct the device compiler read `sel` for `score`, two pointers loaded as one 128-bit value.)
inline esimd::simd<uint32_t, 2 * kEntries> list_entries(const int32_t *sel, const uint32_t *score, int stride, int ways, int side, int r, int e0) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, kEntries> place = esimd::block_load<uint32_t, kEntries>(reinterpret_cast<const uint32_t *>(sel) + static_cast<size_t>(r) * kTop + e0);
  place = esimd::min(place, esimd::simd<uint32_t, kEntries>(static_cast<uint32_t>(stride - 1)));
  esimd::simd<uint32_t, 2 * kEntries> list;
  list.template select<kEntries, 1>(0) = esimd::gather<uint32_t, kEntries>(score + static_cast<size_t>(r) * stride, place * 4u) & kKeyMask;
  list.template select<kEntries, 1>(kEntries) = place * static_cast<uint32_t>(ways) + static_cast<uint32_t>(side);
  return list;
}
// ... stored at its places in the row's list.
inline void store_entries(uint32_t *row, int e0, esimd::simd<uint32_t, 2 * kEntries> list) SYCL_ESIMD_FUNCTION {
  esimd::block_store<uint32_t, kEntries>(row + e0, esimd::simd<uint32_t, kEntries>(list.template select<kEntries, 1>(0)));
  esimd::block_store<uint32_t, kEntries>(row + kTop + e0, esimd::simd<uint32_t, kEntries>(list.template select<kEntries, 1>(kEntries)));
}

class IndexListsK;
template <int WAYS>
class IndexExchangeK;
// One item per (row, kEntries entries), one item per work-group (the peer stores want every core, as the sums' do).
template <int WAYS>
sycl::event exchange(sycl::queue &q, int side, int rows, const IndexListSource &src, const QsaIndexScratch &x, bool to_owner) {
  std::array<uint32_t *, WAYS> box;
  std::copy_n(x.mail.inbox.begin(), WAYS, box.begin());
  const int32_t *sel = src.sel;
  const uint32_t *score = src.score;
  const int stride = src.stride, rows_max = x.mail.rows_max, parity = x.parity & 1;
  uint32_t *lists = x.lists, *error = x.mail.error;
  const uint64_t wait_cycles = x.mail.wait_cycles;
  return q.parallel_for<IndexExchangeK<WAYS>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kTop / kEntries)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)), e0 = static_cast<int>(it.get_global_id(1)) * kEntries;
        const esimd::simd<uint32_t, 2 * kEntries> mine = list_entries(sel, score, stride, WAYS, side, r, e0);
        const size_t at = 2 * static_cast<size_t>(e0);  // the message's place in a slot
        auto keep = [&](int from, esimd::simd<uint32_t, 2 * kEntries> list) SYCL_ESIMD_FUNCTION {
          store_entries(lists + (static_cast<size_t>(from) * rows + r) * kQsaListWords, e0, list);
        };
        const size_t my_slot = mail_slot(WAYS, rows_max, parity, side, r) + at;
        if (to_owner) {
          const int owner = row_owner(r, rows);
          if (owner != side) {
            mail::mail_send<2 * kEntries>(box[owner] + my_slot, mine, kPairMailEmpty, 0u);
            return;
          }
        } else {
#pragma unroll
          for (int j = 1; j < WAYS; ++j) mail::mail_send<2 * kEntries>(box[(side + j) % WAYS] + my_slot, mine, kPairMailEmpty, 0u);
        }
        keep(side, mine);
#pragma unroll
        for (int j = 1; j < WAYS; ++j) {
          const int from = (side + j) % WAYS;
          keep(from, mail::mail_take<2 * kEntries>(box[side] + mail_slot(WAYS, rows_max, parity, from, r) + at, kPairMailEmpty, wait_cycles, error, 0u));
        }
      });
}

// The entries of a list's 512 ascending ids below `id` (unused entries hold kNoBlock).
constexpr int32_t kNoBlock = 0x7FFFFFFF;
inline int ids_below(const int32_t *ids, int32_t id) {
  int n = 0;
  for (int step = kTop / 2; step > 0; step /= 2) n += ids[n + step - 1] < id ? step : 0;
  return n + (ids[n] < id ? 1 : 0);
}

template <int WAYS>
class IndexMergeK;
// The union is put in block order first (an entry's place = its own index + the other lists' ids below its), so topk_wg's
// "ties to the lowest index, ascending" means blocks, as in a select over the whole row.
template <int WAYS>
sycl::event merge(sycl::queue &q, int rows, const std::array<const uint32_t *, kWireCardsMax> &all, const int32_t *nblk, int32_t *sel, int32_t *sel_n) {
  constexpr int kUnion = WAYS * kTop, kItems = topk::kSelItems;
  static_assert(kUnion <= topk::kSelCand, "the union fits the select's candidate SLM");
  std::array<const uint32_t *, WAYS> lists;
  std::copy_n(all.begin(), WAYS, lists.begin());
  return q.submit([&](sycl::handler &h) {
    const topk::SelLocal loc(h);
    sycl::local_accessor<int32_t, 1> ids(sycl::range<1>(kUnion), h);
    sycl::local_accessor<uint32_t, 1> keys(sycl::range<1>(kUnion), h);
    h.parallel_for<IndexMergeK<WAYS>>(sycl::nd_range<1>(static_cast<size_t>(rows) * kItems, kItems), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0));
      int count[WAYS], total = 0;
      for (int w = 0; w < WAYS; ++w) {
        count[w] = sycl::min(qsa_side_blocks(nblk[r], WAYS, w), kTop);
        total += count[w];
      }
      for (int i = li; i < kUnion; i += kItems) {
        const int w = i / kTop, j = i % kTop;
        const uint32_t *list = lists[w] + static_cast<size_t>(r) * kQsaListWords;
        ids[i] = j < count[w] ? static_cast<int32_t>(list[kTop + j]) : kNoBlock;
        keys[i] = list[j];
      }
      sycl::group_barrier(it.get_group());
      const topk::SelCand sorted = loc.cand();
      for (int i = li; i < kUnion; i += kItems) {
        const int w = i / kTop, j = i % kTop;
        if (j >= count[w]) continue;
        int at = j;
        for (int o = 0; o < WAYS; ++o)
          if (o != w) at += ids_below(&ids[o * kTop], ids[i]);
        sorted.key[at] = keys[i];
        sorted.idx[at] = ids[i];
      }
      sycl::group_barrier(it.get_group());
      topk::topk_wg(
          it, loc.slm(), total, [](int) { return true; }, [=](int i) { return sorted.key[i]; }, [=](int i) { return sorted.idx[i]; }, kTop,
          sel + static_cast<size_t>(r) * kTop, sel_n + r);
    });
  });
}

}  // namespace

size_t qsa_index_mail_words(int ways, int rows_max) { return mail_slot(ways, rows_max, 2, 0, 0); }
sycl::event qsa_index_mail_init(sycl::queue &q, uint32_t *inbox, int ways, int rows_max) {
  return q.fill(inbox, kPairMailEmpty, qsa_index_mail_words(ways, rows_max));
}

sycl::event index_lists_exchange(sycl::queue &q, const QsaShape &s, int rows, const IndexListSource &src, const QsaIndexScratch &x, bool to_owner) {
  if (to_owner && (s.idx_ways() != kWireCardsMax || rows < kOwnerMinRows))
    throw std::invalid_argument("index split: lists go to a row's owner on four cards from " + std::to_string(kOwnerMinRows) + " rows (got " +
                                std::to_string(s.idx_ways()) + " cards, " + std::to_string(rows) + " rows)");
  return s.idx_ways() == 2 ? exchange<2>(q, s.idx_side(), rows, src, x, to_owner) : exchange<4>(q, s.idx_side(), rows, src, x, to_owner);
}

sycl::event index_lists_write(sycl::queue &q, const QsaShape &s, int rows, const IndexListSource &src, uint32_t *lists) {
  const int32_t *sel = src.sel;
  const uint32_t *score = src.score;
  const int stride = src.stride, ways = s.idx_ways(), side = s.idx_side();
  return q.parallel_for<IndexListsK>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kTop / kEntries)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)), e0 = static_cast<int>(it.get_global_id(1)) * kEntries;
        store_entries(lists + static_cast<size_t>(r) * kQsaListWords, e0, list_entries(sel, score, stride, ways, side, r, e0));
      });
}

sycl::event index_lists_to_owner(sycl::queue &q, const QsaShape &s, int m, const uint32_t *lists, const PairSplitSend &send, const int32_t *nblk,
                                 int32_t *sel, int32_t *sel_n) {
  if (!send.sp || send.sp->bf16 || send.sp->cards != s.cards)
    throw std::invalid_argument("index split: a call's lists go to their owners on the fp32 split of its " + std::to_string(s.cards) + " cards");
  const PairSplit &sp = *send.sp;
  pair_split_send(q, send.side, s.card, m, kQsaListWords, reinterpret_cast<const float *>(lists), sp, send.seq);
  pair_split_wait_sent(q, sp, send.seq);
  const RowRange own = pair_split_owner_rows(sp, s.card, m);
  if (own.rows() <= 0) return {};
  std::array<const uint32_t *, kWireCardsMax> from{};
  for (int c = 0; c < s.cards; ++c)
    from[static_cast<size_t>(c)] = c == s.card ? lists + static_cast<size_t>(own.lo) * kQsaListWords
                                               : reinterpret_cast<const uint32_t *>(pair_split_sent_rows(sp, c, kQsaListWords));
  return index_lists_merge(q, s.idx_ways(), own.rows(), from, nblk + own.lo, sel + static_cast<size_t>(own.lo) * kTop, sel_n + own.lo);
}

sycl::event index_lists_merge(sycl::queue &q, int ways, int rows, const std::array<const uint32_t *, kWireCardsMax> &lists, const int32_t *nblk,
                              int32_t *sel, int32_t *sel_n) {
  return ways == 2 ? merge<2>(q, rows, lists, nblk, sel, sel_n) : merge<4>(q, rows, lists, nblk, sel, sel_n);
}

}  // namespace xenithium::kernels
