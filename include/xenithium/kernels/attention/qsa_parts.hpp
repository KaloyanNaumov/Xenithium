// Xenithium · qsa_rows in two calls per card (the owner indexer's selection, prefill): the parts and the order in which a
// caller that submits the cards one after the other makes the calls. Host only: no SYCL.
#pragma once

#include <cstdint>

namespace xenithium::kernels {

// QsaRowsPart::select queues the projections, the cache writes, the card's own selects and the caller's share of them,
// and returns. QsaRowsPart::rest queues the rest (every row's attention): the caller queues its wait for the other
// cards' rows on the queue first. all = one call (no owner selection, or one card).
enum class QsaRowsPart : uint8_t { all, select, rest };

struct QsaRowsCall {
  int card;
  QsaRowsPart part;
};

// The calls of one lane over `cards` cards, in submission order; returns their count (out holds 2 * cards). With the
// owner selection every card's select comes before any card's rest: a card whose wait (queued before its rest) is
// already on its queue while the host has still to submit another card's share can hold the host, in a submit that
// blocks until the card's queue drains, until the wait's bound (Flash-Next on four cards: cards 0-2 timed out in every
// call past 512 blocks, wire error words split0-2).
inline int qsa_rows_call_order(int cards, bool owner, QsaRowsCall *out) {
  int n = 0;
  for (int c = 0; c < cards; ++c) out[n++] = {c, owner ? QsaRowsPart::select : QsaRowsPart::all};
  if (owner)
    for (int c = 0; c < cards; ++c) out[n++] = {c, QsaRowsPart::rest};
  return n;
}

}  // namespace xenithium::kernels
