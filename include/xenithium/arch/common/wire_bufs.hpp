// Xenithium · the buffers to put back to their first state after a wait between the cards expired.
//
// A message that comes after its reader gave up stays in the mailbox, and the next message of that slot would be summed
// with it or hidden by it. The rows a given-up sum left are NaN, and the kernels read dead rows of their inputs. So the
// mailboxes are emptied, the flag lines and counts zeroed, the activations zeroed, as the constructors leave them.
#pragma once

#include <cstddef>
#include <vector>

#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch {

class WireBufs {
 public:
  static constexpr int kEmptyByte = 0xFF;  // a mailbox's empty words (kPairMailEmpty, kMoeMailEmpty, kMailEmpty) are all ones
  void mailbox(size_t card, void *p, size_t bytes) { add(card, p, bytes, kEmptyByte); }
  void zero(size_t card, void *p, size_t bytes) { add(card, p, bytes, 0); }
  // The cards must be idle on these buffers. Waits.
  void reset(Fabric &fab) const {
    for (const Buf &b : bufs_) fab.compute(b.card).memset(b.p, b.fill, b.bytes);
    for (size_t c = 0; c < fab.size(); ++c) fab.compute(c).wait_and_throw();
  }

 private:
  struct Buf {
    size_t card, bytes;
    void *p;
    int fill;
  };
  void add(size_t card, void *p, size_t bytes, int fill) {
    if (p && bytes > 0) bufs_.push_back({card, bytes, p, fill});
  }
  std::vector<Buf> bufs_;
};

}  // namespace xenithium::arch
