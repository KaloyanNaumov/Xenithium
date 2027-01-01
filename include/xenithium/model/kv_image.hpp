// Xenithium · a sequence's image in host memory: its KV pages and the state beside them (core/kv_offload.hpp keeps them).
//
// The bytes: the sequence states first (what the model's snapshots hold, `state_bytes` each), then for every card every
// paged KV buffer, its pages in logical order. Physical page numbers are not in it, so an image goes back into whatever
// pages a slot holds then. The bytes sit in blocks of kKvBlockBytes that need not be neighbours.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace xenithium::model {

inline constexpr size_t kKvBlockBytes = size_t{2} << 20;  // a large page of the host: a pinned region splits into whole ones

struct KvImage {
  int64_t tokens = 0;              // the KV rows of positions [0, tokens)
  std::vector<int64_t> states;     // the positions a sequence can continue from, ascending, each <= tokens
  uint64_t bytes = 0;
  std::vector<uint8_t *> blocks;   // ceil(bytes / kKvBlockBytes) of them; empty: not in host memory now
};

// The copy of one sequence from the cards to its image. The scheduler thread makes it and lets it go; run() is called
// once from another thread. The pages it reads stay allocated whatever happens to the slot, until reclaim() finds them read.
class KvExport {
 public:
  virtual ~KvExport() = default;
  virtual void run(const std::function<void()> &on_progress) = 0;  // throws when a copy failed; on_progress: pages were read
  virtual void reclaim() = 0;                                      // scheduler thread: the pages read so far go back to the pool
  [[nodiscard]] virtual int64_t held_tokens() const = 0;           // scheduler thread: the tokens whose pages it still holds
};

// One paged KV buffer on a card: physical page p starts at base + p * page_bytes.
struct PagedBuffer {
  uint8_t *base = nullptr;
  size_t page_bytes = 0;
};

class KvImageLayout {
 public:
  struct Copy {
    uint8_t *dev = nullptr, *host = nullptr;
    size_t bytes = 0;
  };

  KvImageLayout() = default;
  KvImageLayout(std::vector<std::vector<PagedBuffer>> cards, size_t state_bytes) : cards_(std::move(cards)), state_bytes_(state_bytes) {}

  [[nodiscard]] int cards() const { return static_cast<int>(cards_.size()); }
  [[nodiscard]] size_t state_bytes() const { return state_bytes_; }
  [[nodiscard]] const std::vector<PagedBuffer> &buffers(int card) const { return cards_.at(static_cast<size_t>(card)); }
  [[nodiscard]] size_t page_bytes(int card) const {
    size_t b = 0;
    for (const PagedBuffer &buf : buffers(card)) b += buf.page_bytes;
    return b;
  }
  [[nodiscard]] uint64_t bytes(int pages, int states) const {
    uint64_t b = static_cast<uint64_t>(states) * state_bytes_;
    for (int c = 0; c < cards(); ++c) b += static_cast<uint64_t>(pages) * page_bytes(c);
    return b;
  }

  // on_piece(host, offset in the range, bytes) for the image's bytes [at, at + bytes), cut where a block ends.
  template <class F>
  static void walk(const KvImage &im, uint64_t at, size_t bytes, F &&on_piece) {
    for (size_t done = 0; done < bytes;) {
      const size_t in_block = static_cast<size_t>((at + done) % kKvBlockBytes), n = std::min(bytes - done, kKvBlockBytes - in_block);
      on_piece(im.blocks.at(static_cast<size_t>((at + done) / kKvBlockBytes)) + in_block, done, n);
      done += n;
    }
  }

  // The copies of a card's logical pages [lo, hi) of an image of `pages` pages; phys[i] = logical page i's physical page.
  // Neighbours in both memories become one copy.
  [[nodiscard]] std::vector<Copy> copies(const KvImage &im, int pages, int card, std::span<const int32_t> phys, int lo, int hi) const {
    std::vector<Copy> out;
    uint64_t at = static_cast<uint64_t>(im.states.size()) * state_bytes_;
    for (int c = 0; c < card; ++c) at += static_cast<uint64_t>(pages) * page_bytes(c);
    for (const PagedBuffer &buf : buffers(card)) {
      for (int i = lo; i < hi;) {
        int end = i + 1;
        while (end < hi && phys[static_cast<size_t>(end)] == phys[static_cast<size_t>(end - 1)] + 1) ++end;
        uint8_t *dev = buf.base + static_cast<size_t>(phys[static_cast<size_t>(i)]) * buf.page_bytes;
        walk(im, at + static_cast<uint64_t>(i) * buf.page_bytes, static_cast<size_t>(end - i) * buf.page_bytes,
             [&](uint8_t *host, size_t off, size_t n) { out.push_back({dev + off, host, n}); });
        i = end;
      }
      at += static_cast<uint64_t>(pages) * buf.page_bytes;
    }
    return out;
  }

 private:
  std::vector<std::vector<PagedBuffer>> cards_;
  size_t state_bytes_ = 0;
};

}  // namespace xenithium::model
