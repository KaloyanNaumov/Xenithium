// Xenithium · which pages of a host-memory pool hold a sequence's KV (the bookkeeping; the model owns the memory and
// copies). A slot's first positions are there, from position 0: put takes their pages, grow adds the next ones of a
// sequence that goes on decoding with its old pages in host memory, drop returns them all. The host pool's pages have
// the VRAM pool's layout (model/kv_pages.hpp), so a move is a page copy. A sequence that leaves its slot keeps its pages
// under an owner past the slots (hand_over), so there may be more sequences than slots.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::model {

class KvHostPages {
 public:
  KvHostPages() = default;
  KvHostPages(int slots, int pages) : free_(static_cast<size_t>(pages)), held_(static_cast<size_t>(slots)), pages_(pages) {
    std::iota(free_.rbegin(), free_.rend(), 0);  // popped from the back: the lowest page first
  }

  [[nodiscard]] int pages() const { return pages_; }
  [[nodiscard]] int free_pages() const { return static_cast<int>(free_.size()); }
  [[nodiscard]] int held_pages(int owner) const { return static_cast<size_t>(owner) >= held_.size() ? 0 : static_cast<int>(held_[static_cast<size_t>(owner)].size()); }
  // the host page of each of the slot's logical pages, from position 0
  [[nodiscard]] std::span<const int32_t> pages_of(int slot) const { return held_.at(static_cast<size_t>(slot)); }

  // n pages for the slot, which holds none; false (nothing changed): fewer are free
  [[nodiscard]] bool put(int slot, int n) {
    std::vector<int32_t> &h = held_.at(static_cast<size_t>(slot));
    if (!h.empty()) throw std::logic_error("kv host pages: the slot's sequence is in host memory already");
    if (n > free_pages()) return false;
    h.assign(free_.rbegin(), free_.rbegin() + n);
    free_.resize(free_.size() - static_cast<size_t>(n));
    return true;
  }
  // n more pages behind the slot's; empty (nothing changed): fewer are free
  [[nodiscard]] std::span<const int32_t> grow(int slot, int n) {
    std::vector<int32_t> &h = held_.at(static_cast<size_t>(slot));
    if (n > free_pages()) return {};
    h.insert(h.end(), free_.rbegin(), free_.rbegin() + n);
    free_.resize(free_.size() - static_cast<size_t>(n));
    return std::span<const int32_t>(h).last(static_cast<size_t>(n));
  }
  void drop(int owner) { keep(owner, 0); }
  // only the owner's first n pages stay its own
  void keep(int owner, int n) {
    if (held_pages(owner) <= n) return;  // (no host pool, or an owner it never saw: none)
    std::vector<int32_t> &h = held_[static_cast<size_t>(owner)];
    free_.insert(free_.end(), h.rbegin(), h.rend() - n);
    h.resize(static_cast<size_t>(n));
  }
  // from's pages are to's, which holds none; to may be past every owner so far
  void hand_over(int from, int to) {
    if (held_pages(to) > 0) throw std::logic_error("kv host pages: owner " + std::to_string(to) + " holds a sequence already");
    held_.resize(std::max(held_.size(), static_cast<size_t>(to) + 1));
    held_[static_cast<size_t>(to)] = std::exchange(held_.at(static_cast<size_t>(from)), {});
  }

 private:
  std::vector<int32_t> free_;
  std::vector<std::vector<int32_t>> held_;  // [owner: a slot, or a number past them] its host pages in logical order (empty: not in host memory)
  int pages_ = 0;
};

}  // namespace xenithium::model
