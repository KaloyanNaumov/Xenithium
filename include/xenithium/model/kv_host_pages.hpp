// Xenithium · which pages of a host-memory pool hold a sequence's KV (the bookkeeping; the model owns the memory and
// copies). A slot's first positions are there, from position 0: put takes their pages, grow adds the next ones of a
// sequence that goes on decoding with its old pages in host memory, drop returns them all. The host pool's pages have
// the VRAM pool's layout (model/kv_pages.hpp), so a move is a page copy.
#pragma once

#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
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
  [[nodiscard]] int held_pages(int slot) const { return held_.empty() ? 0 : static_cast<int>(held_.at(static_cast<size_t>(slot)).size()); }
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
  void drop(int slot) {
    if (held_.empty()) return;  // no host pool
    std::vector<int32_t> &h = held_.at(static_cast<size_t>(slot));
    free_.insert(free_.end(), h.rbegin(), h.rend());
    h.clear();
  }

 private:
  std::vector<int32_t> free_;
  std::vector<std::vector<int32_t>> held_;  // [slot] its host pages in logical order (empty: not in host memory)
  int pages_ = 0;
};

}  // namespace xenithium::model
