// Xenithium · the shared paged KV pool, host side.
// The attention kernels read and write K / V through a page table: GqaCache:pages is [slots][slot_pages] ints, entry
// (s, i) = the physical page holding tokens [64 i, 64 i + 64) of slot s's sequence (kernels/attention/gqa.hpp). KvPages
// keeps that table on the host for a pool of `pool_pages` physical pages shared by every slot:
// - reserve(slot, tokens) maps the slot's logical pages [0, ceil(tokens / 64)) (all or nothing; false = the pool
// cannot, nothing changed), lazily as a sequence grows;
// - release(slot) returns every page of the slot (a finished or reset sequence);
// - dirty is the flat table range changed since the last clear_dirty: the caller uploads it to the cards.
// Unmapped entries hold 0, a valid page: a kernel never reads past a row's own position, but a prefetch of the next
// tile's page id may, so every entry must address memory inside the pool.
// The fixed layout (shared false) is the identity table with every page owned from the start: reserve succeeds up
// to the slot's capacity and release keeps the pages (bit for bit).
// `scramble` hands free pages out in a fixed pseudo-random order instead of lowest-first (a gate: results must not
// depend on where pages live).
// Shared pages: share(dst, src, n) maps dst's logical pages [0, n) to src's physical
// ones (a prefix-cache fork: positions below a snapshot at a page boundary, which neither sequence writes again) with a
// reference count per physical page; release / trim return a page to the free list when its last holder lets go.
// unshare(slot, from) gives the slot private copies of its shared pages from logical page `from` on (copy-on-write: the
// caller copies the returned (old, new) physical pairs before it writes there).
// Holds: hold(slot, n) gives the slot's first n physical pages one more holder and returns their ids; the pages stay allocated
// after release(slot) / trim / begin until unhold hands them back (a save of the slot's image to the CPU tier copies pages the
// slot no longer maps: nothing may allocate them before the copy is done). A held page shared with another slot is
// copied-on-write by it, as for any page with two holders.
// KV lending: a shared, unscrambled pool has a limit: pages >= limit are lent (their memory holds other
// data, model/kv_lend.hpp) and never handed out. reserve / unshare take pages below it only; set_limit raises it, or
// lowers it to no less than high_water (the pages from there up are free).
// Index-only pages (kernels::QsaTier): a slot's old logical pages may name ids past the pool, whose K / V are elsewhere
// (leave_pool / return_to_pool). They stay among the slot's held pages and hold no pool page.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xenithium::model {

class KvPages {
 public:
  static constexpr int kPageTokens = 64;

  KvPages() = default;
  // shared = false: the identity layout (pool_pages must be slots x slot_pages)
  KvPages(int slots, int slot_pages, int pool_pages, bool shared, bool scramble = false)
      : slots_(slots), slot_pages_(slot_pages), pool_pages_(pool_pages), limit_(pool_pages), shared_(shared), scramble_(scramble) {
    if (slots < 1 || slot_pages < 1 || pool_pages < 1) throw std::invalid_argument("kv pages: slots, slot pages and pool pages >= 1");
    if (!shared && static_cast<int64_t>(pool_pages) != static_cast<int64_t>(slots) * slot_pages)
      throw std::invalid_argument("kv pages: the fixed layout holds slots x slot_pages pages");
    if (shared && pool_pages < slot_pages) throw std::invalid_argument("kv pages: a shared pool holds at least one slot's capacity");
    table_.assign(static_cast<size_t>(slots) * slot_pages, 0);
    held_.assign(static_cast<size_t>(slots), 0);
    if (!shared) {
      std::iota(table_.begin(), table_.end(), 0);
      std::fill(held_.begin(), held_.end(), slot_pages);
      dirty_lo_ = 0;
      dirty_hi_ = table_.size();
      return;
    }
    // the free list is popped from the back: lowest page first, or a fixed shuffle
    ref_.assign(static_cast<size_t>(pool_pages), 0);
    free_.resize(static_cast<size_t>(pool_pages));
    std::iota(free_.rbegin(), free_.rend(), 0);
    if (scramble) {
      std::mt19937 rng(18);
      std::shuffle(free_.begin(), free_.end(), rng);
    }
    dirty_lo_ = 0;
    dirty_hi_ = table_.size();
  }

  bool shared() const { return shared_; }
  int slots() const { return slots_; }
  int slot_pages() const { return slot_pages_; }
  int pool_pages() const { return pool_pages_; }
  int64_t pool_tokens() const { return static_cast<int64_t>(pool_pages_) * kPageTokens; }
  int64_t free_tokens() const { return shared_ ? static_cast<int64_t>(free_.size()) * kPageTokens : 0; }
  // the lend limit: free pages below it, the lowest page from which every page up is free
  int limit() const { return limit_; }
  int free_below_limit() const {
    if (!shared_) return 0;
    if (limit_ >= pool_pages_) return static_cast<int>(free_.size());
    // free_ is sorted descending (unscrambled): the pages < limit are its tail
    return static_cast<int>(free_.end() - std::upper_bound(free_.begin(), free_.end(), limit_, std::greater<int32_t>()));
  }
  int high_water() const {
    if (!shared_) return pool_pages_;
    int h = pool_pages_;
    while (h > 0 && ref_[static_cast<size_t>(h - 1)] == 0) --h;
    return h;
  }
  // The pool grows to new_pool_pages (more than it holds): the added pages join the free list behind every page it
  // holds now (they are handed out last), and every table entry and refcount stays as it is. false (unchanged): a
  // fixed or scrambled pool, a lend limit below the pool (the added pages would sit above it), or no growth.
  bool grow(int new_pool_pages) {
    if (!shared_ || scramble_ || limit_ < pool_pages_ || new_pool_pages <= pool_pages_) return false;
    std::vector<int32_t> add;
    add.reserve(static_cast<size_t>(new_pool_pages - pool_pages_));
    for (int p = new_pool_pages - 1; p >= pool_pages_; --p) add.push_back(p);
    free_.insert(free_.begin(), add.begin(), add.end());
    ref_.resize(static_cast<size_t>(new_pool_pages), 0);
    pool_pages_ = limit_ = new_pool_pages;
    return true;
  }
  // The pool shrinks to new_pool_pages (fewer than it holds, at least one slot's capacity): the pages above leave the free
  // list. Only free pages go, none with a holder (a held, parked or saved page keeps the pool where it is, high_water()):
  // false (unchanged) when one is held, for a fixed or scrambled pool, or while a lend limit sits below the pool (the lent
  // pages are not free for the KV: the caller takes the limit up first).
  bool shrink(int new_pool_pages) {
    if (!shared_ || scramble_ || limit_ < pool_pages_ || new_pool_pages >= pool_pages_ || new_pool_pages < slot_pages_ ||
        new_pool_pages < high_water())
      return false;
    free_.erase(std::remove_if(free_.begin(), free_.end(), [&](int32_t p) { return p >= new_pool_pages; }), free_.end());
    ref_.resize(static_cast<size_t>(new_pool_pages));
    pool_pages_ = limit_ = new_pool_pages;
    return true;
  }
  // pages -> [1, pool_pages] (page 0 is what unmapped table entries address); false (unchanged): a scrambled or fixed
  // pool, or below high_water
  bool set_limit(int pages) {
    pages = std::clamp(pages, 1, pool_pages_);
    if (!shared_ || (scramble_ && pages < pool_pages_) || pages < high_water()) return false;
    limit_ = pages;
    return true;
  }
  // pages the slot still needs for positions [0, tokens) (0: it holds them)
  int pages_short(int slot, int64_t tokens) const {
    check(slot);
    return std::max(0, std::min(pages_for(tokens), slot_pages_) - held_[static_cast<size_t>(slot)]);
  }
  int64_t used_tokens() const {  // physical pages in use (a shared page once)
    if (shared_) return (static_cast<int64_t>(pool_pages_) - static_cast<int64_t>(free_.size())) * kPageTokens;
    int64_t n = 0;
    for (int h : held_) n += h;
    return n * kPageTokens;
  }
  int held_pages(int slot) const { return held_.at(static_cast<size_t>(slot)); }
  // 1 + the highest physical page the slot maps (0: none): the pool cannot shrink below it while the slot holds it
  int slot_high(int slot) const {
    int h = 0;
    if (!shared_) return held_.at(static_cast<size_t>(slot));
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    for (int i = 0; i < held_.at(static_cast<size_t>(slot)); ++i) h = std::max(h, table_[row + i] + 1);
    return h;
  }
  // of them, the ones that hold a pool page (the others are index-only)
  int pool_pages_of(int slot) const {
    int n = 0;
    for (int i = 0; i < held_pages(slot); ++i) n += in_pool(page(slot, i));
    return n;
  }
  static int pages_for(int64_t tokens) { return static_cast<int>((std::max<int64_t>(tokens, 0) + kPageTokens - 1) / kPageTokens); }

  bool reserve(int slot, int64_t tokens) {
    check(slot);
    const int want = pages_for(tokens);
    if (want > slot_pages_) return false;
    int &h = held_[static_cast<size_t>(slot)];
    if (want <= h) return true;
    if (!shared_) return false;  // unreachable: the fixed layout holds every page
    if (want - h > free_below_limit()) return false;
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    for (int i = h; i < want; ++i) {
      table_[row + i] = free_.back();
      ref_[static_cast<size_t>(free_.back())] = 1;
      free_.pop_back();
    }
    mark(row + h, row + want);
    h = want;
    return true;
  }

  void release(int slot) {
    check(slot);
    if (!shared_) return;
    int &h = held_[static_cast<size_t>(slot)];
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    for (int i = h - 1; i >= 0; --i) {  // back on the free list so the lowest page comes out first again
      drop(table_[row + i]);
      table_[row + i] = 0;
    }
    if (h > 0) mark(row, row + h);
    h = 0;
    if (!scramble_) std::sort(free_.begin(), free_.end(), std::greater<int32_t>());
  }

  // (prefix cache): the slot keeps the pages of positions [0, tokens) and returns the rest (a
  // sequence resumed at an earlier position of its own history). The fixed layout keeps every page.
  void trim(int slot, int64_t tokens) {
    check(slot);
    if (!shared_) return;
    int &h = held_[static_cast<size_t>(slot)];
    const int keep = std::min(h, pages_for(tokens));
    if (keep == h) return;
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    for (int i = h - 1; i >= keep; --i) {
      drop(table_[row + i]);
      table_[row + i] = 0;
    }
    mark(row + keep, row + h);
    h = keep;
    if (!scramble_) std::sort(free_.begin(), free_.end(), std::greater<int32_t>());
  }
  // The slot's logical pages [first, first + ids.size()) name the index-only pages `ids` (>= pool_pages()) from now on;
  // their pool pages are free. The caller has copied what they held, and no kernel that reads the old table runs.
  void leave_pool(int slot, int first, std::span<const int32_t> ids) {
    check(slot);
    const int n = static_cast<int>(ids.size());
    if (!shared_ || first < 0 || first + n > held_[static_cast<size_t>(slot)]) throw std::invalid_argument("kv pages: the slot holds no such pages to move out");
    const size_t row = static_cast<size_t>(slot) * slot_pages_ + static_cast<size_t>(first);
    for (int i = 0; i < n; ++i) {
      int32_t &entry = table_[row + i];
      if (!in_pool(entry) || in_pool(ids[static_cast<size_t>(i)])) throw std::logic_error("kv pages: a pool page leaves the pool for an index-only id");
      drop(entry);
      entry = ids[static_cast<size_t>(i)];
    }
    if (n > 0) mark(row, row + n);
    if (!scramble_) std::sort(free_.begin(), free_.end(), std::greater<int32_t>());
  }
  // The slot's index-only pages among its first n get pool pages again; false (nothing changed): too few are free.
  [[nodiscard]] bool return_to_pool(int slot, int n) {
    check(slot);
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    const int last = std::min(n, held_[static_cast<size_t>(slot)]);
    int out = 0;
    for (int i = 0; i < last; ++i) out += !in_pool(table_[row + i]);
    if (out > free_below_limit()) return false;
    for (int i = 0; i < last; ++i)
      if (!in_pool(table_[row + i])) table_[row + i] = take_page();
    if (out > 0) mark(row, row + last);
    return true;
  }
  // n pool pages for another use than a slot's sequence (the VRAM copies of blocks in host memory), kept until the pool
  // is rebuilt; empty: too few are free
  [[nodiscard]] std::vector<int32_t> set_aside(int n) {
    std::vector<int32_t> pages;
    if (!shared_ || n > free_below_limit()) return pages;
    for (int i = 0; i < n; ++i) pages.push_back(take_page());
    return pages;
  }
  bool in_pool(int32_t page) const { return page < pool_pages_; }
  // dst's logical pages [0, n) become src's physical pages [0, n) (n <= src's held pages); dst's own pages
  // there are let go, its pages past n kept. Returns false (nothing changed) on the fixed layout or a bad n.
  bool share(int dst, int src, int n) {
    check(dst);
    check(src);
    if (!shared_ || dst == src || n < 1 || n > held_[static_cast<size_t>(src)] || n > slot_pages_) return false;
    int &hd = held_[static_cast<size_t>(dst)];
    const size_t rd = static_cast<size_t>(dst) * slot_pages_, rs = static_cast<size_t>(src) * slot_pages_;
    for (int i = 0; i < n; ++i)
      if (!in_pool(table_[rs + i])) return false;  // no pool page to share
    for (int i = 0; i < n; ++i) {
      const int32_t p = table_[rs + i];
      ++ref_[static_cast<size_t>(p)];  // first: dst may already hold p
      if (i < hd) drop(table_[rd + i]);
      table_[rd + i] = p;
    }
    if (n > hd) {  // entries past dst's old pages: unmapped before
      hd = n;
    }
    mark(rd, rd + n);
    if (!scramble_) std::sort(free_.begin(), free_.end(), std::greater<int32_t>());
    return true;
  }
  // the first n logical pages of the slot (n <= held_pages), each with one more holder; empty on the fixed layout
  std::vector<int32_t> hold(int slot, int n) {
    check(slot);
    std::vector<int32_t> out;
    if (!shared_) return out;
    n = std::clamp(n, 0, held_[static_cast<size_t>(slot)]);
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const int32_t p = table_[row + i];
      ++ref_[static_cast<size_t>(p)];
      out.push_back(p);
    }
    return out;
  }
  // one holder of each of the n physical pages lets go; a page whose last holder this was is free again
  void unhold(const int32_t *pages, int n) {
    if (!shared_ || n <= 0) return;
    const size_t before = free_.size();
    for (int i = 0; i < n; ++i) drop(pages[i]);
    if (free_.size() != before && !scramble_) std::sort(free_.begin(), free_.end(), std::greater<int32_t>());
  }
  // holders of physical page p (tests, gauges)
  int holders(int32_t p) const { return shared_ ? ref_.at(static_cast<size_t>(p)) : 1; }
  bool page_shared(int slot, int i) const {
    return shared_ && i >= 0 && i < held_.at(static_cast<size_t>(slot)) && in_pool(page(slot, i)) && ref_[static_cast<size_t>(table_[static_cast<size_t>(slot) * slot_pages_ + i])] > 1;
  }
  int shared_pages(int slot) const {
    int n = 0;
    for (int i = 0; i < held_.at(static_cast<size_t>(slot)); ++i) n += page_shared(slot, i);
    return n;
  }
  // copy-on-write: every shared page of the slot from logical page `from` on gets a fresh private page; returns the
  // (old, new) physical pairs the caller copies (empty: nothing shared there). Throws when the pool cannot.
  std::vector<std::pair<int32_t, int32_t>> unshare(int slot, int from) {
    check(slot);
    std::vector<std::pair<int32_t, int32_t>> moved;
    if (!shared_) return moved;
    const size_t row = static_cast<size_t>(slot) * slot_pages_;
    for (int i = std::max(from, 0); i < held_[static_cast<size_t>(slot)]; ++i) {
      const int32_t p = table_[row + i];
      if (!in_pool(p) || ref_[static_cast<size_t>(p)] < 2) continue;
      if (free_.empty() || free_.back() >= limit_) throw std::runtime_error("kv pages: no free page for a copy-on-write");
      const int32_t np = free_.back();
      free_.pop_back();
      ref_[static_cast<size_t>(np)] = 1;
      --ref_[static_cast<size_t>(p)];
      table_[row + i] = np;
      mark(row + i, row + i + 1);
      moved.emplace_back(p, np);
    }
    return moved;
  }
  // the physical page of the slot's logical page i (i < held_pages(slot))
  int32_t page(int slot, int i) const { return table_.at(static_cast<size_t>(slot) * slot_pages_ + static_cast<size_t>(i)); }

  const std::vector<int32_t> &table() const { return table_; }
  // the flat table range [lo, hi) changed since clear_dirty (lo == hi: nothing)
  size_t dirty_lo() const { return dirty_lo_; }
  size_t dirty_hi() const { return dirty_hi_; }
  bool dirty() const { return dirty_hi_ > dirty_lo_; }
  void clear_dirty() { dirty_lo_ = dirty_hi_ = 0; }

 private:
  void check(int slot) const {
    if (slot < 0 || slot >= slots_) throw std::invalid_argument("kv pages: no such slot");
  }
  int32_t take_page() {
    const int32_t p = free_.back();
    free_.pop_back();
    ref_[static_cast<size_t>(p)] = 1;
    return p;
  }
  void drop(int32_t p) {  // one holder lets go of physical page p
    if (!in_pool(p)) return;  // index-only: its K / V are in host memory, freed there
    if (--ref_[static_cast<size_t>(p)] == 0) free_.push_back(p);
  }
  void mark(size_t lo, size_t hi) {
    if (!dirty()) {
      dirty_lo_ = lo;
      dirty_hi_ = hi;
    } else {
      dirty_lo_ = std::min(dirty_lo_, lo);
      dirty_hi_ = std::max(dirty_hi_, hi);
    }
  }
  int slots_ = 0, slot_pages_ = 0, pool_pages_ = 0, limit_ = 0;
  bool shared_ = false, scramble_ = false;
  std::vector<int32_t> table_, free_;
  std::vector<int32_t> ref_;  // holders per physical page (shared pools)
  std::vector<int> held_;
  size_t dirty_lo_ = 0, dirty_hi_ = 0;
};

}  // namespace xenithium:model
