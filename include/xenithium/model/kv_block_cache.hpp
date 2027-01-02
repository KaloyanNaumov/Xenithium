// Xenithium · which blocks of the KV pages in host memory have a copy in VRAM (the bookkeeping; the model owns the memory
// and copies).
// A sequence's old pages may keep their K / V in host memory only (kernels::QsaTier). The attention reads a selected
// 4-token block there in place; blocks a sequence selects often are worth a copy in VRAM. Each attention layer selects
// its own blocks, so each has its own least-recently-used list over the same number of places. A block is named by its
// place in the host pool (host page x kPageBlocks + block of the page).
// The caller reports a step's selected blocks (touch), ends the step, and takes the copies to make (take_fills). The
// lists count a copy as made from then on; the kernels read the block from host memory until the caller has copied it and
// changed its entry, so a late copy costs time and never bits. One round of fills is under way at a time: the next is
// taken after the last one's entries are written, since a place may be given away again.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace xenithium::model {

class KvBlockCache {
 public:
  static constexpr int kPageBlocks = 16;  // blocks of a 64-token page
  static constexpr int32_t kNone = -1;

  struct Fill {
    int layer = 0;
    int32_t block = kNone;    // copied from host memory ..
    int32_t place = kNone;    // .. to this place of the layer
    int32_t evicted = kNone;  // the block that had the place: read from host memory again (kNone: the place was free)
  };

  KvBlockCache(int layers, int host_pages, int places)
      : host_blocks_(static_cast<size_t>(host_pages) * kPageBlocks), places_(places), layers_(static_cast<size_t>(layers)) {
    if (layers < 1 || host_pages < 1 || places < 1) throw std::invalid_argument("kv block cache: layers, host pages and places >= 1");
    for (Layer &l : layers_) {
      l.place_of.assign(host_blocks_, kNone);
      l.missed_in.assign(host_blocks_, 0);
      l.used.resize(static_cast<size_t>(places));
      for (int p = 0; p < places; ++p) l.used[static_cast<size_t>(p)] = {.newer = p - 1, .older = p + 1 < places ? p + 1 : kNone};
      l.newest = 0;
      l.oldest = places - 1;
    }
  }

  [[nodiscard]] int layers() const { return static_cast<int>(layers_.size()); }
  [[nodiscard]] int places() const { return places_; }
  // the block's place in the layer's part of VRAM (kNone: only in host memory)
  [[nodiscard]] int32_t place_of(int layer, int32_t block) const { return layers_.at(static_cast<size_t>(layer)).place_of.at(static_cast<size_t>(block)); }

  // The current step's selection read this block (a block may come more than once).
  void touch(int layer, int32_t block) {
    Layer &l = layers_[static_cast<size_t>(layer)];
    const auto b = static_cast<size_t>(block);
    if (const int32_t p = l.place_of[b]; p != kNone) {
      ++hits_;
      if (l.used[static_cast<size_t>(p)].step != step_) use(l, p);
    } else {
      ++misses_;
      if (l.missed_in[b] != step_) {
        l.missed_in[b] = step_;
        l.missed.push_back(block);
      }
    }
  }

  // At most `most` copies for the blocks the current step missed, layer by layer; ends the step. A place read in this step
  // is not given away.
  [[nodiscard]] std::vector<Fill> take_fills(size_t most) {
    std::vector<Fill> fills;
    for (size_t i = 0; i < layers_.size(); ++i) {
      Layer &l = layers_[(first_layer_ + i) % layers_.size()];
      for (const int32_t block : l.missed) {
        if (fills.size() >= most || !can_give_place(l)) break;
        fills.push_back(give_place(static_cast<int>((first_layer_ + i) % layers_.size()), block));
      }
    }
    first_layer_ = (first_layer_ + 1) % layers_.size();  // a round cut short by `most` does not starve the same layers
    end_step();
    return fills;
  }

  // Copies for blocks no step has missed (their pages leave the pool now), as many of the first ones as the layer has free
  // places; appended to `fills`. None of the blocks has a place yet. The caller ends the step after its last layer: until
  // then the blocks count as read in it, and none of them would give its place away.
  void fill_free(int layer, std::span<const int32_t> blocks, std::vector<Fill> &fills) {
    const auto free = static_cast<size_t>(places_ - layers_[static_cast<size_t>(layer)].held);
    for (const int32_t block : blocks.first(std::min(free, blocks.size()))) fills.push_back(give_place(layer, block));
  }

  // Ends the step without copies.
  void end_step() {
    for (Layer &l : layers_) l.missed.clear();
    ++step_;
  }

  // The host pages hold no sequence any more: their blocks' places are free (the next ones given away).
  void forget(std::span<const int32_t> host_pages) {
    for (Layer &l : layers_)
      for (const int32_t page : host_pages)
        for (int b = 0; b < kPageBlocks; ++b) {
          int32_t &p = l.place_of.at(static_cast<size_t>(page) * kPageBlocks + static_cast<size_t>(b));
          if (p == kNone) continue;
          l.used[static_cast<size_t>(p)].block = kNone;
          unlink(l, p);
          append_oldest(l, p);
          p = kNone;
          --l.held;
        }
  }

  // selected blocks found in VRAM / read from host memory, since the start (every row's reads)
  [[nodiscard]] uint64_t hits() const { return hits_; }
  [[nodiscard]] uint64_t misses() const { return misses_; }

 private:
  struct Place {
    int32_t block = kNone;
    int32_t newer = kNone, older = kNone;  // the layer's list by last use
    uint32_t step = 0;                     // of the last use (0: never)
  };
  struct Layer {
    std::vector<int32_t> place_of;    // [host block]
    std::vector<uint32_t> missed_in;  // [host block] the last step that missed it
    std::vector<int32_t> missed;      // the current step's, once each
    std::vector<Place> used;          // [place]
    int32_t newest = kNone, oldest = kNone;
    int held = 0;                     // places with a block
  };

  // The place read longest ago (a free one before any other) may go to another block, unless this step read or gave it.
  [[nodiscard]] bool can_give_place(const Layer &l) const { return l.used[static_cast<size_t>(l.oldest)].step != step_; }
  Fill give_place(int layer, int32_t block) {
    Layer &l = layers_[static_cast<size_t>(layer)];
    const int32_t p = l.oldest, evicted = l.used[static_cast<size_t>(p)].block;
    if (evicted != kNone) l.place_of[static_cast<size_t>(evicted)] = kNone;
    else ++l.held;
    l.used[static_cast<size_t>(p)].block = block;
    l.place_of[static_cast<size_t>(block)] = p;
    use(l, p);
    return {.layer = layer, .block = block, .place = p, .evicted = evicted};
  }

  static void unlink(Layer &l, int32_t p) {
    const Place &x = l.used[static_cast<size_t>(p)];
    (x.newer == kNone ? l.newest : l.used[static_cast<size_t>(x.newer)].older) = x.older;
    (x.older == kNone ? l.oldest : l.used[static_cast<size_t>(x.older)].newer) = x.newer;
  }
  static void append_oldest(Layer &l, int32_t p) {
    Place &x = l.used[static_cast<size_t>(p)];
    x.newer = l.oldest, x.older = kNone, x.step = 0;
    (l.oldest == kNone ? l.newest : l.used[static_cast<size_t>(l.oldest)].older) = p;
    l.oldest = p;
  }
  void use(Layer &l, int32_t p) {
    unlink(l, p);
    Place &x = l.used[static_cast<size_t>(p)];
    x.newer = kNone, x.older = l.newest, x.step = step_;
    (l.newest == kNone ? l.oldest : l.used[static_cast<size_t>(l.newest)].newer) = p;
    l.newest = p;
  }

  size_t host_blocks_ = 0;
  int places_ = 0;
  std::vector<Layer> layers_;
  uint32_t step_ = 1;
  size_t first_layer_ = 0;
  uint64_t hits_ = 0, misses_ = 0;
};

}  // namespace xenithium::model
