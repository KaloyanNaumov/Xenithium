// Xenithium · the error words of the waits between the cards (kernels/comm/wire.hpp), one per card and wire (no SYCL,
// host-testable).
//
// A wait that runs into its bound stores 1 in its wire's word and the kernel goes on. The words sit in pinned host
// memory, which the cards write only then: after the wait every call ends with anyway, the host reads them with plain
// loads, without a copy or another wait.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace xenithium::arch {

class WireWords {
 public:
  static constexpr int kStride = 16;  // words from one to the next: the kernels also read the record words behind a word (kWireCapAt), 0 here
  static constexpr int kWiresMax = 32;
  static constexpr size_t bytes(int cards) { return static_cast<size_t>(cards) * kWiresMax * kStride * sizeof(uint32_t); }
  struct Hit {
    int card = 0, wire = 0;
    bool operator==(const Hit &) const = default;
  };

  WireWords() = default;
  WireWords(void *memory, int cards) : words_(static_cast<uint32_t *>(memory)), cards_(cards) { std::memset(memory, 0, bytes(cards)); }

  [[nodiscard]] uint32_t *at(int card, int wire) const { return words_ + (static_cast<size_t>(card) * kWiresMax + static_cast<size_t>(wire)) * kStride; }
  // Whether a wait of the wires in `mask` (bit = wire) expired.
  [[nodiscard]] bool any(uint32_t mask) const {
    uint32_t e = 0;
    for (int c = 0; c < cards_; ++c)
      for (uint32_t m = mask; m; m &= m - 1) e |= __atomic_load_n(at(c, __builtin_ctz(m)), __ATOMIC_RELAXED);
    return e != 0;
  }
  // The expired ones, by card, and their words cleared. Call it with the cards idle on those wires.
  std::vector<Hit> take(uint32_t mask) {
    std::vector<Hit> hits;
    for (int c = 0; c < cards_; ++c)
      for (uint32_t m = mask; m; m &= m - 1)
        if (const int w = __builtin_ctz(m); __atomic_exchange_n(at(c, w), 0u, __ATOMIC_RELAXED) != 0) hits.push_back({c, w});
    return hits;
  }

 private:
  uint32_t *words_ = nullptr;
  int cards_ = 0;
};

}  // namespace xenithium::arch
