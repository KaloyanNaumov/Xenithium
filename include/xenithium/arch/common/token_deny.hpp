// Xenithium · token ids a model's picks may not take, per slot (kernels::deny_tokens; StepModel::deny_tokens).
//
// The head applies it to the step's logits on the cards, between the lm_head and the pick. Everything after reads those
// logits: the pick, the sampling candidates, the host's rows, the log-probs, and the check of every draft, so a drafted
// denied id is rejected whoever proposed it.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch {

class TokenDeny {
 public:
  TokenDeny(Fabric &fab, int vocab_per_card, int slots);
  TokenDeny(const TokenDeny &) = delete;
  TokenDeny &operator=(const TokenDeny &) = delete;
  ~TokenDeny();
  // The VRAM of one card's copy of the set; the memory plan counts it.
  [[nodiscard]] static size_t card_bytes(int64_t vocab);

  void set(std::span<const uint64_t> bits);  // the denied ids: bit t of word t / 64, the whole vocabulary
  void slot(int slot, bool on) { slots_.at(static_cast<size_t>(slot)) = on; }
  // The next pick's rows [row, row + n) belong to `slot`. Call it for every row before the pick is submitted.
  void mark(int row, int n, int slot);
  // On card c's logits [rows][vocab / cards], on its compute queue.
  void apply(size_t c, float *logits, int rows);

 private:
  Fabric &fab_;
  int vpc_;
  size_t words_;
  std::vector<uint64_t *> bits_;  // per card
  uint8_t *rows_;                 // the rows' flags, pinned host: a recorded step graph reads them when it runs
  std::vector<uint8_t> slots_;
};

}  // namespace xenithium::arch
