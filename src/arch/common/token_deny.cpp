#include "xenithium/arch/common/token_deny.hpp"

#include <algorithm>
#include <stdexcept>

#include "xenithium/kernels/head/head.hpp"

namespace xenithium::arch {

namespace {
constexpr size_t kPage = 4096;  // the smallest allocation a kernel is handed
}  // namespace

size_t TokenDeny::card_bytes(int64_t vocab) { return std::max(kPage, static_cast<size_t>((vocab + 63) / 64) * sizeof(uint64_t)); }

TokenDeny::TokenDeny(Fabric &fab, int vocab_per_card, int slots)
    : fab_(fab), vpc_(vocab_per_card), words_((static_cast<size_t>(vocab_per_card) * fab.size() + 63) / 64), slots_(static_cast<size_t>(slots), 0) {
  const size_t bytes = card_bytes(static_cast<int64_t>(vpc_) * static_cast<int64_t>(fab_.size()));
  for (size_t c = 0; c < fab_.size(); ++c) {
    bits_.push_back(static_cast<uint64_t *>(fab_.alloc(c, bytes)));
    fab_.compute(c).memset(bits_.back(), 0, bytes).wait();
  }
  rows_ = static_cast<uint8_t *>(fab_.alloc_host(kPage));
  std::fill_n(rows_, kPage, uint8_t{0});
}

TokenDeny::~TokenDeny() {
  for (size_t c = 0; c < fab_.size(); ++c) fab_.compute(c).wait();
  for (uint64_t *b : bits_) fab_.release(b);
  fab_.release(rows_);
}

void TokenDeny::set(std::span<const uint64_t> bits) {
  if (bits.size() != words_) throw std::invalid_argument("token deny: the set must cover the vocabulary");
  for (size_t c = 0; c < fab_.size(); ++c) fab_.compute(c).memcpy(bits_[c], bits.data(), bits.size_bytes()).wait();
}

void TokenDeny::mark(int row, int n, int slot) {
  if (row < 0 || n < 0 || row + n > kernels::kPickMaxRows) throw std::invalid_argument("token deny: rows");
  const uint8_t on = slots_.at(static_cast<size_t>(slot));
  if (std::all_of(rows_ + row, rows_ + row + n, [on](uint8_t f) { return f == on; })) return;
  for (size_t c = 0; c < fab_.size(); ++c) fab_.compute(c).wait();  // an earlier pick may still read the flags
  std::fill_n(rows_ + row, n, on);
}

void TokenDeny::apply(size_t c, float *logits, int rows) {
  kernels::deny_tokens(fab_.compute(c), logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, bits_[c], rows_);
}

}  // namespace xenithium::arch
