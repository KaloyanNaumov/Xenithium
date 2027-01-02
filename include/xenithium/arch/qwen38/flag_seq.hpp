// Xenithium · qwen38: the numbers on the prompt path's flag lines (kernels/comm/wire.hpp PairSplit; no SYCL, host-testable).
//
// A card waits until a flag line holds the number of the send it expects, and the numbers wrap (kPairSplitSeqs). A wait
// passes early when the line still holds that same number from an older send: the rows are then read before they arrive.
// One counter for all lines allows that: lanes 1 to 3 and the selection's lines rest while short prompts advance the
// counter, and 4,095 sends later it is back at their last number. So every set of lines counts its own sends: a send's
// number is one more than the line set's last, and never equals what a line holds.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace xenithium::arch::qwen38 {

template <int Lanes, uint32_t Seqs>
class PromptFlagSeq {
 public:
  uint32_t lane(int j) { return advance(lane_[static_cast<size_t>(j)]); }    // the next send on lane j's lines
  uint32_t select(int j) { return advance(select_[static_cast<size_t>(j)]); }  // on lane j's selection lines
  [[nodiscard]] uint32_t last_lane(int j) const { return lane_[static_cast<size_t>(j)]; }
  [[nodiscard]] uint32_t last_select(int j) const { return select_[static_cast<size_t>(j)]; }
  [[nodiscard]] uint32_t peek_lane(int j) const { return next(lane_[static_cast<size_t>(j)]); }

 private:
  static uint32_t next(uint32_t seq) { return seq % (Seqs - 1) + 1; }  // (= kernels::pair_split_next_seq: 1 .. Seqs - 1)
  static uint32_t advance(uint32_t &seq) { return seq = next(seq); }
  std::array<uint32_t, static_cast<size_t>(Lanes)> lane_{}, select_{};
};

}  // namespace xenithium::arch::qwen38
