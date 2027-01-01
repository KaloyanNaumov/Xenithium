// Xenithium · qwen38: the plan of one prompt call that reads several sequences (no SYCL, host-testable).
//
// Model::prefill_begin over several PrefillSegs runs on the rows-by-owner path (prefill.cpp) as one lane that holds every
// member's rows, one after the other. The row-wise work (the mixers, the projections, the MoE) runs once over the call,
// so the experts are read once instead of once per prompt; the sequence state (GDN, QSA, the n-gram block's ring) runs per
// member, on its own slot and position. Rows are never padded: a padding row would pass the GDN as a token.
//
// Derived from the merged prefill call of nxtlvltech's b-line (see NOTICE). Copyright 2026 nxtlvltech, Apache-2.0.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xenithium::arch::qwen38::pf_merge {

inline constexpr int kSliceRows = 4;  // (= kernels::kDecodeRows: a slice record's rows)
// A member's fewest rows: any two reach the rows-by-owner path's own minimum (kPfOwnerMinRows, 128).
inline constexpr int kMinRows = 64;
// A longer prompt pays its call's fixed cost by itself.
inline constexpr int kMaxRows = 512;
inline constexpr int kMaxMembers = 16;
// The last position a member may reach: 512 blocks of 4 tokens, where every block is attended and the top-512 selection
// (one launch per sequence over the call's shared buffers) does not run.
inline constexpr int64_t kMaxEnd = 2048;

// What the model knows of a slot when it is asked whether its next n tokens may share a call.
struct Candidate {
  int n = 0;
  int64_t pos = 0, capacity = 0;
  bool text_only = true;      // no image rows in the call or in the block it continues
  bool broken = false;        // a failed call left the slot
  bool pending = false;       // a verify waits for its commit
  bool pf_committed = false;  // the slot's last call was a prompt call
  int last_rows = 0;          // the rows its last step kept (the GDN replays them)
  int replay_rows = 4;        // the most rows the many-row GDN replays
  bool tree_path = false;     // that step kept a branch of a draft tree
};

// Why the slot's call may not be shared (empty = it may).
[[nodiscard]] inline std::string refusal(const Candidate &c) {
  if (c.n < kMinRows || c.n > kMaxRows) return "takes " + std::to_string(kMinRows) + ".." + std::to_string(kMaxRows) + " rows a sequence, not " + std::to_string(c.n);
  if (!c.text_only) return "image rows";
  if (c.broken) return "the slot's last prompt call was aborted";
  if (c.pending) return "a verify waits for its commit";
  if (c.pos + c.n > c.capacity) return "past the KV capacity";
  if (c.pos + c.n > kMaxEnd) return "ends past " + std::to_string(kMaxEnd) + " tokens";
  if (!c.pf_committed && c.last_rows > c.replay_rows) return "the slot's last step kept more rows than the GDN replays";
  if (!c.pf_committed && c.last_rows > 0 && c.tree_path) return "the slot's last step kept a branch";
  return {};
}

// One sequence of the call. The caller gives the slot's state; plan() places the rows.
struct Member {
  int slot = 0;
  int rows = 0;
  int64_t pos = 0;    // the slot's position: its first row's
  int last_rows = 0;  // the rows its first slice replays
  int64_t rope = 0;   // the records' kSegRope
  int gdn_par = 0;    // the slot's GDN parity
  int row0 = 0;       // plan(): its first row in the call
  int slice0 = 0;     // plan(): its first slice record
  [[nodiscard]] int last_row() const { return row0 + rows - 1; }  // the row that gives its first token
  [[nodiscard]] int slices() const { return (rows + kSliceRows - 1) / kSliceRows; }
};

// The call's most rows for a prefill chunk: a member's last slice may be short, and the records of kMaxMembers such slices
// still fit the chunk's.
[[nodiscard]] constexpr int rows_cap(int chunk) { return chunk - kSliceRows * kMaxMembers; }

// Places the members one after the other; returns why they may not share a call of `cap` rows (empty = placed).
[[nodiscard]] inline std::string plan(std::span<Member> members, int cap) {
  if (members.size() < 2 || members.size() > static_cast<size_t>(kMaxMembers))
    return "a shared call takes 2.." + std::to_string(kMaxMembers) + " sequences, not " + std::to_string(members.size());
  int row = 0, slice = 0;
  for (size_t i = 0; i < members.size(); ++i) {
    Member &m = members[i];
    for (size_t j = 0; j < i; ++j)
      if (members[j].slot == m.slot) return "slot " + std::to_string(m.slot) + " twice in one call";
    m.row0 = row;
    m.slice0 = slice;
    row += m.rows;
    slice += m.slices();
  }
  if (row > cap) return std::to_string(row) + " rows, more than the " + std::to_string(cap) + " of a shared call";
  return {};
}

// A 4-row slice's record (the kernels' kSegPos / kSegRope / kSegAccept / kSegParity / kSegSlot words, rows.hpp).
struct SliceRecord {
  int64_t pos = 0, rope = 0;
  int accept = 0, parity = 0, slot = 0;
};

// The call's records in row order. A member's first slice replays its slot's own pending rows, a later one the slice
// before it; the parity stays the slot's (the call commits once).
[[nodiscard]] inline std::vector<SliceRecord> records(std::span<const Member> members) {
  std::vector<SliceRecord> out;
  for (const Member &m : members)
    for (int s = 0; s < m.slices(); ++s)
      out.push_back({.pos = m.pos + kSliceRows * s, .rope = m.rope, .accept = s > 0 ? kSliceRows : m.last_rows, .parity = m.gdn_par, .slot = m.slot});
  return out;
}

}  // namespace xenithium::arch::qwen38::pf_merge
