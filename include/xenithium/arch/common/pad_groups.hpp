// Xenithium · segments that pass the drafter together (no SYCL, host-testable).
//
// A drafter pass holds the same number of context rows for each of its segments, so a segment with fewer rows is padded
// to the widest one's. Near the end of a segment's context the padding would pass the capacity: such a segment passes
// alone, with its own rows.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace xenithium::arch {

// The segments of `group` (indexes) in passes that may be padded: rows[i] = segment i's rows, room[i] = the positions
// from its first row to the capacity (>= rows[i]). The passes cover the group once; the first holds every segment with room.
inline std::vector<std::vector<int>> pad_groups(std::vector<int> group, std::span<const int> rows, std::span<const int64_t> room) {
  std::vector<std::vector<int>> out, alone;
  while (group.size() > 1) {
    int widest = 0;
    for (const int i : group) widest = std::max(widest, rows[static_cast<size_t>(i)]);
    const auto tight = std::stable_partition(group.begin(), group.end(), [&](int i) { return room[static_cast<size_t>(i)] >= widest; });
    if (tight == group.end()) break;
    for (auto it = tight; it != group.end(); ++it) alone.push_back({*it});
    group.erase(tight, group.end());  // the widest left may be narrower now
  }
  if (!group.empty()) out.push_back(std::move(group));
  out.insert(out.end(), alone.begin(), alone.end());
  return out;
}

}  // namespace xenithium::arch
