// Xenithium · the plan of gdn_rows' row core that norms its own rows (GdnRowsScratch::fused_norm), as pure functions:
// the kernel and the host gate read the same rules. Host-only (no SYCL).
// A work-group (a value head) takes the rows [t_lo, t_hi) in order. Its 32 items each write 4 of a row's 128 o values
// to the row's slot in shared local memory. After a run of 32 rows, and after the last row, the items meet at a
// barrier, then item i norms the run's i-th row from its slot. The slots hold two runs, taken by turns: an item past
// the barrier writes the next run's rows while another still reads the last run's.
#pragma once

namespace xenithium::kernels {

inline constexpr int kGdnStageItems = 32;                // a work-group's items, and the rows of a run
inline constexpr int kGdnStaged = 2 * kGdnStageItems;    // the rows the slots hold

constexpr int gdn_stage_slot(int t, int t_lo) { return (t - t_lo) % kGdnStaged; }     // row t's slot
constexpr int gdn_stage_run(int t, int t_lo) { return (t - t_lo) % kGdnStageItems; }  // the run's rows before row t
// a barrier follows row t
constexpr bool gdn_stage_ends(int t, int t_lo, int t_hi) { return gdn_stage_run(t, t_lo) == kGdnStageItems - 1 || t + 1 == t_hi; }
// the row that `item` norms after row t's barrier; the run has it only when it is <= t
constexpr int gdn_stage_row(int t, int t_lo, int item) { return t - gdn_stage_run(t, t_lo) + item; }

}  // namespace xenithium::kernels
