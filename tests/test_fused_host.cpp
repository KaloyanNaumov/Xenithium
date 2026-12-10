// Xenithium · gate fused-host: the plan of a mixer launch that runs a decode sum itself (kernels/comm/row_sum.hpp) and
// of the GDN row core that norms its own rows (kernels/linear_attention/gdn_stage.hpp), as pure host functions. Written
// for this engine. Host only.
// A row's work-group of 32 items must do the sum's own launch's work for that row: every message of the row exactly
// once, at the slot the sum's launch uses, inside the hop's slot region. And the rule that picks the form (the arch
// layer and the kernels' guards read the same one) must name the shipped shapes and leave the other wires alone.
#include <cstdio>
#include <vector>

#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/kernels/linear_attention/gdn_stage.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

namespace k = xenithium::kernels;

// The slots a row's work-group touches, against the (row, chunk) grid of the sum's own launch: each message once.
void check_row_plan(int rows, int n, int cols, const char *what) {
  const int chunks = n / cols;
  bool once = true, in_region = true;
  int most = 0;
  for (int parity = 0; parity < 2; ++parity)
    for (int r = 0; r < rows; ++r) {
      std::vector<int> seen(static_cast<size_t>(chunks), 0);
      for (int lid = 0; lid < k::kRowSumItems; ++lid) {
        const int mine = k::row_sum_chunks(lid, chunks);
        most = mine > most ? mine : most;
        for (int i = 0; i < mine; ++i) {
          const int ch = k::row_sum_chunk(lid, i);
          if (ch < 0 || ch >= chunks) {
            once = false;
            continue;
          }
          ++seen[static_cast<size_t>(ch)];
          const size_t at = k::pair_slot_at(parity, r, n, ch * cols);
          // the grid's slot of (parity, row, chunk), and its last word inside hop 1's region
          if (at != (static_cast<size_t>(parity) * k::kPairRows + static_cast<size_t>(r)) * static_cast<size_t>(n) + static_cast<size_t>(ch) * cols ||
              at + static_cast<size_t>(cols) > k::pair_hop_words(n))
            in_region = false;
        }
      }
      for (int v : seen) once = once && v == 1;
    }
  CHECK(once, "%s: rows %d, n %d, %d columns a message: every message of a row exactly once", what, rows, n, cols);
  CHECK(in_region, "%s: rows %d, n %d, %d columns a message: the launch's slots, inside the hop's region", what, rows, n, cols);
  // an item's messages are a loop in the kernel ahead of its norm: 1 KiB of slots at most
  CHECK(most * cols <= 256, "%s: rows %d, n %d: an item exchanges %d x %d columns", what, rows, n, most, cols);
}

void check_plans() {
  for (int n : {2048, 2560})
    for (int rows = 1; rows <= k::kPairRows; ++rows) {
      check_row_plan(rows, n, k::pair_cols(rows, n, false), "the attention's sum");
      if (rows <= k::kStepRows32) check_row_plan(rows, n, 64, "the MoE's combine");
    }
  // The messages the plan is checked on are pair_reduce's: 256 B at 1-2 rows, 512 B at 3-5, 1 KiB from 6 (fp32 words).
  CHECK(k::pair_cols(1, 2048, false) == 64 && k::pair_cols(2, 2560, false) == 64 && k::pair_cols(3, 2048, false) == 128 &&
            k::pair_cols(5, 2560, false) == 128 && k::pair_cols(6, 2048, false) == 256 && k::pair_cols(128, 2560, false) == 256,
        "pair_reduce's fp32 messages: 64, 128, 256 columns by rows");
  CHECK(k::pair_slot_at(0, 0, 2048, 0) == 0 && k::pair_slot_at(1, 3, 2048, 128) == (128u + 3u) * 2048u + 128u && k::pair_hop_words(2560) == 2u * 128u * 2560u,
        "the inbox: [parity][128 rows][n] words a hop");
}

void check_rule() {
  using W = k::SumWire;
  // Qwen4-35B-A3B at two cards (4 streams of 2048, the pair wire), Flash-Next at four (2560, the quad wire)
  CHECK(k::pair_sum_in_mixer(4, 2048, W::pair) && k::pair_sum_in_mixer(4, 2560, W::quad) && k::pair_sum_in_mixer(4, 2048, W::quad) &&
            k::pair_sum_in_mixer(4, 2560, W::pair),
        "the fp32 mailbox sums of two and four cards run in the mixer");
  for (W w : {W::none, W::pair_bf16, W::pair_i8, W::quad_bf16, W::owner}) {
    CHECK(!k::pair_sum_in_mixer(4, 2048, w) && !k::pair_sum_in_mixer(4, 2560, w), "wire %d keeps pair_reduce", static_cast<int>(w));
    CHECK(!k::moe_sum_in_mixer(4, 2048, 4, w) && !k::moe_sum_in_mixer(4, 2560, 4, w), "wire %d keeps the MoE's combine", static_cast<int>(w));
  }
  CHECK(!k::pair_sum_in_mixer(4, 5376, W::pair) && !k::pair_sum_in_mixer(2, 2048, W::pair) && !k::moe_sum_in_mixer(4, 5376, 4, W::pair),
        "another mixer shape keeps the sums' own launches");
  CHECK(k::moe_sum_in_mixer(4, 2048, 1, W::pair) && k::moe_sum_in_mixer(4, 2560, 32, W::quad) && !k::moe_sum_in_mixer(4, 2048, 33, W::pair) &&
            !k::moe_sum_in_mixer(4, 2560, 128, W::quad) && !k::moe_sum_in_mixer(4, 2048, 0, W::pair),
        "the MoE's combine runs in the mixer for steps of 1-32 rows");
}

// The GDN row core's staged norm over the rows [t_lo, t_hi), the first new row A: every new row is normed once, by one
// item, and its slot still holds it when that item reads as late as it can (the other items have then written the
// whole next run).
void check_gdn_stage(int t_lo, int t_hi, int A) {
  std::vector<int> slot_row(static_cast<size_t>(k::kGdnStaged), -1), normed(static_cast<size_t>(t_hi), 0);
  std::vector<int> late;  // the rows normed after the last barrier
  bool held = true;
  auto read_late = [&] {
    for (const int row : late) held = held && slot_row[static_cast<size_t>(k::gdn_stage_slot(row, t_lo))] == row;
    late.clear();
  };
  for (int t = t_lo; t < t_hi; ++t) {
    if (t >= A) slot_row[static_cast<size_t>(k::gdn_stage_slot(t, t_lo))] = t;
    if (!k::gdn_stage_ends(t, t_lo, t_hi)) continue;
    read_late();  // an item is past the last barrier's read before it reaches this one
    for (int item = 0; item < k::kGdnStageItems; ++item) {
      const int row = k::gdn_stage_row(t, t_lo, item);
      if (row > t || row < A) continue;
      ++normed[static_cast<size_t>(row)];
      late.push_back(row);
    }
  }
  read_late();
  bool once = true;
  for (int t = 0; t < t_hi; ++t) once = once && normed[static_cast<size_t>(t)] == (t >= t_lo && t >= A ? 1 : 0);
  CHECK(once, "gdn stage: rows [%d, %d), first new row %d: a new row not normed once, or another row normed", t_lo, t_hi, A);
  CHECK(held, "gdn stage: rows [%d, %d), first new row %d: a slot written again before its row was read", t_lo, t_hi, A);
}

void check_gdn_stages() {
  // the row core's ranges: a whole call (from row 0), the scan's lead rows, its trail rows (from a multiple of 64 on)
  for (const int t_lo : {0, 7, 64, 135})
    for (int n = 1; n <= 3 * k::kGdnStaged + 1; ++n)
      for (const int A : {0, 1, t_lo, t_lo + 31, t_lo + 32, t_lo + n - 1}) check_gdn_stage(t_lo, t_lo + n, A);
}

}  // namespace

int main() {
  check_plans();
  check_rule();
  check_gdn_stages();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
