// Xenithium · gate launch-shapes: the launch-shape choices the kernels make from the launch profile, as pure host
// functions (kernels/linear_attention/gdn_ab_block.hpp), on the profiles of the four cards. Written for this engine.
// Host only. The GDN a | b block's thresholds: the smallest block whose launch fits one wave of the card's thread
// slots, pinned at 32 / 20 / 16 cores and 48 / 24 / 12 heads a card, and the decode steps' block.
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/kernels/linear_attention/gdn_ab_block.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/util/cards.hpp"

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
namespace rt = xenithium::rt;

rt::LaunchProfile profile(const char *key) { return rt::derive(*xenithium::util::card_by_key(key)); }

void check_gdn_ab() {
  const rt::LaunchProfile b70 = profile("b70"), b65 = profile("b65"), b50 = profile("b50");
  using B = k::GdnAbBlock;
  CHECK(k::gdn_ab_threads(B::one_row, 192, 24) == 2304 && k::gdn_ab_threads(B::four_rows, 192, 24) == 576 &&
            k::gdn_ab_threads(B::big, 193, 24) == 150,
        "one thread per block of rows x a | b dots (24 v heads = 48 dots a row)");
  // The smallest block whose launch fits one wave of the slots: the edges at 24 v heads a card (the 27B at two cards,
  // Flash-Next at two) are 170 / 680 rows on a B70, 106 / 424 on 20 cores, 85 / 340 on 16.
  CHECK(k::gdn_ab_block(b70, 170, 24) == B::one_row && k::gdn_ab_block(b70, 171, 24) == B::four_rows &&
            k::gdn_ab_block(b70, 680, 24) == B::four_rows && k::gdn_ab_block(b70, 681, 24) == B::big,
        "B70, 24 heads: 1x4 to 170 rows, 4x4 to 680, then 8x8");
  CHECK(k::gdn_ab_block(b65, 106, 24) == B::one_row && k::gdn_ab_block(b65, 107, 24) == B::four_rows &&
            k::gdn_ab_block(b65, 424, 24) == B::four_rows && k::gdn_ab_block(b65, 425, 24) == B::big,
        "20 cores, 24 heads: 1x4 to 106 rows, 4x4 to 424, then 8x8");
  CHECK(k::gdn_ab_block(b50, 85, 24) == B::one_row && k::gdn_ab_block(b50, 86, 24) == B::four_rows &&
            k::gdn_ab_block(b50, 340, 24) == B::four_rows && k::gdn_ab_block(b50, 341, 24) == B::big,
        "16 cores, 24 heads: 1x4 to 85 rows, 4x4 to 340, then 8x8");
  CHECK(k::gdn_ab_block(b70, 85, 48) == B::one_row && k::gdn_ab_block(b70, 128, 48) == B::four_rows &&
            k::gdn_ab_block(b70, 341, 48) == B::big && k::gdn_ab_block(b50, 192, 48) == B::big,
        "48 heads (one card): 4x4 from 86 rows, 8x8 from 341 on a B70; 8x8 at 192 rows on 16 cores");
  // Flash-Next at four cards: 12 heads never take 8x8; 1x4 while it fits (341 / 213 / 170 rows), then 4x4.
  CHECK(k::gdn_ab_block(b70, 256, 12) == B::one_row && k::gdn_ab_block(b70, 341, 12) == B::one_row &&
            k::gdn_ab_block(b70, 342, 12) == B::four_rows && k::gdn_ab_block(b70, 4096, 12) == B::four_rows &&
            k::gdn_ab_block(b65, 213, 12) == B::one_row && k::gdn_ab_block(b65, 214, 12) == B::four_rows &&
            k::gdn_ab_block(b50, 170, 12) == B::one_row && k::gdn_ab_block(b50, 171, 12) == B::four_rows,
        "12 heads: 1x4 to 341 / 213 / 170 rows, then 4x4");
  // Decode steps (at most 32 rows on the 27B, 128 on Flash-Next at four cards) keep 1x4 on a B70.
  CHECK(k::gdn_ab_block(b70, 32, 24) == B::one_row && k::gdn_ab_block(b70, 128, 12) == B::one_row && k::gdn_ab_block(b70, 100, 6) == B::one_dot,
        "decode steps run 1x4 on a B70; heads not a multiple of 4: 1x1");
  CHECK(k::gdn_ab_block_fits(B::big, 24) && !k::gdn_ab_block_fits(B::big, 12) && !k::gdn_ab_block_fits(B::one_row, 6),
        "a block fits the heads it divides");
}

}  // namespace

int main() {
  check_gdn_ab();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
