// Xenithium · gate prefill-moe-rule-host: the prefill experts' form as a pure rule (arch/qwen38/prefill_moe_rule.hpp).
// Written for this engine. Host only: no card, no checkpoint.
// The R&D window measured --prefill-moe w4a8 at TP2 with cold experts and the exchange on: +15 % at 8K, +9 % at 32K, +8 % at
// 128K prompt reading, decode unchanged; four cards measured +3.1..3.4 %. So `auto` takes W4A8 at two and four cards,
// whatever the cold fraction (the rule has no such input), and w4a16 at one card (its W4A8 is the slower per-segment form,
// except where the W4A8 block kernels serve the card's expert columns: Qwen4's 512, one_card_a8_blocks)
// and for experts without an int4 form. The flag overrides. The banner words come out of the same function.
#include <cstdio>
#include <string>

#include "xenithium/arch/qwen38/prefill_moe_rule.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

namespace q = xenithium::arch::qwen38;

bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

}  // namespace

int main() {
  // auto, int4 experts: w4a8 from two cards (TP2 flips; TP4 is unchanged), w4a16 on one
  for (int cards : {2, 3, 4, 8}) {
    const q::PrefillMoeChoice c = q::prefill_moe_choose("auto", cards, true);
    CHECK(c.form == "w4a8", "auto at %d cards takes w4a8, got %s", cards, c.form.c_str());
    CHECK(has(c.why, "auto") && has(c.why, "W4A8"), "auto at %d cards names its reason: \"%s\"", cards, c.why.c_str());
  }
  {
    const q::PrefillMoeChoice c = q::prefill_moe_choose("auto", 1, true);
    CHECK(c.form == "w4a16", "auto at one card keeps w4a16, got %s", c.form.c_str());
    CHECK(has(c.why, "one card") && has(c.why, "per-segment"), "the one-card reason: \"%s\"", c.why.c_str());
  }
  // auto, experts with no W4A8 form (int8 / FP8): w4a16 at any card count, the reason says so
  for (int cards : {1, 2, 4}) {
    const q::PrefillMoeChoice c = q::prefill_moe_choose("auto", cards, false);
    CHECK(c.form == "w4a16", "auto, no a8 form, %d cards: w4a16, got %s", cards, c.form.c_str());
    CHECK(has(c.why, "no W4A8 form"), "no-a8 reason at %d cards: \"%s\"", cards, c.why.c_str());
  }
  // an explicit flag overrides, whatever the cards and the experts, and says it was set
  for (const char *flag : {"w4a8", "w4a16", "w4a16-fast"})
    for (int cards : {1, 2, 4})
      for (bool a8 : {true, false}) {
        const q::PrefillMoeChoice c = q::prefill_moe_choose(flag, cards, a8);
        CHECK(c.form == flag, "--prefill-moe %s at %d cards (a8 %d) is kept, got %s", flag, cards, a8, c.form.c_str());
        CHECK(has(c.why, "--prefill-moe"), "the override names the flag: \"%s\"", c.why.c_str());
      }
  // unchanged against the old rule where it must be: TP4 int4 auto = w4a8; w4a16 on one card; int8/FP8 auto = w4a16 (the caller then picks w8a16/w8a8)
  CHECK(q::prefill_moe_choose("auto", 4, true).form == "w4a8", "TP4 int4 auto is w4a8 as before");
  CHECK(q::prefill_moe_choose("auto", 1, true).form == "w4a16", "TP1 auto is w4a16 as before");
  CHECK(q::prefill_moe_choose("auto", 4, false).form == "w4a16", "TP4 w8 experts auto stays w4a16 (the caller maps them to w8a16 / w8a8)");
  // one card, the W4A8 block kernels serve its expert columns (Qwen4's 512; Niluthon/Xenithium 27a73a62): auto takes w4a8
  {
    const q::PrefillMoeChoice c = q::prefill_moe_choose("auto", 1, true, true);
    CHECK(c.form == "w4a8" && has(c.why, "block kernels"), "auto at one card with W4A8 blocks takes w4a8: %s / \"%s\"", c.form.c_str(), c.why.c_str());
    CHECK(q::prefill_moe_choose("auto", 1, true, false).form == "w4a16", "one card without a W4A8 block shape (Flash-Next's 640) keeps w4a16");
    CHECK(q::prefill_moe_choose("auto", 1, false, true).form == "w4a16", "no int4 experts: w4a16 whatever the block shape");
    CHECK(q::prefill_moe_choose("w4a16", 1, true, true).form == "w4a16", "the flag overrides the one-card rule");
    CHECK(q::prefill_moe_choose("auto", 2, true, true).form == "w4a8" && q::prefill_moe_choose("auto", 4, true, false).form == "w4a8", "two and four cards unchanged");
  }
  // the one change: two cards
  CHECK(q::prefill_moe_choose("auto", 2, true).form == "w4a8", "TP2 int4 auto flips to w4a8 (the measured win)");

  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
