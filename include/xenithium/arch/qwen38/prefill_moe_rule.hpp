// Xenithium · qwen38: the form of the experts that read the prompt (--prefill-moe), as a pure rule. Host-testable: no
// card, no checkpoint (tests/test_prefill_moe_rule_host.cpp).
//
// The rule follows what was measured, not what was guessed. On two cards with cold experts and the exchange on,
// --prefill-moe w4a8 reads the prompt +15 % at 8K, +9 % at 32K and +8 % at 128K against w4a16, decode unchanged (R&D
// window, WR); four cards measured +3.1..3.4 % at 32K-128K. So `auto` takes W4A8 at two and four cards, whether the
// experts are all hot or not: the cold fraction does not enter. One card's W4A8 is the older per-segment form, slower than
// the W4A16 blocks, so one card keeps w4a16, except where the W4A8 block kernels serve its expert columns (Qwen4-35B-A3B's
// 512: moe_rows_blk8_shape; Niluthon/Xenithium 27a73a62 measured the prompt read +9.2 % over the W4A16 blocks at 32K, one
// B70). Int8 and FP8 experts have no int4 form: their prompt form comes from
// --w8-expert-act (the caller handles them; a8_available is false for them).
#pragma once

#include <string>
#include <string_view>

namespace xenithium::arch::qwen38 {

struct PrefillMoeChoice {
  std::string form;  // "w4a8", "w4a16" or "w4a16-fast"
  std::string why;   // the banner's words for the choice (after "--prefill-moe <flag>: ")
};

// flag: the --prefill-moe value ("auto" lets the rule decide, anything else is kept); cards: the tensor-parallel width;
// a8_available: the experts are int4, so the W4A8 block kernels apply to them; one_card_a8_blocks: at one card, the
// per-card expert columns are a shape the W4A8 block kernels serve (kernels::moe_rows_blk8_shape).
[[nodiscard]] inline PrefillMoeChoice prefill_moe_choose(std::string_view flag, int cards, bool a8_available, bool one_card_a8_blocks = false) {
  if (flag != "auto") return {std::string(flag), "set by --prefill-moe"};
  if (!a8_available) return {"w4a16", "auto: the experts have no W4A8 form"};
  if (cards >= 2) return {"w4a8", "auto: W4A8 reads the prompt faster on two and four cards, cold experts or not"};
  if (one_card_a8_blocks) return {"w4a8", "auto: one card whose expert columns the W4A8 block kernels serve reads the prompt faster than on W4A16"};
  return {"w4a16", "auto: one card's W4A8 is the per-segment form, slower than the W4A16 blocks"};
}

}  // namespace xenithium::arch::qwen38
