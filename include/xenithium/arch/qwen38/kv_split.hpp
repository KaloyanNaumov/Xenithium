// Xenithium · the KV split a qwen38 load runs. Host only: no SYCL.
// `tokens` splits a kv head's tokens over the cards that share the head, so it means something only where kv_heads < cards
// (Qwen4's 2 kv heads on four cards). Where each card holds whole kv heads (one or two cards) there is nothing to split:
// `tokens` is a split of one, the layout of `heads` (QsaShape::kv_ways() is 1 either way), and the load runs it as `heads`.
#pragma once

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/attention/qsa_shape.hpp"

namespace xenithium::arch::qwen38 {

[[nodiscard]] constexpr kernels::QsaKvSplit effective_kv_split(int kv_heads, int cards, kernels::QsaKvSplit asked) {
  return kv_heads < cards ? asked : kernels::QsaKvSplit::heads;
}
[[nodiscard]] constexpr kernels::QsaKvSplit effective_kv_split(const Config &cfg, int cards, kernels::QsaKvSplit asked) {
  return effective_kv_split(cfg.kv_heads, cards, asked);
}

}  // namespace xenithium::arch::qwen38
