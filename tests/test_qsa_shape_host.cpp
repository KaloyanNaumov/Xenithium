// Xenithium · gate qsa-shape-host: QsaShape's KV split arithmetic (kernels/attention/qsa_shape.hpp) and qwen38's effective
// split (arch/qwen38/qsa.hpp). `tokens` splits a kv head's tokens over the cards that share it: with whole kv heads per
// card (kv_heads >= cards) there is nothing to split, kv_ways() is 1 and every size is `heads`'. Written for this engine.
// Host only.
#include <cstdio>

#include "xenithium/arch/qwen38/kv_split.hpp"
#include "xenithium/kernels/attention/qsa_shape.hpp"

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

namespace k = xenithium::kernels;
namespace q = xenithium::arch::qwen38;

k::QsaShape shape(int cards, int card, int kv_heads, k::QsaKvSplit split) {
  k::QsaShape s;
  s.hidden = 2048, s.q_heads = 24, s.kv_heads = kv_heads, s.cards = cards, s.card = card, s.split = split;
  return s;
}

void split_of_one() {
  // Qwen4: 24 q heads, 2 kv heads. One and two cards hold whole kv heads: `tokens` changes nothing.
  for (const int cards : {1, 2})
    for (int card = 0; card < cards; ++card) {
      const k::QsaShape h = shape(cards, card, 2, k::QsaKvSplit::heads), t = shape(cards, card, 2, k::QsaKvSplit::tokens);
      CHECK(t.kv_ways() == 1 && t.kv_side() == 0 && t.page_tokens() == k::kQsaPage, "TP%d card %d: the split by tokens is a split of one", cards, card);
      CHECK(t.split_ok() && h.split_ok(), "TP%d card %d: the heads split is fine either way", cards, card);
      CHECK(t.hq() == h.hq() && t.hkv() == h.hkv() && t.lgrp() == h.lgrp() && t.attn_grp() == h.attn_grp() && t.attn_hq() == h.attn_hq() && t.qkv_n() == h.qkv_n() &&
                t.q_n() == h.q_n() && t.peer_q_n() == 0 && t.o_k() == h.o_k() && t.kv0() == h.kv0(),
            "TP%d card %d: every size of `tokens` is `heads`'", cards, card);
    }
  // kv_heads == cards: one kv head per card, still nothing to split
  const k::QsaShape eq = shape(2, 1, 2, k::QsaKvSplit::tokens);
  CHECK(eq.kv_ways() == 1 && eq.hkv() == 1 && eq.kv0() == 1, "kv_heads == cards: one kv head a card, a split of one");
  // four cards share a kv head by two: the real split
  const k::QsaShape four = shape(4, 3, 2, k::QsaKvSplit::tokens);
  CHECK(four.kv_ways() == 2 && four.kv_side() == 1 && four.page_tokens() == k::kQsaPage / 2 && four.split_ok(), "TP4: two cards per kv head, each stores half a page");
  CHECK(shape(4, 0, 2, k::QsaKvSplit::heads).kv_ways() == 1, "TP4 heads: no split");
}

void effective() {
  CHECK(q::effective_kv_split(2, 1, k::QsaKvSplit::tokens) == k::QsaKvSplit::heads, "TP1 tokens runs as heads");
  CHECK(q::effective_kv_split(2, 2, k::QsaKvSplit::tokens) == k::QsaKvSplit::heads, "TP2 tokens runs as heads (kv_heads == cards)");
  CHECK(q::effective_kv_split(2, 4, k::QsaKvSplit::tokens) == k::QsaKvSplit::tokens, "TP4 tokens is the split");
  CHECK(q::effective_kv_split(2, 4, k::QsaKvSplit::heads) == k::QsaKvSplit::heads, "TP4 heads is heads");
  CHECK(q::effective_kv_split(8, 4, k::QsaKvSplit::tokens) == k::QsaKvSplit::heads, "a model with whole kv heads on four cards: nothing to split");
  // what the effective split gives the shape: kv_ways() of the asked split, when it is a split at all
  for (const int cards : {1, 2, 4}) {
    k::QsaShape s;
    s.hidden = 2048, s.q_heads = 24, s.kv_heads = 2, s.cards = cards;
    s.split = q::effective_kv_split(s.kv_heads, cards, k::QsaKvSplit::tokens);
    CHECK(s.kv_ways() == (cards == 4 ? 2 : 1), "TP%d: the effective split's kv_ways", cards);
  }
}

}  // namespace

int main() {
  split_of_one();
  effective();
  std::printf("qsa-shape-host: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
