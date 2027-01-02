// Xenithium · QSA on one card: the model's heads over the cards, the KV format and split (QsaShape), and the shapes the
// integer-XMX prefill attention serves. Host only: no SYCL. The semantics are in qsa.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "xenithium/kernels/attention/qsa_ref.hpp"

namespace xenithium::kernels {

enum class QsaKv : uint8_t { bf16, i8, i8v4 };  // i8v4: K int8, V int4
// How the cards that hold the same kv head store its KV (qsa.hpp): `heads` = each holds all of its tokens, `tokens` =
// they split the tokens (two cards per kv head only).
enum class QsaKvSplit : uint8_t { heads, tokens };
// Where the compressed index keys are stored (qsa.hpp): on every card, or each block's on one card.
enum class QsaIndexSplit : uint8_t { replicated, blocks };
inline bool qsa_kv_scaled(QsaKv kv) { return kv != QsaKv::bf16; }  // 8-bit (4-bit V) codes + scale pools
inline bool qsa_kv_v4(QsaKv kv) { return kv == QsaKv::i8v4; }

struct QsaShape {
  int hidden = 0, q_heads = 0, kv_heads = 0;  // the whole model
  int cards = 1, card = 0;
  float eps = 1e-6f;
  QsaKv kv = QsaKv::i8;
  QsaKvSplit split = QsaKvSplit::heads;
  QsaIndexSplit index = QsaIndexSplit::replicated;
  int hq() const { return q_heads / cards; }   // this card's q heads (the ones whose output it gates and projects)
  // this card's kv heads: kv_heads / cards, or (TP4: 2 kv heads over 4 cards) one kv head that
  // cards / kv_heads cards hold alike (cards 2k and 2k + 1 hold kv head k, each with half its q heads)
  int hkv() const { return kv_heads >= cards ? kv_heads / cards : 1; }
  int kv0() const { return kv_heads >= cards ? card * hkv() : card * kv_heads / cards; }  // this card's first kv head
  int grp() const { return q_heads / kv_heads; }  // the model's q heads per kv head
  int lgrp() const { return hq() / hkv(); }       // this card's q heads per kv head (grp, or grp x kv_heads / cards)
  // The KV split by tokens: the cards that share a kv head (1 = none: the heads split, or whole kv heads per card),
  // this card's place among them (it stores the positions p with p % kv_ways() == kv_side()) and the tokens of a 64-token
  // page it stores.
  int kv_ways() const { return split == QsaKvSplit::tokens && kv_heads < cards ? cards / kv_heads : 1; }
  int kv_side() const { return card % kv_ways(); }
  int page_tokens() const { return kQsaPage / kv_ways(); }
  // The index keys split by blocks: the cards that share them (1 = every card holds all), this card's place among them
  // (it stores the blocks b with b % idx_ways() == idx_side()) and the keys of a page's 16 blocks it stores.
  int idx_ways() const { return index == QsaIndexSplit::blocks ? cards : 1; }
  int idx_side() const { return card % idx_ways(); }
  int page_keys() const { return kQsaPageBlocks / idx_ways(); }
  // The attention's q heads per kv head and in all: lgrp(), or with the split every q head of the kv head (grp()).
  int attn_grp() const { return kv_ways() > 1 ? grp() : lgrp(); }
  int attn_hq() const { return hkv() * attn_grp(); }
  // the heads split over the cards: whole kv heads per card, or whole cards per kv head with its q heads split evenly
  // (the split by tokens: two cards per kv head)
  bool split_ok() const {
    return cards >= 1 && card >= 0 && card < cards && kv_heads > 0 && q_heads % kv_heads == 0 && q_heads % cards == 0 &&
           (kv_heads % cards == 0 || (cards % kv_heads == 0 && grp() % (cards / kv_heads) == 0)) && kv_ways() <= 2;
  }
  int q_n() const { return hq() * 2 * kQsaDim; }               // q | gate per head
  int peer_q_n() const { return (attn_hq() - hq()) * kQsaDim; }  // the split: the partner's q heads (no gates)
  int qkv_n() const { return q_n() + peer_q_n() + 2 * hkv() * kQsaDim; }    // ... | the partner's q (split) | k | v
  int idx_n() const { return (kQsaIdxHeads + 1) * kQsaIdxDim; }
  int o_k() const { return hq() * kQsaDim; }
  int kv_elem() const { return kv == QsaKv::bf16 ? 2 : 1; }                  // K bytes per element
  int v_row_bytes() const { return qsa_kv_v4(kv) ? kQsaDim / 2 : kQsaDim * kv_elem(); }  // one token's V of one head
  int v_scale_bytes() const { return qsa_kv_v4(kv) ? kQsaV4Scales * 2 : 4; }  // V scale bytes per (token, kv head)
};

// ---- the indexer's compressed keys: how they are stored (qsa.hpp QsaCache::kc / kc8) ----
// bf16: kc, [pages][16][128] bf16. int8 (--qsa-index-keys int8): INSTEAD of kc, kc8 [pages][16][128] int8 codes and kcs
// [pages][16] fp32 scales (qsa_ref_i8 per block: scale = amax / 127), 2,112 bytes a page against 4,096. A cache holds
// one form: the pointer that is set says which (QsaCache::index_i8()).
enum class QsaIndexKeys : uint8_t { bf16, int8 };
inline constexpr size_t kQsaPageKcBytes = static_cast<size_t>(kQsaPageBlocks) * kQsaIdxDim * 2;
inline constexpr size_t kQsaPageKc8Bytes = static_cast<size_t>(kQsaPageBlocks) * kQsaIdxDim;
inline constexpr size_t kQsaPageKcsBytes = static_cast<size_t>(kQsaPageBlocks) * 4;
inline constexpr size_t qsa_page_index_bytes(QsaIndexKeys m) { return m == QsaIndexKeys::int8 ? kQsaPageKc8Bytes + kQsaPageKcsBytes : kQsaPageKcBytes; }

// The buffers of one cache's pool, in the order every page mover walks them (the fork copy, the RAM / NVMe spill
// record, the KV lending): K, V, the K and V scales (8-bit KV), then the index keys (kc, or kc8 and kcs). `bytes` is the
// size of ONE page of that buffer. A pool that lacks a buffer (null) contributes nothing; the page movers take this list
// and nothing else, so a new pool is carried by all of them or by none.
struct QsaPagePtrs {
  void *k = nullptr, *v = nullptr, *ks = nullptr, *vs = nullptr, *kc = nullptr, *kc8 = nullptr, *kcs = nullptr;
};
struct QsaPageSizes {
  size_t k = 0, v = 0, ks = 0, vs = 0;  // bytes of one page
  size_t kc = kQsaPageKcBytes;          // (the index split: this card's blocks only)
};
inline std::vector<std::pair<void *, size_t>> qsa_page_buffers(const QsaPagePtrs &p, const QsaPageSizes &z) {
  std::vector<std::pair<void *, size_t>> b;
  if (p.k) b.push_back({p.k, z.k});
  if (p.v) b.push_back({p.v, z.v});
  if (p.ks && p.vs) {
    b.push_back({p.ks, z.ks});
    b.push_back({p.vs, z.vs});
  }
  if (p.kc) b.push_back({p.kc, z.kc});
  if (p.kc8) b.push_back({p.kc8, kQsaPageKc8Bytes});
  if (p.kcs) b.push_back({p.kcs, kQsaPageKcsBytes});
  return b;
}

// The prompt attention's kernel (qsa.hpp's QsaScratch / QsaRowsScratch::prefill_attn; server --qsa-prefill): simd, xmx (24-bit codes of q and P),
// and at 12 q heads per kv head xmx16 (16-bit codes) and xmx16p8 (16-bit q, 8-bit P).
enum class QsaPrefillAttn : uint8_t { simd, xmx, xmx16, xmx16p8 };
inline constexpr bool qsa_pf_is_xmx(QsaPrefillAttn a) { return a != QsaPrefillAttn::simd; }
// the xmx kernel's form: 0 the 24-bit codes, 1 xmx16, 2 xmx16p8 (qsa_pf_xmx.hpp)
inline constexpr int qsa_pf_xmx_form(QsaPrefillAttn a) { return a == QsaPrefillAttn::xmx16p8 ? 2 : a == QsaPrefillAttn::xmx16 ? 1 : 0; }

// ---- the tile form of the prefill attention on integer XMX (qsa.hpp QsaPrefillAttn::xmx;
// src/kernels/attention/qsa_pf_xmx_tiles.cpp; the row form, qsa_pf_xmx.cpp, has its own layout: qsa.hpp) ----
// Its DPAS calls take q heads in lane groups of 8: head h is lane h % 8 of group h / 8, a group's unused lanes hold
// zero codes. A card's 8 q heads per kv head (Qwen4-35B-A3B on one / two cards) are one group; its 6 (Flash-Next on four
// cards) one group with lanes 6 and 7 zero; its 12 (Flash-Next on one / two cards) two groups, the second with 4 heads
// (lanes 4 to 7 zero). Each group has its own q-code record and its own DPAS chain; the K codes are gathered once and
// feed every group. The softmax state of head h lives with the work-group's item qsa_pf_xmx_owner (of four).
// A new group size is one more entry of qsa_pf_xmx_heads and one more instance in qsa_attn_pf_xmx_tiles.
inline constexpr int kQsaPfXmxLanes = 8;
inline constexpr int kQsaPfXmxItems = 4;  // work-items per work-group (they split the 256 dims of o and the heads' softmax)
inline constexpr bool qsa_pf_xmx_heads(int lgrp) { return lgrp == 6 || lgrp == kQsaPfXmxLanes || lgrp == 12; }
// lane groups of a card's lgrp q heads per kv head
inline constexpr int qsa_pf_xmx_groups(int lgrp) { return (lgrp + kQsaPfXmxLanes - 1) / kQsaPfXmxLanes; }
// q heads whose softmax state one work-item carries (the last items may carry fewer: 6 heads = 2 + 2 + 2 + 0)
inline constexpr int qsa_pf_xmx_item_heads(int lgrp) { return (lgrp + kQsaPfXmxItems - 1) / kQsaPfXmxItems; }
// the work-item that carries head h's softmax state, and the head's DPAS lane group and lane
inline constexpr int qsa_pf_xmx_owner(int lgrp, int h) { return h / qsa_pf_xmx_item_heads(lgrp); }
inline constexpr int qsa_pf_xmx_group_of(int h) { return h / kQsaPfXmxLanes; }
inline constexpr int qsa_pf_xmx_lane_of(int h) { return h % kQsaPfXmxLanes; }
// q's codes per (row, kv head, lane group) the xmx kernel reads (QsaScratch::xmx_qcodes): three int8 digits of 256 dims x
// 8 lanes, then the lanes' 8 fp32 scales in a 64-byte slot. The same record at 6 heads (their q rows and partials stay 6
// wide); a (row, kv head) has qsa_pf_xmx_groups(lgrp) of them, group-major.
inline constexpr int kQsaPfXmxQcodeBytes = 3 * kQsaDim * kQsaPfXmxLanes + 64;  // 6,208
// The tile form serves this card's shape: int8-v4 KV, 6, 8 or 12 q heads per kv head, no split by tokens.
inline bool qsa_pf_xmx_tiles_fits(const QsaShape &s) { return s.kv == QsaKv::i8v4 && qsa_pf_xmx_heads(s.lgrp()) && s.kv_ways() == 1; }
// The lower-digit forms (xmx16, xmx16p8: form 1 and 2) are the tile form's, built for 12 q heads per kv head only.
inline bool qsa_pf_xmx_form_fits(const QsaShape &s, int form) { return form == 0 || (qsa_pf_xmx_tiles_fits(s) && s.lgrp() == 12); }
// Bytes of the tile form's xmx_qcodes for `rows` rows on this card.
inline size_t qsa_pf_xmx_tiles_qcode_bytes(const QsaShape &s, int rows) {
  return static_cast<size_t>(rows) * s.hkv() * qsa_pf_xmx_groups(s.lgrp()) * kQsaPfXmxQcodeBytes;
}

}  // namespace xenithium::kernels
