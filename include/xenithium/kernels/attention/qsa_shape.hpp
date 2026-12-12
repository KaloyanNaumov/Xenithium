// Xenithium · QSA on one card: the model's heads over the cards, the KV format and split (QsaShape), and the shapes the
// integer-XMX prefill attention serves. Host only: no SYCL. The semantics are in qsa.hpp.
#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/attention/qsa_ref.hpp"

namespace xenithium::kernels {

enum class QsaKv : uint8_t { bf16, i8, i8v4 };  // i8v4: K int8, V int4
// How the cards that hold the same kv head store its KV (qsa.hpp): `heads` = each holds all of its tokens, `tokens` =
// they split the tokens (two cards per kv head only).
enum class QsaKvSplit : uint8_t { heads, tokens };
inline bool qsa_kv_scaled(QsaKv kv) { return kv != QsaKv::bf16; }  // 8-bit (4-bit V) codes + scale pools
inline bool qsa_kv_v4(QsaKv kv) { return kv == QsaKv::i8v4; }

struct QsaShape {
  int hidden = 0, q_heads = 0, kv_heads = 0;  // the whole model
  int cards = 1, card = 0;
  float eps = 1e-6f;
  QsaKv kv = QsaKv::i8;
  QsaKvSplit split = QsaKvSplit::heads;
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

// ---- the prefill attention on integer XMX (qsa.hpp QsaPrefillAttn::xmx; src/kernels/attention/qsa_pf_xmx.cpp) ----
// Its DPAS calls take q heads in lane groups of 8: head h is lane h % 8 of group h / 8, a group's unused lanes hold
// zero codes. A card's 8 q heads per kv head (Qwen4-35B-A3B on one / two cards) are one group; its 6 (Flash-Next on four
// cards) one group with lanes 6 and 7 zero; its 12 (Flash-Next on one / two cards) two groups, the second with 4 heads
// (lanes 4 to 7 zero). Each group has its own q-code record and its own DPAS chain; the K codes are gathered once and
// feed every group. The softmax state of head h lives with the work-group's item qsa_pf_xmx_owner (of four).
// A new group size is one more entry of qsa_pf_xmx_heads and one more instance in qsa_attn_pf_xmx.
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
// The xmx kernel serves this card's shape: int8-v4 KV, 6, 8 or 12 q heads per kv head, no split by tokens.
inline bool qsa_pf_xmx_fits(const QsaShape &s) { return s.kv == QsaKv::i8v4 && qsa_pf_xmx_heads(s.lgrp()) && s.kv_ways() == 1; }
// Bytes of xmx_qcodes for `rows` rows on this card.
inline size_t qsa_pf_xmx_qcode_bytes(const QsaShape &s, int rows) {
  return static_cast<size_t>(rows) * s.hkv() * qsa_pf_xmx_groups(s.lgrp()) * kQsaPfXmxQcodeBytes;
}

}  // namespace xenithium::kernels
