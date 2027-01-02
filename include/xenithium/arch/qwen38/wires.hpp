// Xenithium · qwen38: the waits between the cards by name, and the report of one that expired (no SYCL, host-testable).
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/arch/common/wire_words.hpp"

namespace xenithium::arch::qwen38::wires {

// The wires' words (arch::WireWords). The prompt path's lanes have one each.
inline constexpr int kLanes = 4;
enum Wire : int {
  kDecodeSum, kDecodeShare, kDecodeExperts, kDecodeKvPair, kPick, kDrafterSum, kDrafterTopk, kNgramRows,
  kIndexLists, kDrafterContext, kPromptRows, kPromptExperts, kPromptKvPair,
  kLaneSum, kLaneShare = kLaneSum + kLanes, kLaneSelect = kLaneShare + kLanes, kNgramShare = kLaneSelect + kLanes,
  kWires
};
static_assert(kWires <= WireWords::kWiresMax);
constexpr uint32_t bits(int first, int count = 1) { return ((1u << count) - 1u) << first; }
// A decode step's; the prompt calls'; the token pick and the exchange of the index lists (XEN_INDEX_SPLIT), which both
// use; the drafter's own passes, whose errors cost guesses only (the verify takes none but the model's own tokens); the
// drafter's context pass behind a prompt call, which runs on the prompt's wire.
inline constexpr uint32_t kStep = bits(kDecodeSum, 4) | bits(kNgramRows), kPrompt = bits(kPromptRows, kWires - kPromptRows),
                          kPicks = bits(kPick), kLists = bits(kIndexLists), kDrafter = bits(kDrafterSum, 2), kContext = bits(kDrafterContext);

// The kinds a counter tells apart (the lanes together), and their names (the metric's label).
inline constexpr std::array<const char *, 17> kKinds{"decode_sum", "decode_share", "decode_experts", "decode_kv_pair", "pick", "drafter_sum", "drafter_topk", "ngram_rows", "index_lists",
                                                     "drafter_context", "prompt_rows", "prompt_experts", "prompt_kv_pair", "lane_sum", "lane_share", "lane_select", "ngram_share"};
constexpr int kind_of(int wire) { return wire < kLaneSum ? wire : kLaneSum + (wire - kLaneSum) / kLanes; }
constexpr bool has_lane(int wire) { return wire >= kLaneSum && wire < kNgramShare; }
constexpr int lane_of(int wire) { return has_lane(wire) ? (wire - kLaneSum) % kLanes : 0; }

// A call whose waits expired.
struct Report {
  struct Seq {
    int slot = 0, rows = 0;
    int64_t pos = 0;
  };
  bool prompt = false;
  std::vector<WireWords::Hit> hits;
  std::vector<Seq> seqs;
  uint64_t number = 0;            // the step's or the prompt call's, since the start
  int rows = 0, lanes = 0;
  int part = 0;                   // a prompt call's part (1 = the first) with its layers [layer0, layer1) of `layers`
  int layer0 = 0, layer1 = 0, layers = 0;
  bool end = false;               // the part ended the call (the head ran in it)
  double ms = 0, limit_ms = 0;    // the time since the part or step was started; the bound of one wait at the cards' top clock
  std::string detail;             // the flag lines as they stand, ...
};
inline std::string text(const Report &r) {
  std::string s = "qwen38: " + std::to_string(r.hits.size()) + (r.hits.size() == 1 ? " wait" : " waits") + " between the cards expired:";
  for (size_t i = 0; i < r.hits.size(); ++i) {
    s += std::string(i ? ", " : " ") + kKinds[static_cast<size_t>(kind_of(r.hits[i].wire))];
    if (has_lane(r.hits[i].wire)) s += " " + std::to_string(lane_of(r.hits[i].wire));
    s += " on card " + std::to_string(r.hits[i].card);
  }
  s += r.prompt ? "; prompt call " : "; step ";
  s += std::to_string(r.number) + " of " + std::to_string(r.rows) + " rows";
  if (r.prompt) {
    s += r.lanes > 0 ? " in " + std::to_string(r.lanes) + (r.lanes == 1 ? " lane" : " lanes") : " on every card";
    s += ", part " + std::to_string(r.part) + ", layers " + std::to_string(r.layer0) + " to " + std::to_string(r.layer1) + " of " + std::to_string(r.layers) +
         (r.end ? " and the head" : "");
  }
  char b[96];
  std::snprintf(b, sizeof b, "; %.0f ms (a wait's limit is %.0f); slots", r.ms, r.limit_ms);
  s += b;
  for (size_t i = 0; i < r.seqs.size(); ++i)
    s += std::string(i ? ", " : " ") + std::to_string(r.seqs[i].slot) + " (" + std::to_string(r.seqs[i].rows) + " at " + std::to_string(r.seqs[i].pos) + ")";
  if (!r.detail.empty()) s += "; " + r.detail;
  return s;
}

}  // namespace xenithium::arch::qwen38::wires
