// The error words of the waits between the cards (arch/common/wire_words.hpp) and the report of one that expired
// (arch/qwen38/wires.hpp), no GPU.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "xenithium/arch/common/wire_words.hpp"
#include "xenithium/arch/qwen38/wires.hpp"

namespace {
int fails = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  fails += !ok;
}
namespace w = xenithium::arch::qwen38::wires;
using Words = xenithium::arch::WireWords;
}  // namespace

int main() {
  constexpr int kCards = 4;
  alignas(64) static uint32_t memory[Words::bytes(kCards) / sizeof(uint32_t)];
  memory[5] = 7;  // (an allocation's old bytes)
  Words words(memory, kCards);
  expect(!words.any(~0u), "new words are clear");
  std::set<const uint32_t *> at;
  bool inside = true;
  for (int c = 0; c < kCards; ++c)
    for (int i = 0; i < w::kWires; ++i) {
      at.insert(words.at(c, i));
      inside = inside && words.at(c, i) >= memory && words.at(c, i) + Words::kStride <= memory + Words::bytes(kCards) / sizeof(uint32_t);
    }
  expect(at.size() == static_cast<size_t>(kCards) * w::kWires && inside, "a word for each wire of each card, inside the memory");

  *words.at(2, w::kLaneShare) = 1;
  *words.at(3, w::kLaneSum + 1) = 1;
  *words.at(0, w::kPick) = 1;
  expect(!words.any(w::kStep) && words.any(w::kPrompt) && words.any(w::kPicks), "a mask sees its own wires only");
  const auto hits = words.take(w::kPrompt);
  expect(hits == std::vector<Words::Hit>{{2, w::kLaneShare}, {3, w::kLaneSum + 1}} && !words.any(w::kPrompt), "taken by card, and cleared");
  expect(words.any(w::kPicks), "the others stay");

  expect((w::kStep & w::kPrompt) == 0 && (w::kPicks & (w::kStep | w::kPrompt | w::kDrafter)) == 0 && (w::kDrafter & (w::kStep | w::kPrompt)) == 0 &&
             (w::kContext & (w::kStep | w::kPrompt | w::kPicks | w::kDrafter)) == 0 &&
             (w::kLists & (w::kStep | w::kPrompt | w::kPicks | w::kDrafter | w::kContext)) == 0 &&
             (w::kStep | w::kPrompt | w::kPicks | w::kLists | w::kDrafter | w::kContext) == (1u << w::kWires) - 1,
         "every wire belongs to a step, a prompt call, the pick, the drafter or its context");
  std::set<std::string> kinds;
  for (int i = 0; i < w::kWires; ++i) kinds.insert(w::kKinds[static_cast<size_t>(w::kind_of(i))]);
  expect(kinds.size() == w::kKinds.size() && w::kind_of(w::kLaneSum + 3) == w::kind_of(w::kLaneSum) && w::kind_of(w::kNgramShare) == static_cast<int>(w::kKinds.size()) - 1,
         "every kind has a wire, the four lanes share theirs");

  w::Report r{.prompt = true, .hits = hits, .seqs = {{5, 120, 448}, {9, 64, 0}}, .number = 812, .rows = 184, .lanes = 1, .part = 3, .layer0 = 12, .layer1 = 17, .layers = 48,
              .ms = 4213, .limit_ms = 4000, .detail = "lane lines"};
  expect(w::text(r) == "qwen38: 2 waits between the cards expired: lane_share 0 on card 2, lane_sum 1 on card 3; prompt call 812 of 184 rows in 1 lane, part 3, layers 12 to 17 of 48; "
                       "4213 ms (a wait's limit is 4000); slots 5 (120 at 448), 9 (64 at 0); lane lines",
         "a prompt call's report: " + w::text(r));
  r = {.hits = {{1, w::kDecodeExperts}}, .seqs = {{0, 8, 1000}}, .number = 7, .rows = 8, .ms = 1002, .limit_ms = 1000, .detail = {}};
  expect(w::text(r) == "qwen38: 1 wait between the cards expired: decode_experts on card 1; step 7 of 8 rows; 1002 ms (a wait's limit is 1000); slots 0 (8 at 1000)", "a step's report");

  // what a step pays for the check
  const auto t0 = std::chrono::steady_clock::now();
  int set = 0;
  constexpr int kRounds = 1'000'000;
  for (int i = 0; i < kRounds; ++i) set += words.any(w::kStep | w::kDrafter | w::kContext);
  const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / kRounds;
  std::printf("the check of a step on four cards: %.0f ns (words in the host's cache)\n", ns);
  expect(set == 0, "no word set");
  return fails ? 1 : 0;
}
