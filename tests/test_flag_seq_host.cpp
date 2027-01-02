// The numbers on the prompt path's flag lines (arch/qwen38/flag_seq.hpp), no GPU: no send finds its number on the line.
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

#include "xenithium/arch/qwen38/flag_seq.hpp"

namespace {
int fails = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  fails += !ok;
}
constexpr uint32_t kSeqs = 4096;
constexpr int kLanes = 4;
using Seq = xenithium::arch::qwen38::PromptFlagSeq<kLanes, kSeqs>;
}  // namespace

int main() {
  // lane 3 and the selection's lines rest while lane 0 makes a whole turn of the numbers, and one more or less
  for (const int rest : {4093, 4094, 4095, 4096, 2 * 4095 - 1, 8190}) {
    Seq s;
    const uint32_t lane3 = s.lane(3), sel2 = s.select(2);
    for (int i = 0; i < rest; ++i) s.lane(0);
    const bool a = s.lane(3) != lane3;
    for (int i = 0; i < 4095; ++i) s.lane(1);
    expect(a && s.select(2) != sel2, "lines that rested for " + std::to_string(rest) + " sends of lane 0 get another number");
  }
  // the n-gram block shares its rows on the selection's lines in every call; the index lists' lines rest until a long prompt selects
  for (const int rest : {4093, 4094, 4095, 4096, 8190}) {
    Seq s;
    const uint32_t lists0 = s.lists(0);
    for (int i = 0; i < rest; ++i) s.select(0);
    expect(s.lists(0) != lists0 && s.last_lists(0) == lists0 + 1, "the index lists' lines that rested for " + std::to_string(rest) + " shares on the selection's get another number");
  }
  // any order of sends: a line never holds the number of the send that comes next, and every number has its table entry
  Seq s;
  std::array<uint32_t, 3 * kLanes> line{};
  std::mt19937 rng(11);
  bool fresh = true, in_table = true;
  for (int i = 0; i < 400000; ++i) {
    const int at = rng() % 64 ? 0 : static_cast<int>(rng() % line.size());  // lane 0 takes most sends
    const uint32_t ahead = at < kLanes ? s.peek_lane(at) : 0;
    const uint32_t n = at < kLanes ? s.lane(at) : at < 2 * kLanes ? s.select(at - kLanes) : s.lists(at - 2 * kLanes);
    fresh = fresh && n != line[static_cast<size_t>(at)] && (at >= kLanes || (ahead == n && s.last_lane(at) == n));
    in_table = in_table && n >= 1 && n < kSeqs;
    line[static_cast<size_t>(at)] = n;
  }
  expect(fresh, "400,000 sends: a line never holds the next send's number");
  expect(in_table, "every number is 1 .. 4,095");
  return fails ? 1 : 0;
}
