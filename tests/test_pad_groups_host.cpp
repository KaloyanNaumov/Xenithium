// The drafter's segment groups at the context limit (arch/common/pad_groups.hpp), no GPU.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "xenithium/arch/common/pad_groups.hpp"

namespace {
int fails = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  fails += !ok;
}
// every segment once, and no pass pads a segment past its room
bool sound(const std::vector<int> &group, const std::vector<int> &rows, const std::vector<int64_t> &room) {
  std::vector<int> seen;
  for (const auto &pass : xenithium::arch::pad_groups(group, rows, room)) {
    if (pass.empty()) return false;
    int widest = 0;
    for (const int i : pass) widest = std::max(widest, rows[static_cast<size_t>(i)]), seen.push_back(i);
    for (const int i : pass)
      if (widest > room[static_cast<size_t>(i)]) return false;
  }
  std::vector<int> want = group;
  std::ranges::sort(want);
  std::ranges::sort(seen);
  return seen == want;
}
}  // namespace

int main() {
  using Groups = std::vector<std::vector<int>>;
  using xenithium::arch::pad_groups;
  // a chat 4 positions before a capacity of 262,144 beside a stream with 8 rows
  expect(pad_groups({0, 1}, std::vector<int>{4, 8}, std::vector<int64_t>{4, 100000}) == Groups{{1}, {0}}, "a segment without room for the widest rows passes alone");
  expect(pad_groups({0, 1}, std::vector<int>{4, 8}, std::vector<int64_t>{8, 8}) == Groups{{0, 1}}, "room for exactly the widest rows: one pass");
  expect(pad_groups({0, 1, 2}, std::vector<int>{1, 8, 2}, std::vector<int64_t>{2, 8, 3}) == Groups{{1}, {0}, {2}}, "two segments without room");
  expect(pad_groups({2}, std::vector<int>{1, 1, 5}, std::vector<int64_t>{1, 1, 5}) == Groups{{2}}, "a segment by itself at the last position");
  expect(pad_groups({}, std::vector<int>{}, std::vector<int64_t>{}).empty(), "no segments, no pass");
  bool all = true;
  for (int a = 1; a <= 16; ++a)
    for (int b = 1; b <= 16; ++b)
      for (int ra = a; ra <= 17; ++ra)
        for (int rb = b; rb <= 17; ++rb) all = all && sound({0, 1}, {a, b}, {ra, rb});
  expect(all, "two segments: every row count and every room up to 17 positions");
  std::mt19937 rng(5);
  for (int t = 0; t < 20000; ++t) {
    const int n = 1 + static_cast<int>(rng() % 16);
    std::vector<int> group, rows;
    std::vector<int64_t> room;
    for (int i = 0; i < n; ++i) group.push_back(i), rows.push_back(1 + static_cast<int>(rng() % 16)), room.push_back(rows.back() + static_cast<int>(rng() % 20));
    all = all && sound(group, rows, room);
  }
  expect(all, "up to 16 segments, 20,000 draws");
  return fails ? 1 : 0;
}
