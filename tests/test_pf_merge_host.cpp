// Xenithium · the plan of a qwen38 prompt call for several sequences (arch/qwen38/pf_merge.hpp), no GPU: where the rows and
// the slice records go, which calls may be shared, and, on a toy model with the same kinds of per-sequence state, that
// the shared call driven by the plan leaves every row and every slot as the sequences' own calls do.
//
// Derived from the test of nxtlvltech's b-line (see NOTICE). Copyright 2026 nxtlvltech, Apache-2.0.
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/pf_merge.hpp"

namespace {

namespace pfm = xenithium::arch::qwen38::pf_merge;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  g_failures += !ok;
}

constexpr int kChunk = 4096;

void test_plan() {
  std::vector<pfm::Member> m = {{.slot = 10, .rows = 79},
                                {.slot = 11, .rows = 64, .pos = 256, .last_rows = 3, .gdn_par = 1},
                                {.slot = 12, .rows = 128},
                                {.slot = 13, .rows = 101, .rope = 4096}};
  expect(pfm::plan(m, pfm::rows_cap(kChunk)).empty(), "plan: four sequences fit one call");
  const std::vector<pfm::SliceRecord> r = pfm::records(m);
  int row = 0, slice = 0;
  bool placed = true;
  for (const pfm::Member &mb : m) {
    placed &= mb.row0 == row && mb.slice0 == slice && mb.last_row() == row + mb.rows - 1;
    row += mb.rows, slice += mb.slices();
  }
  expect(placed && static_cast<int>(r.size()) == slice, "plan: the rows and the records follow each other without padding");
  const pfm::SliceRecord &first = r[static_cast<size_t>(m[1].slice0)], &second = r[static_cast<size_t>(m[1].slice0) + 1];
  expect(first.slot == 11 && first.pos == 256 && first.accept == 3 && first.parity == 1, "records: a continued slot's first slice has its position, pending rows and parity");
  expect(second.slot == 11 && second.pos == 260 && second.accept == 4 && second.parity == 1, "records: its next slice is four rows on and replays the slice before");
  expect(r[static_cast<size_t>(m[3].slice0)].rope == 4096 && r[0].rope == 0, "records: the rope base is the slot's");
  // the most short last slices still fit the chunk's records
  std::vector<pfm::Member> most;
  for (int i = 0; i < pfm::kMaxMembers; ++i) most.push_back({.slot = i, .rows = 249});
  expect(pfm::plan(most, pfm::rows_cap(kChunk)).empty() && pfm::records(most).size() <= kChunk / pfm::kSliceRows, "plan: the records of 16 odd lengths fit the chunk's");
}

void test_refusals() {
  const auto plan = [](std::vector<pfm::Member> m, int cap = pfm::rows_cap(kChunk)) { return pfm::plan(m, cap); };
  expect(!plan({{.slot = 1, .rows = 64}}).empty(), "plan: one sequence is refused");
  expect(!plan({{.slot = 1, .rows = 64}, {.slot = 1, .rows = 64}}).empty(), "plan: a slot twice is refused");
  expect(!plan({{.slot = 1, .rows = 100}, {.slot = 2, .rows = 100}}, 199).empty() && plan({{.slot = 1, .rows = 100}, {.slot = 2, .rows = 100}}, 200).empty(),
         "plan: refused from one row over the cap");
  const auto ok = [](auto edit) {
    pfm::Candidate c{.n = 79, .capacity = 262144, .pf_committed = true};
    edit(c);
    return pfm::refusal(c).empty();
  };
  using C = pfm::Candidate;
  expect(ok([](C &) {}), "candidate: a fresh text prompt");
  expect(!ok([](C &c) { c.n = pfm::kMinRows - 1; }) && ok([](C &c) { c.n = pfm::kMinRows; }) && ok([](C &c) { c.n = pfm::kMaxRows; }) && !ok([](C &c) { c.n = pfm::kMaxRows + 1; }),
         "candidate: the fewest and most rows");
  expect(!ok([](C &c) { c.text_only = false; }) && !ok([](C &c) { c.broken = true; }) && !ok([](C &c) { c.pending = true; }), "candidate: image rows, an aborted slot, a pending verify are refused");
  expect(ok([](C &c) { c.pos = pfm::kMaxEnd - 79; }) && !ok([](C &c) { c.pos = pfm::kMaxEnd - 78; }), "candidate: ends within the blocks that need no selection");
  expect(!ok([](C &c) { c.capacity = 78; }), "candidate: past the capacity is refused");
  std::vector<pfm::Member> burst;  // the capacity is a slot's: it bounds each sequence, not the call
  for (int i = 0; i < 10; ++i) burst.push_back({.slot = i, .rows = 390});
  expect(ok([](C &c) { c.n = 390, c.capacity = 2048; }) && pfm::plan(burst, pfm::rows_cap(kChunk)).empty() && burst.back().last_row() + 1 == 3900,
         "plan: ten sequences of slots of 2,048 tokens share a call of 3,900 rows");
  expect(ok([](C &c) { c.pf_committed = false, c.last_rows = 4; }) && !ok([](C &c) { c.pf_committed = false, c.last_rows = 5; }) &&
             !ok([](C &c) { c.pf_committed = false, c.last_rows = 2, c.tree_path = true; }),
         "candidate: pending rows the GDN replays are taken, more of them or a branch refused");
}

// ---- the toy: a recurrent scan (GDN), attention over the slot's rows (QSA), a conv over the rows before (the n-gram
// block), a row-wise map (the MoE)
struct Slot {
  uint64_t scan = 0, ring = 0;
  std::vector<uint64_t> kv;
  bool operator==(const Slot &) const = default;
};

uint64_t mix(uint64_t a, uint64_t b) {
  uint64_t x = a * 0x9E3779B97F4A7C15ull + b + 0x7F4A7C15ull;
  x = (x ^ x >> 29) * 0xBF58476D1CE4E5B9ull;
  return x ^ x >> 32;
}

// One layer over the rows x[r0, r0 + n) of a call, on one sequence's state at position pos.
void layer(std::vector<uint64_t> &x, int r0, int n, int64_t pos, Slot &s) {
  std::vector<uint64_t> y;
  for (int r = 0; r < n; ++r) y.push_back(mix(x[static_cast<size_t>(r0 + r)], r == 0 ? s.ring : x[static_cast<size_t>(r0 + r - 1)]));
  s.ring = x[static_cast<size_t>(r0 + n - 1)];
  s.kv.resize(static_cast<size_t>(pos + n));
  for (int r = 0; r < n; ++r) {
    s.scan = mix(s.scan, y[static_cast<size_t>(r)]);
    s.kv[static_cast<size_t>(pos + r)] = y[static_cast<size_t>(r)] ^ s.scan;
    uint64_t a = 0;
    for (int64_t p = 0; p <= pos + r; ++p) a = mix(a, s.kv[static_cast<size_t>(p)]);
    x[static_cast<size_t>(r0 + r)] = a;
  }
}

using Slots = std::map<int, Slot>;

// The members' rows in one call; returns their last rows.
std::vector<uint64_t> run(const std::vector<pfm::Member> &members, Slots &slots) {
  std::vector<uint64_t> x;
  for (const pfm::Member &m : members)
    for (int r = 0; r < m.rows; ++r) x.push_back(mix(static_cast<uint64_t>(m.slot) << 32 | static_cast<uint64_t>(r), 11));
  for (int l = 0; l < 3; ++l) {
    for (const pfm::Member &m : members) {
      const pfm::SliceRecord at = pfm::records(members)[static_cast<size_t>(m.slice0)];
      layer(x, m.row0, m.rows, at.pos, slots[at.slot]);
    }
    for (uint64_t &v : x) v = mix(v, 17);
  }
  std::vector<uint64_t> last;
  for (const pfm::Member &m : members) last.push_back(x[static_cast<size_t>(m.last_row())]);
  return last;
}

void test_same_as_alone() {
  std::vector<pfm::Member> shared = {{.slot = 1, .rows = 70, .pos = 130}, {.slot = 2, .rows = 64}, {.slot = 5, .rows = 128, .pos = 64}, {.slot = 9, .rows = 99}};
  Slots together;
  for (const pfm::Member &m : shared) {
    Slot &s = together[m.slot];
    s.scan = mix(static_cast<uint64_t>(m.slot), 99), s.ring = mix(static_cast<uint64_t>(m.slot), 123);
    for (int64_t p = 0; p < m.pos; ++p) s.kv.push_back(mix(static_cast<uint64_t>(m.slot), static_cast<uint64_t>(p)));
  }
  Slots alone = together, wrong = together;
  std::vector<uint64_t> first;
  for (pfm::Member m : shared) first.push_back(run({m}, alone).front());  // (row0 and slice0 are 0)
  expect(pfm::plan(shared, pfm::rows_cap(kChunk)).empty() && run(shared, together) == first, "shared call: every sequence's last row is its own call's");
  expect(together == alone, "shared call: every slot's state is its own call's");
  shared[1].row0 -= 1;  // a row of its neighbour
  expect(run(shared, wrong) != first && wrong != alone, "shared call: a row out of place shows");
}

}  // namespace

int main() {
  test_plan();
  test_refusals();
  test_same_as_alone();
  std::printf("pf-merge-host: %d failed\n", g_failures);
  return g_failures ? 1 : 0;
}
