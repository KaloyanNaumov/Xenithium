// Xenithium · the code predictor's picks on the card (code_pick.hpp).
// No contraction, before the shared pick arithmetic: `(v - top) * inv_t + g` rounds twice here as on the host.
#pragma clang fp contract(off)

#include "xenithium/arch/qwen3_tts/code_pick.hpp"

#include <bit>
#include <stdexcept>
#include <string>

#include "pick_math.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

constexpr int kPickItems = 256;                       // a row's work-group
constexpr int kKeysPerItem = kMaxPickIds / kPickItems;  // each item holds ids li, li + 256, ..
constexpr int kDigitBits = 8, kBins = 1 << kDigitBits;  // the radix select's digit of a 64-bit key
constexpr int kTopShift = 64 - kDigitBits;

using KeySlm = sycl::local_accessor<uint64_t, 1>;
using IntSlm = sycl::local_accessor<int32_t, 1>;
using LocalCount = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;

struct PickSlm {
  KeySlm keys;    // the nucleus's kept keys, sorted (bit_ceil(n) slots)
  KeySlm word;    // [1] a key every item reads
  IntSlm hist;    // [kBins] the radix select's digit counts
  IntSlm select;  // [4] the radix select's digit, the keys still needed, the digit's count; the nucleus's slot counter
};

// The digit holding the `need`-th largest candidate: sub-group 0 scans the bins from the top (lane j: a run of
// adjacent bins), the lane whose run crosses `need` walks it. select[0] = the digit, select[1] = the keys still needed
// within it, select[2] = its count.
void digit_from_top(const sycl::sub_group &sg, const IntSlm &hist, int need, const IntSlm &select) {
  const int lanes = static_cast<int>(sg.get_local_linear_range()), lane = static_cast<int>(sg.get_local_linear_id());
  const int run = (kBins + lanes - 1) / lanes;
  const auto bin = [&](int j) { return kBins - 1 - (lane * run + j); };  // the lane's j-th bin, from the top
  int part = 0;
  for (int j = 0; j < run; ++j) part += bin(j) >= 0 ? hist[bin(j)] : 0;
  const int cum = sycl::inclusive_scan_over_group(sg, part, sycl::plus<int>());
  if (cum >= need && cum - part < need) {
    int above = cum - part;
    for (int j = 0; j < run; ++j) {
      const int h = hist[bin(j)];
      if (above + h >= need) {
        select[0] = bin(j);
        select[1] = need - above;
        select[2] = h;
        return;
      }
      above += h;
    }
  }
}

// The k-th largest of the work-group's keys (each item's `mine`, 0 = no key) by a radix select from the top digit: a
// pass counts, per digit, the keys under the prefix chosen so far, takes the digit whose bin holds the k-th and stops
// when that bin holds exactly the keys still needed. The k largest keys are exactly those at or above the result
// (keys are unique). Three barriers a pass; random logits settle in two or three of the eight.
uint64_t kth_largest(const sycl::nd_item<1> &it, const uint64_t (&mine)[kKeysPerItem], int k, const PickSlm &m) {
  const auto grp = it.get_group();
  const auto sg = it.get_sub_group();
  const int li = static_cast<int>(it.get_local_id(0));
  uint64_t prefix = 0;
  int need = k;
  for (int shift = kTopShift; shift >= 0; shift -= kDigitBits) {
    const uint64_t chosen = shift == kTopShift ? 0 : ~0ull << (shift + kDigitBits);  // the digits above this one
    for (int b = li; b < kBins; b += kPickItems) m.hist[b] = 0;
    sycl::group_barrier(grp);
    for (const uint64_t key : mine)
      if (key != 0 && (key & chosen) == prefix) LocalCount(m.hist[static_cast<int>((key >> shift) & (kBins - 1))]).fetch_add(1);
    sycl::group_barrier(grp);
    if (sg.get_group_linear_id() == 0) digit_from_top(sg, m.hist, need, m.select);
    sycl::group_barrier(grp);
    prefix |= static_cast<uint64_t>(m.select[0]) << shift;
    need = m.select[1];
    if (m.select[2] == need) break;  // the whole bin is kept: its lowest key is the floor (the same for every item)
  }
  return prefix;
}

// The work-group's `n` keys (a power of two) in local memory sorted largest first, by a bitonic network: each stage
// compares pairs (i, i + j); a block of k runs descending where bit k of i is clear, so the last block ends descending.
void sort_descending(const sycl::nd_item<1> &it, const KeySlm &keys, int n) {
  const int li = static_cast<int>(it.get_local_id(0));
  for (int k = 2; k <= n; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      sycl::group_barrier(it.get_group());
      for (int p = li; p < n / 2; p += kPickItems) {
        const int i = ((p & ~(j - 1)) << 1) | (p & (j - 1));
        const uint64_t a = keys[i], b = keys[i + j];
        if ((a < b) == ((i & k) == 0)) {
          keys[i] = b;
          keys[i + j] = a;
        }
      }
    }
  sycl::group_barrier(it.get_group());
}

// The floor of the nucleus within the `kept` keys at or above `floor`: those keys gathered and sorted in local memory,
// then the shortest prefix whose weights reach top_p (pickmath::nucleus, one item in key order, as the host); its last
// key is the new floor.
uint64_t nucleus_floor(const sycl::nd_item<1> &it, const uint64_t (&mine)[kKeysPerItem], uint64_t floor, int kept, float inv_t, float top_p, const PickSlm &m) {
  const auto grp = it.get_group();
  const int li = static_cast<int>(it.get_local_id(0));
  const int slots = static_cast<int>(std::bit_ceil(static_cast<unsigned>(kept)));
  for (int i = li; i < slots; i += kPickItems) m.keys[i] = 0;
  if (li == 0) m.select[3] = 0;  // its own cell: items may still read the radix select's three
  sycl::group_barrier(grp);
  for (const uint64_t key : mine)
    if (key != 0 && key >= floor) m.keys[LocalCount(m.select[3]).fetch_add(1)] = key;
  sort_descending(it, m.keys, slots);
  if (li == 0) m.word[0] = m.keys[pickmath::nucleus(m.keys, kept, inv_t, top_p) - 1];
  sycl::group_barrier(grp);
  return m.word[0];
}

}  // namespace

sycl::event pick_codes(sycl::queue &q, int rows, int n, const float *logits, const CodeDraw *draws, int group, int32_t *codes, int frame_width) {
  if (rows < 1 || n < 1 || n > kMaxPickIds || group < 0 || group >= frame_width)
    throw std::invalid_argument("pick_codes: " + std::to_string(rows) + " rows of " + std::to_string(n) + " ids (1.." + std::to_string(kMaxPickIds) + "), group " +
                                std::to_string(group) + " of " + std::to_string(frame_width));
  const size_t sort_slots = std::bit_ceil(static_cast<unsigned>(n));
  return q.submit([&](sycl::handler &h) {
    const PickSlm m{.keys = KeySlm(sycl::range<1>(sort_slots), h), .word = KeySlm(sycl::range<1>(1), h), .hist = IntSlm(sycl::range<1>(kBins), h),
                    .select = IntSlm(sycl::range<1>(4), h)};
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kPickItems, kPickItems), [=](sycl::nd_item<1> it) {
      const auto grp = it.get_group();
      const int r = static_cast<int>(grp.get_group_id(0)), li = static_cast<int>(it.get_local_id(0));
      const CodeDraw d = draws[r];
      const float *row = logits + static_cast<size_t>(r) * n;
      uint64_t mine[kKeysPerItem];
      uint64_t largest = 0;
      for (int j = 0; j < kKeysPerItem; ++j) {
        const int i = li + j * kPickItems;
        mine[j] = i < n ? pickmath::key(row[i], i) : 0;
        largest = sycl::max(largest, mine[j]);
      }
      largest = sycl::reduce_over_group(grp, largest, sycl::maximum<uint64_t>());
      uint64_t best = largest;  // the largest logit (a row's draw is the same for its whole work-group)
      if (d.inv_t != 0) {
        const int kept = d.top_k > 0 ? sycl::min(d.top_k, n) : n;
        uint64_t floor = kept < n ? kth_largest(it, mine, kept, m) : 1;  // 1: every key (all are above 0)
        if (d.top_p < 1) floor = nucleus_floor(it, mine, floor, kept, d.inv_t, d.top_p, m);
        const float top = pickmath::key_value(largest);
        const uint64_t draw = d.draw + static_cast<uint64_t>(group);
        best = 0;
        for (const uint64_t key : mine)
          if (key != 0 && key >= floor) {
            const int32_t id = pickmath::key_id(key);
            best = sycl::max(best, pickmath::key(pickmath::score(pickmath::key_value(key), top, d.inv_t, pickmath::noise(d.key, draw, id)), id));
          }
        best = sycl::reduce_over_group(grp, best, sycl::maximum<uint64_t>());
      }
      if (li == 0) codes[static_cast<size_t>(r) * frame_width + group] = pickmath::key_id(best);
    });
  });
}

}  // namespace xenithium::arch::qwen3_tts
