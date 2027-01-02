// Host-only gate for QSA (precise floating point, like the code under test): YaRN correction
// bounds, the rotary table, the int8 KV codes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/attention/qsa_parts.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/attention/qsa_shape.hpp"
#include "xenithium/kernels/attention/trained_qsa_pages.hpp"

namespace {
namespace k = xenithium::kernels;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }

void test_host() {
  {
    bool ok = true;
    for (const int ways : {1, 2, 4})
      for (int n = 0; n < 70; ++n)
        for (int side = 0; side < ways; ++side) {
          int held = 0;
          for (int b = 0; b < n; ++b) held += b % ways == side;
          ok &= k::qsa_side_blocks(n, ways, side) == held;
        }
    expect(ok, "index split: qsa_side_blocks == the blocks b < n with b % ways == side, 1 / 2 / 4 cards");
  }
  {  // the top 512 of the union of the cards' own top 512 == the top 512 of all blocks, down to one key value for every block
    std::mt19937 rng(7);
    bool ok = true;
    for (const int ways : {2, 4})
      for (const int n : {1, 3, 511, 513, 2049, 5000})
        for (const uint32_t values : {1u, 3u, 40u, 0x7F000000u}) {
          std::vector<uint32_t> keys(static_cast<size_t>(n));
          for (uint32_t &key : keys) key = rng() % values;
          std::vector<int> met;  // the cards' lists as block ids
          for (int side = 0; side < ways; ++side) {
            std::vector<uint32_t> own;
            for (int b = side; b < n; b += ways) own.push_back(keys[static_cast<size_t>(b)]);
            for (const int place : k::qsa_ref_select(own.data(), static_cast<int>(own.size()), k::kQsaTopBlocks)) met.push_back(place * ways + side);
          }
          std::sort(met.begin(), met.end());  // (ties go to the lowest block: the merge reads the union by block)
          std::vector<uint32_t> met_keys;
          for (const int b : met) met_keys.push_back(keys[static_cast<size_t>(b)]);
          std::vector<int> merged;
          for (const int at : k::qsa_ref_select(met_keys.data(), static_cast<int>(met.size()), k::kQsaTopBlocks)) merged.push_back(met[static_cast<size_t>(at)]);
          ok &= merged == k::qsa_ref_select(keys.data(), n, k::kQsaTopBlocks);
        }
    expect(ok, "index split: the selection from the cards' lists == the selection over all blocks, 2 / 4 cards, random and tied keys");
  }
  {
    bool ok = true;
    const int dims[3] = {64, 128, 256}, lo[3] = {14, 28, 56}, hi[3] = {22, 43, 85};
    for (int i = 0; i < 3; ++i) {
      const auto b = k::qsa_yarn_bounds(dims[i], 1e7, 262144, 32, 1);
      ok &= b.low == lo[i] && b.high == hi[i];
    }
    expect(ok, "YaRN correction bounds at factor 2, theta 1e7, 262,144 trained: 14/22, 28/43, 56/85 (rotary 64 / 128 / 256)");
  }
  {
    const auto t = k::qsa_rope_table(300000, 64, 1e7, k::QsaYarn{});
    bool ok = true;
    for (int64_t p : {0LL, 1LL, 777LL, 262143LL, 299999LL})
      for (int i = 0; i < 32; ++i) {
        const float inv = 1.0f / std::pow(1e7f, static_cast<float>(2 * i) / 64.f);
        const float ang = static_cast<float>(p) * inv;
        ok &= t[p * 64 + i] == k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(ang))));
        ok &= t[p * 64 + 32 + i] == k::bf16_bits(static_cast<float>(std::sin(static_cast<double>(ang))));
      }
    k::QsaYarn y2;
    y2.factor = 2;
    const auto t2 = k::qsa_rope_table(4, 64, 1e7, y2);
    const auto b = k::qsa_yarn_bounds(64, 1e7, 262144, 32, 1);
    const float mscale = static_cast<float>(1 + 0.1 * std::log(2.0));
    ok &= t2[0] == k::bf16_bits(mscale);  // cos(0) = attention factor
    for (int i = 0; i < 32; ++i) {
      const float pf = std::pow(1e7f, static_cast<float>(2 * i) / 64.f);
      const float want = i < b.low ? 1.0f / pf : (i > b.high ? 1.0f / (2.f * pf) : -1.f);
      if (want < 0) continue;
      ok &= t2[64 + i] == k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(1.f * want))) * mscale);
    }
    expect(ok, "rotary table: factor 1 == the plain fp32-angle formula; YaRN 2: cos(0) = 1 + 0.1 ln 2, pairs below / above the ramp keep / halve");
  }
  {
    // The load's automatic factor for a max context (qsa_yarn_for): 1 up to the trained positions, past them the
    // smallest factor in steps of 0.01 reaching it; whole factors exact, so their tables equal the integer rule's.
    struct Case {
      int64_t ctx, trained;
      double factor;
    };
    const Case cs[] = {{64, 262144, 1.0},        {262144, 262144, 1.0},    {262208, 262144, 1.01},  {333000, 262144, 1.28},
                       {524288, 262144, 2.0},    {524352, 262144, 2.01},   {1048576, 262144, 4.0},  {1048576, 524288, 2.0},
                       {600000, 524288, 1.15}};
    bool ok = true;
    for (const Case &c : cs) {
      const k::QsaYarn y = k::qsa_yarn_for(c.ctx, c.trained);
      const bool hit = y.factor == c.factor && y.orig == c.trained && y.attn_factor == 0;
      const bool reaches = static_cast<double>(c.trained) * y.factor >= static_cast<double>(c.ctx);
      const bool smallest = y.factor == 1.0 || static_cast<double>(c.trained) * (y.factor - 0.01) < static_cast<double>(c.ctx);
      if (!(hit && reaches && smallest))
        std::printf("  qsa_yarn_for(%lld, %lld) = %.6f (want %.2f)\n", static_cast<long long>(c.ctx), static_cast<long long>(c.trained), y.factor, c.factor);
      ok &= hit && reaches && smallest;
    }
    k::QsaYarn whole;  // the integer rule: factor ceil(context / trained), orig 262,144
    whole.factor = 4;
    ok &= k::qsa_rope_table(4096, 64, 1e7, k::qsa_yarn_for(1048576, 262144)) == k::qsa_rope_table(4096, 64, 1e7, whole);
    ok &= k::qsa_rope_table(4096, 64, 1e7, k::qsa_yarn_for(262144, 262144)) == k::qsa_rope_table(4096, 64, 1e7, k::QsaYarn{});
    expect(ok, "YaRN auto factor: 1 to the trained positions, then the smallest 0.01 step reaching the context (333,000 -> 1.28); "
               "whole factors give the integer rule's table, factor 1 the plain table");
  }
  {
    // int8 KV codes: the amax element at +-127, every code the nearest multiple of the scale, an
    // all-zero row = 0 codes / 0 scale.
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 3.f);
    bool ok = true;
    double e8 = 0, ss = 0;
    for (int rep = 0; rep < 200 && ok; ++rep) {
      std::vector<float> x(256);
      const float sc = std::ldexp(1.f, rep % 40 - 20);
      for (auto &v : x) v = bfr(nd(rng) * sc);
      std::vector<int8_t> c(256);
      float s;
      k::qsa_ref_i8(x.data(), 256, c.data(), &s);
      int top = 0;
      for (int i = 0; i < 256; ++i) {
        const double q = static_cast<double>(c[i]) * s;
        // nearest up to the rounding of 127 / amax vs amax / 127 (a tie can go either way)
        ok &= c[i] >= -127 && c[i] <= 127 && std::fabs(q - x[i]) <= 0.5 * s * (1 + 1e-4);
        top = std::max(top, std::abs(static_cast<int>(c[i])));
        e8 += (q - x[i]) * (q - x[i]);
        ss += static_cast<double>(x[i]) * x[i];
      }
      ok &= top == 127;
    }
    std::vector<float> z(256, 0.f);
    std::vector<int8_t> cz(256, 1);
    float sz = 1.f;
    k::qsa_ref_i8(z.data(), 256, cz.data(), &sz);
    ok &= sz == 0.f && std::all_of(cz.begin(), cz.end(), [](int8_t v) { return v == 0; });
    char what[200];
    std::snprintf(what, sizeof what, "int8 KV codes: amax at +-127, every code the nearest, zero row = 0 (relative RMS error %.2e)",
                  std::sqrt(e8 / ss));
    expect(ok, what);
  }
}

void test_trained_pages() {
  std::vector<int32_t> ids(k::kTrainedQsaTopBlocks);
  std::iota(ids.begin(), ids.end(), 0);
  int32_t entries[k::kTrainedQsaPages]{};
  expect(k::trained_qsa_pack_row(2047, ids.data(), 512, entries) == 0 &&
         k::trained_qsa_pack_row(2048, ids.data(), 512, entries) == 0,
         "trained page pack: all-visible prefix and first partial block stay dense");

  // 512 selected blocks end on page 31; the current block on page 33 is
  // mandatory even though the intermediate page wasn't selected.
  const int pos = 33 * k::kQsaPage + 4;
  const int n = k::trained_qsa_pack_row(pos, ids.data(), 512, entries);
  const uint32_t last = k::trained_qsa_mask(entries[32]);
  expect(n == 33 && k::trained_qsa_page(entries[31]) == 31 && k::trained_qsa_mask(entries[31]) == 0xffffu &&
         k::trained_qsa_page(entries[32]) == 33 && last == 2 &&
         !k::trained_qsa_keeps(last, 3) && k::trained_qsa_keeps(last, 4) && !k::trained_qsa_keeps(last, 8),
         "trained page pack: ordered logical pages include the current block without adding skipped blocks");

  int32_t physical[34]{};
  physical[33] = 7;
  expect(k::trained_qsa_page_base(physical, k::trained_qsa_page(entries[32]), 3, 1) == (7 * 3 + 1) * k::kQsaPage,
         "trained page walk uses the slot's nonidentity physical page table");
  ids.back() = (pos + 1) / k::kQsaCompress;
  const bool rejects_future = k::trained_qsa_pack_row(pos, ids.data(), 512, entries) == -1;
  ids.back() = ids[510];
  expect(rejects_future && k::trained_qsa_pack_row(pos, ids.data(), 512, entries) == -1,
         "trained page pack rejects future and duplicate blocks");
}

// The packed plan is shared by the decode handoff and the XMX prefill mask
// path. Test mixed dense/sparse rows and per-head fallback without a GPU.
void test_trained_plan_regressions() {
  std::vector<int32_t> first(512); std::iota(first.begin(), first.end(), 0);
  std::vector<int32_t> with_own=first; with_own.back()=528;
  int32_t a[k::kTrainedQsaPages]{}, b[k::kTrainedQsaPages]{};
  const int n0=k::trained_qsa_pack_row(2115,first.data(),512,a);
  const int n1=k::trained_qsa_pack_row(2115,with_own.data(),512,b);
  expect(n0==33 && n1==33 && k::trained_qsa_page(a[32])==33 && k::trained_qsa_mask(a[32])==1 &&
         k::trained_qsa_page(b[32])==33 && k::trained_qsa_mask(b[32])==1,
         "trained plan: current block appears exactly once whether selected or appended");

  auto reversed=first; std::reverse(reversed.begin(),reversed.end());
  const std::vector<k::TrainedQsaRow> mixed={{2047,first},{2115,reversed}};
  const auto plan=k::trained_qsa_plan(mixed,4);
  bool ok=plan.sparse() && plan.counts.size()==8 && plan.entries.size()==2*k::kTrainedQsaPages;
  if(ok) {
    for(int h=0;h<4;++h) ok &= plan.counts[h]==0 && plan.counts[4+h]==n0;
    ok &= std::all_of(plan.entries.begin(),plan.entries.begin()+k::kTrainedQsaPages,[](int x){return x==0;});
    ok &= std::equal(a,a+n0,plan.entries.begin()+k::kTrainedQsaPages);
  }
  expect(ok,"trained plan: mixed dense/sparse rows retain per-head dense fallback and sort unsorted input");
  const std::vector<k::TrainedQsaRow> all_dense={{2047,first}};
  const auto dense=k::trained_qsa_plan(all_dense,1);
  expect(!dense.sparse() && dense.counts.empty(),"trained plan: all-visible rows use stock dense dispatch");

  bool duplicate=false, future=false, missing=false, bad_heads=false;
  auto rejects=[&](const std::vector<int32_t> &v){try { const std::vector<k::TrainedQsaRow> rows={{2115,v}}; (void)k::trained_qsa_plan(rows,1); return false; } catch(const std::invalid_argument&) { return true; }};
  auto bad=first; bad.back()=bad[510]; duplicate=rejects(bad);
  bad=first; bad.back()=529; future=rejects(bad);
  bad=first; bad.pop_back(); missing=rejects(bad);
  try { (void)k::trained_qsa_plan(mixed,0); } catch(const std::invalid_argument&) { bad_heads=true; }
  expect(duplicate && future && missing && bad_heads,"trained plan: duplicate, future, incomplete and invalid head count rejected");

  int32_t pages[34]{}; pages[0]=19; pages[33]=7;
  expect(k::trained_qsa_page_base(pages,0,4,3)==(19*4+3)*k::kQsaPage &&
         k::trained_qsa_page_base(pages,33,4,3)==(7*4+3)*k::kQsaPage,
         "trained plan: separated logical pages use nonidentity slot mapping for every KV head");
}

}  // namespace

// qsa_rows in two calls per card (the prefill's owner selection): every card's select is submitted before any card's
// rest, whose wait for the other cards' rows the caller queues first. One pass (select and rest card by card) made
// cards 0-2 of four time out in that wait.
void test_rows_call_order() {
  for (int cards = 1; cards <= 4; ++cards) {
    k::QsaRowsCall calls[8];
    int n = k::qsa_rows_call_order(cards, true, calls);
    bool ok = n == 2 * cards;
    for (int i = 0; ok && i < n; ++i) ok = calls[i].card == i % cards && calls[i].part == (i < cards ? k::QsaRowsPart::select : k::QsaRowsPart::rest);
    expect(ok, "qsa_rows call order, " + std::to_string(cards) + " card(s), owner selection: select on every card, then rest on every card");
    n = k::qsa_rows_call_order(cards, false, calls);
    ok = n == cards;
    for (int i = 0; ok && i < n; ++i) ok = calls[i].card == i && calls[i].part == k::QsaRowsPart::all;
    expect(ok, "qsa_rows call order, " + std::to_string(cards) + " card(s), no owner selection: one whole call per card");
  }
}

// The shapes the integer-XMX prefill attention serves (qsa_shape.hpp: the server's refusal, qsa_rows' check and the
// kernel's instance ask the same rule) and its q codes' size, which the 6-head shape shares with the 8-head one.
void test_pf_xmx_shapes() {
  auto shape = [](int q_heads, int kv_heads, int cards, k::QsaKv kv, k::QsaKvSplit split = k::QsaKvSplit::heads, int card = 0) {
    k::QsaShape s;
    s.q_heads = q_heads, s.kv_heads = kv_heads, s.cards = cards, s.card = card, s.kv = kv, s.split = split;
    return s;
  };
  const k::QsaKv v4 = k::QsaKv::i8v4;
  const k::QsaShape q4_1 = shape(16, 2, 1, v4), q4_2 = shape(16, 2, 2, v4), fn_4 = shape(24, 2, 4, v4);
  expect(k::qsa_pf_xmx_tiles_fits(q4_1) && q4_1.lgrp() == 8 && q4_1.hkv() == 2 && k::qsa_pf_xmx_tiles_fits(q4_2) && q4_2.lgrp() == 8 && q4_2.hkv() == 1 &&
             !k::qsa_pf_xmx_tiles_fits(shape(16, 2, 4, v4)),
         "xmx prefill shapes, 16 q / 2 kv heads (Qwen4-35B-A3B), int8-v4 KV: one card (2 kv heads x 8) and two cards (1 x 8) fit, four cards (1 x 4) do not");
  {
    bool ok = true;
    for (int card = 0; card < 4; ++card) {
      const k::QsaShape s = shape(24, 2, 4, v4, k::QsaKvSplit::heads, card);
      ok &= k::qsa_pf_xmx_tiles_fits(s) && s.lgrp() == 6 && s.hkv() == 1 && s.attn_grp() == 6 && s.attn_hq() == 6;
      ok &= !k::qsa_pf_xmx_tiles_fits(shape(24, 2, 4, v4, k::QsaKvSplit::tokens, card));
    }
    expect(ok, "xmx prefill shapes, 24 q / 2 kv heads (Flash-Next), int8-v4 KV: each of four cards fits at 6 q heads of one kv head "
               "(6 partials per tile group); the split by tokens does not");
  }
  {
    bool ok = true;
    for (const int cards : {1, 2}) {
      const k::QsaShape s = shape(24, 2, cards, v4);
      ok &= k::qsa_pf_xmx_tiles_fits(s) && s.lgrp() == 12 && s.hkv() == 2 / cards && k::qsa_pf_xmx_groups(s.lgrp()) == 2;
    }
    ok &= !k::qsa_pf_xmx_tiles_fits(shape(24, 2, 1, k::QsaKv::i8)) && !k::qsa_pf_xmx_tiles_fits(shape(24, 2, 2, k::QsaKv::bf16));
    expect(ok, "xmx prefill shapes, 24 q / 2 kv heads (Flash-Next) on one or two cards, int8-v4 KV: 12 q heads per kv head fit (two lane groups); "
               "int8 and bf16 KV do not");
    bool bad = true;
    for (const int g : {1, 2, 3, 4, 5, 7, 9, 10, 11, 13, 16, 24}) bad &= !k::qsa_pf_xmx_heads(g);
    expect(bad, "xmx prefill shapes: no instance for 1 to 5, 7, 9 to 11, 13, 16 or 24 q heads per kv head (refused, not rounded)");
  }
  expect(k::qsa_pf_xmx_tiles_fits(shape(12, 2, 1, v4)), "xmx prefill shapes, 12 q / 2 kv heads on one card (2 kv heads x 6: the GPU gate's g6), int8-v4 KV: fits");
  {
    bool ok = true;
    for (const k::QsaKv kv : {k::QsaKv::i8, k::QsaKv::bf16}) ok &= !k::qsa_pf_xmx_tiles_fits(shape(16, 2, 1, kv)) && !k::qsa_pf_xmx_tiles_fits(shape(24, 2, 4, kv));
    expect(ok, "xmx prefill shapes: int8 and bf16 KV do not fit at 8 or at 6 q heads per kv head");
  }
  expect(k::kQsaPfXmxQcodeBytes == 6208 && k::qsa_pf_xmx_tiles_qcode_bytes(fn_4, 192) == 1191936u && k::qsa_pf_xmx_tiles_qcode_bytes(q4_1, 192) == 2383872u &&
             k::qsa_pf_xmx_tiles_qcode_bytes(shape(24, 2, 1, v4), 192) == 4767744u && k::qsa_pf_xmx_tiles_qcode_bytes(shape(24, 2, 2, v4), 192) == 2383872u &&
             k::qsa_part_slots(k::kQsaPfTiles) == 5,
         "xmx prefill q codes: 6,208 bytes per (row, kv head, lane group): 6 heads as 8 (192 rows: 1,191,936 on a four-card Flash-Next card, "
         "2,383,872 on one Qwen4 card), 12 heads two groups (4,767,744 for two kv heads on one Flash-Next card, 2,383,872 for one on two cards); "
         "5 partial slots per (row, kv head)");
}

// ---- the integer-XMX prompt attention's lane groups: a CPU model of qsa_pf_xmx.cpp's indexing and numerics ----
// The kernel's index rules (qsa_shape.hpp: lane group and lane of a head, the softmax owner, the code record of a group) as
// the kernel uses them, and its integer arithmetic in plain C++ (q's 24-bit code in three balanced int8 digits, the int32
// chain over int8 K; P's 24-bit code in three u8 bytes against int4 V), so the device test is owed only the DPAS itself.
struct PfModel {
  static constexpr int kDim = 256, kLanes = 8;
  // q_code_head's code: Q = rne(q 65536 / s), s the power of two >= amax / 127; balanced digits hi mid lo
  static void q_code(const float *q, int8_t d[3][kDim], float &scale) {
    float am = 0.f;
    for (int i = 0; i < kDim; ++i) am = std::max(am, std::fabs(q[i]));
    const float s0 = am > 1e-30f ? am / 127.f : 1.f;
    const float s = std::ldexp(1.f, static_cast<int>(std::ceil(std::log2(s0))));
    for (int i = 0; i < kDim; ++i) {
      const int32_t Q = static_cast<int32_t>(std::nearbyint(static_cast<double>(q[i]) * (65536.0 / s)));
      const int32_t lo = ((Q + 128) & 255) - 128, q1 = (Q - lo) >> 8, mid = ((q1 + 128) & 255) - 128, hi = (q1 - mid) >> 8;
      d[0][i] = static_cast<int8_t>(hi), d[1][i] = static_cast<int8_t>(mid), d[2][i] = static_cast<int8_t>(lo);
    }
    scale = s / 1048576.f;  // s / 65536 / 16
  }
  // one lane's score of a token: ((hi.k << 8) + mid.k) 256 + lo.k, times the scales
  static double score(const int8_t d[3][kDim], float qscale, const int8_t *kc, float kscale) {
    int32_t a[3] = {0, 0, 0};
    for (int p = 0; p < 3; ++p)
      for (int i = 0; i < kDim; ++i) a[p] += static_cast<int32_t>(d[p][i]) * kc[i];
    const int32_t hm = (a[0] << 8) + a[1];
    return (static_cast<double>(hm) * 256.0 + a[2]) * static_cast<double>(kscale) * static_cast<double>(qscale);
  }
};

// A card's q heads through the kernel's lane groups: head h in lane h % 8 of group h / 8 of G / 8 rounded up, scored on its own
// and as the group's lane, must give the same bits for every group size the kernel is built at; the indexing rules cover each
// head exactly once.
void test_pf_xmx_lane_groups() {
  std::mt19937 rng(12);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_int_distribution<int> kd(-127, 127);
  // the indexing
  {
    bool ok = true;
    for (const int G : {6, 8, 12}) {
      const int NL = k::qsa_pf_xmx_groups(G), HPI = k::qsa_pf_xmx_item_heads(G);
      std::vector<int> owned(G, 0);
      std::vector<std::vector<int>> slot(NL, std::vector<int>(k::kQsaPfXmxLanes, 0));
      int per_item[k::kQsaPfXmxItems] = {};
      for (int h = 0; h < G; ++h) {
        const int o = k::qsa_pf_xmx_owner(G, h), lg = k::qsa_pf_xmx_group_of(h), ln = k::qsa_pf_xmx_lane_of(h);
        ok &= o >= 0 && o < k::kQsaPfXmxItems && lg >= 0 && lg < NL && ln >= 0 && ln < k::kQsaPfXmxLanes && h % HPI < HPI;
        ok &= (o * HPI + h % HPI) == h;  // the kernel's h = HPI dq + hh
        ++owned[h], ++slot[lg][ln], ++per_item[o];
      }
      for (int h = 0; h < G; ++h) ok &= owned[h] == 1;
      for (int lg = 0; lg < NL; ++lg)
        for (int ln = 0; ln < k::kQsaPfXmxLanes; ++ln) ok &= slot[lg][ln] == (lg * k::kQsaPfXmxLanes + ln < G ? 1 : 0);
      int total = 0;
      for (int i = 0; i < k::kQsaPfXmxItems; ++i) total += per_item[i], ok &= per_item[i] <= HPI;
      ok &= total == G && HPI * k::kQsaPfXmxItems >= G && (HPI - 1) * k::kQsaPfXmxItems < G;
      // the softmax loop's items: every head below G has one, in item order; at G = 6 item 3 has none
      if (G == 6) ok &= per_item[3] == 0 && per_item[0] == 2 && per_item[2] == 2;
      if (G == 12) ok &= per_item[0] == 3 && per_item[3] == 3 && NL == 2;
      if (G == 8) ok &= per_item[0] == 2 && per_item[3] == 2 && NL == 1;
      // the code records: (row, kv head, group) records back to back, the last ending at qsa_pf_xmx_qcode_bytes
      k::QsaShape s;
      s.q_heads = 2 * G, s.kv_heads = 2, s.cards = 1, s.kv = k::QsaKv::i8v4;
      const size_t total_bytes = k::qsa_pf_xmx_tiles_qcode_bytes(s, 5);
      ok &= total_bytes == static_cast<size_t>(5) * 2 * NL * k::kQsaPfXmxQcodeBytes;
      const size_t last = ((static_cast<size_t>(4) * 2 + 1) * NL + (NL - 1)) * k::kQsaPfXmxQcodeBytes;
      ok &= last + k::kQsaPfXmxQcodeBytes == total_bytes;
    }
    expect(ok, "xmx prefill lane groups (6, 8, 12 q heads): every head has one lane (group h / 8, lane h % 8), one softmax owner (item h / ceil(G / 4)), "
               "unused lanes are the padding; 6 = 2+2+2+0, 8 = 2+2+2+2, 12 = 3+3+3+3 heads per item; the code records tile the buffer");
  }
  // the numerics: a head's integer score does not depend on the lane group or lane it sits in, and is q . k to 2^-24 of amax
  {
    bool same = true;
    double worst = 0;
    for (int trial = 0; trial < 6; ++trial) {
      constexpr int G = 12;
      std::vector<float> q(G * PfModel::kDim);
      for (float &v : q) v = bfr(nd(rng) * (trial % 3 ? 1.f : 40.f));
      for (int i = 0; i < 3; ++i) q[(trial * 5 + i) % q.size()] *= 64.f;  // outlier dims
      std::vector<int8_t> kc(PfModel::kDim);
      for (int8_t &v : kc) v = static_cast<int8_t>(kd(rng));
      const float ks = 0.0123f;
      // the kernel's arrangement: two lane groups (8 + 4)
      int8_t digits[G][3][PfModel::kDim];
      float qs[G];
      for (int h = 0; h < G; ++h) PfModel::q_code(&q[h * PfModel::kDim], digits[h], qs[h]);
      for (int h = 0; h < G; ++h) {
        const double got = PfModel::score(digits[h], qs[h], kc.data(), ks);
        // the same head coded alone (a one-head card's lane 0) and inside a six-head group's lane h % 6
        int8_t d1[3][PfModel::kDim];
        float q1;
        PfModel::q_code(&q[h * PfModel::kDim], d1, q1);
        same &= got == PfModel::score(d1, q1, kc.data(), ks);
        double ref = 0, am = 0;
        for (int i = 0; i < PfModel::kDim; ++i) ref += static_cast<double>(q[h * PfModel::kDim + i]) * kc[i], am = std::max<double>(am, std::fabs(q[h * PfModel::kDim + i]));
        ref *= ks / 16.0;  // (the codes' scale carries the softmax's 1 / sqrt(256))
        // error bound: 256 terms of at most half a code step (s / 2^17, s = qs 2^20) x 127 x ks (rounding of each q element to the 24-bit grid)
        const double bound = 256.0 * (static_cast<double>(qs[h]) * 1048576.0 / 131072.0) * 127.0 * ks / 16.0;
        (void)am;
        worst = std::max(worst, std::fabs(got - ref) / bound);
      }
    }
    expect(same && worst <= 1.0, "xmx prefill q code and int32 chain, 12 heads in 8 + 4 lanes, plain-C++ model of the kernel's arithmetic: "
                                 "a head's score is independent of its lane group (bit-identical), within the half-code-step bound of q . k (worst "
                                 + std::to_string(worst) + " of the bound)");
  }
  // P V: the 24-bit P code per (head, 32-dim group) against int4 V, the same for any group arrangement
  {
    bool ok = true;
    double worst = 0;
    for (int trial = 0; trial < 6; ++trial) {
      constexpr int G = 12, T = 32;
      std::vector<float> p(G * T), vsc(T);
      for (float &v : p) v = std::exp(-6.f * std::fabs(nd(rng)));
      for (float &v : vsc) v = 0.01f + 0.02f * std::fabs(nd(rng));
      std::uniform_int_distribution<int> vd(-8, 7);
      std::vector<int> v(T);
      for (int &x : v) x = vd(rng);
      for (int h = 0; h < G; ++h) {
        float pw[T], mx = 0;
        for (int t = 0; t < T; ++t) pw[t] = p[h * T + t] * vsc[t], mx = std::max(mx, pw[t]);
        // S: the power of two >= mx, at least 2^-100 (the kernel's exponent clamp at 27 -> 2^-100)
        const float S = std::max(std::ldexp(1.f, static_cast<int>(std::ceil(std::log2(mx)))), std::ldexp(1.f, -100));
        int64_t acc = 0, acl = 0;
        double ref = 0;
        for (int t = 0; t < T; ++t) {
          int32_t Q = static_cast<int32_t>(std::nearbyint(static_cast<double>(pw[t]) * (16777216.0 / S)));
          Q = std::min(Q, 16777215);
          acc += static_cast<int64_t>(((Q >> 16) << 8) + ((Q >> 8) & 255)) * v[t];  // (hi.v << 8) + mid.v
          acl += static_cast<int64_t>(Q & 255) * v[t];
          ref += static_cast<double>(pw[t]) * v[t];
        }
        ok &= std::llabs(acc) < (1LL << 31);  // the int32 accumulator's range
        const double got = (static_cast<double>(acc) * 256.0 + static_cast<double>(acl)) * static_cast<double>(S) / 16777216.0;
        worst = std::max(worst, std::fabs(got - ref) / (static_cast<double>(S) * 8.0 * T / 16777216.0 * 0.5 + 1e-300));
      }
    }
    expect(ok && worst <= 1.0, "xmx prefill P V model: 24-bit P codes of 12 heads against int4 V, int32 chain in range, error within half a code step "
                               "per token (worst " + std::to_string(worst) + " of the bound)");
  }
}

// ---- the lower-digit forms (--qsa-prefill xmx16, xmx16p8): the whole attention of one row at 12 heads, in plain C++ ----
// A row's attention over 2,080 selected tokens (int8 K with a scale per token, int4 V with a scale per 32 dims), as the kernel runs it:
// q as the QD top digits of its 24-bit code (one power-of-two scale per head), the integer chain over K with the token scales after,
// steps of 64 tokens with an online softmax, P' = P x V's scale as a PD-digit code against a power of two S per (32 tokens, 32 dims),
// the integer chain over V, o += code S / 2^(8 PD), o / l at the end. Against the same attention in double precision on the decoded
// K and V (what the bf16 form computes, whose products are exact and sums fp32, to about 2^-16 through its P split). The bound is the
// largest element's relative error; one digit of q is not a form (measured here: 5 % without outlier dims, 35 % with).
double pf_form_error(int QD, int PD, int outlier, std::mt19937 &rng) {
  constexpr int G = 12, N = 2080, D = 256;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_int_distribution<int> v4(-8, 7);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  std::vector<float> q(G * D);
  for (float &v : q) v = bfr(nd(rng));
  for (int h = 0; h < G; ++h)
    for (int i = 0; i < 3; ++i) q[h * D + static_cast<int>(rng() % D)] *= static_cast<float>(outlier);
  for (float &v : q) v = bfr(v);
  std::vector<int> kc(static_cast<size_t>(N) * D), vc(static_cast<size_t>(N) * D);
  std::vector<float> ks(N), vs(static_cast<size_t>(N) * 8);
  for (int &x : kc) x = std::clamp(static_cast<int>(std::lrint(nd(rng) * 30.f)), -127, 127);
  for (float &x : ks) x = 0.08f * (0.5f + ud(rng));
  for (int &x : vc) x = v4(rng);
  for (float &x : vs) x = bfr(0.02f + 0.03f * ud(rng));
  double worst = 0;
  for (int h = 0; h < G; ++h) {
    const float *qh = &q[h * D];
    float am = 0.f;
    for (int i = 0; i < D; ++i) am = std::max(am, std::fabs(qh[i]));
    const float s = std::ldexp(1.f, static_cast<int>(std::ceil(std::log2(am / 127.f))));
    std::vector<int64_t> qv(D);  // the kept digits' value on the 24-bit grid
    for (int i = 0; i < D; ++i) {
      const int32_t Q = static_cast<int32_t>(std::nearbyint(static_cast<double>(qh[i]) * (65536.0 / s)));
      const int32_t lo = ((Q + 128) & 255) - 128, q1 = (Q - lo) >> 8, mid = ((q1 + 128) & 255) - 128, hi = (q1 - mid) >> 8;
      qv[i] = QD == 3 ? Q : static_cast<int64_t>(hi * 256 + mid) * 256;
    }
    std::vector<double> sref(N), sk(N);
    for (int t = 0; t < N; ++t) {
      double a = 0, b = 0;
      for (int i = 0; i < D; ++i) a += static_cast<double>(qh[i]) * kc[static_cast<size_t>(t) * D + i], b += static_cast<double>(qv[i]) * kc[static_cast<size_t>(t) * D + i];
      sref[t] = a * ks[t] / 16.0;
      sk[t] = b * ks[t] * (static_cast<double>(s) / 1048576.0);
    }
    const double mref = *std::max_element(sref.begin(), sref.end());
    std::vector<double> oref(D, 0.0), o(D, 0.0);
    double lref = 0, l = 0, m = -1e300;
    for (int t = 0; t < N; ++t) {
      const double p = std::exp(sref[t] - mref);
      lref += p;
      for (int d = 0; d < D; ++d) oref[d] += p * vc[static_cast<size_t>(t) * D + d] * vs[static_cast<size_t>(t) * 8 + d / 32];
    }
    for (int t0 = 0; t0 < N; t0 += 64) {
      const int n = std::min(64, N - t0);
      double mx = -1e300;
      for (int t = 0; t < n; ++t) mx = std::max(mx, sk[t0 + t]);
      const double mn = std::max(m, mx), al = m > -1e299 ? std::exp(m - mn) : 0.0;
      std::vector<double> pe(n);
      double sum = 0;
      for (int t = 0; t < n; ++t) pe[t] = std::exp(sk[t0 + t] - mn), sum += pe[t];
      l = l * al + sum, m = mn;
      for (double &x : o) x *= al;
      for (int c2 = 0; c2 < n; c2 += 32) {
        const int nc = std::min(32, n - c2);
        for (int g = 0; g < 8; ++g) {
          double mp = 0;
          for (int t = 0; t < nc; ++t) mp = std::max(mp, pe[c2 + t] * vs[static_cast<size_t>(t0 + c2 + t) * 8 + g]);
          const double S = std::max(std::ldexp(1.0, static_cast<int>(std::ceil(std::log2(mp)))), std::ldexp(1.0, -100));
          std::vector<int64_t> acc(32, 0);
          for (int t = 0; t < nc; ++t) {
            const int64_t Q = std::min<int64_t>(std::llround(pe[c2 + t] * vs[static_cast<size_t>(t0 + c2 + t) * 8 + g] * std::ldexp(1.0, 8 * PD) / S), (1 << (8 * PD)) - 1);
            for (int d = 0; d < 32; ++d) acc[d] += Q * vc[static_cast<size_t>(t0 + c2 + t) * D + g * 32 + d];
          }
          for (int d = 0; d < 32; ++d) o[g * 32 + d] += static_cast<double>(acc[d]) * S / std::ldexp(1.0, 8 * PD);
        }
      }
    }
    double omax = 0, e = 0;
    for (int d = 0; d < D; ++d) omax = std::max(omax, std::fabs(oref[d] / lref));
    for (int d = 0; d < D; ++d) e = std::max(e, std::fabs(o[d] / l - oref[d] / lref));
    worst = std::max(worst, e / omax);
  }
  return worst;
}

void test_pf_xmx_forms() {
  std::mt19937 rng(77);
  double e[3] = {0, 0, 0};
  const int qd[3] = {3, 2, 2}, pd[3] = {3, 2, 1};
  for (int trial = 0; trial < 2; ++trial)
    for (int f = 0; f < 3; ++f) e[f] = std::max(e[f], pf_form_error(qd[f], pd[f], trial ? 16 : 1, rng));
  expect(k::qsa_pf_xmx_form(k::QsaPrefillAttn::xmx) == 0 && k::qsa_pf_xmx_form(k::QsaPrefillAttn::xmx16) == 1 &&
             k::qsa_pf_xmx_form(k::QsaPrefillAttn::xmx16p8) == 2 && !k::qsa_pf_is_xmx(k::QsaPrefillAttn::simd) && k::qsa_pf_is_xmx(k::QsaPrefillAttn::xmx16p8),
         "xmx prefill forms: simd is not xmx; xmx, xmx16 and xmx16p8 are forms 0, 1 and 2 of the kernel");
  expect(e[0] <= 2e-5 && e[1] <= 3e-3 && e[2] <= 1e-2,
         "xmx prefill forms, one row of 12 heads over 2,080 tokens against double-precision attention on the decoded KV (largest element's relative error, "
         "q with and without 16x outlier dims): 24-bit codes " + std::to_string(e[0]) + " (bound 2e-5), 16-bit " + std::to_string(e[1]) + " (3e-3), 16-bit q and 8-bit P " +
             std::to_string(e[2]) + " (1e-2)");
  const k::QsaShape q12 = [] {
    k::QsaShape s;
    s.q_heads = 24, s.kv_heads = 2, s.cards = 2, s.kv = k::QsaKv::i8v4;
    return s;
  }();
  k::QsaShape q8 = q12;
  q8.q_heads = 16, q8.kv_heads = 2, q8.cards = 1;
  expect(k::qsa_pf_xmx_form_fits(q12, 1) && k::qsa_pf_xmx_form_fits(q12, 2) && k::qsa_pf_xmx_form_fits(q8, 0) && !k::qsa_pf_xmx_form_fits(q8, 1) &&
             !k::qsa_pf_xmx_form_fits(q8, 2),
         "xmx16 and xmx16p8 fit 12 q heads per kv head only (24 q / 2 kv at two cards); 8 heads take the 24-bit form");
}

// ---- --qsa-index-keys int8: the compressed keys as int8 codes with a scale per block (qsa_shape.hpp, qsa.hpp) ----
float idx_gauss(std::mt19937 &r) {  // Box-Muller on the engine's integers: the same values in every build
  const double u1 = (static_cast<double>(r()) + 1.0) / 4294967297.0, u2 = static_cast<double>(r()) / 4294967296.0;
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}
// gemma RMSNorm (x rsqrt(mean x^2 + eps) (1 + w)) of a 128-dim vector, bf16 values (no rope: it rotates pairs, norm-preserving)
void idx_gnorm(const float *v, const float *w, float *o) {
  double ss = 0;
  for (int i = 0; i < 128; ++i) ss += static_cast<double>(v[i]) * v[i];
  const float r = static_cast<float>(1.0 / std::sqrt(ss / 128.0 + 1e-6));
  for (int i = 0; i < 128; ++i) o[i] = bfr(v[i] * r * (1.f + w[i]));
}
// Real-shaped random indexer data for n blocks: each key the gemma-normed mean of four raw keys (the compression), the
// raw keys either iid noise ("iid": the hard case for a rank, all blocks alike), or a topic vector of a run of 16 blocks plus
// noise ("topic": queries aligned to a couple of topics, as a prompt's), "outlier" adds four channels the norm weight
// scales up to 7x (an amax set by a few dims, the worst case of one scale per block). iq: 4 indexer heads, normed.
struct IdxData {
  std::vector<float> kc, iq;  // [n][128] bf16 values, [4][128]
};
IdxData idx_data(int n, const std::string &mode, uint32_t seed) {
  std::mt19937 rng(seed);
  IdxData d;
  d.kc.resize(static_cast<size_t>(n) * 128);
  d.iq.resize(4 * 128);
  std::vector<float> wk(128), wq(128), T(64 * 128), raw(128), mean(128), v(128);
  for (auto &w : wk) w = std::fabs(0.5f * idx_gauss(rng));
  for (auto &w : wq) w = std::fabs(0.5f * idx_gauss(rng));
  if (mode == "outlier")
    for (int j = 0; j < 4; ++j) wk[rng() % 128] += 6.f, wq[rng() % 128] += 6.f;
  for (auto &t : T) t = idx_gauss(rng);
  const bool iid = mode == "iid";
  int topic = 0;
  for (int b = 0; b < n; ++b) {
    if (b % 16 == 0) topic = static_cast<int>(rng() % 64);
    for (int i = 0; i < 128; ++i) mean[i] = 0.f;
    for (int j = 0; j < 4; ++j) {
      const float amp = 0.5f + static_cast<float>(rng() % 1000) / 1000.f;
      for (int i = 0; i < 128; ++i) mean[i] += (iid ? 0.f : amp * T[topic * 128 + i]) + idx_gauss(rng);
    }
    for (int i = 0; i < 128; ++i) mean[i] = bfr(mean[i] / 4.f);
    idx_gnorm(mean.data(), wk.data(), &d.kc[static_cast<size_t>(b) * 128]);
  }
  for (int h = 0; h < 4; ++h) {
    const int t0 = static_cast<int>(rng() % 64), t1 = static_cast<int>(rng() % 64);
    for (int i = 0; i < 128; ++i) v[i] = iid ? idx_gauss(rng) : T[t0 * 128 + i] + T[t1 * 128 + i] + idx_gauss(rng);
    idx_gnorm(v.data(), wq.data(), &d.iq[static_cast<size_t>(h) * 128]);
  }
  return d;
}

double qsa_ref_score_ref(const IdxData &d, int b) { return k::qsa_ref_score(d.iq.data(), &d.kc[static_cast<size_t>(b) * 128]); }

void test_index_i8_codes() {
  std::mt19937 rng(7);
  bool ok = true, exact = true, bound = true, zero = false;
  for (int t = 0; t < 400; ++t) {
    float key[128];
    const float mag = std::ldexp(1.f, static_cast<int>(rng() % 20) - 10);
    for (auto &x : key) x = bfr(mag * idx_gauss(rng));
    int8_t code[128];
    float s = 0.f;
    k::qsa_ref_i8(key, 128, code, &s);
    float am = 0.f;
    int cmax = 0;
    for (int i = 0; i < 128; ++i) {
      am = std::max(am, std::fabs(key[i]));
      cmax = std::max(cmax, std::abs(static_cast<int>(code[i])));
      bound &= std::fabs(key[i] - static_cast<float>(code[i]) * s) <= 0.5001f * s;  // rne: half a step
    }
    ok &= cmax == 127;                                                   // the amax element takes the end code
    exact &= s == am / 127.f;                                            // the stored scale is amax / 127
  }
  float zk[128] = {};
  int8_t zc[128];
  float zs = -1.f;
  k::qsa_ref_i8(zk, 128, zc, &zs);
  zero = zs == 0.f && std::all_of(zc, zc + 128, [](int8_t c) { return c == 0; });
  expect(ok && exact && bound, "int8 index keys: 400 random blocks over 2^20 of magnitude: the amax element has code 127, scale = amax / 127, every element within half a step");
  expect(zero, "int8 index keys: an all-zero block stores scale 0 and codes 0 (its score is 0 whatever the query)");
  // the score model: one block against 4 heads; key quantisation alone and with q's 8-bit codes, against the bf16 score
  const IdxData d = idx_data(64, "topic", 11);
  double worst_k = 0, worst_q = 0, top = 0;
  for (int b = 0; b < 64; ++b) top = std::max(top, qsa_ref_score_ref(d, b));
  for (int b = 0; b < 64; ++b) {
    int8_t code[128];
    float s = 0.f;
    k::qsa_ref_i8(&d.kc[static_cast<size_t>(b) * 128], 128, code, &s);
    const double ref = qsa_ref_score_ref(d, b);
    std::vector<float> kd(128);
    for (int i = 0; i < 128; ++i) kd[i] = static_cast<float>(code[i]) * s;
    worst_k = std::max(worst_k, std::fabs(k::qsa_ref_score(d.iq.data(), kd.data()) - ref));
    worst_q = std::max(worst_q, std::fabs(static_cast<double>(k::qsa_ref_score_i8(d.iq.data(), code, s)) - ref));
  }
  char what[240];
  std::snprintf(what, sizeof what, "int8 index score vs bf16 score over 64 blocks: key codes alone off by %.3f%%, with q's 8-bit codes %.3f%% of the largest score",
                100 * worst_k / top, 100 * worst_q / top);
  expect(worst_k <= 0.02 * top && worst_q <= 0.04 * top, what);
  expect(k::qsa_ref_score_key(-0.0f) == 0u && k::qsa_ref_score_key(1.5f) == 0x3FC00000u, "the select's key is the score's bits with the sign cleared");
}

void test_index_i8_overlap() {
  expect(k::qsa_ref_set_jaccard({}, {}) == 1.0 && k::qsa_ref_set_jaccard({1, 2, 3}, {1, 2, 3}) == 1.0 && k::qsa_ref_set_jaccard({1, 2}, {3, 4}) == 0.0 &&
             std::fabs(k::qsa_ref_set_jaccard({1, 2, 3, 4}, {3, 4, 5, 6}) - 1.0 / 3.0) < 1e-12,
         "overlap metric: |A n B| / |A u B| (equal 1, disjoint 0, 2 of 6 is 1/3)");
  // The gate before any KL: the top-512 block set of the int8 index against the bf16 one, on random keys shaped like the
  // real ones, at 32K / 128K / 250K tokens of keys (8,192 / 32,768 / 62,500 blocks), 3 trials each. Reported, and held at a
  // floor under the measured values (a selection is a rank: blocks within the rounding of the 512th swap).
  struct Row {
    const char *mode;
    int n, trials;
    double floor_q8, floor_key;
  };
  const Row rows[] = {{"iid", 8192, 3, 0.95, 0.96},     {"iid", 32768, 3, 0.95, 0.96},     {"iid", 62500, 2, 0.95, 0.96},
                      {"topic", 8192, 3, 0.96, 0.97},   {"topic", 32768, 3, 0.95, 0.96},   {"topic", 62500, 2, 0.95, 0.96},
                      {"outlier", 8192, 3, 0.94, 0.95}, {"outlier", 32768, 3, 0.92, 0.93}, {"outlier", 62500, 2, 0.93, 0.94}};
  for (const Row &rw : rows) {
    double j8 = 0, jk = 0, j8min = 1;
    for (int t = 0; t < rw.trials; ++t) {
      const IdxData d = idx_data(rw.n, rw.mode, 1000u + static_cast<uint32_t>(t) * 17u);
      std::vector<uint32_t> kref(rw.n), kkey(rw.n), kq8(rw.n);
      for (int b = 0; b < rw.n; ++b) {
        const float *kc = &d.kc[static_cast<size_t>(b) * 128];
        int8_t code[128];
        float s = 0.f;
        k::qsa_ref_i8(kc, 128, code, &s);
        float kd[128];
        for (int i = 0; i < 128; ++i) kd[i] = static_cast<float>(code[i]) * s;
        kref[b] = k::qsa_ref_score_key(static_cast<float>(k::qsa_ref_score(d.iq.data(), kc)));
        kkey[b] = k::qsa_ref_score_key(static_cast<float>(k::qsa_ref_score(d.iq.data(), kd)));
        kq8[b] = k::qsa_ref_score_key(k::qsa_ref_score_i8(d.iq.data(), code, s));
      }
      const auto sref = k::qsa_ref_select(kref.data(), rw.n, 512);
      jk += k::qsa_ref_set_jaccard(sref, k::qsa_ref_select(kkey.data(), rw.n, 512)) / rw.trials;
      const double j = k::qsa_ref_set_jaccard(sref, k::qsa_ref_select(kq8.data(), rw.n, 512));
      j8 += j / rw.trials;
      j8min = std::min(j8min, j);
    }
    char what[300];
    std::snprintf(what, sizeof what, "top-512 block-set overlap vs bf16, %s keys, %d blocks (%d trials): key codes alone %.4f, int8 keys + 8-bit q %.4f (worst %.4f)",
                  rw.mode, rw.n, rw.trials, jk, j8, j8min);
    expect(jk >= rw.floor_key && j8 >= rw.floor_q8, what);
  }
}

// The page movers (the fork copy, the RAM / NVMe spill record, the KV lending) walk qsa_page_buffers and nothing else:
// a record of pages written from one pool and read into another reproduces every buffer's bytes, int8 index keys included.
void test_index_i8_page_buffers() {
  const size_t kb = 2 * 64 * 256, vb = 2 * 64 * 128, ksb = 2 * 64 * 4, vsb = 2 * 64 * k::kQsaV4Scales * 2;  // QFN int8-v4, one card: 2 kv heads
  const k::QsaPageSizes z{kb, vb, ksb, vsb};
  constexpr int P = 8;
  for (const k::QsaIndexKeys mode : {k::QsaIndexKeys::bf16, k::QsaIndexKeys::int8}) {
    const bool i8 = mode == k::QsaIndexKeys::int8;
    // a pool of P pages: one array per buffer
    struct Pool {
      std::vector<uint8_t> k, v, ks, vs, kc, kc8, kcs;
    };
    auto make = [&](uint8_t fill) {
      Pool p;
      p.k.assign(P * kb, fill), p.v.assign(P * vb, fill), p.ks.assign(P * ksb, fill), p.vs.assign(P * vsb, fill);
      if (i8) p.kc8.assign(P * k::kQsaPageKc8Bytes, fill), p.kcs.assign(P * k::kQsaPageKcsBytes, fill);
      else p.kc.assign(P * k::kQsaPageKcBytes, fill);
      return p;
    };
    auto ptrs = [&](Pool &p) {
      k::QsaPagePtrs q;
      q.k = p.k.data(), q.v = p.v.data(), q.ks = p.ks.data(), q.vs = p.vs.data();
      q.kc = p.kc.empty() ? nullptr : p.kc.data();
      q.kc8 = p.kc8.empty() ? nullptr : p.kc8.data();
      q.kcs = p.kcs.empty() ? nullptr : p.kcs.data();
      return q;
    };
    Pool src = make(0), dst = make(0xA5);
    std::mt19937 rng(99);
    for (auto *a : {&src.k, &src.v, &src.ks, &src.vs, &src.kc, &src.kc8, &src.kcs})
      for (auto &x : *a) x = static_cast<uint8_t>(rng());
    const auto bs = k::qsa_page_buffers(ptrs(src), z), bd = k::qsa_page_buffers(ptrs(dst), z);
    size_t per_page = 0;
    for (const auto &b : bs) per_page += b.second;
    expect(bs.size() == (i8 ? 6u : 5u) && per_page == kb + vb + ksb + vsb + k::qsa_page_index_bytes(mode) &&
               (i8 ? (bs[4].second == 2048 && bs[5].second == 64) : bs[4].second == 4096),
           std::string(i8 ? "int8" : "bf16") + " index keys: the page buffer list is K, V, K scales, V scales, then " + (i8 ? "kc8 (2,048 B) and kcs (64 B)" : "kc (4,096 B)") +
               "; no other buffer");
    // save logical pages (physical 3, 1, 6, 4) as one record, restore them to physical (0, 2, 5, 7) of the other pool
    const int from[4] = {3, 1, 6, 4}, to[4] = {0, 2, 5, 7};
    std::vector<uint8_t> rec;
    for (int i = 0; i < 4; ++i)
      for (const auto &b : bs) {
        const auto *p = static_cast<const uint8_t *>(b.first) + static_cast<size_t>(from[i]) * b.second;
        rec.insert(rec.end(), p, p + b.second);
      }
    size_t off = 0;
    for (int i = 0; i < 4; ++i)
      for (const auto &b : bd) {
        std::memcpy(static_cast<uint8_t *>(b.first) + static_cast<size_t>(to[i]) * b.second, rec.data() + off, b.second);
        off += b.second;
      }
    bool same = off == rec.size() && rec.size() == 4 * per_page, untouched = true;
    for (size_t j = 0; j < bs.size(); ++j) {
      const size_t n = bs[j].second;
      for (int i = 0; i < 4; ++i)
        same &= std::memcmp(static_cast<uint8_t *>(bs[j].first) + static_cast<size_t>(from[i]) * n, static_cast<uint8_t *>(bd[j].first) + static_cast<size_t>(to[i]) * n, n) == 0;
      for (int pg : {1, 3, 4, 6})  // pages the record did not name keep the destination's fill
        for (size_t x = 0; x < n; ++x) untouched &= static_cast<uint8_t *>(bd[j].first)[static_cast<size_t>(pg) * n + x] == 0xA5;
    }
    expect(same && untouched, std::string(i8 ? "int8" : "bf16") + " index keys: a 4-page record written from one pool and read into another reproduces every buffer's bytes (index keys included) and touches no other page");
  }
  // a pool without index keys (a cache that has neither form) contributes none; the form is the pointer that is set
  k::QsaPagePtrs none;
  expect(k::qsa_page_buffers(none, z).empty() && k::qsa_page_index_bytes(k::QsaIndexKeys::int8) == 2112 && k::qsa_page_index_bytes(k::QsaIndexKeys::bf16) == 4096,
         "index key bytes a page: bf16 4,096, int8 2,112 (2,048 codes + 64 scales: 52%)");
}

int main() {
  test_host();
  test_pf_xmx_shapes();
  test_pf_xmx_lane_groups();
  test_pf_xmx_forms();
  test_rows_call_order();
  test_index_i8_codes();
  test_index_i8_overlap();
  test_index_i8_page_buffers();
  test_trained_pages();
  test_trained_plan_regressions();
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
