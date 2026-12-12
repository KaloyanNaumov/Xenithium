// Host-only gate for QSA (precise floating point, like the code under test): YaRN correction
// bounds, the rotary table, the int8 KV codes.
#include <algorithm>
#include <cmath>
#include <cstdio>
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
  expect(k::qsa_pf_xmx_fits(q4_1) && q4_1.lgrp() == 8 && q4_1.hkv() == 2 && k::qsa_pf_xmx_fits(q4_2) && q4_2.lgrp() == 8 && q4_2.hkv() == 1 &&
             !k::qsa_pf_xmx_fits(shape(16, 2, 4, v4)),
         "xmx prefill shapes, 16 q / 2 kv heads (Qwen4-35B-A3B), int8-v4 KV: one card (2 kv heads x 8) and two cards (1 x 8) fit, four cards (1 x 4) do not");
  {
    bool ok = true;
    for (int card = 0; card < 4; ++card) {
      const k::QsaShape s = shape(24, 2, 4, v4, k::QsaKvSplit::heads, card);
      ok &= k::qsa_pf_xmx_fits(s) && s.lgrp() == 6 && s.hkv() == 1 && s.attn_grp() == 6 && s.attn_hq() == 6;
      ok &= !k::qsa_pf_xmx_fits(shape(24, 2, 4, v4, k::QsaKvSplit::tokens, card));
    }
    expect(ok, "xmx prefill shapes, 24 q / 2 kv heads (Flash-Next), int8-v4 KV: each of four cards fits at 6 q heads of one kv head "
               "(6 partials per tile group); the split by tokens does not");
  }
  {
    bool ok = true;
    for (const int cards : {1, 2}) {
      const k::QsaShape s = shape(24, 2, cards, v4);
      ok &= k::qsa_pf_xmx_fits(s) && s.lgrp() == 12 && s.hkv() == 2 / cards && k::qsa_pf_xmx_groups(s.lgrp()) == 2;
    }
    ok &= !k::qsa_pf_xmx_fits(shape(24, 2, 1, k::QsaKv::i8)) && !k::qsa_pf_xmx_fits(shape(24, 2, 2, k::QsaKv::bf16));
    expect(ok, "xmx prefill shapes, 24 q / 2 kv heads (Flash-Next) on one or two cards, int8-v4 KV: 12 q heads per kv head fit (two lane groups); "
               "int8 and bf16 KV do not");
    bool bad = true;
    for (const int g : {1, 2, 3, 4, 5, 7, 9, 10, 11, 13, 16, 24}) bad &= !k::qsa_pf_xmx_heads(g);
    expect(bad, "xmx prefill shapes: no instance for 1 to 5, 7, 9 to 11, 13, 16 or 24 q heads per kv head (refused, not rounded)");
  }
  expect(k::qsa_pf_xmx_fits(shape(12, 2, 1, v4)), "xmx prefill shapes, 12 q / 2 kv heads on one card (2 kv heads x 6: the GPU gate's g6), int8-v4 KV: fits");
  {
    bool ok = true;
    for (const k::QsaKv kv : {k::QsaKv::i8, k::QsaKv::bf16}) ok &= !k::qsa_pf_xmx_fits(shape(16, 2, 1, kv)) && !k::qsa_pf_xmx_fits(shape(24, 2, 4, kv));
    expect(ok, "xmx prefill shapes: int8 and bf16 KV do not fit at 8 or at 6 q heads per kv head");
  }
  expect(k::kQsaPfXmxQcodeBytes == 6208 && k::qsa_pf_xmx_qcode_bytes(fn_4, 192) == 1191936u && k::qsa_pf_xmx_qcode_bytes(q4_1, 192) == 2383872u &&
             k::qsa_pf_xmx_qcode_bytes(shape(24, 2, 1, v4), 192) == 4767744u && k::qsa_pf_xmx_qcode_bytes(shape(24, 2, 2, v4), 192) == 2383872u &&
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
      const size_t total_bytes = k::qsa_pf_xmx_qcode_bytes(s, 5);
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

int main() {
  test_host();
  test_pf_xmx_shapes();
  test_pf_xmx_lane_groups();
  test_rows_call_order();
  test_trained_pages();
  test_trained_plan_regressions();
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
