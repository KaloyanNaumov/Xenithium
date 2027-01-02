// GPU gate of slot_attn (kernels/attention/slot_attn.hpp): prep (q / k norms, rope, cache writes) and the attention
// against the host references, bit for bit, on the Qwen3-TTS talker's and code predictor's shapes (16 q / 8 kv heads x
// 128): prefill calls of one slot (causal inside the call), decode steps over several slots at different positions, a
// 600-position context, the predictor's 2-row start and 1-row passes, and all-zero inputs. Outputs are poisoned before
// every launch and the whole KV caches compared. Also slot_attn_exp against libm's exp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include "xenithium/kernels/attention/slot_attn.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace k = xenithium::kernels;

namespace {

int g_fail = 0, g_pass = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

constexpr uint16_t kPoison = 0xA5A5;

struct Lcg {
  uint64_t s;
  float uniform() {  // [-1, 1)
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>(static_cast<int64_t>(s >> 11) - (int64_t{1} << 52)) / static_cast<float>(int64_t{1} << 52);
  }
};

uint16_t bf16_of(float v) {  // round to nearest even (the test's inputs are finite)
  uint32_t b;
  std::memcpy(&b, &v, 4);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

// One shape's state on the card and on the host: caches, norm weights, rope table.
struct Bench {
  sycl::queue &q;
  k::SlotAttnShape s;
  int slots;
  std::vector<uint16_t> kc, vc, qw, kw;  // host copies the references update
  std::vector<float> rope;
  uint16_t *d_k, *d_v, *d_qw, *d_kw;
  float *d_rope;

  Bench(sycl::queue &queue, k::SlotAttnShape shape, int n_slots, uint64_t seed) : q(queue), s(shape), slots(n_slots) {
    const size_t cache = static_cast<size_t>(slots) * s.kv_heads * s.capacity * s.head_dim;
    kc.assign(cache, 0);
    vc.assign(cache, 0);
    Lcg g{seed};
    for (int i = 0; i < s.head_dim; ++i) {
      qw.push_back(bf16_of(1.f + 0.5f * g.uniform()));
      kw.push_back(bf16_of(1.f + 0.5f * g.uniform()));
    }
    rope = k::slot_attn_rope_table(s.capacity, s.head_dim, 1e6);
    d_k = sycl::malloc_device<uint16_t>(cache, q);
    d_v = sycl::malloc_device<uint16_t>(cache, q);
    d_qw = sycl::malloc_device<uint16_t>(qw.size(), q);
    d_kw = sycl::malloc_device<uint16_t>(kw.size(), q);
    d_rope = sycl::malloc_device<float>(rope.size(), q);
    q.memcpy(d_k, kc.data(), cache * 2);
    q.memcpy(d_v, vc.data(), cache * 2);
    q.memcpy(d_qw, qw.data(), qw.size() * 2);
    q.memcpy(d_kw, kw.data(), kw.size() * 2);
    q.memcpy(d_rope, rope.data(), rope.size() * 4).wait();
  }
  ~Bench() {
    for (void *p : {static_cast<void *>(d_k), static_cast<void *>(d_v), static_cast<void *>(d_qw), static_cast<void *>(d_kw), static_cast<void *>(d_rope)})
      sycl::free(p, q);
  }

  // One call of `rows` rows (slot[r], pos[r]) with qkv as given: prep then attention on both sides; true when q, the
  // caches and the output match bit for bit.
  bool call(const std::vector<int32_t> &slot, const std::vector<int32_t> &pos, const std::vector<float> &qkv, std::string &why) {
    const int rows = static_cast<int>(slot.size());
    const size_t qn = static_cast<size_t>(rows) * s.q_heads * s.head_dim;
    std::vector<uint16_t> q_ref(qn), o_ref(qn);
    k::slot_attn_prep_ref(rows, s, qkv.data(), qw.data(), kw.data(), rope.data(), slot.data(), pos.data(), kc.data(), vc.data(), q_ref.data());
    k::slot_attn_ref(rows, s, q_ref.data(), slot.data(), pos.data(), kc.data(), vc.data(), o_ref.data());

    auto *d_qkv = sycl::malloc_device<float>(qkv.size(), q);
    auto *d_slot = sycl::malloc_device<int32_t>(static_cast<size_t>(rows), q);
    auto *d_pos = sycl::malloc_device<int32_t>(static_cast<size_t>(rows), q);
    auto *d_q = sycl::malloc_device<uint16_t>(qn, q);
    auto *d_o = sycl::malloc_device<uint16_t>(qn, q);
    auto *d_scratch = sycl::malloc_device<float>(k::slot_attn_scratch_floats(rows, s), q);
    q.memcpy(d_qkv, qkv.data(), qkv.size() * 4);
    q.memcpy(d_slot, slot.data(), slot.size() * 4);
    q.memcpy(d_pos, pos.data(), pos.size() * 4);
    q.fill(d_q, kPoison, qn);
    q.fill(d_o, kPoison, qn);
    const k::SlotRows at{.slot = d_slot, .pos = d_pos};
    const k::SlotKv kv{.k = reinterpret_cast<k::sa_bf16 *>(d_k), .v = reinterpret_cast<k::sa_bf16 *>(d_v)};
    k::slot_attn_prep(q, rows, s, d_qkv, reinterpret_cast<const k::sa_bf16 *>(d_qw), reinterpret_cast<const k::sa_bf16 *>(d_kw), d_rope, at, kv,
                      reinterpret_cast<k::sa_bf16 *>(d_q));
    k::slot_attn(q, rows, s, reinterpret_cast<const k::sa_bf16 *>(d_q), at, kv.k, kv.v, d_scratch, reinterpret_cast<k::sa_bf16 *>(d_o));
    std::vector<uint16_t> q_dev(qn), o_dev(qn), k_dev(kc.size()), v_dev(vc.size());
    q.memcpy(q_dev.data(), d_q, qn * 2);
    q.memcpy(o_dev.data(), d_o, qn * 2);
    q.memcpy(k_dev.data(), d_k, kc.size() * 2);
    q.memcpy(v_dev.data(), d_v, vc.size() * 2).wait();
    for (void *p : {static_cast<void *>(d_qkv), static_cast<void *>(d_slot), static_cast<void *>(d_pos), static_cast<void *>(d_q), static_cast<void *>(d_o),
                    static_cast<void *>(d_scratch)})
      sycl::free(p, q);
    auto first_diff = [](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
      for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return static_cast<long>(i);
      return -1L;
    };
    for (const auto &[name, dev, ref] : {std::tuple{"q", &q_dev, &q_ref}, std::tuple{"K cache", &k_dev, &kc}, std::tuple{"V cache", &v_dev, &vc},
                                         std::tuple{"out", &o_dev, &o_ref}})
      if (const long at_i = first_diff(*dev, *ref); at_i >= 0) {
        why = std::string(name) + " differs at element " + std::to_string(at_i) + " (card " + std::to_string((*dev)[static_cast<size_t>(at_i)]) + ", host " +
              std::to_string((*ref)[static_cast<size_t>(at_i)]) + ")";
        return false;
      }
    return true;
  }
};

std::vector<float> random_qkv(int rows, const k::SlotAttnShape &s, Lcg &g, float amp) {
  std::vector<float> v(static_cast<size_t>(rows) * s.qkv_width());
  for (float &x : v) x = amp * g.uniform();
  return v;
}

void check(Bench &b, const std::vector<int32_t> &slot, const std::vector<int32_t> &pos, const std::vector<float> &qkv, const std::string &what) {
  std::string why;
  const bool ok = b.call(slot, pos, qkv, why);
  expect(ok, what + (ok ? "" : ": " + why));
}

void test_talker(sycl::queue &q) {
  const k::SlotAttnShape s{.q_heads = 16, .kv_heads = 8, .head_dim = 128, .capacity = 1024, .eps = 1e-6f};
  Bench b(q, s, 3, 7);
  Lcg g{11};
  auto prefill = [&](int slot, int from, int n, const std::string &what) {
    std::vector<int32_t> sl(static_cast<size_t>(n), slot), ps;
    for (int i = 0; i < n; ++i) ps.push_back(from + i);
    check(b, sl, ps, random_qkv(n, s, g, 4.f), what);
  };
  prefill(0, 0, 37, "talker: prefill of 37 rows on slot 0 (causal inside the call)");
  prefill(1, 0, 5, "talker: prefill of 5 rows on slot 1");
  check(b, {0, 1}, {37, 5}, random_qkv(2, s, g, 4.f), "talker: a decode step of 2 slots at positions 37 and 5");
  for (int from = 0; from < 600; from += 128) prefill(2, from, std::min(128, 600 - from), "talker: slot 2 prefill call at " + std::to_string(from));
  check(b, {2, 0, 1}, {600, 38, 6}, random_qkv(3, s, g, 4.f), "talker: a decode step of 3 slots, one at a 601-position context");
  check(b, {1, 2, 0}, {7, 601, 39}, random_qkv(3, s, g, 40.f), "talker: a decode step with large projections (sharp softmax)");
  check(b, {0, 1, 2}, {40, 8, 602}, std::vector<float>(static_cast<size_t>(3) * s.qkv_width(), 0.f), "talker: all-zero projections");
}

void test_predictor(sycl::queue &q) {
  constexpr int kPositions = 17;  // the talker's hidden, code 0 and 15 predicted codes
  const k::SlotAttnShape s{.q_heads = 16, .kv_heads = 8, .head_dim = 128, .capacity = kPositions, .eps = 1e-6f};
  Bench b(q, s, 8, 23);
  Lcg g{29};
  std::vector<int32_t> slots, start;
  for (int sl = 0; sl < 8; ++sl) slots.insert(slots.end(), {sl, sl}), start.insert(start.end(), {0, 1});
  check(b, slots, start, random_qkv(16, s, g, 4.f), "predictor: the 2-row start of 8 sequences in one call");
  int bad = 0;
  std::string first;
  for (int p = 2; p < kPositions - 1; ++p) {
    std::vector<int32_t> sl, ps;
    for (int i = 0; i < 8; ++i) sl.push_back(i), ps.push_back(p);
    std::string why;
    if (!b.call(sl, ps, random_qkv(8, s, g, 4.f), why)) {
      if (!bad) first = "position " + std::to_string(p) + ": " + why;
      ++bad;
    }
  }
  expect(bad == 0, "predictor: 14 one-row passes of 8 sequences" + (bad ? ": " + first : std::string()));
}

void test_exp() {
  // the polynomial's own error near 0; the rounding of x log2 e adds |x| 2^-24 ln 2 further out
  double worst_near = 0, worst_far = 0;
  for (int i = 0; i <= 600000; ++i) {
    const float x = -60.f * static_cast<float>(i) / 600000.f;
    const double want = std::exp(static_cast<double>(x)), got = k::slot_attn_exp(x);
    double &worst = x >= -1.f ? worst_near : worst_far;
    worst = std::max(worst, std::fabs(got - want) / want);
  }
  constexpr double kNear = 0x1p-22, kFar = 4e-6;
  char line[160];
  std::snprintf(line, sizeof line, "slot_attn_exp: relative error at most %.3g on [-1, 0] (bound %.3g), %.3g on [-60, -1] (bound %.3g)", worst_near, kNear,
                worst_far, kFar);
  expect(worst_near <= kNear && worst_far <= kFar && k::slot_attn_exp(-80.f) == 0.f && k::slot_attn_exp(0.f) == 1.f, line);
}

// slot_attn_rsqrt over the norms' range of var + eps and slot_attn_recip over the softmax totals' (>= 1: the max's
// own term), against double; a few ulps (2^-21 relative).
void test_newton() {
  constexpr double kBound = 0x1p-21;
  double worst_rsqrt = 0, worst_recip = 0;
  for (int i = 0; i <= 2000000; ++i) {
    const float x = std::ldexp(1.f + static_cast<float>(i % 1000) / 1000.f, -24 + i / 50000);  // 2^-24 .. 2^16
    worst_rsqrt = std::max(worst_rsqrt, std::fabs(k::slot_attn_rsqrt(x) * std::sqrt(static_cast<double>(x)) - 1.0));
    const float t = 1.f + static_cast<float>(i) * 0.05f;  // 1 .. 100,001
    worst_recip = std::max(worst_recip, std::fabs(k::slot_attn_recip(t) * static_cast<double>(t) - 1.0));
  }
  char line[160];
  std::snprintf(line, sizeof line, "slot_attn_rsqrt / slot_attn_recip: relative error at most %.3g / %.3g (bound %.3g)", worst_rsqrt, worst_recip, kBound);
  expect(worst_rsqrt <= kBound && worst_recip <= kBound, line);
}

}  // namespace

int main() {
  try {
    test_exp();
    test_newton();
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, std::vector<size_t>{0});
    test_talker(f.compute(0));
    test_predictor(f.compute(0));
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_fail;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
