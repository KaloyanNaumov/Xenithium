// xenithium-probe slotattn: the per-slot KV attention (kernels/attention/slot_attn.hpp) at the Qwen3-TTS talker's shape
// (16 q / 8 kv heads x 128) on one card, synthetic full-entropy inputs.
// xenithium-probe slotattn [--iters I] [--context N]
// Correctness: one decode step of 8 rows (one per slot, each at the context) and one 64-row prefill call against the
// host references, bit for bit (q, both caches, the output). Timing: prep + attention per call at 1 / 4 / 8 decode rows
// (one slot each) and contexts 256 / 1,024 / 4,096 (or --context), per call over chains of 20 calls (the launches
// overlap as inside a model step), against the floor of the K / V bytes the rows read once.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "probe.hpp"
#include "xenithium/kernels/attention/slot_attn.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace {

namespace k = xenithium::kernels;

constexpr int kSlots = 8;

uint16_t bf16_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

struct Card {
  xenithium::Fabric &fab;
  sycl::queue &q;
  k::SlotAttnShape s;
  std::vector<uint16_t> kc, vc, qw, kw;
  std::vector<float> rope;
  uint16_t *d_k = nullptr, *d_v = nullptr, *d_qw = nullptr, *d_kw = nullptr, *d_q = nullptr, *d_o = nullptr;
  float *d_rope = nullptr, *d_qkv = nullptr, *d_scratch = nullptr;
  int32_t *d_slot = nullptr, *d_pos = nullptr;
  int max_rows = 0;

  template <class T>
  T *upload(const std::vector<T> &v) {
    T *d = static_cast<T *>(fab.alloc(0, std::max<size_t>(v.size() * sizeof(T), 64)));
    q.memcpy(d, v.data(), v.size() * sizeof(T)).wait();
    return d;
  }

  Card(xenithium::Fabric &f, k::SlotAttnShape shape, int rows_max, std::mt19937 &rng) : fab(f), q(f.compute(0)), s(shape), max_rows(rows_max) {
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const size_t cache = static_cast<size_t>(kSlots) * s.kv_heads * s.capacity * s.head_dim;
    kc.resize(cache), vc.resize(cache);
    for (size_t i = 0; i < cache; ++i) kc[i] = bf16_bits(u(rng)), vc[i] = bf16_bits(u(rng));  // every position already written
    for (int i = 0; i < s.head_dim; ++i) qw.push_back(bf16_bits(1.f + 0.5f * u(rng))), kw.push_back(bf16_bits(1.f + 0.5f * u(rng)));
    rope = k::slot_attn_rope_table(s.capacity, s.head_dim, 1e6);
    d_k = upload(kc), d_v = upload(vc), d_qw = upload(qw), d_kw = upload(kw), d_rope = upload(rope);
    const size_t qn = static_cast<size_t>(rows_max) * s.q_heads * s.head_dim;
    d_q = upload(std::vector<uint16_t>(qn)), d_o = upload(std::vector<uint16_t>(qn));
    d_qkv = upload(std::vector<float>(static_cast<size_t>(rows_max) * s.qkv_width()));
    d_scratch = upload(std::vector<float>(k::slot_attn_scratch_floats(rows_max, s)));
    d_slot = upload(std::vector<int32_t>(static_cast<size_t>(rows_max))), d_pos = upload(std::vector<int32_t>(static_cast<size_t>(rows_max)));
  }

  void set_rows(const std::vector<int32_t> &slot, const std::vector<int32_t> &pos, const std::vector<float> &qkv) {
    q.memcpy(d_slot, slot.data(), slot.size() * 4);
    q.memcpy(d_pos, pos.data(), pos.size() * 4);
    q.memcpy(d_qkv, qkv.data(), qkv.size() * 4).wait();
  }

  void launch(int rows) {
    const k::SlotRows at{.slot = d_slot, .pos = d_pos};
    const k::SlotKv kv{.k = reinterpret_cast<k::sa_bf16 *>(d_k), .v = reinterpret_cast<k::sa_bf16 *>(d_v)};
    k::slot_attn_prep(q, rows, s, d_qkv, reinterpret_cast<const k::sa_bf16 *>(d_qw), reinterpret_cast<const k::sa_bf16 *>(d_kw), d_rope, at, kv,
                      reinterpret_cast<k::sa_bf16 *>(d_q));
    k::slot_attn(q, rows, s, reinterpret_cast<const k::sa_bf16 *>(d_q), at, kv.k, kv.v, d_scratch, reinterpret_cast<k::sa_bf16 *>(d_o));
  }

  // One call on both sides; true when q, the caches and the output are bit-identical.
  bool check(const std::vector<int32_t> &slot, const std::vector<int32_t> &pos, const std::vector<float> &qkv) {
    const int rows = static_cast<int>(slot.size());
    const size_t qn = static_cast<size_t>(rows) * s.q_heads * s.head_dim;
    std::vector<uint16_t> q_ref(qn), o_ref(qn), q_dev(qn), o_dev(qn), k_dev(kc.size()), v_dev(vc.size());
    k::slot_attn_prep_ref(rows, s, qkv.data(), qw.data(), kw.data(), rope.data(), slot.data(), pos.data(), kc.data(), vc.data(), q_ref.data());
    k::slot_attn_ref(rows, s, q_ref.data(), slot.data(), pos.data(), kc.data(), vc.data(), o_ref.data());
    set_rows(slot, pos, qkv);
    q.fill(d_o, uint16_t{0xA5A5}, qn);
    launch(rows);
    q.memcpy(q_dev.data(), d_q, qn * 2);
    q.memcpy(o_dev.data(), d_o, qn * 2);
    q.memcpy(k_dev.data(), d_k, kc.size() * 2);
    q.memcpy(v_dev.data(), d_v, vc.size() * 2).wait();
    return q_dev == q_ref && o_dev == o_ref && k_dev == kc && v_dev == vc;
  }
};

std::vector<float> random_qkv(int rows, const k::SlotAttnShape &s, std::mt19937 &rng) {
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  std::vector<float> v(static_cast<size_t>(rows) * s.qkv_width());
  for (float &x : v) x = u(rng);
  return v;
}

}  // namespace

int cmd_slot_attn(int iters, int context) {
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, std::vector<size_t>{0}, false);
  const std::vector<int> contexts = context > 0 ? std::vector<int>{context} : std::vector<int>{256, 1024, 4096};
  constexpr int kPrefillRows = 64;
  constexpr int kPrefillGap = 16;  // the correctness prefill call starts this far past the first context
  const int cap = *std::max_element(contexts.begin(), contexts.end()) + kPrefillGap + kPrefillRows;
  const k::SlotAttnShape s{.q_heads = 16, .kv_heads = 8, .head_dim = 128, .capacity = cap, .eps = 1e-6f};
  std::mt19937 rng(17);
  Card card(fab, s, kPrefillRows, rng);

  {  // correctness: a decode step of every slot, then a prefill call on slot 0
    std::vector<int32_t> slot, pos, pf_slot(kPrefillRows, 0), pf_pos;
    for (int i = 0; i < kSlots; ++i) slot.push_back(i), pos.push_back(contexts.front() - 1 + i);
    for (int i = 0; i < kPrefillRows; ++i) pf_pos.push_back(contexts.front() + kPrefillGap + i);
    const bool dec = card.check(slot, pos, random_qkv(kSlots, s, rng));
    const bool pf = card.check(pf_slot, pf_pos, random_qkv(kPrefillRows, s, rng));
    std::printf("slotattn correctness vs the host references (q, K, V, out): decode 8 rows %s, prefill %d rows %s\n", dec ? "bit-exact" : "DIFFERENT",
                kPrefillRows, pf ? "bit-exact" : "DIFFERENT");
    if (!dec || !pf) return 1;
  }

  const double floor_gbs = read_floor_gbs(fab.device(0));
  std::printf("slotattn: talker shape (16 q / 8 kv heads x 128), prep + attention per call, median over %d chains of 20 calls\n", iters);
  std::printf("%7s %4s | %9s %9s %6s\n", "context", "rows", "us", "floor us", "x");
  for (const int ctx : contexts)
    for (const int rows : {1, 4, 8}) {
      std::vector<int32_t> slot, pos;
      for (int i = 0; i < rows; ++i) slot.push_back(i), pos.push_back(ctx - 1);
      card.set_rows(slot, pos, random_qkv(rows, s, rng));
      for (int w = 0; w < 50; ++w) card.launch(rows);
      card.q.wait();
      std::vector<double> us;
      constexpr int kChain = 20;  // calls per timed chain: the launches overlap as inside a model step
      for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < kChain; ++c) card.launch(rows);
        card.q.wait();
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kChain);
      }
      std::nth_element(us.begin(), us.begin() + static_cast<long>(us.size() / 2), us.end());
      const double bytes = static_cast<double>(rows) * s.kv_heads * ctx * s.head_dim * 2.0 * 2.0;  // K and V, bf16
      const double floor_us = bytes / (floor_gbs * 1e9) * 1e6, med = us[us.size() / 2];
      std::printf("%7d %4d | %9.1f %9.2f %6.1f\n", ctx, rows, med, floor_us, med / floor_us);
    }
  return 0;
}
