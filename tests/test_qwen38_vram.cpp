// Xenithium · gate qwen38-vram: the one-card layer-ahead fetch's sizing (runtime_vram.hpp prefill_fetch_blobs,
// cold_bytes). Written for this engine. Needs no card (built with the arch library's SYCL headers): a count passes
// through; auto is off on two and four cards, with the MoE CPU path, without the expert TP layout and with nothing cold;
// on one card it covers a layer's mean cold experts x kPfFetchAutoMargin beside the cold-expert stage, in multiples of
// 8, off below kPfFetchAutoMin, at most kPfFetchAutoMax; one card fetches into two buffers, more cards into
// kPfFetchBufs, and the set-aside counts them. The reads histogram (model.hpp reads_counted, reads_steer_serving) is
// counted for the ranking or any serving feature, and kept for the serving features when the ranking file fails.
#include <cstdio>

#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

namespace q = xenithium::arch::qwen38;

// Qwen4-35B-A3B's MoE: 40 layers of 256 experts (hidden 2048, expert width 512).
q::Config qwen4_moe() {
  q::Config c;
  c.family = q::Config::Family::qwen4;
  c.hidden = 2048;
  c.layers = 40;
  c.experts = 256;
  c.topk = 8;
  c.moe_inter = 512;
  return c;
}

q::ModelOptions auto_fetch(int cold_stage) {
  q::ModelOptions o;
  o.moe_tp = true;
  o.moe_cpu.mode = "off";
  o.prefill_cold_stage = cold_stage;
  o.prefill_fetch = -1;  // auto
  return o;
}

}  // namespace

int main() {
  const q::Config c = qwen4_moe();
  const q::ModelOptions a = auto_fetch(64);
  // 4,000 cold over 40 layers: 100 x 1.1 = 110, minus the stage's 64 = 46, up to 48
  CHECK(q::prefill_fetch_blobs(c, a, 1, 4000) == 48, "one card: the mean cold experts beside the stage (%d)", q::prefill_fetch_blobs(c, a, 1, 4000));
  // 8,356 cold: 208.9 x 1.1 = 229.8 -> 230 - 64 = 166 -> 168, capped at 160
  CHECK(q::prefill_fetch_blobs(c, a, 1, 8356) == q::kPfFetchAutoMax, "one card: at most kPfFetchAutoMax");
  // 2,400 cold: 60 x 1.1 = 66 - 64 = 2 -> 8, under kPfFetchAutoMin
  CHECK(q::prefill_fetch_blobs(c, a, 1, 2400) == 0, "one card: off below kPfFetchAutoMin");
  CHECK(q::prefill_fetch_blobs(c, a, 1, 0) == 0, "nothing cold: off");
  CHECK(q::prefill_fetch_blobs(c, a, 2, 8356) == 0 && q::prefill_fetch_blobs(c, a, 4, 8356) == 0, "two and four cards: off");
  q::ModelOptions cpu = a;
  cpu.moe_cpu.mode = "auto";
  CHECK(q::prefill_fetch_blobs(c, cpu, 1, 8356) == 0, "the MoE CPU path: off");
  q::ModelOptions no_tp = a;
  no_tp.moe_tp = false;
  CHECK(q::prefill_fetch_blobs(c, no_tp, 1, 8356) == 0, "without the expert TP layout: off");
  q::ModelOptions n = a;
  n.prefill_fetch = 24;
  CHECK(q::prefill_fetch_blobs(c, n, 2, 0) == 24 && q::prefill_fetch_blobs(c, n, 1, 8356) == 24, "a count passes through");
  // the buffers: two on one card, kPfFetchBufs on more, every one counted in the set-aside
  q::ModelOptions f = a;
  f.prefill_fetch = 48;
  f.exchange = false;
  const q::ColdBytes one = q::cold_bytes(c, f, 1), two = q::cold_bytes(c, f, 2);
  CHECK(one.fetch_bufs == 2 && two.fetch_bufs == q::kPfFetchBufs, "fetch buffers: %d on one card, %d on two", one.fetch_bufs, two.fetch_bufs);
  CHECK(one.blobs() == 64 + 2 * 48 && two.blobs() == 64 + q::kPfFetchBufs * 48, "the set-aside counts every buffer (%lld, %lld blobs)",
        static_cast<long long>(one.blobs()), static_cast<long long>(two.blobs()));
  // the reads histogram: a serving feature keeps it without a ranking file, nothing at all drops it
  q::ModelOptions r;
  r.exchange = false;
  r.expert_cache = 0;
  r.expert_stats = false;
  CHECK(!q::reads_counted(r) && !q::reads_steer_serving(r), "no ranking, no serving feature: no histogram");
  r.rank_file = "rank.bin";
  CHECK(q::reads_counted(r) && !q::reads_steer_serving(r), "the ranking alone: counted, and dropped with a failed file");
  for (int f = 0; f < 3; ++f) {
    q::ModelOptions s = r;
    s.exchange = f == 0;
    s.expert_cache = f == 1 ? -1 : 0;
    s.expert_stats = f == 2;
    CHECK(q::reads_steer_serving(s), "serving feature %d steers by the reads (kept when the ranking file fails)", f);
    s.rank_file.clear();
    CHECK(q::reads_counted(s), "serving feature %d counts the reads without a ranking file", f);
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
