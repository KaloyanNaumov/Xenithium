// Xenithium · gate exchange-guard-host: the expert exchange follows the MoE CPU path that RUNS, not the mode that was asked
// for (arch/qwen38/runtime_vram.hpp: moe_cpu_refusal, moe_cpu_runs, cold_bytes, cold_vram). Written for this engine.
// Host only: no card, no checkpoint.
// The old guard refused the exchange (and kept its spare blobs out of the VRAM plan) whenever `--moe-cpu` was not off, even
// when the CPU path refused itself because the decode experts are W4A8: W4A8 decode then ran with neither cold-expert help.
// The checks: that case (W4A8, `--moe-cpu auto` or `on`-like modes, exchange asked for) now plans the spare blobs and no CPU
// state; the exchange's spares and the CPU path stay exclusive when the CPU path does run; every refusal names itself and the
// switch that conflicts, in the words the boot banner prints.
#include <cstdio>
#include <string>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/arch/qwen38/moe.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"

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
namespace k = xenithium::kernels;

// why the MoE CPU path does not run ("" = it can)
std::string refusal(const q::Config &cfg, const q::ModelOptions &opt, int cards) { return q::moe_cpu_refusal(cfg, opt, cards).value_or(""); }

// The Qwen3.8 Flash-Next MoE's dimensions (config.json): hidden 2560, 512 experts, top-10, expert inner 640.
q::Config flash_next(int act_bits) {
  q::Config c;
  c.hidden = 2560, c.layers = 48, c.experts = 512, c.topk = 10, c.moe_inter = 640, c.shared_inter = 640;
  c.w_bits = 4, c.w_group = 128, c.w_sym = true;
  c.act_bits = act_bits;
  return c;
}

// The options for a load on `cards` cards: the routed experts' spans are the equal split (what serving takes without
// --tp-split), as ModelOptions::expert_spans asks of whoever builds the options.
q::ModelOptions opts(const std::string &cpu, bool exchange, int a8, int cards = 2) {
  q::ModelOptions o;
  o.expert_spans = q::expert_spans(flash_next(16), cards);
  o.moe_cpu.mode = cpu;
  o.exchange = exchange;
  o.decode_moe_a8 = a8;  // -1 = by the checkpoint's act_bits
  return o;
}

bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

void w4a8_keeps_the_exchange() {
  const q::Config cfg = flash_next(8);
  for (const char *mode : {"auto", "avx512", "avx2"}) {
    const q::ModelOptions o = opts(mode, true, -1);
    const std::string why = refusal(cfg, o, 2);
    CHECK(has(why, "W4A8") && has(why, "--decode-moe w4a8"), "%s: the refusal names W4A8 and its switch: \"%s\"", mode, why.c_str());
    CHECK(!q::moe_cpu_runs(cfg, o, 2), "%s: the CPU path is not wanted for W4A8 decode experts", mode);
    const q::ColdBytes z = q::cold_bytes(cfg, o, 2);
    CHECK(z.spare_blobs == o.exchange_spares, "%s: W4A8 + exchange plans %d spare blobs (was 0 under the old guard), got %d", mode, o.exchange_spares,
          z.spare_blobs);
    CHECK(z.cpu_state == 0, "%s: no CPU pool state is set aside for a CPU path that refused itself", mode);
    CHECK(!q::cold_flags_on(cfg, o, 2, false, false), "%s: no cold flags for a CPU path that is not running", mode);
  }
  // the same experts with the CPU path off: the plan is the one the refused-auto case must equal
  const q::ColdBytes off = q::cold_bytes(cfg, opts("off", true, -1), 2), req = q::cold_bytes(cfg, opts("auto", true, -1), 2);
  CHECK(off.spare_blobs == req.spare_blobs && off.cpu_state == req.cpu_state && off.fetch_blobs == req.fetch_blobs,
        "W4A8: --moe-cpu auto plans the same set-aside as --moe-cpu off");
  const q::ColdVram vo = q::cold_vram(cfg, opts("off", true, -1), 2, 1000), vr = q::cold_vram(cfg, opts("auto", true, -1), 2, 1000);
  CHECK(vo.blobs == vr.blobs && vo.table_bytes == vr.table_bytes, "W4A8: the VRAM set-aside of --moe-cpu auto equals that of off (%lld / %zu vs %lld / %zu)",
        static_cast<long long>(vr.blobs), vr.table_bytes, static_cast<long long>(vo.blobs), vo.table_bytes);
  // an explicit --decode-moe w4a8 on a W4A16-tuned checkpoint is the same case
  const q::ModelOptions forced = opts("auto", true, 1);
  CHECK(!q::moe_cpu_runs(flash_next(16), forced, 2) && q::cold_bytes(flash_next(16), forced, 2).spare_blobs == forced.exchange_spares,
        "--decode-moe w4a8 on a W4A16 checkpoint keeps the exchange as well");
}

void w4a16_still_exclusive() {
  const q::Config cfg = flash_next(16);
  const q::ModelOptions o = opts("auto", true, 0);
  const bool isa = k::moe_cpu_detect("auto") != k::MoeCpuIsa::none;
  const std::string why = refusal(cfg, o, 2);
  if (isa) {
    CHECK(why.empty(), "W4A16 on two cards has no static refusal: \"%s\"", why.c_str());
    CHECK(q::moe_cpu_runs(cfg, o, 2), "W4A16 + --moe-cpu auto wants the CPU path");
    const q::ColdBytes z = q::cold_bytes(cfg, o, 2);
    CHECK(z.spare_blobs == 0 && z.cpu_state > 0, "W4A16 + CPU path: no spare blobs (the exchange stays off), the pool's state set aside (%d, %zu)", z.spare_blobs,
          z.cpu_state);
    CHECK(q::cold_flags_on(cfg, o, 2, false, false), "W4A16 + CPU path: cold flags are on");
  } else {
    CHECK(has(why, "CPU has neither"), "no ISA: the refusal says so: \"%s\"", why.c_str());
    CHECK(q::cold_bytes(cfg, o, 2).spare_blobs == o.exchange_spares, "no ISA: the exchange keeps its spares");
  }
  // mode off: untouched
  CHECK(!q::moe_cpu_runs(cfg, opts("off", true, 0), 2) && q::cold_bytes(cfg, opts("off", true, 0), 2).spare_blobs == o.exchange_spares,
        "W4A16 + off: the exchange's spares, no CPU path");
  CHECK(!q::moe_cpu_runs(cfg, opts("", true, 0), 2), "an empty mode is off");
}

void refusals_name_themselves() {
  // TP4: 160 columns per card come in 32-column quarters
  const q::ModelOptions four = opts("auto", true, 0, 4);
  const std::string tp4 = refusal(flash_next(16), four, 4);
  CHECK(has(tp4, "TP4") && has(tp4, "32-column"), "TP4: \"%s\"", tp4.c_str());
  CHECK(!q::moe_cpu_runs(flash_next(16), four, 4) && q::cold_bytes(flash_next(16), four, 4).spare_blobs > 0,
        "TP4: a refused CPU path keeps the exchange's spares");
  // 8-bit experts
  q::Config i8 = flash_next(16);
  i8.experts_format = q::Config::ExpertFormat::int8;
  CHECK(has(refusal(i8, opts("auto", true, 0), 2), "int4 experts, not FP8 or int8"), "int8 experts refuse the CPU path");
  // rotated experts
  q::Config rot = flash_next(16);
  rot.w_rotate = true;
  CHECK(has(refusal(rot, opts("auto", true, 0), 2), "rotated"), "rotated experts refuse the CPU path");
  // EP layout
  q::ModelOptions ep = opts("auto", true, 0);
  ep.moe_tp = false;
  CHECK(has(refusal(flash_next(16), ep, 2), "expert TP layout"), "EP layout refuses the CPU path");
}

}  // namespace

int main() {
  w4a8_keeps_the_exchange();
  w4a16_still_exclusive();
  refusals_name_themselves();
  std::printf("exchange-guard-host: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
