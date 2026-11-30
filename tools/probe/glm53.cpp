// xenithium-probe glm53: the GLM-5.3-Flash device model on two cards (TP2). Loads the model, runs a prompt in steps of
// up to 32 rows, then greedy decode steps of one row, and prints the step times, the wire errors, the MoE CPU pool's
// work and the load.
// xenithium-probe glm53 --model DIR [--tokens FILE | --prompt-len N] [--gen N] [--dump DIR] [--hot-gib G] [--rank FILE]
//                       [--context N] [--graphs 0|1] [--cpu-threads N]
// --tokens FILE: whitespace-separated token ids (the prompt). --prompt-len N: N synthetic ids (default 16).
// --dump DIR: per-layer fp32 dumps of every step with llama.cpp's tensor names (graphs off).
// --hot-gib G: VRAM for hot experts per card (default: what is free after the rest, minus 0.5 GiB).
// --rank FILE: XRC1 route counts, the hot set's order.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/glm53/model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

#include "probe.hpp"

namespace g53 = xenithium::arch::glm53;

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5))];
}

}  // namespace

int cmd_glm53(int argc, char **argv) {
  std::string dir, tokens_file, dump, rank;
  int prompt_len = 16, gen = 32, graphs = 1, cpu_threads = 8;
  int64_t context = 4096;
  double hot_gib = -1;
  for (int i = 0; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("glm53: " + a + " needs a value");
    const char *v = argv[++i];
    if (a == "--model") dir = v;
    else if (a == "--tokens") tokens_file = v;
    else if (a == "--prompt-len") prompt_len = std::atoi(v);
    else if (a == "--gen") gen = std::atoi(v);
    else if (a == "--dump") dump = v;
    else if (a == "--hot-gib") hot_gib = std::atof(v);
    else if (a == "--rank") rank = v;
    else if (a == "--context") context = std::atoll(v);
    else if (a == "--graphs") graphs = std::atoi(v);
    else if (a == "--cpu-threads") cpu_threads = std::atoi(v);
    else throw std::invalid_argument("glm53: unknown flag " + a);
  }
  if (dir.empty()) throw std::invalid_argument("usage: xenithium-probe glm53 --model DIR [--tokens FILE | --prompt-len N] [--gen N] [--dump DIR] [--hot-gib G] [--rank FILE] [--context N] [--graphs 0|1] [--cpu-threads N]");

  g53::ModelOptions mo;
  mo.context = context;
  mo.hot_bytes_per_card = hot_gib < 0 ? -1 : static_cast<int64_t>(hot_gib * 1073741824.0);
  mo.rank_file = rank;
  mo.graphs = graphs != 0;
  mo.moe_cpu.threads = cpu_threads;
  mo.dump_dir = dump;
  if (!dump.empty()) std::filesystem::create_directories(dump);

  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, {0, 1});
  g53::Model m(loader, fab, dir, mo);
  const auto &cfg = m.config();
  const auto &ls = m.load_stats();
  std::printf("glm53: loaded in %.1f s (dense %.1f s, experts %.1f s); dense %.2f / %.2f GiB; hot experts %lld (%.2f / %.2f GiB), cold %lld (%.2f GiB "
              "in the GGUF); free before the experts %.2f GiB\n",
              ls.total_s, ls.dense_s, ls.experts_s, static_cast<double>(ls.dense_bytes[0]) / 1073741824.0, static_cast<double>(ls.dense_bytes[1]) / 1073741824.0,
              static_cast<long long>(ls.hot_experts), static_cast<double>(ls.hot_bytes[0]) / 1073741824.0, static_cast<double>(ls.hot_bytes[1]) / 1073741824.0,
              static_cast<long long>(ls.cold_experts), static_cast<double>(ls.cold_bytes) / 1073741824.0, ls.free_after_dense_gib);
  std::printf("glm53: MoE CPU pool %s; context %lld; graphs %s\n", ls.moe_cpu.c_str(), static_cast<long long>(m.capacity()), mo.graphs && dump.empty() ? "on" : "off");

  std::vector<int32_t> prompt;
  if (!tokens_file.empty()) {
    std::ifstream f(tokens_file);
    if (!f) throw std::runtime_error("glm53: cannot read " + tokens_file);
    for (long long t; f >> t;) prompt.push_back(static_cast<int32_t>(t));
  } else {
    for (int i = 0; i < prompt_len; ++i) prompt.push_back(static_cast<int32_t>((100 + 7919LL * i) % cfg.vocab));
    if (cfg.bos >= 0 && !prompt.empty()) prompt[0] = static_cast<int32_t>(cfg.bos);
  }
  if (prompt.empty()) throw std::invalid_argument("glm53: empty prompt");
  if (static_cast<int64_t>(prompt.size()) + gen + 1 > m.capacity()) throw std::invalid_argument("glm53: prompt + gen past the context");

  m.begin_sequence();
  const int cap = m.step_rows_cap();
  const auto tp = clk::now();
  int32_t next = 0;
  for (size_t i = 0; i < prompt.size(); i += static_cast<size_t>(cap)) {
    const int n = static_cast<int>(std::min(prompt.size() - i, static_cast<size_t>(cap)));
    m.step(prompt.data() + i, n);
    next = m.tokens(n).back();
  }
  const double prompt_ms = ms_since(tp);
  std::printf("glm53: prompt %zu tokens in %.1f ms (%.1f tok/s), %d graphs recorded\n", prompt.size(), prompt_ms,
              static_cast<double>(prompt.size()) * 1e3 / prompt_ms, m.graphs_recorded());

  std::vector<int32_t> out;
  std::vector<double> step_ms;
  for (int i = 0; i < gen; ++i) {
    out.push_back(next);
    const auto t0 = clk::now();
    m.step(&next, 1);
    step_ms.push_back(ms_since(t0));
    next = m.tokens(1)[0];
  }
  out.push_back(next);
  std::printf("glm53: generated");
  for (int32_t t : out) std::printf(" %d", t);
  std::printf("\n");
  if (!step_ms.empty()) {
    const double med = pct(step_ms, 0.5);
    std::printf("glm53: decode %d steps: median %.2f ms, p90 %.2f ms, %.2f tok/s (median); first step %.2f ms (graph recording %s)\n", gen, med,
                pct(step_ms, 0.9), 1e3 / med, step_ms[0], m.graphs_recorded() > 0 ? "inside" : "none");
  }
  // one eager step with profiling: the GPU span (embed start to pick end, card 0)
  if (m.position() + 1 <= m.capacity()) {
    m.set_profiling(true);
    const auto t0 = clk::now();
    m.step(&next, 1);
    const double wall = ms_since(t0);
    std::printf("glm53: eager step %.2f ms wall, GPU span %.2f ms (card 0)\n", wall, m.gpu_span_ms());
    m.set_profiling(false);
  }
  const auto cs = m.moe_cpu_stats();
  std::printf("glm53: wire errors 0x%x; cards agree %s; MoE CPU pool: %llu requests, %llu experts, %llu timeouts, %.1f us per request, longest %.0f us\n",
              m.wire_errors(), m.cards_agree() ? "yes" : "NO", static_cast<unsigned long long>(cs.requests), static_cast<unsigned long long>(cs.experts),
              static_cast<unsigned long long>(cs.timeouts), cs.requests ? cs.busy_us / static_cast<double>(cs.requests) : 0.0, cs.max_us);
  return 0;
}
