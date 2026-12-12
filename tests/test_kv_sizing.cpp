// Host-only gate: the extensible KV pool's sizing, vLLM's way (--gpu-memory-utilization), without a card.
//   the arithmetic: a scripted free-memory figure per card to the pool's pages (util ceiling, reserve, committed KV,
//     the tightest card, the least and the most), and --kv-pool-tokens N winning over the measurement;
//   the usage accounting: parked prefix pages count free (vllm:kv_cache_usage_perc), the parked share beside it;
//   vLLM's boot line and the vllm:cache_config_info metric (name, type and label set);
//   the virtual memory region over a host backend: commit in granules, all or nothing, the base never moves;
//   the page pool growing in place: tables and refcounts kept, the added pages handed out last.
// No GPU, no checkpoint, no network.
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/memory/kv_sizing.hpp"
#include "xenithium/memory/pool_after_experts.hpp"
#include "xenithium/model/kv_pages.hpp"
#include "xenithium/rt/vmm.hpp"

namespace mem = xenithium::memory;
namespace rt = xenithium::rt;
using xenithium::model::KvPages;
using xenithium::memory::fixed;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr int64_t kGiB = 1073741824, kMiB = 1048576;

void test_sizing() {
  const int64_t page = 4 * kMiB;
  // a 32 GiB card, 20 GiB free after the load, the warm-up and the graph capture; nothing of the KV committed yet
  const mem::KvCard a{32 * kGiB, 20 * kGiB, 0, page};
  mem::KvSizingRequest rq;
  rq.reserve_bytes = kGiB / 4;
  rq.min_pages = 64;
  rq.max_pages = 1 << 20;
  const mem::KvCard one[] = {a};
  mem::KvSizing s = mem::size_kv_pool(one, rq);
  // util 1.0: everything free less the 0.25 GiB reserve: (20 - 0.25) GiB / 4 MiB = 5056 pages
  expect(s.source == mem::KvPoolSource::measured && s.pages == 5056 && s.tight_card == 0 && !s.below_least,
         "sizing: util 1.0 takes the free memory less the reserve (" + std::to_string(s.pages) + " pages)");
  // util 0.9: the ceiling is 28.8 GiB, the server uses 12 GiB: 16.8 GiB (the ceiling binds, not the headroom)
  rq.utilization = 0.9;
  s = mem::size_kv_pool(one, rq);
  const int64_t want09 = (static_cast<int64_t>(0.9 * static_cast<double>(32 * kGiB)) - 12 * kGiB) / page;
  expect(s.pages == want09 && s.pages < 5056, "sizing: util 0.9 leaves a tenth of the card (" + std::to_string(s.pages) + " pages)");
  // KV already committed and resident is neither used nor free: the same card read after a first commit gives the same pool
  rq.utilization = 1.0;
  const mem::KvCard committed{32 * kGiB, 10 * kGiB, 10 * kGiB, page};
  const mem::KvCard two[] = {committed};
  s = mem::size_kv_pool(two, rq);
  expect(s.pages == 5056, "sizing: committed KV is not counted twice (" + std::to_string(s.pages) + " pages)");
  // the tightest card sets the pool; each card has its own page size
  const mem::KvCard three[] = {a, {32 * kGiB, 15 * kGiB, 0, page}, {32 * kGiB, 18 * kGiB, 0, page}};
  s = mem::size_kv_pool(three, rq);
  expect(s.tight_card == 1 && s.pages == (15 * kGiB - kGiB / 4) / page, "sizing: the card with the least room sets the pool");
  // less than the least: the least, flagged
  const mem::KvCard tiny[] = {{32 * kGiB, kGiB / 4, 0, page}};
  s = mem::size_kv_pool(tiny, rq);
  expect(s.pages == 64 && s.below_least, "sizing: room below the least gives the least and says so");
  // more than slots x context: the most
  rq.max_pages = 1000;
  s = mem::size_kv_pool(one, rq);
  expect(s.pages == 1000 && !s.below_least, "sizing: at most slots x context");
  rq.max_pages = 1 << 20;
  // no figure from the cards: the least
  s = mem::size_kv_pool(std::span<const mem::KvCard>{}, rq);
  expect(s.pages == 64 && s.below_least, "sizing: no card read gives the least");
  // a ceiling below what the server already uses
  rq.utilization = 0.3;
  s = mem::size_kv_pool(one, rq);
  expect(s.pages == 64 && s.below_least, "sizing: a ceiling under the server's own use gives the least");
}

// The extensible pool's floor at load, and what a commit leaves free (cell F-KV; Niluthon's pool_after_experts and
// drafter warm-up booking on our commit-after-capture path).
void test_graph_room() {
  using mem::PoolAfterExpertsRoom;
  // Qwen4-class TP2: every expert hot beside the least (4 contexts of 1,048,576 tokens), 80 MiB over it. 64 KiB pages: one
  // context 16,384 pages (1 GiB), the least 65,536 (4 GiB). The graphs: pool_fill_keep (0.0625 + 0.64 GiB at 1 Mi tokens)
  // and DFlash 2's warm-up 0.21 GiB.
  const int64_t page = 64 * 1024, one = 16384, least = 4 * one, all = 16 * one;
  const double graphs_gib = 0.0625 + 0.64 + 0.21;
  auto pages_of = [&](double gib) { return static_cast<int64_t>(gib * static_cast<double>(kGiB) / static_cast<double>(page)); };
  const int64_t beside_experts = least + pages_of(80.0 / 1024.0), beside_graphs = beside_experts - pages_of(graphs_gib);
  const PoolAfterExpertsRoom tight{.least_pages = least, .one_context_pages = one, .all_pages = all, .beside_experts_pages = beside_experts, .beside_graphs_pages = beside_graphs};
  const mem::ExtensibleLoadPages f = mem::extensible_load_pages(tight);
  // what the base did: the floor of an extensible pool was the least whatever was left (kvp_.pool_pages())
  const double base_free_gib = static_cast<double>(beside_experts - least) * static_cast<double>(page) / static_cast<double>(kGiB);
  const double new_free_gib = static_cast<double>(beside_experts - f.pages) * static_cast<double>(page) / static_cast<double>(kGiB);
  constexpr double kRecordAheadFloorGiB = 0.125;  // serve.cpp: no bound-bucket graph is recorded ahead under it
  expect(base_free_gib < kRecordAheadFloorGiB, "the base's floor (the least) leaves " + fixed(base_free_gib, 3) + " GiB: no graph recorded ahead (the window's 0.08)");
  expect(f.pages == beside_graphs && f.pages < least && f.pages >= one && f.keeps_graph_room,
         "every expert hot, the graphs' room not beside the least: the floor goes under it (" + std::to_string(f.pages) + " of " + std::to_string(least) + " pages)");
  expect(new_free_gib >= graphs_gib - static_cast<double>(page) / static_cast<double>(kGiB) && new_free_gib > kRecordAheadFloorGiB,
         "the VRAM the graphs and the drafter's warm-up take is free when they run (" + fixed(new_free_gib, 3) + " GiB)");
  // room beside the least for the graphs: the floor stays the least (the commit grows it), the room is kept
  PoolAfterExpertsRoom roomy = tight;
  roomy.beside_experts_pages = least + 3 * one, roomy.beside_graphs_pages = least + 3 * one - pages_of(graphs_gib);
  const mem::ExtensibleLoadPages g = mem::extensible_load_pages(roomy);
  expect(g.pages == least && g.keeps_graph_room, "room beside the least: the floor is the least, never grown at load, the graphs' room kept");
  // some experts cold beside the least: the floor is the least, the room is not kept (booked out of the hot experts)
  PoolAfterExpertsRoom cold = tight;
  cold.beside_experts_pages = least - 100, cold.beside_graphs_pages = least - 100 - pages_of(graphs_gib);
  const mem::ExtensibleLoadPages c = mem::extensible_load_pages(cold);
  expect(c.pages == least && !c.keeps_graph_room, "experts cold beside the least: the least, the graphs' room not kept");
  // never under one context, and then the room is not kept
  PoolAfterExpertsRoom none = tight;
  none.beside_graphs_pages = one / 2;
  const mem::ExtensibleLoadPages n = mem::extensible_load_pages(none);
  expect(n.pages == one && !n.keeps_graph_room, "never under one context");

  // the commit leaves the graphs' room: --reserve 0 left 0 free on the base, the graph LRU then evicts and re-records
  constexpr int64_t kGraphRoom = (64 + 32) * kMiB;
  expect(mem::kv_keep_free_bytes(0.25, 0, kGraphRoom) == kGiB / 4, "the reserve above the graphs' room is the reserve");
  expect(mem::kv_keep_free_bytes(0, 0, kGraphRoom) == kGraphRoom, "--reserve 0: the graphs' room is what stays free");
  expect(mem::kv_keep_free_bytes(0.25, 1.5, kGraphRoom) == kGiB / 4 + 3 * kGiB / 2, "no warm-up yet: the extra is kept too");
  const int64_t pg = 4 * kMiB;
  const mem::KvCard card[] = {{32 * kGiB, 20 * kGiB, 0, pg}};
  mem::KvSizingRequest rq;
  rq.min_pages = 1, rq.max_pages = 1 << 20;
  rq.reserve_bytes = 0;  // the base
  const int64_t base_left = 20 * kGiB - mem::size_kv_pool(card, rq).pages * pg;
  rq.reserve_bytes = mem::kv_keep_free_bytes(0, 0, kGraphRoom);
  const int64_t kept_left = 20 * kGiB - mem::size_kv_pool(card, rq).pages * pg;
  expect(base_left < 64 * kMiB && kept_left >= kGraphRoom, "a pool sized with --reserve 0 leaves " + std::to_string(base_left / kMiB) + " MiB on the base, " + std::to_string(kept_left / kMiB) + " MiB with the graphs' room");
}

void test_override() {
  const int64_t page = 4 * kMiB;
  const mem::KvCard a{32 * kGiB, 20 * kGiB, 0, page};
  const mem::KvCard cards[] = {a};
  mem::KvSizingRequest rq;
  rq.min_pages = 4096;  // one 262,144-token context
  rq.max_pages = 131072;
  rq.override_tokens = 1048576;
  mem::KvSizing s = mem::size_kv_pool(cards, rq);
  expect(s.source == mem::KvPoolSource::override_tokens && s.pages == 16384 && s.tight_card == -1,
         "override: --kv-pool-tokens 1,048,576 is 16,384 pages, not measured");
  rq.utilization = 0.1;  // the ceiling does not apply to a number
  expect(mem::size_kv_pool(cards, rq).pages == 16384, "override: the utilization ceiling does not apply");
  expect(mem::size_kv_pool(std::span<const mem::KvCard>{}, rq).pages == 16384, "override: no card read is needed");
  rq.override_tokens = 100000;  // rounds up to whole pages
  expect(mem::size_kv_pool(cards, rq).pages == 4096, "override: below one context it is one context (100,000 tokens = 1,563 pages < 4,096)");
  rq.override_tokens = 100 * 1000 * 1000;
  expect(mem::size_kv_pool(cards, rq).pages == 131072, "override: above slots x context it is slots x context");
  rq.override_tokens = 64 * 5000 + 1;
  expect(mem::size_kv_pool(cards, rq).pages == 5001, "override: rounded up to a whole page");
  rq.override_tokens = -1;  // auto
  expect(mem::size_kv_pool(cards, rq).source == mem::KvPoolSource::measured, "override: -1 is auto, measured");
}

void test_usage() {
  expect(mem::kv_usage_fraction(1000, 600, 400) == 0.2, "usage: pages in use less the parked ones, over the pool");
  expect(mem::kv_parked_fraction(1000, 600, 400) == 0.4, "usage: the parked share beside it");
  expect(mem::kv_usage_fraction(1000, 600, 0) == 0.6, "usage: nothing parked, in use over the pool");
  expect(mem::kv_usage_fraction(1000, 400, 400) == 0.0, "usage: a pool of parked prefix pages only reads empty");
  expect(mem::kv_usage_fraction(1000, 100, 400) == 0.0 && mem::kv_parked_fraction(1000, 100, 400) == 0.1,
         "usage: parked tokens past the pages in use stay within them");
  expect(mem::kv_usage_fraction(0, 0, 0) == 0.0 && mem::kv_parked_fraction(0, 0, 0) == 0.0, "usage: no pool reads 0");
  expect(mem::kv_usage_fraction(1000, 2000, 0) == 1.0, "usage: never above 1");
}

void test_text() {
  expect(mem::with_commas(0) == "0" && mem::with_commas(999) == "999" && mem::with_commas(1000) == "1,000" &&
             mem::with_commas(1048576) == "1,048,576" && mem::with_commas(-12345) == "-12,345",
         "text: thousands separators");
  expect(mem::kv_boot_line(1048576, 5.48, 262144) ==
             "GPU KV cache size: 1,048,576 tokens (5.48 GiB per card), Maximum concurrency for 262,144 tokens per request: 4.00x",
         "text: vLLM's boot line (tokens, GiB per card, maximum concurrency at the context): " + mem::kv_boot_line(1048576, 5.48, 262144));
  expect(mem::kv_boot_line(1000, 1.0, 0).find("0.00x") != std::string::npos, "text: a zero context does not divide by zero");
  const std::string line = mem::kv_measure_line(0.25, 2.5, 0.25, 40000, 12.5, 32.0);
  expect(line.find("0.25 GiB free") != std::string::npos && line.find("40000 KV cache blocks (12.50 GiB) fit within the requested 32.00 GiB") != std::string::npos,
         "text: the measurement line names the free, committed and requested figures: " + line);

  mem::CacheConfigInfo ci;
  ci.num_gpu_blocks = 16384;
  ci.kv_cache_size_tokens = 1048576;
  ci.kv_cache_max_concurrency = 4.0;
  ci.cache_dtype = "int8";
  const std::string m = mem::cache_config_info_metric(ci);
  expect(m.starts_with("# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n# TYPE vllm:cache_config_info gauge\n"),
         "metric: vllm:cache_config_info is a gauge with vLLM's help text");
  const std::string want =
      "vllm:cache_config_info{block_size=\"64\",gpu_memory_utilization=\"1.0\",cache_dtype=\"int8\",num_gpu_blocks_override=\"None\","
      "enable_prefix_caching=\"True\",kv_cache_memory_bytes=\"None\",enable_extensible_kv_cache=\"True\",num_gpu_blocks=\"16384\","
      "num_cpu_blocks=\"None\",kv_cache_size_tokens=\"1048576\",kv_cache_max_concurrency=\"4.0\",engine=\"\"} 1.0\n";
  expect(m.find(want) != std::string::npos, "metric: the label set is CacheConfig.metrics_info()'s names and str() values, plus engine: " + m);
  ci.gpu_memory_utilization = 0.92, ci.num_gpu_blocks_override = 100, ci.enable_prefix_caching = false;
  const std::string m2 = mem::cache_config_info_metric(ci);
  expect(m2.find("gpu_memory_utilization=\"0.92\"") != std::string::npos && m2.find("num_gpu_blocks_override=\"100\"") != std::string::npos &&
             m2.find("enable_prefix_caching=\"False\"") != std::string::npos,
         "metric: a float, a number and a bool the way Python prints them");
}

void test_vmm() {
  constexpr size_t G = 2 * kMiB;
  auto be = std::make_shared<rt::HostVmm>(G, 8 * kMiB);  // four granules of physical memory
  {
    rt::VmmRegion r(be, 16 * kMiB);
    uint8_t *base = r.base();
    expect(r.reserved_bytes() == 16 * kMiB && r.committed_bytes() == 0 && be->physical_used() == 0, "vmm: reserving commits nothing");
    r.commit(0, 3 * kMiB);
    expect(r.committed_bytes() == 4 * kMiB && r.committed(0, 4 * kMiB) && !r.committed(0, 4 * kMiB + 1), "vmm: a commit maps whole granules");
    std::memset(base + 100, 0x5c, 64);
    r.commit(0, 4 * kMiB);
    expect(r.committed_bytes() == 4 * kMiB && be->live_objects() == 1, "vmm: committed granules are skipped");
    r.commit(3 * kMiB, 7 * kMiB);
    expect(r.committed_bytes() == 8 * kMiB && r.base() == base && base[100] == 0x5c && base[163] == 0x5c,
           "vmm: more granules map without moving the base or touching the data");
    bool threw = false;
    try {
      r.commit(8 * kMiB, 9 * kMiB);  // the card has no room left
    } catch (const std::exception &) {
      threw = true;
    }
    expect(threw && r.committed_bytes() == 8 * kMiB && !r.committed(8 * kMiB, 9 * kMiB), "vmm: a commit the card cannot back throws and maps nothing");
    threw = false;
    try {
      r.commit(15 * kMiB, 17 * kMiB);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, "vmm: a commit past the reservation is refused");
    expect(r.round_down(3 * kMiB) == 2 * kMiB && r.round_up(3 * kMiB) == 4 * kMiB, "vmm: the granule rounding");
  }
  expect(be->physical_used() == 0 && be->live_objects() == 0 && be->mapped_bytes() == 0, "vmm: the region's destructor gives every granule back");

  // all or nothing over several runs: granule 0 mapped, 1 free, a run of 2..3 needs more than the budget
  auto be2 = std::make_shared<rt::HostVmm>(G, 4 * kMiB);
  rt::VmmRegion r2(be2, 16 * kMiB);
  r2.commit(0, G);
  bool threw = false;
  try {
    r2.commit(0, 4 * G);
  } catch (const std::exception &) {
    threw = true;
  }
  expect(threw && r2.committed_bytes() == G && be2->physical_used() == G, "vmm: a commit that fails part way unmaps what it mapped");
  r2.commit(G, 2 * G);  // the budget still holds that one
  expect(r2.committed_bytes() == 2 * G, "vmm: and the budget is intact afterwards");
}

void test_kv_pages_grow() {
  // 4 slots x 4 pages, a pool of 8: grow to 16 with live sequences
  KvPages p(4, 4, 8, true);
  expect(p.reserve(0, 4 * 64) && p.reserve(1, 3 * 64), "grow: two sequences take 7 pages");
  expect(p.share(2, 0, 2), "grow: a fork shares two of the first sequence's pages");
  const std::vector<int32_t> table = p.table();
  const int64_t used = p.used_tokens();
  expect(p.free_tokens() == 64 && used == 7 * 64, "grow: before, one page free");
  expect(p.grow(16) && p.pool_pages() == 16 && p.pool_tokens() == 16 * 64 && p.limit() == 16, "grow: the pool takes 16 pages");
  expect(p.table() == table && p.used_tokens() == used && p.free_tokens() == 9 * 64, "grow: tables and the pages in use stay, nine pages free");
  p.release(0);  // the first sequence goes: its two shared pages stay with the fork, its other two are freed
  expect(p.held_pages(2) == 2 && p.page(2, 0) == table[0] && p.free_tokens() == 11 * 64, "grow: refcounts held across the growth (the fork keeps its shared pages)");
  // the old free page goes first, then the added pages in order
  expect(p.reserve(3, 4 * 64), "grow: a sequence takes 4 pages");
  bool added = false;
  for (int i = 0; i < 4; ++i) added = added || p.page(3, i) >= 8;
  expect(added, "grow: handed-out pages reach the added range once the old free ones are in use");
  expect(!p.grow(16) && !p.grow(10), "grow: no growth to the same size or below");
  KvPages q(4, 4, 8, true);
  expect(q.set_limit(6) && !q.grow(16) && q.pool_pages() == 8, "grow: refused while a lend limit sits below the pool");
  KvPages s(4, 4, 8, true, true);
  expect(!s.grow(16), "grow: refused on a scrambled pool");
  KvPages f(2, 4, 8, false);
  expect(!f.grow(16), "grow: refused on a fixed layout");
}

}  // namespace

int main() {
  test_sizing();
  test_graph_room();
  test_override();
  test_usage();
  test_text();
  test_vmm();
  test_kv_pages_grow();
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "all passed", g_failures);
  return g_failures ? 1 : 0;
}
