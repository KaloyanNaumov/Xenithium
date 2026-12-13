// Xenithium · how big the KV pool is, vLLM's way: after the weights, the experts, the warm-up and the graph capture, from
// the memory measured free then, under a ceiling (--gpu-memory-utilization, the fraction of each card the engine may
// occupy). The arithmetic is vLLM's measure_kv_cache_bytes (a worker's profiling, extensible_kv_cache.py): everything
// resident except the committed KV is the engine's own; the pool takes the rest of the ceiling, capped by the card's
// real headroom (free + committed) less the reserve. Pure functions: the callers read the cards and commit the pages.
// Also what the server reports of the result: the boot lines (vLLM's words), vllm:cache_config_info, the usage figure.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace xenithium::memory {

constexpr double kKvGiB = 1073741824.0;

// One card, bytes. `committed` is the KV memory already physically resident (pages mapped and written), so it is
// neither counted a second time as used nor as free: free + committed is what the pool could hold in all.
struct KvCard {
  int64_t total = 0;
  int64_t free = 0;
  int64_t committed = 0;
  int64_t page_bytes = 1;  // one 64-token page of every layer on this card
};

// Pages one card's pool may hold: min(util x total - non-KV use, free + committed - reserve) / page_bytes, never negative.
inline int64_t kv_pages_for_card(const KvCard &c, double utilization, int64_t reserve_bytes) {
  const int64_t non_kv_used = c.total - c.free - c.committed;
  const int64_t requested = static_cast<int64_t>(utilization * static_cast<double>(c.total));
  const int64_t headroom = c.free + c.committed - reserve_bytes;
  const int64_t available = std::min(requested - non_kv_used, headroom);
  return available > 0 ? available / std::max<int64_t>(c.page_bytes, 1) : 0;
}

// What a commit or a grow leaves free on every card, bytes: the reserve (and `extra`, what the server has not taken yet),
// never less than `graph_room`, the VRAM a step or drafter graph recorded on first use keeps free: under that the graph
// LRU evicts and re-records (a decode step 30 % slower, the measured cost of a pool that took it).
inline int64_t kv_keep_free_bytes(double reserve_gib, double extra_gib, int64_t graph_room) {
  return std::max(static_cast<int64_t>((reserve_gib + extra_gib) * kKvGiB), graph_room);
}

// The pool a grow back to a size the pool already held may reach: the same measure as the pool's sizing, but with only
// `floor_bytes` kept free (the room a graph recording keeps, not the reserve and the layout margin), and never past `peak`
// (the largest pool held so far). 0 when the cards cannot hold even that.
inline int64_t kv_regrow_pages(std::span<const KvCard> cards, double utilization, int64_t floor_bytes, int64_t peak) {
  int64_t fit = INT64_MAX;
  for (const auto &c : cards) fit = std::min(fit, kv_pages_for_card(c, utilization, floor_bytes));
  if (cards.empty()) fit = 0;
  return std::max<int64_t>(0, std::min(fit, peak));
}

// The same with a floor per card (what each card keeps free): the tightest card sets the pool.
inline int64_t kv_regrow_pages(std::span<const KvCard> cards, std::span<const int64_t> floors, double utilization, int64_t peak) {
  int64_t fit = INT64_MAX;
  for (size_t i = 0; i < cards.size(); ++i) fit = std::min(fit, kv_pages_for_card(cards[i], utilization, i < floors.size() ? floors[i] : 0));
  if (cards.empty()) fit = 0;
  return std::max<int64_t>(0, std::min(fit, peak));
}

enum class KvPoolSource : uint8_t {
  measured,         // the cards' free memory under the ceiling
  override_tokens,  // --kv-pool-tokens N: no measurement, the ceiling does not apply
};

struct KvSizing {
  int64_t pages = 0;
  KvPoolSource source = KvPoolSource::measured;
  int tight_card = -1;     // the card whose room set a measured size (-1: an override)
  bool below_least = false;  // the measurement held less than min_pages: the pool is min_pages
};

struct KvSizingRequest {
  double utilization = 1.0;   // --gpu-memory-utilization
  int64_t reserve_bytes = 0;  // --reserve, per card
  int64_t override_tokens = -1;  // --kv-pool-tokens: -1 = auto (measured), N = that many tokens
  int64_t min_pages = 1;      // at least one context
  int64_t max_pages = INT64_MAX;  // at most slots x context
  int page_tokens = 64;
};

// The pool in pages. An explicit --kv-pool-tokens N wins over the measurement and the ceiling (vLLM's
// num_gpu_blocks_override); otherwise the tightest card's measured pages, clamped to [min_pages, max_pages].
inline KvSizing size_kv_pool(std::span<const KvCard> cards, const KvSizingRequest &r) {
  KvSizing s;
  const int64_t lo = std::max<int64_t>(r.min_pages, 1), hi = std::max(r.max_pages, lo);
  if (r.override_tokens >= 0) {
    s.source = KvPoolSource::override_tokens;
    s.pages = std::clamp((r.override_tokens + r.page_tokens - 1) / r.page_tokens, lo, hi);
    return s;
  }
  int64_t fit = INT64_MAX;
  for (size_t i = 0; i < cards.size(); ++i) {
    const int64_t p = kv_pages_for_card(cards[i], r.utilization, r.reserve_bytes);
    if (p < fit) fit = p, s.tight_card = static_cast<int>(i);
  }
  if (cards.empty()) fit = 0;
  s.below_least = fit < lo;
  s.pages = std::clamp(fit, lo, hi);
  return s;
}

// vLLM's usage: the pages the running requests hold over the pool. Pages a parked prefix sequence holds are a cache,
// evictable at once for a request that needs pages, so they count free (vLLM's cached-free blocks).
inline double kv_usage_fraction(int64_t pool_tokens, int64_t used_tokens, int64_t parked_tokens) {
  if (pool_tokens <= 0) return 0.0;
  const int64_t held = std::clamp<int64_t>(used_tokens - parked_tokens, 0, pool_tokens);
  return static_cast<double>(held) / static_cast<double>(pool_tokens);
}
inline double kv_parked_fraction(int64_t pool_tokens, int64_t used_tokens, int64_t parked_tokens) {
  if (pool_tokens <= 0) return 0.0;
  return static_cast<double>(std::clamp<int64_t>(std::min(parked_tokens, used_tokens), 0, pool_tokens)) / static_cast<double>(pool_tokens);
}

inline std::string with_commas(int64_t v) {
  std::string d = std::to_string(v < 0 ? -v : v), out;
  for (size_t i = 0; i < d.size(); ++i) {
    if (i && (d.size() - i) % 3 == 0) out += ',';
    out += d[i];
  }
  return v < 0 ? "-" + out : out;
}

inline std::string fixed(double v, int digits) {
  char b[48];
  std::snprintf(b, sizeof b, "%.*f", digits, v);
  return b;
}

// vLLM's boot line (kv_cache_utils.update_kv_cache_capacity): tokens, then the pool per card, then the maximum
// concurrency at the configured context.
inline std::string kv_boot_line(int64_t pool_tokens, double gib_per_card, int64_t context) {
  const double conc = context > 0 ? static_cast<double>(pool_tokens) / static_cast<double>(context) : 0.0;
  return "GPU KV cache size: " + with_commas(pool_tokens) + " tokens (" + fixed(gib_per_card, 2) + " GiB per card), Maximum concurrency for " +
         with_commas(context) + " tokens per request: " + fixed(conc, 2) + "x";
}

// l35's measurement line (measure_kv_cache_blocks): the memory after the warm-up and what the pool took of it.
inline std::string kv_measure_line(double free_gib, double committed_gib, double reserve_gib, int64_t pages, double pool_gib, double requested_gib) {
  return "Memory after warm-up and graph capture: " + fixed(free_gib, 2) + " GiB free, " + fixed(committed_gib, 2) + " GiB committed to the KV cache, " +
         fixed(reserve_gib, 2) + " GiB kept as the reserve; " + std::to_string(pages) + " KV cache blocks (" + fixed(pool_gib, 2) +
         " GiB) fit within the requested " + fixed(requested_gib, 2) + " GiB";
}

// vllm:cache_config_info: an info gauge (one sample, value 1) whose labels are CacheConfig.metrics_info(), every field as
// str(value) plus engine (vllm/v1/metrics/loggers.py: log_metrics_info). The fields that mean something here, in
// CacheConfig's order; None is "None", a bool "True" / "False", a float Python's repr.
struct CacheConfigInfo {
  int block_size = 64;
  double gpu_memory_utilization = 1.0;
  std::string cache_dtype = "auto";
  int64_t num_gpu_blocks_override = -1;  // -1 = None
  bool enable_prefix_caching = true;
  int64_t kv_cache_memory_bytes = -1;    // -1 = None
  int64_t num_gpu_blocks = 0;
  int64_t num_cpu_blocks = -1;           // -1 = None
  int64_t kv_cache_size_tokens = 0;
  double kv_cache_max_concurrency = 0;
  bool enable_extensible_kv_cache = true;
};

inline std::string py_float(double v) {
  char b[48];
  std::snprintf(b, sizeof b, "%.15g", v);
  std::string s = b;
  if (s.find_first_of(".en") == std::string::npos) s += ".0";
  return s;
}

inline std::string cache_config_info_metric(const CacheConfigInfo &i) {
  auto none_or = [](int64_t v) { return v < 0 ? std::string("None") : std::to_string(v); };
  auto py_bool = [](bool v) { return std::string(v ? "True" : "False"); };
  std::string s = "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n# TYPE vllm:cache_config_info gauge\nvllm:cache_config_info{";
  s += "block_size=\"" + std::to_string(i.block_size) + "\",";
  s += "gpu_memory_utilization=\"" + py_float(i.gpu_memory_utilization) + "\",";
  s += "cache_dtype=\"" + i.cache_dtype + "\",";
  s += "num_gpu_blocks_override=\"" + none_or(i.num_gpu_blocks_override) + "\",";
  s += "enable_prefix_caching=\"" + py_bool(i.enable_prefix_caching) + "\",";
  s += "kv_cache_memory_bytes=\"" + none_or(i.kv_cache_memory_bytes) + "\",";
  s += "enable_extensible_kv_cache=\"" + py_bool(i.enable_extensible_kv_cache) + "\",";
  s += "num_gpu_blocks=\"" + std::to_string(i.num_gpu_blocks) + "\",";
  s += "num_cpu_blocks=\"" + none_or(i.num_cpu_blocks) + "\",";
  s += "kv_cache_size_tokens=\"" + std::to_string(i.kv_cache_size_tokens) + "\",";
  s += "kv_cache_max_concurrency=\"" + py_float(i.kv_cache_max_concurrency) + "\",";
  s += "engine=\"\"} 1.0\n";
  return s;
}

}  // namespace xenithium::memory
