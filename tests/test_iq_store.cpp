// Xenithium · the GGUF IQ expert store on the cards (GPU).
// xenithium-test-iq-store [--model DIR] [--hot-gib 19.1] [--rank XRC1] [--cards 0,1] [--populate 1] [--min-avail-gib 54]
//                         [--exchanges 0] [--spares 2] [--ds41 1] [--warm-gib 61]
// Loads the store with a Fabric over the cards, prints the load report (seconds, bytes to each card, mapped bytes,
// populate seconds, MemAvailable before and after), runs verify() (hash of every hot blob read back), and compares 32
// random hot card blobs, copied back from VRAM, with gather() from the GGUF map.
// --exchanges N: then N random live exchanges (tests/iq_exchange_check.hpp): gather into pinned staging, copy to
// the spare blob on each card, relocate, spare_put; each new blob is read back from VRAM and compared with gather().
// --ds41 1: DeepSeek-V4.1-Flash's shape (40 layers from 0, 384 experts, hidden 5120, inter 2304). --warm-gib G: the
// background read of the cold experts after load; the test waits for it (at most 300 s) and prints its bytes and time.
// The load report gives Cached of /proc/meminfo before and after the load (what the load adds to the page cache).
// Without --model (ctest): skip. It needs the cards to itself: it maps the whole GGUF and fills the page cache with the
// cold experts.
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "iq_exchange_check.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {

double meminfo_gib(const char *key) {
  std::ifstream f("/proc/meminfo");
  std::string k;
  long v = 0;
  while (f >> k >> v) {
    if (k == key) return static_cast<double>(v) / (1024.0 * 1024.0);
    f.ignore(256, '\n');
  }
  return 0;
}
double mem_available_gib() { return meminfo_gib("MemAvailable:"); }

// Copy with a time bound (l0::Queue waits have none).
void copy_back(xenithium::l0::Queue &q, void *dst, const void *src, size_t bytes) {
  q.copy(dst, src, bytes, false);
  const auto t0 = std::chrono::steady_clock::now();
  while (!q.done()) {
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) throw std::runtime_error("D2H copy passed its 10 s bound");
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, rank_path, cards = "0,1";
  double hot_gib = 19.1, min_avail = 54, warm_gib = 0;
  bool ds41 = false;
  bool populate = true;
  int exchanges = 0, spares = 2;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") model = v;
    else if (k == "--hot-gib") hot_gib = std::stod(v);
    else if (k == "--rank") rank_path = v;
    else if (k == "--cards") cards = v;
    else if (k == "--populate") populate = v != "0";
    else if (k == "--min-avail-gib") min_avail = std::stod(v);
    else if (k == "--exchanges") exchanges = std::stoi(v);
    else if (k == "--spares") spares = std::stoi(v);
    else if (k == "--ds41") ds41 = v != "0";
    else if (k == "--warm-gib") warm_gib = std::stod(v);
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::printf("iq_store: skip (no --model; this test needs the cards and the whole GGUF)\n");
    return 0;
  }
  const double avail0 = mem_available_gib();
  if (avail0 < min_avail) {
    std::fprintf(stderr, "iq_store: MemAvailable %.1f GiB < %.1f GiB: not started\n", avail0, min_avail);
    return 1;
  }
  std::vector<size_t> ranks;
  std::stringstream ss(cards);
  for (std::string t; std::getline(ss, t, ',');) ranks.push_back(std::stoul(t));

  namespace c = xenithium::arch::common;
  c::IqStoreConfig cfg;
  if (ds41) cfg = c::IqStoreConfig{0, 40, 384, 5120, 2304, 2};
  cfg.cards = static_cast<int>(ranks.size());
  std::vector<double> rank;
  if (!rank_path.empty()) rank = xenithium::model::read_route_counts(rank_path, cfg.layers, cfg.experts);

  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, ranks, false);
  auto vram_free = [&](const char *when) {  // free VRAM of each card (GiB); the lowest is returned
    double lo = 1e30;
    std::printf("iq_store: VRAM free %s:", when);
    for (size_t k = 0; k < fab.size(); ++k) {
      const auto vs = xenithium::l0::vram_state(loader.info(fab.rank_index(k)));
      const double f = vs.ok ? vs.free / 1073741824.0 : -1.0;
      std::printf(" card %zu %.2f GiB", k, f);
      if (vs.ok) lo = std::min(lo, f);
    }
    std::printf("\n");
    return lo;
  };
  if (const double f0 = vram_free("before load"); f0 < 1e29 && f0 < hot_gib + 3.5) {
    std::fprintf(stderr, "iq_store: free VRAM %.2f GiB < hot %.2f + 3.5 GiB: not started\n", f0, hot_gib);
    return 1;
  }
  c::IqExpertStore store(fab, cfg);
  c::IqStoreOptions opt;
  opt.model_dir = model;
  opt.hot_bytes_per_card = static_cast<int64_t>(hot_gib * 1073741824.0);
  opt.rank = rank.empty() ? nullptr : &rank;
  opt.populate = populate;
  opt.hash = true;
  opt.spares = exchanges > 0 ? spares : 0;
  opt.warm_gib = warm_gib;
  const double cached0 = meminfo_gib("Cached:");
  store.load(opt);
  const double avail1 = mem_available_gib(), cached1 = meminfo_gib("Cached:");
  vram_free("after load");
  const auto &st = store.stats();
  int hot = 0;
  for (int m = 0; m < cfg.layers; ++m) hot += store.hot_count(m);
  int cold_m = 0;
  const int max_cold = store.max_cold(&cold_m);
  std::printf("iq_store: cards %s, hot budget %.2f GiB per card, rank %s\n", cards.c_str(), hot_gib, rank_path.empty() ? "none (even split)" : rank_path.c_str());
  std::printf("iq_store: hot experts %d of %d; max cold %d (slot %d)\n", hot, cfg.layers * cfg.experts, max_cold, cold_m);
  for (int k = 0; k < store.cards(); ++k) std::printf("iq_store: card %d: %.3f GB of hot blobs\n", k, static_cast<double>(store.hot_bytes(k)) / 1e9);
  std::printf("iq_store: load %.2f s (alloc %.2f, gather %.2f, h2d wait %.2f, populate %.2f s)\n", st.load_s, st.alloc_s, st.gather_s, st.h2d_wait_s, st.populate_s);
  std::printf("iq_store: read %.3f GB, to the cards %.3f GB, mapped %.3f GB, cold %.3f GB, populated %.3f GB, buffered reads %d\n",
              st.read_bytes / 1e9, st.h2d_bytes / 1e9, st.mapped_bytes / 1e9, st.cold_bytes / 1e9, st.populated_bytes / 1e9, st.buffered_reads);
  std::printf("iq_store: MemAvailable before %.1f GiB, after %.1f GiB; Cached before %.2f GiB, after %.2f GiB (%+.3f)\n", avail0, avail1,
              cached0, cached1, cached1 - cached0);
  {
    uint64_t hot_b = 0, all_b = 0;
    for (int m = 0; m < cfg.layers; ++m) {
      const auto &l = store.layout(m);
      const uint64_t ex = 2ull * l.inter * l.gu_row_bytes() + static_cast<uint64_t>(l.hidden) * (l.inter / 256) * xenithium::kernels::iq_block_bytes(l.dn);
      hot_b += static_cast<uint64_t>(store.hot_count(m)) * ex;
      all_b += static_cast<uint64_t>(cfg.experts) * ex;
    }
    std::printf("iq_store: hot share %.2f %% of the GGUF expert bytes (%.2f of %.2f GB)\n", 100.0 * hot_b / all_b, hot_b / 1e9, all_b / 1e9);
  }
  if (warm_gib > 0) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!store.stats().warm_done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(300))
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto w = store.stats();
    std::printf("iq_store: warm read %.2f GB (%.2f GiB) in %.2f s (%.2f GB/s), done %d; Cached now %.2f GiB, MemAvailable %.1f GiB\n",
                w.warm_bytes / 1e9, w.warm_bytes / 1073741824.0, w.warm_s, w.warm_s > 0 ? w.warm_bytes / 1e9 / w.warm_s : 0.0, w.warm_done ? 1 : 0,
                meminfo_gib("Cached:"), mem_available_gib());
  }

  const auto tv = std::chrono::steady_clock::now();
  const int64_t mism = store.verify(16);
  std::printf("iq_store: verify() = %lld mismatches (%.1f s)\n", static_cast<long long>(mism),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count());

  // 32 random hot blobs: VRAM copy back == gather() from the map.
  std::mt19937 rng(7);
  int checked = 0, bad = 0;
  void *bounce = fab.alloc_host(16u << 20);
  std::vector<uint8_t> ref(16u << 20);
  for (int tries = 0; checked < 32 && tries < 100000; ++tries) {
    const int m = static_cast<int>(rng() % cfg.layers), e = static_cast<int>(rng() % cfg.experts), k = static_cast<int>(rng() % store.cards());
    if (!store.hot(m, e)) continue;
    const size_t n = store.layout(m).stride;
    copy_back(fab.copy(static_cast<size_t>(k)), bounce, store.card_blob(m, e, k), n);
    store.gather(m, e, k, ref.data());
    if (std::memcmp(bounce, ref.data(), store.layout(m).bytes) != 0) ++bad;
    ++checked;
  }
  std::printf("iq_store: %d random hot blobs read back from VRAM, %d differ from gather()\n", checked, bad);
  bool xok = true;
  if (exchanges > 0) {
    const auto tx = std::chrono::steady_clock::now();
    auto write = [&](int m, int e, uint8_t *const *to) {
      for (int k = 0; k < store.cards(); ++k) {
        store.gather(m, e, k, static_cast<uint8_t *>(bounce));
        copy_back(fab.copy(static_cast<size_t>(k)), to[k], bounce, store.layout(m).stride);
      }
    };
    auto read = [&](int m, int e, int k, uint8_t *dst) {
      copy_back(fab.copy(static_cast<size_t>(k)), bounce, store.card_blob(m, e, k), store.layout(m).stride);
      std::memcpy(dst, bounce, store.layout(m).stride);
    };
    const xchg::Result x = xchg::run(store, cfg.layers, cfg.experts, exchanges, 77, 6, 16, write, read);
    std::printf("iq_store: exchange: %d exchanges in %.1f s (%d double steps, %d on a larger blob, %d takes refused), spares %d; "
                "%d blobs differ, hot bytes changed %d, free count wrong %d, shared blobs %d, hot counts %d, misuse not refused %d; "
                "second thread %ld calls, %d bad\n",
                x.exchanges, std::chrono::duration<double>(std::chrono::steady_clock::now() - tx).count(), x.doubles, x.mixed, x.take_fail,
                spares, x.blob_bad, x.bytes_bad, x.free_bad, x.distinct_bad, x.count_bad, x.guard_bad, x.bg_calls, x.bg_bad);
    xok = x.exchanges == exchanges && x.blob_bad == 0 && x.bytes_bad == 0 && x.free_bad == 0 && x.distinct_bad == 0 && x.count_bad == 0 &&
          x.guard_bad == 0 && x.bg_bad == 0;
    for (int m : x.slots)
      for (int e = 0; e < 16; ++e) store.drop(m, e);
  }
  fab.release(bounce);
  const bool ok = mism == 0 && bad == 0 && checked > 0 && xok;
  std::printf("iq_store: %s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
