// Xenithium · the GGUF IQ expert store with DeepSeek-V4.1-Flash's shape (DS brief 03, checks 1 to 4), host mode.
//   - A load of a deepseek41 pack (inter 2,304: 5 down super-blocks for each card, DS spec D3). Report: hot experts,
//     hot share of the expert bytes, load time, mapped bytes, and the growth of Cached in /proc/meminfo (D8 rule 2:
//     under 1 GiB when warm_gib is 0).
//   - Check set: 3 layers of each (gate/up, down) type pair, experts 0, 192, 383, both cards. gather() equals
//     cold_view() row by row, and equals card_blob() for a hot expert. The gaps of the blob are 0. With XEN_DS_DUMP the
//     gathered blobs go to that folder: scripts/ds41_store_check.py compares them with gguf-py's bytes.
//   - verify() finds no mismatch. Then 1,000 random live exchanges (tests/iq_exchange_check.hpp).
//   - XEN_DS_WARM_GIB > 0: the background read after load; reports its bytes and rate.
// Env: XEN_DS_PACK (model folder, default the dev pack), XEN_DS_HOT_GIB (hot bytes for each card, default 0.25),
// XEN_DS_RANK (XRC1 route counts; else the even split), XEN_DS_XCHG (exchanges, default 1000), XEN_DS_THREADS.
// Skips (exit 0) when the pack is absent or MemAvailable < 30 GiB plus twice the hot bytes.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "iq_exchange_check.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/model/route_counts.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

using namespace xenithium;
using arch::common::IqExpertStore;
using arch::common::IqStoreConfig;
using arch::common::IqStoreOptions;

const char *kDevPack = "/srv/storage4b/coordinator-data/models-fast/models/DeepSeek-V4.1-Flash-XEN-dev";

uint64_t meminfo(const char *key) {
  std::ifstream f("/proc/meminfo");
  std::string k, unit;
  uint64_t v = 0;
  while (f >> k >> v >> unit)
    if (k == key) return v * 1024;
  return 0;
}

double env_num(const char *k, double d) {
  const char *v = std::getenv(k);
  return v != nullptr && v[0] != '\0' ? std::strtod(v, nullptr) : d;
}

bool all_zero(const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (p[i] != 0) return false;
  return true;
}

}  // namespace

int main() {
  const char *pk = std::getenv("XEN_DS_PACK");
  const std::string pack = pk != nullptr && pk[0] != '\0' ? pk : kDevPack;
  const double hot_gib = env_num("XEN_DS_HOT_GIB", 0.25), warm_gib = env_num("XEN_DS_WARM_GIB", 0);
  const int xchg_n = static_cast<int>(env_num("XEN_DS_XCHG", 1000)), threads = static_cast<int>(env_num("XEN_DS_THREADS", 16));
  if (!std::filesystem::exists(pack + "/native/XIQ.json")) {
    std::printf("SKIP iq_store_ds_host: %s/native/XIQ.json not found (set XEN_DS_PACK)\n", pack.c_str());
    return 0;
  }
  const uint64_t avail = meminfo("MemAvailable:"), need = (30ull << 30) + static_cast<uint64_t>(2 * hot_gib * (1ull << 30));
  if (avail < need) {
    std::printf("SKIP iq_store_ds_host: MemAvailable %.1f GiB < %.1f GiB\n", avail / 1073741824.0, need / 1073741824.0);
    return 0;
  }

  const IqStoreConfig cfg{0, 40, 384, 5120, 2304, 2};
  const int L = cfg.layers, E = cfg.experts;
  std::vector<double> rank;
  const char *rk = std::getenv("XEN_DS_RANK");
  if (rk != nullptr && rk[0] != '\0') rank = model::read_route_counts(rk, L, E);

  IqExpertStore st(cfg);
  IqStoreOptions o;
  o.model_dir = pack;
  o.hot_bytes_per_card = static_cast<int64_t>(hot_gib * (1ull << 30));
  o.rank = rank.empty() ? nullptr : &rank;
  o.threads = threads;
  o.populate = false;
  o.hash = true;
  o.spares = xchg_n > 0 ? 1 : 0;
  o.warm_gib = warm_gib;
  const uint64_t cached0 = meminfo("Cached:");
  st.load(o);
  const uint64_t cached1 = meminfo("Cached:");
  const auto S = st.stats();

  // ---- the load report ----
  int hot = 0;
  uint64_t hot_bytes = 0, all_bytes = 0;
  for (int m = 0; m < L; ++m) {
    const auto &l = st.layout(m);
    const uint64_t gu = static_cast<uint64_t>(l.inter) * l.gu_row_bytes();
    const uint64_t dn = static_cast<uint64_t>(l.hidden) * (l.inter / 256) * kernels::iq_block_bytes(l.dn);
    hot += st.hot_count(m);
    hot_bytes += static_cast<uint64_t>(st.hot_count(m)) * (2 * gu + dn);
    all_bytes += static_cast<uint64_t>(E) * (2 * gu + dn);
  }
  std::printf("iq_store_ds_host: %s, hot %.2f GiB/card%s: %d hot experts of %d, %.1f %% of the expert bytes (%.2f of %.2f GB)\n",
              pack.c_str(), hot_gib, rank.empty() ? " (even split)" : " (rank file)", hot, L * E, 100.0 * hot_bytes / all_bytes,
              hot_bytes / 1e9, all_bytes / 1e9);
  std::printf("iq_store_ds_host: load %.2f s (alloc %.2f, gather %.2f), read %.2f GB (%d buffered reads), mapped %.2f GB, cold %.2f GB\n",
              S.load_s, S.alloc_s, S.gather_s, S.read_bytes / 1e9, S.buffered_reads, S.mapped_bytes / 1e9, S.cold_bytes / 1e9);
  const double dcached = (static_cast<double>(cached1) - static_cast<double>(cached0)) / 1073741824.0;
  std::printf("iq_store_ds_host: Cached %.2f -> %.2f GiB (%+.3f GiB) over the load\n", cached0 / 1073741824.0, cached1 / 1073741824.0, dcached);
  CHECK(S.buffered_reads == 0, "O_DIRECT refused %d reads", S.buffered_reads);
  if (warm_gib == 0) CHECK(dcached < 1.0, "D8 rule 2: Cached grew by %.3f GiB over the load", dcached);

  // ---- check set: 3 layers of each type pair ----
  const char *dump = std::getenv("XEN_DS_DUMP");
  if (dump != nullptr && dump[0] != '\0') std::filesystem::create_directories(dump);
  std::map<std::pair<int, int>, int> per_pair;
  int blobs = 0, view_bad = 0, hot_bad = 0, pad_bad = 0;
  size_t maxs = 0;
  for (int m = 0; m < L; ++m) maxs = std::max(maxs, st.layout(m).stride);
  std::vector<uint8_t> blob(maxs);
  for (int m = 0; m < L; ++m) {
    const auto &l = st.layout(m);
    int &n = per_pair[{static_cast<int>(l.gu), static_cast<int>(l.dn)}];
    if (n++ >= 3) continue;
    CHECK(l.dn_nb() == 5 && l.h_pad == 128 && l.dn_first(1) == 4, "m %d: layout dn_nb %d h_pad %d dn_first(1) %d", m, l.dn_nb(), l.h_pad,
          l.dn_first(1));
    const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes(), row = static_cast<size_t>(l.dn_row_bytes());
    for (const int e : {0, E / 2, E - 1})
      for (int c = 0; c < 2; ++c) {
        st.gather(m, e, c, blob.data());
        ++blobs;
        const auto v = st.cold_view(m, e, c);
        bool ok = std::memcmp(v.gate, blob.data() + l.gate, gu) == 0 && std::memcmp(v.up, blob.data() + l.up, gu) == 0;
        for (int r = 0; ok && r < l.hidden; ++r) ok = std::memcmp(v.down + static_cast<size_t>(r) * v.dn_stride, blob.data() + l.down + r * row, row) == 0;
        view_bad += !ok;
        pad_bad += !(all_zero(blob.data() + l.gate + gu, l.up - l.gate - gu) && all_zero(blob.data() + l.up + gu, l.down - l.up - gu) &&
                     all_zero(blob.data() + l.bytes, l.stride - l.bytes));
        if (st.hot(m, e)) hot_bad += std::memcmp(st.card_blob(m, e, c), blob.data(), l.stride) != 0;
        if (dump != nullptr && dump[0] != '\0') {
          char name[64];
          std::snprintf(name, sizeof name, "/m%02d_e%03d_c%d.bin", m, e, c);
          std::ofstream(std::string(dump) + name, std::ios::binary).write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(l.stride));
        }
      }
  }
  std::printf("iq_store_ds_host: check set: %zu type pairs, %d card blobs\n", per_pair.size(), blobs);
  CHECK(view_bad == 0, "%d gathered blobs differ from cold_view", view_bad);
  CHECK(hot_bad == 0, "%d hot card blobs differ from gather", hot_bad);
  CHECK(pad_bad == 0, "%d blobs have nonzero gaps", pad_bad);
  CHECK(st.verify(4) == 0, "verify");

  // ---- the live exchange with DeepSeek's shape ----
  if (xchg_n > 0) {
    auto write = [&](int m, int e, uint8_t *const *to) {
      for (int c = 0; c < st.cards(); ++c) st.gather(m, e, c, to[c]);
    };
    auto read = [&](int m, int e, int c, uint8_t *dst) { std::memcpy(dst, st.card_blob(m, e, c), st.layout(m).stride); };
    const xchg::Result x = xchg::run(st, L, E, xchg_n, 77, 6, 16, write, read);
    std::printf("iq_store_ds_host: exchange: %d exchanges (%d double steps, %d on a larger blob, %d takes refused); second thread: %ld calls\n",
                x.exchanges, x.doubles, x.mixed, x.take_fail, x.bg_calls);
    CHECK(x.exchanges == xchg_n && x.blob_bad == 0, "exchange: %d of %d blobs differ from gather", x.blob_bad, x.exchanges);
    CHECK(x.bytes_bad == 0 && x.count_bad == 0, "exchange: hot bytes changed %d times, hot counts %d times", x.bytes_bad, x.count_bad);
    CHECK(x.free_bad == 0 && x.distinct_bad == 0, "exchange: free count wrong %d times, shared blobs %d times", x.free_bad, x.distinct_bad);
    CHECK(x.guard_bad == 0 && x.bg_bad == 0, "exchange: %d misuses not refused, %d bad second-thread calls", x.guard_bad, x.bg_bad);
  }

  // ---- the background read ----
  if (warm_gib > 0) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!st.stats().warm_done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(300))
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto W = st.stats();
    std::printf("iq_store_ds_host: warm read: %.2f GB in %.2f s (%.2f GB/s), done %d; Cached now %.2f GiB\n", W.warm_bytes / 1e9, W.warm_s,
                W.warm_s > 0 ? W.warm_bytes / 1e9 / W.warm_s : 0.0, W.warm_done ? 1 : 0, meminfo("Cached:") / 1073741824.0);
    CHECK(W.warm_done, "warm read ended within 300 s");
  }
  std::printf("iq_store_ds_host: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
