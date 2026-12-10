// Xenithium · host test of the expert store's direct cache (IqExpertStore, XEN_DIRECT_LRU): no card, no model.
//
// A pack of its own: one shard of random bytes with 2 MoE slots (q4_k gate / up; q4_k and q6_k down), 8 experts each,
// hidden 256, inner 2,304 on 4 cards (576 inner columns for each card: the cards' down rows share super-blocks). Every
// tensor starts off a 4 KiB border, and the last one ends at the file's end, also off a border.
//   1. Each card's pinned view (three O_DIRECT reads for each expert, 4 readers) = the map's view, byte for byte: gate,
//      up, every down row at the full row stride. gather_cards = gather, from the cache and from a direct read.
//   2. The warm read ends at the first expert with route count 0, and fills at most 80 % of the slots.
//   3. A held slot is never evicted (every slot held: the map's view); 4 threads that pin one expert start one read.
//   4. A prompt's one-time reads (scan) evict no warm expert; the same reads as decode reads do.
// The folder: XEN_TEST_DIR, else /srv/data when it can be written (tmpfs refuses O_DIRECT: the store then reads
// buffered, and the test prints that), else /tmp.
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

#include "xenithium/arch/common/iq_expert_store.hpp"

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
using arch::common::IqDirectStats;
using arch::common::IqExpertStore;
using arch::common::IqStoreConfig;
using arch::common::IqStoreOptions;
using kernels::IqPin;
using kernels::IqType;

constexpr int kHidden = 256, kInter = 2304, kExperts = 8, kCards = 4, kSlots = 2;

IqStoreConfig config() {
  IqStoreConfig c;
  c.first_layer = 3, c.layers = kSlots, c.experts = kExperts, c.hidden = kHidden, c.inter = kInter, c.cards = kCards;
  return c;
}

// Writes <dir>/shard.bin and <dir>/native/XIQ.json.
void make_pack(const std::string &dir) {
  const IqType dn[kSlots] = {IqType::q4_k, IqType::q6_k};
  const char *dn_name[kSlots] = {"q4_k", "q6_k"};
  std::vector<uint8_t> bytes(1000);  // the first tensor starts at 1,000
  std::string layers;
  const std::string file = dir + "/shard.bin";
  for (int m = 0; m < kSlots; ++m) {
    const kernels::IqBlobLayout l = kernels::iq_tp_layout(kHidden, kInter, kCards, IqType::q4_k, dn[m]);
    const uint64_t gu = static_cast<uint64_t>(kInter) * l.gu_row_bytes() * kExperts;
    const uint64_t down = static_cast<uint64_t>(kHidden) * (kInter / 256) * kernels::iq_block_bytes(dn[m]) * kExperts;
    const uint64_t n[3] = {gu, gu, down};
    const char *name[3] = {"gate", "up", "down"};
    layers += std::string(m ? "," : "") + "{\"m\":" + std::to_string(m) + ",\"layer\":" + std::to_string(3 + m) + ",\"gu\":\"q4_k\",\"dn\":\"" + dn_name[m] + "\"";
    for (int k = 0; k < 3; ++k) {
      layers += std::string(",\"") + name[k] + "\":{\"file\":\"" + file + "\",\"offset\":" + std::to_string(bytes.size()) + ",\"bytes\":" + std::to_string(n[k]) + "}";
      bytes.resize(bytes.size() + n[k] + (m == kSlots - 1 && k == 2 ? 0 : 777));  // 777: the next tensor is off a border too
    }
    layers += "}";
  }
  uint64_t x = 0x9E3779B97F4A7C15ull;
  for (uint8_t &b : bytes) {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    b = static_cast<uint8_t>(x);
  }
  std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  struct stat st {};
  ::stat(file.c_str(), &st);
  std::filesystem::create_directories(dir + "/native");
  std::ofstream(dir + "/native/XIQ.json") << "{\"format\":\"XIQ1\",\"hidden\":" << kHidden << ",\"inter\":" << kInter << ",\"experts\":" << kExperts
                                          << ",\"first_layer\":3,\"shards\":[{\"file\":\"" << file << "\",\"size\":" << bytes.size()
                                          << ",\"mtime\":" << static_cast<long long>(st.st_mtime) << "}],\"layers\":[" << layers << "]}";
  CHECK(bytes.size() % 4096 != 0, "the shard must end off a 4 KiB border");
}

bool wait_ready(const IqPin &p) {
  for (int i = 0; i < 100000 && p.ready != nullptr && p.ready->load() == 0; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
  return p.ready == nullptr || p.ready->load() != 0;
}

// One card's view against the map's view of the same expert.
bool same_bytes(const IqExpertStore &st, int m, int e, int c, const kernels::IqExpertView &v) {
  const kernels::IqBlobLayout &l = st.layout(m);
  const kernels::IqExpertView w = st.cold_view(m, e, c);
  const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes(), row = static_cast<size_t>(l.dn_row_bytes());
  bool ok = v.dn_stride == w.dn_stride && std::memcmp(v.gate, w.gate, gu) == 0 && std::memcmp(v.up, w.up, gu) == 0;
  for (int n = 0; ok && n < l.hidden; ++n) ok = std::memcmp(v.down + static_cast<size_t>(n) * v.dn_stride, w.down + static_cast<size_t>(n) * w.dn_stride, row) == 0;
  return ok;
}

bool same_gather(IqExpertStore &st, int m, int e) {
  const size_t z = st.layout(m).stride;
  std::vector<std::vector<uint8_t>> got(kCards, std::vector<uint8_t>(z, 0xAA)), want(kCards, std::vector<uint8_t>(z, 0x55));
  uint8_t *dst[kCards];
  for (int c = 0; c < kCards; ++c) dst[c] = got[c].data(), st.gather(m, e, c, want[c].data());
  return st.gather_cards(m, e, dst) && got == want;
}

void load(IqExpertStore &st, const std::string &dir, int slots, uint64_t slot_bytes, const std::vector<double> *rank) {
  char gib[32];
  std::snprintf(gib, sizeof gib, "%.9f", static_cast<double>(static_cast<uint64_t>(slots) * slot_bytes + 4096) / static_cast<double>(1ull << 30));
  setenv("XEN_DIRECT_CACHE_GIB", gib, 1);
  IqStoreOptions o;
  o.model_dir = dir, o.hot_bytes_per_card = 0, o.populate = false, o.threads = 2, o.direct_lru = true;
  o.rank = rank, o.warm_gib = rank != nullptr ? 1 : 0;
  st.load(o);
}

// 1: every view of every expert, the counters, gather_cards
uint64_t test_bytes(const std::string &dir) {
  IqExpertStore st(config());
  load(st, dir, 64, 2 << 20, nullptr);  // 128 MiB: more slots than the 16 experts
  IqDirectStats s = st.direct_stats();
  CHECK(st.direct() && s.slots == kSlots * kExperts && s.free_slots == s.slots && s.readers == 4, "cache: on %d, %d slots, %d free, %d readers",
        static_cast<int>(st.direct()), s.slots, s.free_slots, s.readers);
  CHECK(s.slot_bytes % 4096 == 0, "slot bytes %llu", static_cast<unsigned long long>(s.slot_bytes));
  std::vector<IqPin> pins;
  for (int m = 0; m < kSlots; ++m)
    for (int e = 0; e < kExperts; ++e)
      for (int c = 0; c < kCards; ++c) pins.push_back(st.pin(IqExpertStore::handle(m, e), c));  // all at once: the 4 readers run together
  int bad = 0, in_map = 0;
  for (size_t i = 0; i < pins.size(); ++i) {
    const int m = static_cast<int>(i) / (kExperts * kCards), e = static_cast<int>(i) / kCards % kExperts, c = static_cast<int>(i) % kCards;
    if (!wait_ready(pins[i]) || !same_bytes(st, m, e, c, pins[i].view)) ++bad;
    if (pins[i].ready == nullptr || pins[i].view.gate == st.cold_view(m, e, c).gate) ++in_map;
  }
  CHECK(bad == 0 && in_map == 0, "%d of %zu pinned views differ from the map's bytes; %d point into the map", bad, pins.size(), in_map);
  s = st.direct_stats();
  CHECK(s.misses == 16 && s.hits + s.shared == 48 && s.overflow == 0 && s.reads == 16 && s.free_slots == 0,
        "first pins: %llu misses, %llu hits, %llu shared, %llu overflow, %llu reads, %d free", static_cast<unsigned long long>(s.misses),
        static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.shared), static_cast<unsigned long long>(s.overflow),
        static_cast<unsigned long long>(s.reads), s.free_slots);
  CHECK(s.buffered > 0 || s.read_bytes >= st.stats().cold_bytes, "O_DIRECT bytes %llu below the experts' %llu", static_cast<unsigned long long>(s.read_bytes),
        static_cast<unsigned long long>(st.stats().cold_bytes));
  CHECK(same_gather(st, 0, 5) && same_gather(st, 1, 7), "gather_cards from the cache differs from gather");
  for (const IqPin &p : pins) st.unpin(p.slot);
  const IqPin again = st.pin(IqExpertStore::handle(1, 3), 2);
  CHECK(again.ready != nullptr && again.ready->load() == 1 && st.direct_stats().misses == 16, "a second pin is a hit with no read");
  st.unpin(again.slot);
  std::printf("direct cache: %d slots x %llu B, %llu O_DIRECT bytes, %llu ranges read buffered, longest read %.2f ms\n", s.slots,
              static_cast<unsigned long long>(s.slot_bytes), static_cast<unsigned long long>(s.read_bytes), static_cast<unsigned long long>(s.buffered),
              s.max_read_ms);
  return s.slot_bytes;
}

// 2: the warm read ends at the first expert that the counts never picked
void test_warm_cutoff(const std::string &dir, uint64_t slot_bytes) {
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts, 0.0);
  rank[1] = 9, rank[kExperts + 2] = 7, rank[kExperts + 5] = 5;
  IqExpertStore st(config());
  load(st, dir, 16, slot_bytes, &rank);
  CHECK(st.wait_warm(30, "test"), "the warm read did not end");
  const IqDirectStats s = st.direct_stats();
  CHECK(s.warm_experts == 3 && s.reads == 3 && s.free_slots == 13, "warm read: %llu experts, %llu reads, %d free (3 experts have a count)",
        static_cast<unsigned long long>(s.warm_experts), static_cast<unsigned long long>(s.reads), s.free_slots);
  CHECK(same_gather(st, 0, 0), "gather_cards from a direct read differs from gather");
  CHECK(st.direct_stats().reads == 3, "gather_cards of an expert outside the cache took a slot");
}

// 2 (the 80 % bound), 3 and 4, on 6 slots
void test_lru(const std::string &dir, uint64_t slot_bytes) {
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts, 0.0);
  rank[1] = 900, rank[kExperts + 2] = 800, rank[kExperts + 5] = 700, rank[7] = 600, rank[2] = 5, rank[kExperts] = 4;  // 6 experts with a count
  const int warm[4][2] = {{0, 1}, {1, 2}, {1, 5}, {0, 7}};
  const auto is_warm = [&](int m, int e) {
    for (const auto &w : warm)
      if (w[0] == m && w[1] == e) return true;
    return false;
  };
  IqExpertStore st(config());
  load(st, dir, 6, slot_bytes, &rank);
  CHECK(st.wait_warm(30, "test"), "the warm read did not end");
  IqDirectStats s = st.direct_stats();
  CHECK(s.slots == 6 && s.warm_experts == 4 && s.free_slots == 2, "%d slots: warm read %llu experts, %d free (80 %% of 6 slots = 4)", s.slots,
        static_cast<unsigned long long>(s.warm_experts), s.free_slots);

  // 3: one read for 4 threads; held slots stay; every slot held: the map
  std::vector<IqPin> held;
  held.push_back(st.pin(IqExpertStore::handle(0, 1), 0));
  CHECK(held[0].ready != nullptr && held[0].ready->load() == 1 && st.direct_stats().hits == 1, "a warm expert is a hit");
  std::vector<IqPin> four(kCards);
  {
    std::vector<std::thread> th;
    for (int c = 0; c < kCards; ++c) th.emplace_back([&, c] { four[static_cast<size_t>(c)] = st.pin(IqExpertStore::handle(0, 3), c); });
    for (auto &t : th) t.join();
  }
  int bad = 0;
  for (int c = 0; c < kCards; ++c) {
    if (!wait_ready(four[static_cast<size_t>(c)]) || !same_bytes(st, 0, 3, c, four[static_cast<size_t>(c)].view)) ++bad;
    held.push_back(four[static_cast<size_t>(c)]);
  }
  s = st.direct_stats();
  CHECK(bad == 0 && s.misses == 1 && s.reads == 5, "4 threads on one expert: %d bad views, %llu misses, %llu reads", bad,
        static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.reads));
  held.push_back(st.pin(IqExpertStore::handle(0, 4), 0));
  for (int w = 1; w < 4; ++w) held.push_back(st.pin(IqExpertStore::handle(warm[w][0], warm[w][1]), 0));
  const IqPin over = st.pin(IqExpertStore::handle(0, 6), 1);
  s = st.direct_stats();
  CHECK(over.ready == nullptr && over.slot < 0 && over.view.gate == st.cold_view(0, 6, 1).gate && s.overflow == 1 && s.evictions == 0,
        "every slot held: the pin must give the map's view (overflow %llu, evictions %llu)", static_cast<unsigned long long>(s.overflow),
        static_cast<unsigned long long>(s.evictions));
  for (const IqPin &p : held) CHECK(wait_ready(p), "a held pin's read did not end");
  for (const IqPin &p : held) st.unpin(p.slot);

  // 4: 12 one-time reads. As a prompt's reads they leave the 4 warm experts; as decode reads they evict one
  const auto one_time_reads = [&] {
    int wrong = 0;
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e) {
        if (is_warm(m, e)) continue;
        const IqPin p = st.pin(IqExpertStore::handle(m, e), 3);
        if (!wait_ready(p) || !same_bytes(st, m, e, 3, p.view)) ++wrong;
        if (p.slot >= 0) st.unpin(p.slot);
      }
    return wrong;
  };
  const auto warm_misses = [&] {
    const uint64_t before = st.direct_stats().misses;
    for (const auto &w : warm) {
      const IqPin p = st.pin(IqExpertStore::handle(w[0], w[1]), 0);
      wait_ready(p);
      st.unpin(p.slot);
    }
    return st.direct_stats().misses - before;
  };
  st.scan(true);
  CHECK(one_time_reads() == 0, "a prompt's views differ from the map's bytes");
  st.scan(false);
  CHECK(st.direct_stats().evictions >= 10, "the prompt's reads must evict (%llu evictions)", static_cast<unsigned long long>(st.direct_stats().evictions));
  const uint64_t after_scan = warm_misses();
  CHECK(after_scan == 0, "a prompt's one-time reads evicted %llu of the 4 warm experts", static_cast<unsigned long long>(after_scan));
  CHECK(one_time_reads() == 0, "a decode read's views differ from the map's bytes");
  const uint64_t after_decode = warm_misses();
  CHECK(after_decode >= 1, "the control: the same reads as decode reads must evict a warm expert (the clock), %llu did", static_cast<unsigned long long>(after_decode));
}

// XEN_DIRECT_LRU=0: the map, as before
void test_off(const std::string &dir, uint64_t slot_bytes) {
  setenv("XEN_DIRECT_LRU", "0", 1);
  IqExpertStore st(config());
  load(st, dir, 6, slot_bytes, nullptr);
  const IqPin p = st.pin(IqExpertStore::handle(1, 4), 2);
  CHECK(!st.direct() && p.ready == nullptr && p.slot < 0 && p.view.gate == st.cold_view(1, 4, 2).gate && !st.direct_stats().on,
        "XEN_DIRECT_LRU=0: pin must give the map's view");
  setenv("XEN_DIRECT_LRU", "1", 1);
}

}  // namespace

int main() {
  const char *env = std::getenv("XEN_TEST_DIR");
  const std::string base = env != nullptr && *env ? env : ::access("/srv/data", W_OK) == 0 ? "/srv/data" : "/tmp";
  std::string tmpl = base + "/iq-direct-test-XXXXXX";
  if (::mkdtemp(tmpl.data()) == nullptr) {
    std::printf("[FAIL] mkdtemp in %s\n", base.c_str());
    return 1;
  }
  std::printf("iq_store_direct_host: pack in %s\n", tmpl.c_str());
  setenv("XEN_DIRECT_LRU", "1", 1);
  unsetenv("XEN_DIRECT_READERS"), unsetenv("XEN_WARM_ZERO_COUNT");
  try {
    make_pack(tmpl);
    const uint64_t slot_bytes = test_bytes(tmpl);
    test_warm_cutoff(tmpl, slot_bytes);
    test_lru(tmpl, slot_bytes);
    test_off(tmpl, slot_bytes);
  } catch (const std::exception &e) {
    ++g_failures;
    std::printf("[FAIL] exception: %s\n", e.what());
  }
  std::filesystem::remove_all(tmpl);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
