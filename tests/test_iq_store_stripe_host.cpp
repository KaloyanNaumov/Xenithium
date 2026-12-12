// Xenithium · host test of the expert store's stripes (arch/common/iq_stripe.hpp, IqExpertStore with IqStoreOptions::stripe):
// no card, no model.
//   1. --expert-store-config: the JSON subset (dirs, io_threads, direct, build, xen_weights, xen_max_gib, xen_build_threads) and
//      every refusal (a key this build does not apply, a relative or repeated dir, weights of the wrong count, bad values).
//   2. The placement rule (iq_stripe_plan): bytes in proportion to the weights within one record, the best-ranked experts spread
//      over the drives first, capacities respected, no fit refused with the bytes, offsets 4 KiB aligned and in key order,
//      the same input gives the same plan.
//   3. KvIoPool's first lane (the NVMe KV tier's pool, now the direct cache's reader pool): a task submitted `first` runs before
//      the tasks queued behind a running one.
//   4. A pack of its own (2 MoE slots x 8 experts, DeepSeek's shape, 4 cards in host mode): the stripes are built on 3
//      directories with the weights 4:2:1 (build_stripe, verify on), then
//      a. every view of every expert (cold_view, gather, gather_cards, the hot card blobs, each card's pin of the direct
//         cache) equals the GGUF-in-place store's, byte for byte, with the GGUF deleted;
//      b. the directories may be named in any order; a stripe file missing, or a pack packed again, is refused with build
//         "never" and rebuilt with "auto"; a build that does not fit leaves no file behind;
//      c. the drives' counters: with every expert cold and read once, each drive's reads = the experts it holds and its read
//         bytes = its file's size (whole records, one read each), the sum = what the direct cache counts;
//      d. one queue for each drive: with the reads of drive 0 held, the experts of the other drives are read at once, drive 0's
//         wait in its own queue (inflight = its readers, queued = the rest), and all end when it is released;
//      e. the warm read and a pin of the same expert (the second task of a promotion does nothing) on stripes.
// The folder: XEN_TEST_DIR, else /srv/data when it can be written, else /tmp (tmpfs refuses O_DIRECT: the store then reads
// buffered, and the counters hold all the same).
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/model/kv_spill.hpp"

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
using arch::common::IqDirStats;
using arch::common::IqExpertStore;
using arch::common::IqStoreConfig;
using arch::common::IqStoreOptions;
using arch::common::IqStripeManifest;
using arch::common::IqStripePlan;
using arch::common::IqStripeSpec;
using kernels::IqPin;
using kernels::IqType;
namespace fs = std::filesystem;

constexpr int kHidden = 256, kInter = 2304, kExperts = 8, kCards = 4, kSlots = 2;
constexpr uint64_t kGiB = 1ull << 30;

// ---- 1: the config ----------------------------------------------------------------------------------------------------

void test_config() {
  IqStripeSpec s;
  std::string err;
  CHECK(arch::common::parse_expert_store_config("", s, err) && !s.on(), "empty text is off");
  CHECK(arch::common::parse_expert_store_config("{}", s, err) && !s.on(), "{} is off");
  CHECK(arch::common::parse_expert_store_config(
            R"({"dirs":["/a","/b//"],"io_threads":9,"direct":false,"build":"never","xen_weights":[1,2.5],"xen_max_gib":[0,10],"xen_build_threads":3})", s, err),
        "a full config: %s", err.c_str());
  CHECK(s.on() && s.dirs == std::vector<std::string>({"/a", "/b"}) && s.io_threads == 9 && !s.direct && s.build == IqStripeSpec::Build::never &&
            s.weights == std::vector<double>({1, 2.5}) && s.max_gib == std::vector<double>({0, 10}) && s.build_threads == 3,
        "the parsed fields");
  CHECK(arch::common::parse_expert_store_config(R"({"dirs":["/a"]})", s, err) && s.build == IqStripeSpec::Build::automatic && s.direct && s.weights.empty() && s.io_threads == 0,
        "the defaults: build auto, direct, equal weights");
  struct Bad {
    const char *text, *word;
  } bad[] = {
      {R"([1])", "JSON object"},
      {R"({"dirs":["/a"],"pool_gib":4})", "not applied by this build"},
      {R"({"dirs":["/a"],"verify":true})", "dirs io_threads"},  // the refusal lists the keys it takes
      {R"({"dirs":["a"]})", "absolute"},
      {R"({"dirs":["/a","/a/"]})", "distinct"},
      {R"({"dirs":["/a","/b"],"xen_weights":[1]})", "one number for each of the 2 dirs"},
      {R"({"dirs":["/a"],"xen_weights":[0]})", "above 0"},
      {R"({"dirs":["/a"],"xen_max_gib":[-1]})", "0 or more"},
      {R"({"dirs":["/a"],"build":"sometimes"})", "build must be"},
      {R"({"dirs":["/a"],"io_threads":0})", "io_threads"},
      {R"({"io_threads":4})", "dirs is empty"},
      {R"({"dirs":"/a"})", "array"},
  };
  for (const Bad &b : bad) CHECK(!arch::common::parse_expert_store_config(b.text, s, err) && err.find(b.word) != std::string::npos, "%s: refused with '%s' (got '%s')", b.text, b.word, err.c_str());
}

// ---- 2: the placement rule --------------------------------------------------------------------------------------------

void test_plan() {
  constexpr uint64_t rec = 3 * 4096;
  std::vector<uint64_t> rb(1000, rec);
  IqStripePlan p;
  std::string err;
  const std::vector<uint64_t> big(3, 1ull << 40);
  CHECK(arch::common::iq_stripe_plan(rb, nullptr, {4, 2, 1}, big, p, err), "plan: %s", err.c_str());
  const double want[3] = {4.0 / 7, 2.0 / 7, 1.0 / 7};
  for (int d = 0; d < 3; ++d)
    CHECK(std::abs(static_cast<double>(p.dir_bytes[d]) - want[d] * rb.size() * rec) <= static_cast<double>(rec), "drive %d holds %llu B, its share is %.0f", d,
          static_cast<unsigned long long>(p.dir_bytes[d]), want[d] * rb.size() * rec);
  CHECK(p.dir_bytes[0] + p.dir_bytes[1] + p.dir_bytes[2] == rb.size() * rec, "every record is placed once");
  std::vector<uint64_t> fill(3, 0);  // offsets: aligned, in key order, no gap, no overlap
  bool ok = true;
  for (size_t k = 0; k < rb.size(); ++k) {
    const size_t d = static_cast<size_t>(p.dir[k]);
    ok = ok && p.off[k] % 4096 == 0 && p.off[k] == fill[d];
    fill[d] += rb[k];
  }
  CHECK(ok && fill == p.dir_bytes, "offsets: 4 KiB aligned, in key order, the records tile each file");
  IqStripePlan q;
  CHECK(arch::common::iq_stripe_plan(rb, nullptr, {4, 2, 1}, big, q, err) && q.dir == p.dir && q.off == p.off, "the same input gives the same plan");

  // the best-ranked experts go to different drives first
  std::vector<double> rank(rb.size(), 0.0);
  for (size_t i = 0; i < 6; ++i) rank[500 + i * 37] = 100.0 - static_cast<double>(i);
  CHECK(arch::common::iq_stripe_plan(rb, &rank, {1, 1, 1}, big, p, err), "ranked plan: %s", err.c_str());
  std::set<int> top;
  for (size_t i = 0; i < 3; ++i) top.insert(p.dir[500 + i * 37]);
  std::set<int> next;
  for (size_t i = 3; i < 6; ++i) next.insert(p.dir[500 + i * 37]);
  CHECK(top.size() == 3 && next.size() == 3, "the 3 best experts sit on 3 drives, and the next 3 too (%zu, %zu drives)", top.size(), next.size());

  // capacities: a drive takes no more than it may, the rest go to the others
  CHECK(arch::common::iq_stripe_plan(rb, nullptr, {1, 1, 1}, {10 * rec, 1ull << 40, 1ull << 40}, p, err) && p.dir_bytes[0] == 10 * rec && p.dir_bytes[1] + p.dir_bytes[2] == 990 * rec,
        "a drive with room for 10 records holds 10 (%llu)", static_cast<unsigned long long>(p.dir_bytes[0]));
  CHECK(!arch::common::iq_stripe_plan(rb, nullptr, {1, 1, 1}, {100 * rec, 100 * rec, 100 * rec}, p, err) && err.find("need") != std::string::npos, "no fit is refused with the bytes: '%s'", err.c_str());
  CHECK(!arch::common::iq_stripe_plan(rb, nullptr, {1, 0, 1}, big, p, err), "a weight of 0 is refused");

  // records of different sizes: the load stays proportional to the weights within one record
  std::vector<uint64_t> mixed(600);
  uint64_t x = 12345;
  for (auto &r : mixed) x = x * 6364136223846793005ull + 1442695040888963407ull, r = (1 + (x >> 40) % 7) * 4096;
  CHECK(arch::common::iq_stripe_plan(mixed, nullptr, {1, 3}, {1ull << 40, 1ull << 40}, p, err), "mixed sizes");
  const double a = static_cast<double>(p.dir_bytes[0]), b = static_cast<double>(p.dir_bytes[1]);
  CHECK(std::abs(b / 3.0 - a) <= 7 * 4096.0, "weights 1:3 -> %.0f : %.0f", a, b);
}

// ---- 3: the pool's first lane -----------------------------------------------------------------------------------------

void test_pool_lane() {
  model::KvIoPool pool(1);
  std::mutex mu;
  std::vector<int> order;
  std::atomic<bool> release{false}, started{false};
  pool.submit([&] {
    started = true;
    while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  });
  while (!started) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  for (int i = 1; i <= 3; ++i) pool.submit([&, i] {
      std::lock_guard<std::mutex> lk(mu);
      order.push_back(i);
    });
  pool.submit(
      [&] {
        std::lock_guard<std::mutex> lk(mu);
        order.push_back(9);
      },
      true);
  CHECK(pool.queued() == 4, "4 tasks wait (%zu)", pool.queued());
  release = true;
  for (int i = 0; i < 5000 && pool.queued() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  while (true) {
    std::lock_guard<std::mutex> lk(mu);
    if (order.size() == 4) break;
  }
  CHECK(order == std::vector<int>({9, 1, 2, 3}), "the first-lane task runs first, the others in order (%d %d %d %d)", order[0], order[1], order[2], order[3]);
}

// ---- 4: the pack and the stripes ---------------------------------------------------------------------------------------

IqStoreConfig config() {
  IqStoreConfig c;
  c.first_layer = 3, c.layers = kSlots, c.experts = kExperts, c.hidden = kHidden, c.inter = kInter, c.cards = kCards;
  return c;
}

// <dir>/shard.bin of random bytes with 2 slots of 8 experts, and <dir>/native/XIQ.json (as test_iq_store_direct_host's pack:
// every tensor off a 4 KiB border, the last one ending off one).
void make_pack(const std::string &dir, uint64_t seed) {
  std::vector<uint8_t> bytes(1000);
  std::string layers;
  const std::string file = dir + "/shard.bin";
  for (int m = 0; m < kSlots; ++m) {
    const IqType dn = m ? IqType::q6_k : IqType::q4_k;
    const kernels::IqBlobLayout l = kernels::iq_tp_layout(kHidden, kInter, kCards, IqType::q4_k, dn);
    const uint64_t gu = static_cast<uint64_t>(kInter) * l.gu_row_bytes() * kExperts;
    const uint64_t down = static_cast<uint64_t>(kHidden) * (kInter / 256) * kernels::iq_block_bytes(dn) * kExperts;
    const uint64_t n[3] = {gu, gu, down};
    const char *name[3] = {"gate", "up", "down"};
    layers += std::string(m ? "," : "") + "{\"m\":" + std::to_string(m) + ",\"layer\":" + std::to_string(3 + m) + ",\"gu\":\"q4_k\",\"dn\":\"" + (m ? "q6_k" : "q4_k") + "\"";
    for (int k = 0; k < 3; ++k) {
      layers += std::string(",\"") + name[k] + "\":{\"file\":\"" + file + "\",\"offset\":" + std::to_string(bytes.size()) + ",\"bytes\":" + std::to_string(n[k]) + "}";
      bytes.resize(bytes.size() + n[k] + (m == kSlots - 1 && k == 2 ? 0 : 777));
    }
    layers += "}";
  }
  uint64_t x = 0x9E3779B97F4A7C15ull ^ seed;
  for (uint8_t &b : bytes) x ^= x << 13, x ^= x >> 7, x ^= x << 17, b = static_cast<uint8_t>(x);
  std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  struct stat st {};
  ::stat(file.c_str(), &st);
  fs::create_directories(dir + "/native");
  std::ofstream(dir + "/native/XIQ.json") << "{\"format\":\"XIQ1\",\"hidden\":" << kHidden << ",\"inter\":" << kInter << ",\"experts\":" << kExperts << ",\"first_layer\":3,\"shards\":[{\"file\":\""
                                          << file << "\",\"size\":" << bytes.size() << ",\"mtime\":" << static_cast<long long>(st.st_mtime) << "}],\"layers\":[" << layers << "]}";
}

void set_cache(int slots) {
  char gib[32];
  std::snprintf(gib, sizeof gib, "%.9f", static_cast<double>(static_cast<uint64_t>(slots) * (2 << 20) + 4096) / static_cast<double>(kGiB));
  setenv("XEN_DIRECT_CACHE_GIB", gib, 1);
}

IqStoreOptions options(const std::string &pack, int64_t hot_bytes, const std::vector<double> *rank) {
  IqStoreOptions o;
  o.model_dir = pack, o.hot_bytes_per_card = hot_bytes, o.populate = false, o.threads = 2, o.direct_lru = true, o.rank = rank;
  return o;
}

bool wait_ready(const IqPin &p) {
  for (int i = 0; i < 100000 && p.ready != nullptr && p.ready->load() == 0; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
  return p.ready == nullptr || p.ready->load() != 0;
}

// One card's view against another store's cold view of the same expert.
bool same_view(const IqExpertStore &st, int m, int c, const kernels::IqExpertView &v, const kernels::IqExpertView &w) {
  const kernels::IqBlobLayout &l = st.layout(m);
  const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes(), row = static_cast<size_t>(l.dn_row_bytes());
  (void)c;
  bool ok = v.dn_stride == w.dn_stride && std::memcmp(v.gate, w.gate, gu) == 0 && std::memcmp(v.up, w.up, gu) == 0;
  for (int n = 0; ok && n < l.hidden; ++n) ok = std::memcmp(v.down + static_cast<size_t>(n) * v.dn_stride, w.down + static_cast<size_t>(n) * w.dn_stride, row) == 0;
  return ok;
}

std::vector<std::string> stripe_files(const std::string &dir) {
  std::vector<std::string> out;
  for (const auto &e : fs::directory_iterator(dir))
    if (e.path().filename().string().rfind("xiqs-", 0) == 0) out.push_back(e.path().filename().string());
  std::sort(out.begin(), out.end());
  return out;
}

IqStripeManifest manifest_of(const std::string &dir) {
  IqStripeManifest m;
  for (const std::string &n : stripe_files(dir))
    if (n.size() > 5 && n.substr(n.size() - 5) == ".json") {
      std::ifstream f(dir + "/" + n);
      const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      std::string err;
      CHECK(arch::common::iq_stripe_manifest_parse(text, m, err), "manifest %s: %s", n.c_str(), err.c_str());
    }
  return m;
}

void test_stripes(const std::string &root) {
  const std::string pack = root + "/pack", d0 = root + "/d0", d1 = root + "/d1", d2 = root + "/d2";
  for (const std::string &d : {pack, d0, d1, d2}) fs::create_directories(d);
  make_pack(pack, 1);
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts);
  for (size_t i = 0; i < rank.size(); ++i) rank[i] = static_cast<double>((i * 5) % 16) + 1;

  IqStripeSpec spec;
  std::string err;
  CHECK(arch::common::parse_expert_store_config("{\"dirs\":[\"" + d0 + "\",\"" + d1 + "\",\"" + d2 + "\"],\"xen_weights\":[4,2,1],\"io_threads\":4}", spec, err), "%s", err.c_str());
  std::printf("-- build\n");
  std::vector<std::string> log;
  const std::string id = IqExpertStore::build_stripe(pack, spec, &rank, true, [&](const std::string &l) { log.push_back(l); });
  CHECK(id.size() == 16 && !log.empty() && log.back().find("done") != std::string::npos, "build: id '%s', %zu log lines", id.c_str(), log.size());
  for (const std::string &d : {d0, d1, d2}) CHECK(stripe_files(d).size() == 2, "%s holds a stripe file and a manifest", d.c_str());
  const IqStripeManifest man = manifest_of(d0);
  CHECK(man.files.size() == 3 && man.dir.size() == static_cast<size_t>(kSlots * kExperts) && man.build_id == id, "manifest: %zu files", man.files.size());
  uint64_t held[3] = {0, 0, 0};
  for (size_t d = 0; d < 3; ++d) {
    held[d] = man.files[d].experts;
    CHECK(man.files[d].weight == (d == 0 ? 4 : d == 1 ? 2 : 1), "weight of file %zu", d);
  }
  CHECK(held[0] + held[1] + held[2] == 16 && held[0] >= held[1] && held[1] >= held[2] && held[0] > held[2], "16 experts over weights 4:2:1 = %llu / %llu / %llu",
        static_cast<unsigned long long>(held[0]), static_cast<unsigned long long>(held[1]), static_cast<unsigned long long>(held[2]));

  std::printf("-- baseline\n");
  // the baseline: the GGUF in place, a hot set (3 experts of the best rank in slot terms) and the direct cache
  const int64_t hot_budget = static_cast<int64_t>(kernels::iq_tp_layout(kHidden, kInter, kCards, IqType::q4_k, IqType::q6_k).stride) * 5;
  set_cache(64);
  IqExpertStore base(config());
  base.load(options(pack, hot_budget, &rank));
  CHECK(!base.striped() && base.dir_stats().size() == 1, "the baseline reads the GGUF in place");
  int hot_n = 0;
  for (int m = 0; m < kSlots; ++m) hot_n += base.hot_count(m);
  CHECK(hot_n > 0 && hot_n < kSlots * kExperts, "a mixed hot / cold set (%d hot)", hot_n);

  // the GGUF is not needed once the stripes exist: move it away (the baseline holds it open and mapped)
  fs::rename(pack + "/shard.bin", pack + "/shard.bin.gone");

  IqStoreOptions so = options(pack, hot_budget, &rank);
  so.stripe = spec;
  so.stripe.build = IqStripeSpec::Build::never;
  std::printf("-- a\n");
  {  // a
    IqExpertStore st(config());
    st.load(so);
    CHECK(st.striped() && st.dir_stats().size() == 3, "striped: %zu drives", st.dir_stats().size());
    bool same_hot = true, same_blob = true, same_cold = true, same_gather = true;
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e) {
        same_hot = same_hot && st.hot(m, e) == base.hot(m, e);
        const size_t z = st.layout(m).stride;
        for (int c = 0; c < kCards; ++c) {
          same_cold = same_cold && same_view(st, m, c, st.cold_view(m, e, c), base.cold_view(m, e, c));
          if (st.hot(m, e) && base.hot(m, e)) same_blob = same_blob && std::memcmp(st.card_blob(m, e, c), base.card_blob(m, e, c), z) == 0;
        }
        std::vector<std::vector<uint8_t>> got(kCards, std::vector<uint8_t>(z, 0xAA)), want(kCards, std::vector<uint8_t>(z, 0x55)), viag(kCards, std::vector<uint8_t>(z, 0x33));
        uint8_t *dst[kCards];
        for (int c = 0; c < kCards; ++c) dst[c] = got[c].data(), st.gather(m, e, c, viag[c].data()), base.gather(m, e, c, want[c].data());
        same_gather = same_gather && viag == want && st.gather_cards(m, e, dst) && got == want;
      }
    CHECK(same_hot && same_blob && same_cold && same_gather, "views equal the GGUF store's: hot set %d, hot blobs %d, cold views %d, gather %d", same_hot, same_blob, same_cold, same_gather);
    std::vector<IqPin> pins;
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e)
        for (int c = 0; c < kCards; ++c) pins.push_back(st.pin(IqExpertStore::handle(m, e), c));
    int bad = 0;
    for (size_t i = 0; i < pins.size(); ++i) {
      const int m = static_cast<int>(i) / (kExperts * kCards), e = static_cast<int>(i) / kCards % kExperts, c = static_cast<int>(i) % kCards;
      if (!wait_ready(pins[i]) || !same_view(st, m, c, pins[i].view, base.cold_view(m, e, c))) ++bad;
    }
    CHECK(bad == 0, "%d of %zu pinned views differ from the GGUF store's bytes", bad, pins.size());
    for (const IqPin &p : pins)
      if (p.slot >= 0) st.unpin(p.slot);
    const auto ds = st.dir_stats();
    uint64_t reads = 0;
    for (const IqDirStats &d : ds) reads += d.reads;
    CHECK(reads >= 16 && ds[0].placed_bytes > ds[2].placed_bytes && ds[1].path == d1, "drive counters: %llu reads, drive 1 is %s", static_cast<unsigned long long>(reads), ds[1].path.c_str());
  }
  std::printf("-- b order\n");
  {  // b: any order of dirs
    IqStoreOptions r = so;
    r.stripe.dirs = {d2, d0, d1};
    r.stripe.weights = {1, 4, 2};
    IqExpertStore st(config());
    st.load(r);
    bool ok = st.striped();
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e) ok = ok && same_view(st, m, 0, st.cold_view(m, e, 1), base.cold_view(m, e, 1));
    CHECK(ok, "the dirs in another order give the same experts");
    const auto ds = st.dir_stats();
    CHECK(ds.size() == 3 && ds[0].path == d0 && ds[2].path == d2, "the drives are in the manifest's order: %s %s %s", ds[0].path.c_str(), ds[1].path.c_str(), ds[2].path.c_str());
  }
  std::printf("-- b missing\n");
  {  // b: a missing stripe file; never refuses, with the name
    const std::string f1 = d1 + "/" + man.files[1].name;
    fs::rename(f1, f1 + ".away");
    IqExpertStore st(config());
    bool threw = false;
    try {
      st.load(so);
    } catch (const std::exception &e) {
      threw = std::string(e.what()).find(man.files[1].name) != std::string::npos;
    }
    CHECK(threw, "a missing stripe file is refused by name with build never");
    fs::rename(f1 + ".away", f1);
  }
  fs::rename(pack + "/shard.bin.gone", pack + "/shard.bin");
  std::printf("-- c\n");
  {  // c: every expert cold, each read once: the drives' counters
    IqStoreOptions o = so;
    o.hot_bytes_per_card = 0;
    set_cache(64);
    IqExpertStore st(config());
    st.load(o);
    std::vector<IqPin> pins;
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e) pins.push_back(st.pin(IqExpertStore::handle(m, e), 0));
    for (const IqPin &p : pins) CHECK(wait_ready(p), "a read ended");
    const auto ds = st.dir_stats();
    const auto dstat = st.direct_stats();
    uint64_t reads = 0, bytes = 0;
    for (size_t d = 0; d < ds.size(); ++d) {
      reads += ds[d].reads, bytes += ds[d].read_bytes;
      CHECK(ds[d].reads == man.files[d].experts && ds[d].read_bytes == ds[d].placed_bytes, "drive %zu: %llu reads of %llu experts, %llu bytes of its file's %llu", d,
            static_cast<unsigned long long>(ds[d].reads), static_cast<unsigned long long>(man.files[d].experts), static_cast<unsigned long long>(ds[d].read_bytes),
            static_cast<unsigned long long>(ds[d].placed_bytes));
      uint64_t in_buckets = 0;
      for (const uint64_t b : ds[d].buckets) in_buckets += b;
      CHECK(in_buckets == ds[d].reads && ds[d].read_s > 0 && ds[d].inflight == 0 && ds[d].queued == 0, "drive %zu: histogram %llu = reads, idle", d, static_cast<unsigned long long>(in_buckets));
    }
    CHECK(reads == 16 && dstat.reads == 16 && (bytes == dstat.read_bytes || dstat.buffered > 0), "the sum of the drives: %llu reads, %llu B (the direct cache counts %llu, %llu buffered)", static_cast<unsigned long long>(reads),
          static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(dstat.read_bytes), static_cast<unsigned long long>(dstat.buffered));
    for (const IqPin &p : pins) st.unpin(p.slot);
  }
  std::printf("-- d\n");
  {  // d: one queue for each drive
    IqStoreOptions o = so;
    o.hot_bytes_per_card = 0;
    o.stripe.io_threads = 3;  // 4:2:1 -> 2, 1, 1 readers
    std::atomic<bool> hold{true};
    std::atomic<int> entered0{0};
    o.read_hook = [&](int dir) {
      if (dir != 0) return;
      ++entered0;
      while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    set_cache(64);
    IqExpertStore st(config());
    st.load(o);
    const auto ds0 = st.dir_stats();
    CHECK(ds0[0].readers == 2 && ds0[1].readers == 1 && ds0[2].readers == 1, "readers: %d %d %d", ds0[0].readers, ds0[1].readers, ds0[2].readers);
    std::vector<IqPin> on0, other;
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e) (man.dir[static_cast<size_t>(m * kExperts + e)] == 0 ? on0 : other).push_back(st.pin(IqExpertStore::handle(m, e), 0));
    CHECK(on0.size() >= 4 && !other.empty(), "drive 0 holds %zu of the 16 experts", on0.size());
    bool others_done = true;
    for (const IqPin &p : other) others_done = others_done && wait_ready(p);
    CHECK(others_done, "the experts of drives 1 and 2 are read while drive 0's reads are held");
    for (int i = 0; i < 2000 && entered0.load() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    bool none_ready = true;
    for (const IqPin &p : on0) none_ready = none_ready && p.ready->load() == 0;
    const auto ds = st.dir_stats();
    CHECK(none_ready && ds[0].inflight == 2 && ds[0].queued == on0.size() - 2 && ds[1].inflight == 0 && ds[2].inflight == 0,
          "drive 0: none ready, %d in flight (its 2 readers), %llu queued (of %zu); the others idle (%d, %d)", ds[0].inflight, static_cast<unsigned long long>(ds[0].queued), on0.size(),
          ds[1].inflight, ds[2].inflight);
    CHECK(ds[1].reads + ds[2].reads == other.size(), "drives 1 and 2 read their %zu experts", other.size());
    hold = false;
    bool all = true;
    for (const IqPin &p : on0) all = all && wait_ready(p);
    CHECK(all, "all of drive 0's reads end when it is released");
    for (const IqPin &p : on0) st.unpin(p.slot);
    for (const IqPin &p : other) st.unpin(p.slot);
  }
  std::printf("-- e\n");
  {  // e: the warm read and a pin of the same expert on stripes
    IqStoreOptions o = options(pack, 0, &rank);
    o.stripe = spec;
    o.stripe.build = IqStripeSpec::Build::never;
    o.warm_gib = 1;
    set_cache(32);
    IqExpertStore st(config());
    st.load(o);
    std::vector<IqPin> pins;
    for (int e = 0; e < kExperts; ++e) pins.push_back(st.pin(IqExpertStore::handle(1, e), e % kCards));
    bool ok = true;
    for (int e = 0; e < kExperts; ++e) ok = ok && wait_ready(pins[static_cast<size_t>(e)]) && same_view(st, 1, e % kCards, pins[static_cast<size_t>(e)].view, base.cold_view(1, e, e % kCards));
    CHECK(ok && st.wait_warm(30, "test"), "pins during the warm read are served, the warm read ends");
    for (const IqPin &p : pins) st.unpin(p.slot);
    const auto s = st.direct_stats();
    CHECK(s.reads <= 16 && s.reads >= 8, "no expert is read twice (%llu reads of 16 experts)", static_cast<unsigned long long>(s.reads));
  }
  std::printf("-- stale\n");
  // b: the pack packed again (its XIQ.json names another mtime): the stripes are stale
  {
    const auto later = fs::last_write_time(pack + "/shard.bin") + std::chrono::seconds(7);
    fs::last_write_time(pack + "/shard.bin", later);
    struct stat st {};
    ::stat((pack + "/shard.bin").c_str(), &st);
    std::ifstream in(pack + "/native/XIQ.json");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const size_t at = text.find("\"mtime\":") + 8;
    const size_t end = text.find('}', at);
    text.replace(at, end - at, std::to_string(static_cast<long long>(st.st_mtime)));
    std::ofstream(pack + "/native/XIQ.json") << text;
    IqExpertStore never(config());
    bool refused = false;
    try {
      never.load(so);
    } catch (const std::exception &e) {
      refused = std::string(e.what()).find("other GGUF files") != std::string::npos;
    }
    CHECK(refused, "stripes of a pack that was packed again are refused with build never");
    IqStoreOptions a = so;
    a.stripe.build = IqStripeSpec::Build::automatic;
    set_cache(64);
    IqExpertStore built(config());
    built.load(a);
    CHECK(built.striped() && manifest_of(d0).build_id != id, "build auto: new stripes (%s, the old were %s)", manifest_of(d0).build_id.c_str(), id.c_str());
  }
  std::printf("-- nofit\n");
  // b: a build that does not fit leaves nothing behind
  {
    const std::string e0 = root + "/e0", e1 = root + "/e1";
    fs::create_directories(e0), fs::create_directories(e1);
    IqStripeSpec tiny;
    CHECK(arch::common::parse_expert_store_config("{\"dirs\":[\"" + e0 + "\",\"" + e1 + "\"],\"xen_max_gib\":[0.0001,0.0001]}", tiny, err), "%s", err.c_str());
    bool threw = false;
    try {
      IqExpertStore::build_stripe(pack, tiny, nullptr, false, nullptr);
    } catch (const std::exception &e) {
      threw = std::string(e.what()).find("need") != std::string::npos;
    }
    CHECK(threw && stripe_files(e0).empty() && stripe_files(e1).empty(), "a build that does not fit is refused and leaves no file");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  setenv("XEN_DIRECT_LRU", "1", 1);  // the direct cache on whatever its size
  std::printf("== config\n");
  test_config();
  std::printf("== plan\n");
  test_plan();
  std::printf("== pool lane\n");
  test_pool_lane();
  std::printf("== stripes\n");
  std::string base = "/tmp";
  if (const char *e = std::getenv("XEN_TEST_DIR"); e != nullptr && e[0] != '\0') base = e;
  else if (::access("/srv/data", W_OK) == 0) base = "/srv/data";
  const std::string root = base + "/xen-iq-stripe-test-" + std::to_string(::getpid());
  fs::remove_all(root);
  fs::create_directories(root);
  try {
    test_stripes(root);
  } catch (const std::exception &e) {
    ++g_failures;
    std::printf("[FAIL] exception: %s\n", e.what());
  }
  fs::remove_all(root);
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
