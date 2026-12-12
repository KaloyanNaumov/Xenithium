// Host-only gate for the CPU primary tier's store (include/xenithium/model/kv_spill.hpp, KvSpill::open_ram): vLLM's native CPU
// offloading, a pool of pinned host memory (here malloc'd: the pinning is the model's, the bookkeeping is the store's).
//   1. a record written through Out in pieces that cross slot boundaries comes back byte-identical through In, by its key, and
//      the catalog (has / meta / keys) and the payload accounting (stats().ram_bytes) agree with what was written;
//   2. the pool is the capacity: a save that finds no free slot evicts the oldest-written record (never the newest, never the
//      record's own companion), a KV image and its snapshot go together, an evicted key is a miss (the engine's cold path);
//   3. LRU is by write order and a record being read is not a victim; a record that cannot fit at all fails and leaves the pool
//      as it was (its slots back);
//   4. the occupancy numbers vLLM publishes: resident / write-pinned / read-pinned slots, evictions split by whether a reload
//      ever asked for the record, the allocation sizes, the ages;
//   5. erase gives the slots back; a companion that is gone refuses the commit; close() resets the store;
//   6. the file-system tier behind the pool: the record the pool would drop is written to a file first and reloads from there
//      byte-identical, the catalog keeps its key, ram_bytes falls, the directory's bytes and the demotion counters rise, the cap
//      applies to the files only; a pool with no directory writes nothing to disk.
// No GPU, no checkpoint, no network: a directory under the temp folder, created and removed by the gate itself.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "xenithium/model/kv_spill.hpp"

namespace fs = std::filesystem;
namespace sp = xenithium::model;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr size_t kSlot = 4096;  // the host gate's slot: small, so a few KiB cross several slots

std::vector<uint8_t> payload(uint64_t seed, size_t bytes) {
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> v(bytes);
  for (size_t i = 0; i < bytes; ++i) v[i] = static_cast<uint8_t>(rng());
  return v;
}

// A pool of `slots` slots in two regions (the model hands the store several 1 GiB blocks).
struct Arena {
  std::vector<void *> blocks;
  std::vector<sp::KvSpill::RamRegion> regions;
  explicit Arena(size_t slots) {
    const size_t a = slots / 2, b = slots - a;
    for (const size_t n : {a, b}) {
      void *p = std::aligned_alloc(4096, n * kSlot);
      std::memset(p, 0xEE, n * kSlot);  // what a reused slot must not leak into a record
      blocks.push_back(p);
      regions.push_back({p, n * kSlot});
    }
  }
  ~Arena() {
    for (void *p : blocks) std::free(p);
  }
};

// Saves `bytes` of seed's payload as one record; the writes are cut into pieces of `piece` bytes (crossing slot edges).
bool save(sp::KvSpill &s, uint64_t seed, size_t bytes, uint64_t *key, uint64_t companion = 0, sp::KvSpill::Kind kind = sp::KvSpill::kSlotKv, size_t piece = 1500,
          int64_t pos = 1000) {
  sp::KvSpill::Meta m;
  m.key = s.next_key();
  m.kind = kind;
  m.pos = pos;
  m.aux[0] = static_cast<int64_t>(seed);
  m.companion = companion;
  sp::KvSpill::Out out;
  std::string e;
  if (!out.open(s, m, &e)) return false;
  if (!out.reserve(bytes)) {  // the model knows an image's size before it copies it off the cards
    out.close();
    return false;
  }
  const auto v = payload(seed, bytes);
  for (size_t off = 0; off < bytes; off += piece)
    if (!out.write(v.data() + off, std::min(piece, bytes - off))) {
      out.close();
      return false;
    }
  if (!out.finish(&e)) return false;
  *key = m.key;
  return true;
}

// Reads a record back through In in pieces of `piece` bytes and compares it with seed's payload.
bool reload_ok(sp::KvSpill &s, uint64_t key, uint64_t seed, size_t bytes, bool *from_ram = nullptr, size_t piece = 1777) {
  sp::KvSpill::In in;
  sp::KvSpill::Meta m;
  std::string e;
  if (!in.open(s, key, &m, &e)) return false;
  if (from_ram) *from_ram = in.in_ram();
  std::vector<uint8_t> got(bytes);
  size_t off = 0;
  while (off < bytes) {
    const size_t n = in.read(got.data() + off, std::min(piece, bytes - off));
    if (n == 0) break;
    off += n;
  }
  const bool whole = off == bytes && m.bytes == bytes && m.pos == 1000 && m.aux[0] == static_cast<int64_t>(seed);
  if (!in.finish(&e)) return false;
  return whole && got == payload(seed, bytes);
}

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("kvcpu-" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  ::chmod(tmp.c_str(), 0700);

  // 1. write in pieces across slot edges, reload by key, bit-exact; the catalog and the accounting agree
  {
    Arena ar(16);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, "", 0, &e) && s.is_open() && s.ram() && !s.has_fs(), "open_ram over two regions, no directory: the CPU tier alone");
    auto c = s.cpu_stats();
    expect(c.on && c.num_chunks == 16 && c.chunk_bytes == kSlot && c.resident_chunks == 0, "16 slots, none resident");
    uint64_t k1 = 0, k2 = 0;
    expect(save(s, 11, 10000, &k1) && save(s, 22, 5000, &k2, 0, sp::KvSpill::kSnapshot, 999), "two records saved (10000 B = 3 slots, 5000 B = 2 slots)");
    expect(k1 != 0 && k2 != 0 && k1 != k2 && s.has(k1) && s.has(k2), "keys are distinct and the catalog holds both");
    sp::KvSpill::Meta m;
    expect(s.meta(k1, &m) && m.bytes == 10000 && m.kind == sp::KvSpill::kSlotKv && m.pos == 1000, "meta without a read: bytes, kind, position");
    expect(s.stats().ram_bytes == 15000 && s.stats().bytes == 0, "ram_bytes is the payload held (15000); the directory holds nothing");
    c = s.cpu_stats();
    expect(c.resident_chunks == 5 && c.write_pinned_chunks == 0 && c.read_pinned_chunks == 0, "5 slots resident, none pinned once the writes are done");
    bool ram = false;
    expect(reload_ok(s, k1, 11, 10000, &ram) && ram, "record 1 reloads byte-identical from the pool");
    expect(reload_ok(s, k2, 22, 5000), "record 2 reloads byte-identical");
    expect(reload_ok(s, k1, 11, 10000), "a record reloads again (a reload does not consume it)");
    expect(s.keys().size() == 2, "keys(): both records");
    uint64_t kz = 0;
    sp::KvSpill::Meta z;
    z.key = s.next_key();
    z.kind = sp::KvSpill::kSnapshot;
    z.pos = 1000;
    sp::KvSpill::Out out;
    expect(out.open(s, z, &e) && out.finish(&e), "an empty record commits");
    kz = z.key;
    sp::KvSpill::In in;
    expect(in.open(s, kz, &m, &e) && m.bytes == 0 && in.read(&e, 1) == 0 && in.finish(&e), "and reads back empty");
    s.close();
    expect(!s.is_open() && !s.ram(), "close(): the store is closed, the arena is the caller's again");
  }

  // 2. the pool is the capacity: oldest-written first, a pair together, the companion of the writer is kept
  {
    Arena ar(8);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, "", 0, &e), "an 8-slot pool");
    uint64_t a = 0, b = 0, c = 0, d = 0;
    expect(save(s, 1, 2 * kSlot, &a) && save(s, 2, 2 * kSlot, &b) && save(s, 3, 2 * kSlot, &c), "three 2-slot records: 6 of 8 slots");
    expect(s.cpu_stats().resident_chunks == 6, "6 resident");
    expect(save(s, 4, 3 * kSlot, &d), "a 3-slot record needs room: it is saved");
    expect(!s.has(a) && s.has(b) && s.has(c) && s.has(d), "the oldest-written record (a) was evicted, the others stay");
    expect(!reload_ok(s, a, 1, 2 * kSlot), "an evicted key is a miss: the cold path");
    expect(reload_ok(s, b, 2, 2 * kSlot) && reload_ok(s, c, 3, 2 * kSlot) && reload_ok(s, d, 4, 3 * kSlot), "the survivors reload byte-identical");
    auto st = s.cpu_stats();
    expect(st.resident_chunks == 7 && st.evicted_unused_chunks == 2 && st.evicted_used_chunks == 0, "7 resident; 2 slots evicted, none of them ever reloaded");
    expect(s.stats().ram_evictions == 1 && s.stats().ram_bytes == 2 * kSlot + 2 * kSlot + 3 * kSlot, "one record evicted; ram_bytes follows");

    // a pair goes together: image (companion = snapshot) and snapshot
    uint64_t snap = 0, img = 0;
    expect(save(s, 5, kSlot, &snap, 0, sp::KvSpill::kSnapshot), "a one-slot snapshot (it takes the last free slot)");
    expect(s.has(b), "b is still there");
    expect(save(s, 6, 2 * kSlot, &img, snap), "its 2-slot image, companion = the snapshot: b (the oldest) goes for room");
    expect(!s.has(b) && s.has(snap), "b went, the snapshot is kept");
    // pool now: c(2) d(3) snap(1) img(2) = 8, full. A 2-slot save evicts the oldest (c)
    uint64_t f = 0;
    expect(save(s, 7, 2 * kSlot, &f), "another 2-slot record");
    expect(!s.has(c) && s.has(d) && s.has(snap) && s.has(img), "c (oldest) went; the pair is intact");
    // next: oldest is d (3 slots): the pair survives; d goes
    expect(save(s, 8, 3 * kSlot, &f), "a 3-slot record");
    expect(!s.has(d), "d went");
    // now the oldest is snap: evicting it takes its image with it
    uint64_t g = 0;
    expect(save(s, 9, 2 * kSlot, &g), "a 2-slot record forces the pair out");
    expect(!s.has(snap) && !s.has(img), "the snapshot and the image that depends on it left together");
    // a writer's own companion is never its victim: companion is the oldest record, the pool is full of newer ones
    Arena ar2(4);
    sp::KvSpill t;
    expect(t.open_ram(ar2.regions, kSlot, "", 0, &e), "a 4-slot pool");
    uint64_t s1 = 0, o1 = 0, o2 = 0, im = 0;
    expect(save(t, 1, kSlot, &s1, 0, sp::KvSpill::kSnapshot) && save(t, 2, kSlot, &o1) && save(t, 3, kSlot, &o2), "the snapshot first, then two others");
    expect(save(t, 4, 2 * kSlot, &im, s1), "an image needs 2 slots with 1 free: the others go, not its snapshot");
    expect(t.has(s1) && t.has(im) && !t.has(o1), "the companion (the oldest record) is kept; o1 evicted instead");
    expect(!save(t, 5, 4 * kSlot, &o2, s1), "an image that needs the whole pool cannot evict its companion: it fails, up front");
    expect(t.has(s1) && t.has(im) && t.has(o2) && t.cpu_stats().resident_chunks == 4, "and nothing was evicted for it: the pool is as it was");
    expect(t.cpu_stats().write_pinned_chunks == 0, "the failed write's slots are not left pinned");
  }

  // 3. a record being read is not a victim; a record that cannot fit fails clean
  {
    Arena ar(4);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, "", 0, &e), "a 4-slot pool");
    uint64_t a = 0, b = 0, x = 0;
    expect(save(s, 1, 2 * kSlot, &a) && save(s, 2, 2 * kSlot, &b), "two 2-slot records fill it");
    sp::KvSpill::In in;
    sp::KvSpill::Meta m;
    expect(in.open(s, a, &m, &e), "a is opened for a reload (pinned)");
    auto c = s.cpu_stats();
    expect(c.read_pinned_chunks == 2 && c.write_pinned_chunks == 0, "2 slots read-pinned");
    expect(save(s, 3, 2 * kSlot, &x), "a save needs room: a is pinned, so b is the victim although a is older");
    expect(s.has(a) && !s.has(b) && s.has(x), "a survives while it is read");
    std::vector<uint8_t> got(2 * kSlot);
    expect(in.read(got.data(), got.size()) == got.size() && in.finish(&e) && got == payload(1, 2 * kSlot), "the pinned reload completes byte-identical");
    expect(s.cpu_stats().read_pinned_chunks == 0, "unpinned after finish");
    // everything is pinned: nothing can be evicted
    sp::KvSpill::In i1, i2;
    expect(i1.open(s, a, &m, &e) && i2.open(s, x, &m, &e), "both records opened");
    uint64_t y = 0;
    expect(!save(s, 4, kSlot, &y), "no victim: the save fails (cold path), it does not block or evict a record being read");
    expect(s.has(a) && s.has(x) && s.cpu_stats().write_pinned_chunks == 0, "the pool is as it was");
    i1.close();
    i2.close();
    expect(!save(s, 5, 5 * kSlot, &y), "a record bigger than the pool cannot be kept");
    expect(s.has(a) && s.has(x) && s.cpu_stats().resident_chunks == 4, "and it evicted nothing: a record bigger than the pool does not wear the pool away");
    // no slot leaked: the whole pool is usable again
    uint64_t w = 0;
    expect(save(s, 6, 4 * kSlot, &w) && reload_ok(s, w, 6, 4 * kSlot), "after the failures the whole pool takes a 4-slot record");
    expect(s.cpu_stats().resident_chunks == 4, "4 resident, none leaked");
  }

  // 4. vLLM's gauges and counters: ever_used, write pins, allocation sizes, ages
  {
    Arena ar(6);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, "", 0, &e), "a 6-slot pool");
    uint64_t a = 0, b = 0, c = 0;
    expect(save(s, 1, 2 * kSlot, &a) && save(s, 2, 2 * kSlot, &b) && save(s, 3, 2 * kSlot, &c), "three records fill it");
    expect(reload_ok(s, a, 1, 2 * kSlot), "a is reloaded once (a demand)");
    uint64_t d = 0;
    sp::KvSpill::Meta m;
    m.key = s.next_key();
    m.pos = 1000;
    sp::KvSpill::Out out;
    expect(out.open(s, m, &e), "a write is opened");
    std::vector<uint8_t> v(kSlot + 1, 7);
    expect(out.write(v.data(), v.size()), "it takes 2 slots (evicting a: the oldest, and reloaded before)");
    auto st = s.cpu_stats();
    expect(st.write_pinned_chunks == 2 && st.evicted_used_chunks == 2 && st.evicted_unused_chunks == 0, "2 slots write-pinned while it is open; a's 2 slots were evicted as 'ever used'");
    expect(out.finish(&e), "committed");
    d = m.key;
    st = s.cpu_stats();
    expect(st.write_pinned_chunks == 0 && st.lifetime_eviction.count == 1 && st.idle_before_evict.count == 1 && st.time_to_first_demand.count == 1, "the age histograms hold one observation each");
    expect(st.allocation_size.count == 4 && st.allocation_size.sum == 2 + 2 + 2 + 2, "allocation sizes: four stores of 2 slots");
    // b was never read: evicting it counts as unused
    uint64_t f = 0;
    expect(save(s, 8, 2 * kSlot, &f), "another save evicts b");
    st = s.cpu_stats();
    expect(!s.has(b) && st.evicted_unused_chunks == 2 && st.evicted_used_chunks == 2, "b's 2 slots counted as evicted unused");
    (void)d;
  }

  // 5. erase, a companion that is gone, close
  {
    Arena ar(6);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, "", 0, &e), "a 6-slot pool");
    uint64_t snap = 0, img = 0, other = 0;
    expect(save(s, 1, 2 * kSlot, &snap, 0, sp::KvSpill::kSnapshot), "a snapshot");
    expect(s.erase(snap) && !s.has(snap), "erase removes it");
    expect(s.cpu_stats().resident_chunks == 0 && s.stats().ram_bytes == 0, "its slots are back and ram_bytes is 0");
    expect(!s.erase(snap), "erasing it again is a miss, not an error");
    expect(!save(s, 2, kSlot, &img, snap), "an image whose snapshot is gone is not committed");
    expect(s.cpu_stats().resident_chunks == 0 && s.cpu_stats().write_pinned_chunks == 0, "and holds no slot");
    expect(save(s, 3, 3 * kSlot, &other), "the pool is whole");
    sp::KvSpill::In in;
    sp::KvSpill::Meta m;
    expect(in.open(s, other, &m, &e), "opened for a read");
    expect(!s.erase(other) && s.has(other), "a record being read is not erased out from under the reader");
    in.close();
    expect(s.erase(other), "after the read it is");
    expect(save(s, 4, 2 * kSlot, &other), "saved again");
    s.close();
    expect(!s.is_open() && s.cpu_stats().num_chunks == 0 && !s.cpu_stats().on, "close(): no catalog, no arena, no gauges");
    expect(s.open_ram(ar.regions, kSlot, "", 0, &e) && s.cpu_stats().resident_chunks == 0 && s.keys().empty(), "reopened over the same arena: empty");
    expect(!s.open_ram({}, kSlot, "", 0, &e) && e.find("fewer than two") != std::string::npos, "an arena below two slots is refused with its reason");
  }

  // 6. the file-system tier behind the pool: demotion
  {
    const std::string dir = (tmp / "fs").string();
    Arena ar(8);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, dir, 1ull << 30, &e) && s.ram() && s.has_fs(), "a pool with a directory behind it (" + e + ")");
    uint64_t a = 0, b = 0, c = 0, d = 0;
    expect(save(s, 1, 3 * kSlot, &a) && save(s, 2, 3 * kSlot, &b), "two 3-slot records");
    expect(s.stats().bytes == 0, "nothing is on disk while the pool has room");
    expect(save(s, 3, 3 * kSlot, &c), "a third needs room: a is written to a file first");
    expect(s.has(a) && s.has(b) && s.has(c), "a is still in the catalog under its key");
    expect(s.stats().demotions == 1 && s.stats().demote_bytes == 3 * kSlot && s.stats().bytes == 3 * kSlot, "one demotion; the directory holds a's 3 slots of payload");
    expect(s.stats().ram_bytes == 6 * kSlot && s.stats().ram_evictions == 0, "ram_bytes fell to b + c; a was demoted, not dropped");
    auto st = s.cpu_stats();
    expect(st.demoted_chunks == 3 && st.evicted_unused_chunks == 3 && st.resident_chunks == 6, "the pool counts a's slots as evicted and demoted; 6 resident");
    bool ram = true;
    expect(reload_ok(s, a, 1, 3 * kSlot, &ram) && !ram, "a reloads byte-identical from its file (not from the pool)");
    expect(reload_ok(s, b, 2, 3 * kSlot, &ram) && ram, "b reloads from the pool");
    // the files: one record file, no .tmp left
    size_t bins = 0, tmps = 0;
    for (const auto &de : fs::directory_iterator(dir)) {
      const std::string n = de.path().filename().string();
      if (n.find(".tmp.") != std::string::npos) ++tmps;
      else if (n.size() > 4 && n.compare(n.size() - 4, 4, ".bin") == 0) ++bins;
    }
    expect(bins == 1 && tmps == 0, "the directory holds one record file and no temp file");
    expect(s.erase(a) && s.stats().bytes == 0, "erasing the demoted record removes its file from the total");
    // a pair: the snapshot and its image are demoted together and reload from files
    uint64_t snap = 0, img = 0;
    expect(save(s, 4, kSlot, &snap, 0, sp::KvSpill::kSnapshot) && save(s, 5, 2 * kSlot, &img, snap), "a snapshot and its image (b is demoted for room)");
    expect(save(s, 6, 4 * kSlot, &d), "a 4-slot record: the oldest ones (c, snap, img ...) go to the directory");
    expect(s.has(c) && s.has(snap) && s.has(img) && s.has(d), "everything is still in the catalog");
    expect(reload_ok(s, c, 3, 3 * kSlot, &ram) && !ram, "c was demoted: reloads from its file");
    expect(reload_ok(s, snap, 4, kSlot) && reload_ok(s, img, 5, 2 * kSlot), "the pair reloads byte-identical");
    expect(reload_ok(s, d, 6, 4 * kSlot, &ram) && ram, "d is in the pool");
    // a 5-slot record pushes the snapshot and its image (together) and then d out to the directory
    uint64_t big = 0;
    expect(save(s, 7, 5 * kSlot, &big), "a 5-slot record");
    expect(reload_ok(s, snap, 4, kSlot, &ram) && !ram && reload_ok(s, img, 5, 2 * kSlot, &ram) && !ram, "the pair left the pool together and reloads from files");
    expect(reload_ok(s, d, 6, 4 * kSlot, &ram) && !ram && reload_ok(s, big, 7, 5 * kSlot, &ram) && ram, "d went to a file too; the new record is in the pool");
    s.close();
  }

  // 6b. the cap applies to the files only; a reload that pinned a record keeps it in the pool
  {
    const std::string dir = (tmp / "fs2").string();
    Arena ar(4);
    sp::KvSpill s;
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, dir, 2 * kSlot + 200, &e), "a 4-slot pool with a directory capped at a little over 2 slots");
    uint64_t k[5] = {};
    for (int i = 0; i < 5; ++i) expect(save(s, 10 + i, 2 * kSlot, &k[i]), "2-slot record " + std::to_string(i));
    // pool holds the newest two records (k3, k4); k0 k1 k2 were demoted in turn; the cap (2 slots + 200) keeps one file
    expect(s.stats().demotions == 3, "three records were demoted");
    expect(s.stats().bytes <= 2 * kSlot + 200 && s.stats().evictions >= 2, "the directory's cap evicted the older files");
    expect(s.has(k[4]) && s.has(k[3]) && !s.has(k[0]) && !s.has(k[1]), "the pool's records stand; the oldest demoted ones were dropped by the cap");
    expect(s.stats().ram_bytes == 4 * kSlot, "ram_bytes is the pool's alone");
    s.close();
  }

  // 7. the four combinations at the store: none, the pool alone (sections 1-5), the directory alone (T1b's store, untouched by the
  //    pool), both (section 6). The directory alone writes files, holds nothing in memory and shows no pool.
  {
    sp::KvSpill none;
    expect(!none.is_open() && !none.ram() && !none.cpu_stats().on, "none: a store never opened is closed, has no pool");
    const std::string dir = (tmp / "fsonly").string();
    sp::KvSpill s;
    std::string e;
    expect(s.open(dir, 1ull << 30, &e) && s.is_open() && !s.ram() && s.has_fs(), "the directory alone: the file store opens as before (" + e + ")");
    expect(!s.cpu_stats().on && s.cpu_stats().num_chunks == 0, "no pool, no gauges");
    uint64_t a = 0, b = 0;
    expect(save(s, 31, 10000, &a) && save(s, 32, 5000, &b), "records are written (the reserve of a file store is a no-op)");
    expect(s.stats().bytes == 15000 && s.stats().ram_bytes == 0 && s.stats().saves == 2, "the directory holds the 15000 payload bytes, memory none");
    bool ram = true;
    expect(reload_ok(s, a, 31, 10000, &ram) && !ram && reload_ok(s, b, 32, 5000), "they reload byte-identical from files");
    size_t bins = 0;
    for (const auto &de : fs::directory_iterator(dir)) {
      const std::string n = de.path().filename().string();
      if (n.size() > 4 && n.compare(n.size() - 4, 4, ".bin") == 0) ++bins;
    }
    expect(bins == 2, "two record files");
    s.close();
    sp::KvSpill again;  // a restart over the directory finds them (the T1b property)
    expect(again.open(dir, 1ull << 30, &e) && again.has(a) && again.has(b) && reload_ok(again, a, 31, 10000), "a restart over the directory finds the records");
  }

  std::error_code ec;
  fs::remove_all(tmp, ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
