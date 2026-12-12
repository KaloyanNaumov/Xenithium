// Host-only gate for the NVMe tier's I/O off the engine thread (include/xenithium/model/kv_spill.hpp: KvIoPool, KvStagePool,
// KvSpill::set_io / prefetch, KvSpillWriter over the writer pool). No GPU, no checkpoint: a directory under the temp folder.
//   1. kv_crc32_combine: the CRC of A||B from the CRCs of A and B equals the CRC of the whole, for every split of a buffer tried;
//      the staging pool hands out all of a request or none and never waits;
//   2. a demotion from the RAM pool is staged and written by the writer threads: the saving thread returns while the file write is
//      still blocked by an injected delay (it waits for nothing but its copy into staging), the record is readable from staging
//      while its file is not visible, and the file is the record's whole once the write completes (byte-identical on reload);
//   3. a reload of a record still in flight reads the staged copy, whole; a record dropped while in flight leaves no file;
//   4. backpressure: with the staging or the queue full a demotion is dropped, counted (backpressure_drops), the slots are freed,
//      and the saving thread does not wait; the NVMe-only writer refuses a record with no room (Stats::dropped) the same way;
//   5. read-ahead: several records are read in flight at once on the reader threads (their reads overlap), a reload that starts
//      while one is being read waits for that record only, reads the staged copy afterwards (its CRC was checked there), a
//      corrupted file is dropped and counted, a full read staging gives up the oldest unclaimed copy;
//   6. a crash mid-write (the process ends inside a chunk write, for a demotion and for an NVMe-only record) leaves no visible
//      record: the next open finds no `<kind>-<key>.bin`, and sweeps the `.tmp.` the dead write left;
//   7. the writer's chunk tasks run on several threads and the record's CRC is the combination of theirs: a multi-chunk record
//      written on 4 threads is byte-identical on reload, commits in begin() order (a KV image after its snapshot), and is not
//      visible while its commit is held;
//   8. several directories: records are striped by key, the reload finds them, the cap is the total, a file of a record in the
//      wrong directory is swept;
//   9. the four combinations (none, RAM, NVMe, RAM + NVMe) each store and reload a record with the I/O workers on.
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/model/kv_spill.hpp"

namespace fs = std::filesystem;
namespace sp = xenithium::model;
using Clock = std::chrono::steady_clock;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

constexpr size_t kSlot = 4096;   // the pool's slot
constexpr size_t kChunk = 3000;  // a staging chunk: not a multiple of the slot, so copies cross both edges

std::vector<uint8_t> payload(uint64_t seed, size_t bytes) {
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> v(bytes);
  for (size_t i = 0; i < bytes; ++i) v[i] = static_cast<uint8_t>(rng());
  return v;
}

struct Arena {
  void *p = nullptr;
  std::vector<sp::KvSpill::RamRegion> regions;
  explicit Arena(size_t slots) {
    p = std::aligned_alloc(4096, slots * kSlot);
    std::memset(p, 0xEE, slots * kSlot);
    regions.push_back({p, slots * kSlot});
  }
  ~Arena() { std::free(p); }
};

// A gate the I/O workers wait at until the test opens it (an injected stall in a chunk write or read).
struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool open = true;
  std::atomic<int> waiting{0};
  void close() {
    std::lock_guard<std::mutex> lk(mu);
    open = false;
  }
  void release() {
    {
      std::lock_guard<std::mutex> lk(mu);
      open = true;
    }
    cv.notify_all();
  }
  void pass() {
    std::unique_lock<std::mutex> lk(mu);
    if (open) return;
    ++waiting;
    cv.wait(lk, [&] { return open; });
    --waiting;
  }
  bool wait_for_waiters(int n, double ms = 5000) {
    const auto t0 = Clock::now();
    while (waiting.load() < n && ms_since(t0) < ms) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return waiting.load() >= n;
  }
};

bool save(sp::KvSpill &s, uint64_t seed, size_t bytes, uint64_t *key, uint64_t companion = 0, sp::KvSpill::Kind kind = sp::KvSpill::kSlotKv, size_t piece = 1500) {
  sp::KvSpill::Meta m;
  m.key = s.next_key();
  m.kind = kind;
  m.pos = 1000;
  m.aux[0] = static_cast<int64_t>(seed);
  m.companion = companion;
  sp::KvSpill::Out out;
  std::string e;
  if (!out.open(s, m, &e)) return false;
  if (!out.reserve(bytes)) {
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

struct Reload {
  bool ok = false;
  sp::KvSpill::In::Source src = sp::KvSpill::In::Source::kNone;
};
Reload reload(sp::KvSpill &s, uint64_t key, uint64_t seed, size_t bytes, size_t piece = 1777) {
  Reload r;
  sp::KvSpill::In in;
  sp::KvSpill::Meta m;
  std::string e;
  if (!in.open(s, key, &m, &e)) return r;
  r.src = in.source();
  std::vector<uint8_t> got(bytes);
  size_t off = 0;
  while (off < bytes) {
    const size_t n = in.read(got.data() + off, std::min(piece, bytes - off));
    if (n == 0) break;
    off += n;
  }
  const bool whole = off == bytes && m.bytes == bytes && m.aux[0] == static_cast<int64_t>(seed);
  if (!in.finish(&e)) return r;
  r.ok = whole && got == payload(seed, bytes);
  return r;
}

std::vector<std::string> list(const std::string &dir) {
  std::vector<std::string> v;
  for (const auto &de : fs::directory_iterator(dir)) v.push_back(de.path().filename().string());
  std::sort(v.begin(), v.end());
  return v;
}
bool has_final(const std::string &dir, uint64_t key) {
  for (const std::string &n : list(dir))
    if (n.find("-" + std::to_string(key) + ".bin") != std::string::npos && n.find(".tmp.") == std::string::npos) return true;
  return false;
}
bool has_tmp(const std::string &dir) {
  for (const std::string &n : list(dir))
    if (n.find(".tmp.") != std::string::npos) return true;
  return false;
}

std::string fresh_dir(const char *tag) {
  static int n = 0;
  const std::string d = (fs::temp_directory_path() / ("xen-nvme-async-" + std::string(tag) + "-" + std::to_string(::getpid()) + "-" + std::to_string(++n))).string();
  fs::remove_all(d);
  return d;
}

sp::KvIoConfig io_cfg(int nr, int nw, size_t wstage_chunks, size_t rstage_chunks, int depth) {
  sp::KvIoConfig c;
  c.n_read = nr;
  c.n_write = nw;
  c.chunk_bytes = kChunk;
  c.write_stage_bytes = wstage_chunks * kChunk;
  c.read_stage_bytes = rstage_chunks * kChunk;
  c.queue_depth = depth;
  return c;
}

// staging chunks the NVMe-only writer is given (malloc'd; the model's are pinned)
struct Chunks {
  std::vector<std::vector<unsigned char>> mem;
  std::vector<void *> ptrs;
  Chunks(size_t n, size_t bytes) {
    mem.assign(n, std::vector<unsigned char>(bytes));
    for (auto &m : mem) ptrs.push_back(m.data());
  }
};

}  // namespace

int main() {
  // ---- 1. crc combine, the staging pool ----
  {
    std::mt19937_64 rng(7);
    std::vector<uint8_t> v(100000);
    for (auto &b : v) b = static_cast<uint8_t>(rng());
    bool all = true;
    for (const size_t cut : {size_t{0}, size_t{1}, size_t{7}, size_t{8}, size_t{9}, size_t{4096}, size_t{4097}, size_t{50000}, size_t{99999}, size_t{100000}}) {
      const uint32_t a = sp::KvSpill::crc32(0, v.data(), cut), b = sp::KvSpill::crc32(0, v.data() + cut, v.size() - cut);
      all = all && sp::kv_crc32_combine(a, b, v.size() - cut) == sp::KvSpill::crc32(0, v.data(), v.size());
    }
    expect(all, "kv_crc32_combine(crc(A), crc(B), |B|) == crc(A||B) at ten cut points, empty halves included");
    uint32_t folded = 0;
    for (size_t off = 0; off < v.size(); off += 3000) {
      const size_t n = std::min<size_t>(3000, v.size() - off);
      folded = sp::kv_crc32_combine(folded, sp::KvSpill::crc32(0, v.data() + off, n), n);
    }
    expect(folded == sp::KvSpill::crc32(0, v.data(), v.size()), "folding 3000-byte pieces in order gives the whole's CRC");

    sp::KvStagePool pool;
    pool.configure(1000, 4);
    std::vector<unsigned char *> a, b;
    expect(pool.acquire(3, &a) && a.size() == 3 && pool.in_use() == 3, "staging: 3 of 4 chunks taken");
    expect(!pool.acquire(2, &b) && b.empty() && pool.in_use() == 3, "staging: a request that does not fit gets none (all or nothing) and does not wait");
    pool.release(a);
    expect(pool.in_use() == 0 && pool.acquire(4, &b) && b.size() == 4, "staging: chunks come back and are reused up to the bound");
    pool.release(b);
  }

  // ---- 2 + 3. a demotion is staged and written in the background; a reload of a record in flight ----
  {
    const std::string dir = fresh_dir("demote");
    Arena ar(8);  // 8 slots of 4 KiB
    sp::KvSpill s;
    Gate gate;
    s.io_probe = [&](bool write, uint64_t, uint64_t) {
      if (write) gate.pass();
    };
    s.set_io(io_cfg(2, 4, 64, 64, 8));
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, dir, 1ull << 30, &e) && s.async_demote(), "RAM pool + directory with 4 writer threads: demotion is asynchronous (" + e + ")");
    uint64_t a = 0, b = 0, c = 0;
    expect(save(s, 1, 3 * kSlot + 100, &a), "record a (3.02 slots: 4 slots) saved to the pool");
    expect(save(s, 2, 4 * kSlot, &b), "record b saved (the pool is full)");
    gate.close();  // every chunk write blocks from here on
    const auto t0 = Clock::now();
    const bool saved = save(s, 3, 3 * kSlot, &c);  // needs room: a is demoted
    const double ms = ms_since(t0);
    expect(saved, "record c saved: a was given up for its room");
    expect(gate.wait_for_waiters(1), "a's file write is under way and stalled by the injected delay");
    expect(ms < 1000.0, "the saving thread did not wait for the stalled file write (" + std::to_string(static_cast<int>(ms)) + " ms)");
    expect(s.has(a) && !has_final(dir, a), "a is in the catalog and no file of its name is visible yet");
    const auto g = s.io_gauges();
    expect(g.write_records == 1 && g.write_staged_bytes > 0, "the gauges show one write in flight holding staging");
    expect(s.stats().ram_bytes == 4 * kSlot + 3 * kSlot, "a's slots went back to the pool at once (ram_bytes counts b and c only)");
    // 3. a reload of the record still in flight reads the staged copy, whole
    const Reload r = reload(s, a, 1, 3 * kSlot + 100);
    expect(r.ok && r.src == sp::KvSpill::In::Source::kStaged, "a reload of the record in flight reads its staged copy, byte-identical");
    expect(!has_final(dir, a), "...and the file is still not visible");
    expect(s.ready(a) == sp::KvSpill::Ready::kReady, "the record in flight is ready (readable now)");
    gate.release();
    s.drain();
    expect(has_final(dir, a) && !has_tmp(dir), "after the write completes the file is visible and no temp name is left");
    const Reload r2 = reload(s, a, 1, 3 * kSlot + 100);
    expect(r2.ok && r2.src == sp::KvSpill::In::Source::kFile, "the record then reloads from its file, byte-identical");
    expect(s.stats().demotions == 1 && s.stats().demote_bytes == 3 * kSlot + 100 && s.stats().bytes == 3 * kSlot + 100, "one demotion counted, the file's bytes in the total");
    expect(s.io_gauges().write_records == 0, "nothing in flight afterwards");
    // dropped while in flight: no file
    gate.close();
    uint64_t d = 0;
    expect(save(s, 4, 4 * kSlot, &d), "record d saved (b is demoted)");
    expect(gate.wait_for_waiters(1), "b's write is stalled");
    expect(s.erase(b), "b is erased while its write is in flight");
    gate.release();
    s.drain();
    expect(!s.has(b) && !has_final(dir, b) && !has_tmp(dir), "an abandoned demotion leaves no file and no temp name");
    s.close();
    fs::remove_all(dir);
  }

  // ---- 2b. the engine never waits on a slow write, a concurrent read goes on ----
  {
    const std::string dir = fresh_dir("slow");
    Arena ar(6);
    sp::KvSpill s;
    s.io_probe = [&](bool write, uint64_t, uint64_t) {
      if (write) std::this_thread::sleep_for(std::chrono::milliseconds(150));  // every chunk write takes 150 ms
    };
    s.set_io(io_cfg(2, 2, 64, 64, 8));
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, dir, 1ull << 30, &e), "a 6-slot pool, 2 writer threads, 150 ms per chunk write");
    uint64_t k[4] = {0, 0, 0, 0};
    const auto t0 = Clock::now();
    for (int i = 0; i < 4; ++i) expect(save(s, 10 + static_cast<uint64_t>(i), 3 * kSlot, &k[i]), "save " + std::to_string(i) + " (each past the first demotes the oldest)");
    const double ms = ms_since(t0);
    // two records of 12288 bytes = 5 chunks each demoted: ~5 chunk writes of 150 ms over 2 threads per record, ~375 ms each if awaited
    expect(ms < 400.0, "four saves with two demotions of five 150 ms chunks each took " + std::to_string(static_cast<int>(ms)) + " ms on the saving thread (the writes alone are ~750 ms of thread time)");
    // a concurrent read: the newest record is in the pool and reloads while the demotions are still writing
    const auto t1 = Clock::now();
    const Reload rr = reload(s, k[3], 13, 3 * kSlot);
    expect(rr.ok && rr.src == sp::KvSpill::In::Source::kArena && ms_since(t1) < 100.0, "a pool record reloads at once while the writers are busy");
    s.drain();
    const Reload r0 = reload(s, k[0], 10, 3 * kSlot), r1 = reload(s, k[1], 11, 3 * kSlot);
    expect(r0.ok && r0.src == sp::KvSpill::In::Source::kFile && r1.ok && r1.src == sp::KvSpill::In::Source::kFile, "the demoted records reload from their files, byte-identical");
    s.close();
    fs::remove_all(dir);
  }

  // ---- 4. backpressure ----
  {
    const std::string dir = fresh_dir("bp");
    Arena ar(6);
    sp::KvSpill s;
    Gate gate;
    s.io_probe = [&](bool write, uint64_t, uint64_t) {
      if (write) gate.pass();
    };
    s.set_io(io_cfg(1, 1, /*stage chunks=*/5, 8, /*depth=*/8));  // 15000 bytes of staging: one 12288-byte record fits, two do not
    std::string e;
    expect(s.open_ram(ar.regions, kSlot, dir, 1ull << 30, &e), "a 6-slot pool, staging for one demotion at a time");
    gate.close();
    uint64_t a = 0, b = 0, c = 0, d = 0;
    expect(save(s, 21, 3 * kSlot, &a) && save(s, 22, 3 * kSlot, &b), "two records fill the pool");
    const auto t0 = Clock::now();
    expect(save(s, 23, 3 * kSlot, &c), "a third: the oldest (a) is staged for its write");
    expect(gate.wait_for_waiters(1), "a's write is stalled");
    expect(save(s, 24, 3 * kSlot, &d), "a fourth save still succeeds: b finds no staging room and is dropped");
    const double ms = ms_since(t0);
    expect(ms < 1000.0, "neither save waited for the stalled writer (" + std::to_string(static_cast<int>(ms)) + " ms)");
    expect(s.stats().backpressure_drops == 1, "one demotion dropped for want of staging, counted");
    expect(!s.has(b) && s.has(a) && s.has(c) && s.has(d), "b is gone (the cold path); a (in flight), c and d stand");
    expect(s.stats().ram_bytes == 6 * kSlot, "the pool holds c and d only: the dropped record's slots are back");
    gate.release();
    s.drain();
    expect(has_final(dir, a) && !has_final(dir, b), "a's file landed, b never had one");
    s.close();
    fs::remove_all(dir);

    // the queue depth bounds records in flight the same way
    const std::string dir2 = fresh_dir("bp2");
    Arena ar2(8);
    sp::KvSpill q;
    Gate g2;
    q.io_probe = [&](bool write, uint64_t, uint64_t) {
      if (write) g2.pass();
    };
    q.set_io(io_cfg(1, 1, 64, 8, /*depth=*/1));
    expect(q.open_ram(ar2.regions, kSlot, dir2, 1ull << 30, &e), "queue depth 1");
    g2.close();
    uint64_t r[5] = {};
    expect(save(q, 31, 2 * kSlot, &r[0]) && save(q, 32, 2 * kSlot, &r[1]) && save(q, 33, 2 * kSlot, &r[2]) && save(q, 34, 2 * kSlot, &r[3]), "the pool (8 slots) fills with four records");
    expect(save(q, 35, 2 * kSlot, &r[4]), "the fifth demotes the first");
    expect(g2.wait_for_waiters(1), "its write is stalled");
    expect(save(q, 36, 2 * kSlot, &r[4]) && save(q, 37, 2 * kSlot, &r[4]), "two more saves: each needs a demotion and finds the queue full");
    expect(q.stats().backpressure_drops == 2, "the queue depth dropped two demotions, counted");
    g2.release();
    q.drain();
    q.close();
    fs::remove_all(dir2);

    // the NVMe-only writer: a record the staging has no room for is refused at its door and counted
    const std::string dir3 = fresh_dir("bp3");
    sp::KvSpill st;
    sp::KvSpillWriter w;
    Chunks ch(4, 1024);
    expect(st.open(dir3, 1ull << 30, &e) && w.start(st, ch.ptrs, 1024), "an NVMe-only store with a writer of 4 x 1 KiB chunks");
    sp::KvSpill::Meta m;
    m.key = st.next_key();
    m.kind = sp::KvSpill::kSlotKv;
    expect(!w.begin(m, 5) && w.stats().dropped == 1 && w.pending_records() == 0, "a record that needs 5 chunks of 4 is refused, counted, nothing begun");
    expect(w.begin(m, 4), "a record that needs 4 is taken");
    w.abort();
    w.drain();
    w.stop();
    st.close();
    fs::remove_all(dir3);
  }

  // ---- 5. read-ahead ----
  {
    const std::string dir = fresh_dir("pre");
    sp::KvSpill s;
    std::atomic<int> cur{0}, peak{0};
    Gate gate;
    s.io_probe = [&](bool write, uint64_t, uint64_t) {
      if (write) return;
      const int n = ++cur;
      int p = peak.load();
      while (n > p && !peak.compare_exchange_weak(p, n)) {
      }
      gate.pass();
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      --cur;
    };
    s.set_io(io_cfg(4, 2, 64, 6, 8));  // read staging: 6 chunks of 3000 bytes
    std::string e;
    expect(s.open(dir, 1ull << 30, &e), "an NVMe-only store with 4 reader threads");
    uint64_t k[3] = {};
    for (int i = 0; i < 3; ++i) expect(save(s, 40 + static_cast<uint64_t>(i), 5000, &k[i]), "record " + std::to_string(i) + " written (5000 bytes = 2 chunks)");
    expect(s.ready(k[0]) == sp::KvSpill::Ready::kReady, "a file record not read ahead is ready (the reload reads it itself)");
    gate.close();
    expect(s.prefetch(k[0]) && s.prefetch(k[1]), "two read-aheads start");
    expect(!s.prefetch(k[0]), "starting one again is a no-op");
    expect(gate.wait_for_waiters(2), "reads of both records are in flight at once");
    expect(s.ready(k[0]) == sp::KvSpill::Ready::kLoading && s.io_gauges().read_records == 2, "both read as loading; the gauge shows two");
    // a reload that starts while its record is being read waits for that record, and for it only
    std::atomic<bool> done{false};
    Reload rl;
    const auto t0 = Clock::now();
    std::thread t([&] {
      rl = reload(s, k[0], 40, 5000);
      done = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    expect(!done.load(), "the reload of a record being read ahead is waiting for it");
    const Reload other = reload(s, k[2], 42, 5000);  // another record: not read ahead, read by the reload itself, not held up
    expect(other.ok && other.src == sp::KvSpill::In::Source::kFile, "a record nobody is reading ahead reloads from its file without waiting");
    gate.release();
    t.join();
    expect(rl.ok && rl.src == sp::KvSpill::In::Source::kStaged && ms_since(t0) >= 80.0, "after the read completes the reload reads the staged copy, byte-identical");
    expect(peak.load() >= 2, "reads of different records overlapped on the reader threads (peak " + std::to_string(peak.load()) + ")");
    s.drain();
    expect(s.stats().pre_reads == 2 && s.stats().pre_bytes == 10000 && s.stats().pre_hits >= 1 && s.stats().pre_s > 0, "the read-ahead's counters: two records, their bytes, a hit, file seconds");
    // the staging gives up the oldest unclaimed copy for a new read-ahead (6 chunks: records 0 and 1 hold 4, a third needs 2)
    expect(s.prefetch(k[2]) && (s.drain(), true), "a third read-ahead starts (the staging had 2 chunks left)");
    expect(s.io_gauges().read_staged_bytes == 6 * kChunk, "the read staging is full");
    uint64_t k4 = 0;
    expect(save(s, 44, 5000, &k4) && s.prefetch(k4), "a fourth record's read-ahead takes the oldest unclaimed copy's room");
    s.drain();
    expect(reload(s, k4, 44, 5000).src == sp::KvSpill::In::Source::kStaged, "and is served from staging");
    // a corrupted file: the read-ahead's CRC finds it, the record is dropped and counted
    uint64_t kc = 0;
    expect(save(s, 45, 7000, &kc), "record to corrupt");
    s.close();  // the files stay
    {
      const std::string path = dir + "/2-" + std::to_string(kc) + ".bin";
      const int fd = ::open(path.c_str(), O_RDWR);
      uint8_t x = 0;
      expect(fd >= 0 && ::pread(fd, &x, 1, sp::KvSpill::kHeaderBytes + 5000) == 1, "(the file is there)");
      x ^= 0xFF;
      expect(::pwrite(fd, &x, 1, sp::KvSpill::kHeaderBytes + 5000) == 1, "one payload byte flipped");
      ::close(fd);
    }
    s.io_probe = nullptr;
    expect(s.open(dir, 1ull << 30, &e) && s.has(kc), "reopened: the record is in the catalog");
    const uint64_t fails0 = s.stats().crc_failures;
    expect(s.prefetch(kc), "read-ahead of the corrupted record starts");
    s.drain();
    expect(!s.has(kc) && s.stats().crc_failures == fails0 + 1 && s.stats().pre_failed == 1, "its CRC failed: the record is dropped, counted, never served");
    s.close();
    fs::remove_all(dir);
  }

  // ---- 6. a crash mid-write leaves no visible record ----
  {
    for (const int mode : {0, 1}) {  // 0: a demotion from the pool; 1: an NVMe-only record through the writer
      const std::string dir = fresh_dir("crash");
      const pid_t pid = ::fork();
      if (pid == 0) {  // the child: write until the second chunk, then die inside the write like a killed process
        sp::KvSpill s;
        std::atomic<int> n{0};
        s.io_probe = [&](bool write, uint64_t, uint64_t) {
          if (write && ++n == 2) ::_exit(77);
        };
        s.set_io(io_cfg(1, 1, 64, 8, 8));
        std::string e;
        if (mode == 0) {
          Arena ar(6);
          if (!s.open_ram(ar.regions, kSlot, dir, 1ull << 30, &e)) ::_exit(70);
          uint64_t a = 0, b = 0, c = 0;
          if (!save(s, 1, 3 * kSlot, &a) || !save(s, 2, 3 * kSlot, &b) || !save(s, 3, 3 * kSlot, &c)) ::_exit(71);  // c demotes a
          s.drain();                                                                                                     // never returns: the probe ends the process
          ::_exit(72);
        }
        if (!s.open(dir, 1ull << 30, &e)) ::_exit(70);
        Chunks ch(4, 1024);
        sp::KvSpillWriter w;
        if (!w.start(s, ch.ptrs, 1024)) ::_exit(73);
        sp::KvSpill::Meta m;
        m.key = s.next_key();
        m.kind = sp::KvSpill::kSlotKv;
        if (!w.begin(m, 4)) ::_exit(74);
        const auto v = payload(5, 4000);
        w.put_bytes(v.data(), v.size(), nullptr);
        w.end();
        w.drain();  // never returns
        ::_exit(75);
      }
      int status = 0;
      ::waitpid(pid, &status, 0);
      expect(WIFEXITED(status) && WEXITSTATUS(status) == 77, std::string("crash mode ") + (mode ? "NVMe-only record" : "demotion") + ": the writer process died inside a chunk write");
      expect(fs::exists(dir) && has_tmp(dir), "the dead write left its temp name");
      bool any_final = false;
      for (const std::string &n : list(dir))
        if (n.find(".bin") != std::string::npos && n.find(".tmp.") == std::string::npos) any_final = true;
      expect(!any_final, "...and no file under a record's own name: nothing a reader could take for a record");
      sp::KvSpill s2;
      std::string e;
      expect(s2.open(dir, 1ull << 30, &e) && s2.keys().empty() && s2.stats().tmp_swept >= 1 && !has_tmp(dir), "the next start finds no record and sweeps the dead write's temp name");
      s2.close();
      fs::remove_all(dir);
    }
  }

  // ---- 7. the NVMe-only writer on several threads ----
  {
    const std::string dir = fresh_dir("wr");
    sp::KvSpill s;
    s.set_io(io_cfg(2, 4, 8, 8, 8));
    std::string e;
    expect(s.open(dir, 1ull << 30, &e), "an NVMe-only store with a 4-thread writer pool");
    Chunks ch(24, 1000);
    sp::KvSpillWriter w;
    expect(w.start(s, ch.ptrs, 1000), "a writer of 24 x 1000-byte chunks over it");
    // a snapshot record and a KV image (companion), 11 chunks and 9.3 chunks
    sp::KvSpill::Meta snap, img;
    snap.key = s.next_key();
    snap.kind = sp::KvSpill::kSnapshot;
    snap.pos = 1000;
    snap.aux[0] = 51;
    img.key = s.next_key();
    img.kind = sp::KvSpill::kSlotKv;
    img.pos = 1000;
    img.aux[0] = 52;
    img.companion = snap.key;
    const auto ps = payload(51, 6500), pi = payload(52, 9300);
    w.hold_commits(true);
    expect(w.begin(snap, 7) && (w.put_bytes(ps.data(), ps.size(), nullptr), true), "the snapshot record is begun and staged");
    w.end();
    expect(w.begin(img, 10), "the image is begun (admitted: chunks free)");
    for (size_t off = 0; off < pi.size(); off += 1000) {
      unsigned char *c = w.take();
      const size_t n = std::min<size_t>(1000, pi.size() - off);
      std::memcpy(c, pi.data() + off, n);
      w.put(c, n);
    }
    w.end();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    expect(w.pending(snap.key) && w.pending(img.key) && !s.has(snap.key) && !s.has(img.key), "with the commits held both records are pending and not in the catalog");
    expect(!has_final(dir, snap.key) && !has_final(dir, img.key), "...and no file has a record's name");
    w.hold_commits(false);
    w.drain();
    expect(s.has(snap.key) && s.has(img.key), "released: both commit (the image after its snapshot: its companion was there)");
    const Reload r1 = reload(s, snap.key, 51, 6500), r2 = reload(s, img.key, 52, 9300);
    expect(r1.ok && r2.ok, "both reload byte-identical (the CRC is the combination of the chunks' CRCs, written on 4 threads)");
    expect(w.stats().chunks >= 16 && w.stats().records == 2, "the writer counts its chunks and records");
    w.stop();
    s.close();
    fs::remove_all(dir);
  }

  // ---- 8. several directories ----
  {
    const std::string d1 = fresh_dir("m1"), d2 = fresh_dir("m2"), d3 = fresh_dir("m3");
    sp::KvSpill s;
    s.set_io(io_cfg(2, 2, 32, 32, 8));
    std::string e;
    expect(s.open(std::vector<std::string>{d1, d2, d3}, 1ull << 30, &e) && s.dirs().size() == 3, "a store over three directories");
    uint64_t keys[9] = {};
    for (int i = 0; i < 9; ++i) expect(save(s, 60 + static_cast<uint64_t>(i), 2000 + static_cast<size_t>(i) * 300, &keys[i]), "record " + std::to_string(i));
    int in_d[3] = {0, 0, 0};
    bool right = true;
    for (int i = 0; i < 9; ++i) {
      const std::string *dirs[3] = {&d1, &d2, &d3};
      for (int d = 0; d < 3; ++d)
        if (has_final(*dirs[d], keys[i])) {
          ++in_d[d];
          right = right && static_cast<uint64_t>(d) == keys[i] % 3;
        }
    }
    expect(right && in_d[0] + in_d[1] + in_d[2] == 9 && in_d[0] > 0 && in_d[1] > 0 && in_d[2] > 0, "records are striped over the three directories by key");
    bool all = true;
    for (int i = 0; i < 9; ++i) {
      s.prefetch(keys[i]);
      all = all && reload(s, keys[i], 60 + static_cast<uint64_t>(i), 2000 + static_cast<size_t>(i) * 300).ok;
    }
    expect(all, "every record reloads byte-identical (read ahead or not)");
    s.close();
    // a file of the wrong directory (the other list) is swept; the rest stands
    fs::copy_file(d1 + "/" + list(d1)[0], d2 + "/" + list(d1)[0]);
    const size_t before = list(d2).size();
    expect(s.open(std::vector<std::string>{d1, d2, d3}, 1ull << 30, &e) && s.keys().size() == 9 && list(d2).size() == before - 1, "reopened: all 9 found, the misplaced copy removed");
    expect(!s.open(std::vector<std::string>{d1, d1}, 0, &e) && e.find("twice") != std::string::npos, "a directory named twice is refused");
    s.close();
    fs::remove_all(d1);
    fs::remove_all(d2);
    fs::remove_all(d3);
  }

  // ---- 9. the four combinations with the I/O workers on ----
  {
    std::string e;
    {  // none: a store never opened stores nothing
      sp::KvSpill s;
      s.set_io(io_cfg(2, 2, 8, 8, 4));
      uint64_t k = 0;
      expect(!s.is_open() && !save(s, 70, 1000, &k), "none: a closed store refuses a record");
    }
    {  // RAM only
      Arena ar(6);
      sp::KvSpill s;
      s.set_io(sp::KvIoConfig{});
      expect(s.open_ram(ar.regions, kSlot, std::vector<std::string>{}, 0, &e) && !s.has_fs() && !s.async_demote(), "RAM only: no directory, no writer pool");
      uint64_t a = 0, b = 0, c = 0;
      expect(save(s, 71, 3 * kSlot, &a) && save(s, 72, 3 * kSlot, &b) && save(s, 73, 3 * kSlot, &c), "three records into two slots' worth");
      expect(!s.has(a) && reload(s, c, 73, 3 * kSlot).src == sp::KvSpill::In::Source::kArena && s.stats().ram_evictions >= 1 && s.stats().backpressure_drops == 0,
             "the oldest was dropped by the pool (not a backpressure drop), the newest reloads from RAM");
    }
    {  // NVMe only
      const std::string dir = fresh_dir("c-nvme");
      sp::KvSpill s;
      s.set_io(io_cfg(2, 2, 8, 8, 4));
      expect(s.open(dir, 1ull << 30, &e) && !s.ram(), "NVMe only");
      Chunks ch(4, 2048);
      sp::KvSpillWriter w;
      expect(w.start(s, ch.ptrs, 2048), "with the background writer");
      sp::KvSpill::Meta m;
      m.key = s.next_key();
      m.kind = sp::KvSpill::kSlotKv;
      m.pos = 1000;
      m.aux[0] = 74;
      const auto p = payload(74, 5000);
      expect(w.begin(m, 3), "begin");
      w.put_bytes(p.data(), p.size(), nullptr);
      w.end();
      w.drain();
      expect(reload(s, m.key, 74, 5000).ok, "the record reloads from its file");
      w.stop();
      s.close();
      fs::remove_all(dir);
    }
    {  // RAM + NVMe
      const std::string dir = fresh_dir("c-both");
      Arena ar(6);
      sp::KvSpill s;
      s.set_io(io_cfg(2, 2, 16, 16, 4));
      expect(s.open_ram(ar.regions, kSlot, dir, 1ull << 30, &e) && s.async_demote(), "RAM + NVMe");
      uint64_t a = 0, b = 0, c = 0;
      expect(save(s, 75, 3 * kSlot, &a) && save(s, 76, 3 * kSlot, &b) && save(s, 77, 3 * kSlot, &c), "three records");
      s.drain();
      expect(s.has(a) && reload(s, a, 75, 3 * kSlot).src == sp::KvSpill::In::Source::kFile && reload(s, c, 77, 3 * kSlot).src == sp::KvSpill::In::Source::kArena,
             "the demoted one reloads from its file, the newest from RAM");
      s.close();
      fs::remove_all(dir);
    }
  }

  std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
  return g_failures == 0 ? 0 : 1;
}
