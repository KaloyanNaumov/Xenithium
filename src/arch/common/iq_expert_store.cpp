// Xenithium · the GGUF IQ expert store: see include/xenithium/arch/common/iq_expert_store.hpp.
#include "xenithium/arch/common/iq_expert_store.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

#include "xenithium/model/kv_spill.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::common {

namespace {

using clk = std::chrono::steady_clock;
double secs(clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); }

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("iq expert store: " + what); }

constexpr uint64_t kPage = 4096;
constexpr size_t kStage = 512ull << 20;  // one staging slot of one card (2 slots for each card)
constexpr size_t kChunk = 64ull << 20;   // one copy op

// Runs f(i) for i in [0, n) on `threads` threads; rethrows the first error.
template <typename F>
void parallel_for(int64_t n, int threads, F &&f) {
  threads = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(threads, n)));
  std::atomic<int64_t> next{0};
  std::vector<std::string> err(static_cast<size_t>(threads));
  std::vector<std::thread> th;
  for (int t = 0; t < threads; ++t)
    th.emplace_back([&, t] {
      try {
        for (int64_t i; (i = next.fetch_add(1)) < n;) f(i);
      } catch (const std::exception &e) {
        err[static_cast<size_t>(t)] = e.what();
        next = n;
      }
    });
  for (auto &x : th) x.join();
  for (const auto &e : err)
    if (!e.empty()) throw std::runtime_error(e);
}

// 64-bit hash of a byte range (the same mixing as qwen38::blob_hash); for load checks, not for security.
uint64_t blob_hash(const uint8_t *p, size_t n) {
  uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ (w * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
    h ^= h >> 29;
  }
  for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
  return h;
}

// The time bound of each copy-engine wait. l0::Queue waits with no bound, so the store polls Queue::done() and throws
// at the bound. XEN_STORE_COPY_WAIT_MS, default 10000 (a staging slot of 512 MiB takes about 25 ms), at most 600000.
double copy_wait_s() {
  static const double s = [] {
    const long long ms = util::env_int("XEN_STORE_COPY_WAIT_MS").value_or(10000);
    return static_cast<double>(std::clamp(ms, 1LL, 600000LL)) / 1000.0;
  }();
  return s;
}

void settle(l0::Queue &q, const char *what) {
  const auto t0 = clk::now();
  while (!q.done()) {
    if (secs(t0) > copy_wait_s()) fail(std::string("copy engine wait passed its bound (XEN_STORE_COPY_WAIT_MS): ") + what);
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

void add_chunked(std::vector<l0::Queue::CopyOp> &ops, void *dst, const void *src, size_t bytes) {
  for (size_t off = 0; off < bytes; off += kChunk)
    ops.push_back({static_cast<uint8_t *>(dst) + off, static_cast<const uint8_t *>(src) + off, std::min(kChunk, bytes - off)});
}

int64_t json_int(const json::Value *v, const std::string &what) {
  if (v == nullptr || !v->is_number() || !v->is_int()) fail("XIQ.json: " + what + " is not an integer");
  char *end = nullptr;
  const long long x = std::strtoll(v->str.c_str(), &end, 10);
  if (end == nullptr || *end != '\0') fail("XIQ.json: " + what + " is not an integer");
  return x;
}

const std::string &json_str(const json::Value &o, const char *key, const std::string &where) {
  const std::string *s = o.get_string(key);
  if (s == nullptr) fail("XIQ.json: " + where + " has no string \"" + key + "\"");
  return *s;
}

kernels::IqType type_of(const std::string &s) {
  using kernels::IqType;
  // the types the CPU pool can decode (moe_cpu_iq.cpp); iq1_s has no decoder
  static const std::pair<const char *, IqType> names[] = {{"iq2_xxs", IqType::iq2_xxs}, {"iq2_xs", IqType::iq2_xs}, {"iq2_s", IqType::iq2_s},
                                                          {"iq3_xxs", IqType::iq3_xxs}, {"iq3_s", IqType::iq3_s},   {"iq4_xs", IqType::iq4_xs},
                                                          {"iq1_m", IqType::iq1_m},     {"q6_k", IqType::q6_k},     {"q4_k", IqType::q4_k}};
  for (const auto &[n, t] : names)
    if (s == n) return t;
  fail("XIQ.json: type \"" + s + "\" has no IQ decoder here");
}

uint64_t ns_since(clk::time_point t0) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count());
}

// MemAvailable of /proc/meminfo in bytes (0 when it cannot be read).
uint64_t mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string k;
  uint64_t v = 0;
  std::string unit;
  while (f >> k >> v >> unit)
    if (k == "MemAvailable:") return v * 1024;
  return 0;
}

uint64_t cgroup_room() {
  std::ifstream f("/proc/self/cgroup");
  std::string line, path;
  while (std::getline(f, line))
    if (line.rfind("0::", 0) == 0) path = line.substr(3);
  return path.empty() ? std::numeric_limits<uint64_t>::max() : iq_cgroup_room("/sys/fs/cgroup", path);
}

// The card parts of one expert, cut from the expert's full tensor data (src = the expert's first byte in the tensor).
void cut_gu(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  const size_t n = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  std::memcpy(dst, src + static_cast<size_t>(card) * n, n);
}
void cut_dn(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  const size_t row = static_cast<size_t>(l.dn_row_bytes());
  const size_t full = static_cast<size_t>(l.inter / 256) * kernels::iq_block_bytes(l.dn);
  const uint8_t *s = src + static_cast<size_t>(l.dn_first(card)) * kernels::iq_block_bytes(l.dn);
  for (int n = 0; n < l.hidden; ++n) std::memcpy(dst + static_cast<size_t>(n) * row, s + static_cast<size_t>(n) * full, row);
}
// The inverse of cut_gu and cut_dn: one card's part of an expert back to its place in the expert's full tensor data.
// The parts of all cards cover every byte (cards x inter_c = inter; the cards' down super-blocks are next to each other
// or share a block, and a shared block has the same bytes on both cards).
void uncut_gu(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  const size_t n = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  std::memcpy(dst + static_cast<size_t>(card) * n, src, n);
}
void uncut_dn(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  const size_t row = static_cast<size_t>(l.dn_row_bytes());
  const size_t full = static_cast<size_t>(l.inter / 256) * kernels::iq_block_bytes(l.dn);
  uint8_t *d = dst + static_cast<size_t>(l.dn_first(card)) * kernels::iq_block_bytes(l.dn);
  for (int n = 0; n < l.hidden; ++n) std::memcpy(d + static_cast<size_t>(n) * full, src + static_cast<size_t>(n) * row, row);
}
// The full slab's packed down data (XEN_IQ_DN_PACK, full_setup): an expert's down data from the GGUF order
// [output row][card] to [card][output row], in place (one element = one card's dn_row_bytes of one row; the cards' parts
// tile the row). Each element goes straight to its place, round the cycles of the transposition: no second copy of the
// data (a bit for each element and one element of scratch).
void pack_dn(const kernels::IqBlobLayout &l, uint8_t *d) {
  const size_t row = static_cast<size_t>(l.dn_row_bytes()), R = static_cast<size_t>(l.hidden), C = static_cast<size_t>(l.cards), n = R * C;
  std::vector<uint64_t> seen((n + 63) / 64, 0);
  std::vector<uint8_t> a(row);
  for (size_t i = 0; i < n; ++i) {
    if ((seen[i / 64] >> (i % 64)) & 1u) continue;
    std::memcpy(a.data(), d + i * row, row);
    for (size_t j = i;;) {  // the element in `a` came from place j = row j / C, card j % C
      const size_t to = j % C * R + j / C;
      seen[to / 64] |= 1ull << (to % 64);
      if (to == i) {
        std::memcpy(d + i * row, a.data(), row);
        break;
      }
      std::swap_ranges(a.begin(), a.end(), d + to * row);
      j = to;
    }
  }
}
// Zero the bytes of a card blob that no section covers (the 64-byte gaps, the tail up to the stride).
void zero_pad(const kernels::IqBlobLayout &l, uint8_t *blob) {
  const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  std::memset(blob + l.gate + gu, 0, l.up - (l.gate + gu));
  std::memset(blob + l.up + gu, 0, l.down - (l.up + gu));
  std::memset(blob + l.bytes, 0, l.stride - l.bytes);
}

}  // namespace

uint64_t iq_cgroup_room(const std::string &root, const std::string &path) {
  constexpr uint64_t none = std::numeric_limits<uint64_t>::max();
  const auto rd = [](const std::string &d, const char *name) -> uint64_t {
    std::ifstream g(d + name);
    std::string s;
    if (!(g >> s) || s == "max") return none;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    return end != nullptr && *end == '\0' ? v : none;
  };
  // The file pages on the cgroup's LRU lists, from memory.stat (hierarchical: the descendants' pages count; shmem is on
  // neither list); 0 when it cannot be read.
  struct FilePages {
    uint64_t inactive = 0, active = 0;
  };
  const auto file_pages = [](const std::string &d) {
    FilePages f;
    std::ifstream g(d + "memory.stat");
    std::string k;
    uint64_t v = 0;
    while (g >> k >> v) {
      if (k == "inactive_file") f.inactive = v;
      if (k == "active_file") f.active = v;
    }
    return f;
  };
  uint64_t room = none, own_active = 0;
  bool own = true;  // the first level is the process's cgroup
  for (std::string p = path;;) {
    const std::string d = root + p + (p.empty() || p.back() != '/' ? "/" : "");
    const uint64_t lim = std::min(rd(d, "memory.high"), rd(d, "memory.max")), cur = rd(d, "memory.current");
    const FilePages f = file_pages(d);
    if (lim != none && cur != none) {
      // Page cache the kernel reclaims before the limit takes pages in use. In this cgroup: its inactive file pages (read
      // once: the load's reads of the hot experts, a warm read not used yet). In an ancestor: every file page outside
      // this cgroup's active ones (an exited sibling scope leaves its page cache, active pages too, charged to the
      // slice). This cgroup's active file pages count at every level: they are the cold experts in use.
      const uint64_t cache = own ? f.inactive : f.inactive + f.active - std::min(f.active, own_active);
      const uint64_t used = cur - std::min(cur, cache);
      room = std::min(room, lim > used ? lim - used : 0);
    }
    if (own) own_active = f.active, own = false;
    const size_t k = p.find_last_of('/');
    if (p.empty() || p == "/" || k == std::string::npos) break;
    p.resize(k);
  }
  return room;
}

IqAdviseWorker::IqAdviseWorker(Run run) : run_(std::move(run)) {
  next_.reserve(512);
  thread_ = std::thread([this] {
    std::vector<uint64_t> list;
    list.reserve(512);
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [this] { return stop_ || !next_.empty(); });
      if (stop_) return;
      list.swap(next_);
      next_.clear();
      lk.unlock();
      run_(list.data(), static_cast<int>(list.size()));
      lk.lock();
    }
  });
}

IqAdviseWorker::~IqAdviseWorker() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_one();
  thread_.join();
}

bool IqAdviseWorker::post(const uint64_t *handles, int n) {
  if (n < 1) return false;
  {
    std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
    if (!lk) return false;  // the thread or another poster holds it for a list copy: drop, do not wait
    next_.assign(handles, handles + n);
  }
  cv_.notify_one();
  return true;
}

std::vector<uint8_t> iq_hot_set(const std::vector<size_t> &blob_bytes, int experts, int cards, int64_t budget,
                                const std::vector<double> *rank) {
  const int L = static_cast<int>(blob_bytes.size());
  const size_t LE = static_cast<size_t>(L) * experts;
  const uint64_t cap = budget < 0 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(budget);
  std::vector<uint8_t> hot(LE, 0);
  uint64_t used = 0;
  if (rank == nullptr) {  // even split: round robin over the slots, lowest expert ids first
    for (int e = 0; e < experts; ++e)
      for (int m = 0; m < L; ++m) {
        if (used + blob_bytes[static_cast<size_t>(m)] > cap) return hot;
        used += blob_bytes[static_cast<size_t>(m)];
        hot[static_cast<size_t>(m) * experts + e] = 1;
      }
    return hot;
  }
  if (rank->size() != LE) fail("route counts must be [" + std::to_string(L) + "][" + std::to_string(experts) + "]");
  std::vector<double> key(LE);
  for (size_t i = 0; i < LE; ++i) {
    const double k = (*rank)[i] / (static_cast<double>(cards) * static_cast<double>(blob_bytes[i / experts]));
    key[i] = k == k ? k : -std::numeric_limits<double>::infinity();  // NaN goes last
  }
  std::vector<size_t> order(LE);
  std::iota(order.begin(), order.end(), size_t{0});
  // index order = (m, e) order: a tie goes to the lower m, then to the lower expert id
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key[a] != key[b] ? key[a] > key[b] : a < b; });
  for (const size_t i : order) {
    const size_t b = blob_bytes[i / experts];
    if (used + b > cap) break;
    used += b;
    hot[i] = 1;
  }
  return hot;
}

std::vector<IqCopy> iq_copy_ops(const std::vector<IqCopyBlob> &blobs, size_t chunk) {
  if (chunk == 0) fail("iq_copy_ops: chunk 0");
  std::vector<IqCopy> ops;
  auto flush = [&](uint8_t *dst, const uint8_t *src, size_t bytes) {
    for (size_t off = 0; off < bytes; off += chunk) ops.push_back({dst + off, src + off, std::min(chunk, bytes - off)});
  };
  size_t i = 0;
  while (i < blobs.size()) {
    const IqCopyBlob &a = blobs[i];
    size_t run = a.bytes, k = i + 1;
    for (; k < blobs.size(); ++k) {
      const IqCopyBlob &b = blobs[k];
      if (b.alloc != a.alloc || b.dst != a.dst + run || b.src != a.src + run) break;
      run += b.bytes;
    }
    flush(a.dst, a.src, run);
    i = k;
  }
  return ops;
}

IqAdviseEnd iq_advise_ranges(const std::vector<IqFileRange> &ranges, uint64_t max_bytes, uint64_t min_avail, const std::atomic<bool> &stop,
                             std::atomic<uint64_t> &advised) {
  constexpr uint64_t kCall = 128ull << 10, kCheck = 1ull << 30;  // one WILLNEED call; bytes between two MemAvailable reads
  uint64_t done = 0, checked = 0;
  for (const IqFileRange &r : ranges) {
    if (r.bytes == 0) continue;
    const uint64_t hi = (r.offset + r.bytes + kPage - 1) & ~(kPage - 1);
    for (uint64_t a = r.offset & ~(kPage - 1); a < hi;) {
      if (stop.load(std::memory_order_relaxed)) return IqAdviseEnd::stopped;
      const uint64_t n = std::min(std::min(kCall, hi - a), (max_bytes - done) & ~(kPage - 1));
      if (n == 0) return IqAdviseEnd::bound;
      (void)::posix_fadvise(r.fd, static_cast<off_t>(a), static_cast<off_t>(n), POSIX_FADV_WILLNEED);
      a += n;
      done += n;
      advised.store(done, std::memory_order_relaxed);
      if (min_avail > 0 && done - checked >= kCheck) {
        checked = done;
        if (mem_available() < min_avail) return IqAdviseEnd::low_memory;
      }
    }
  }
  return IqAdviseEnd::all;
}

// One drive: what its reads cost, and the threads that run the direct cache's reads of its experts.
struct IqExpertStore::Dev {
  std::string path;
  double weight = 1;
  uint64_t placed_bytes = 0, experts = 0;
  int readers = 0;
  std::atomic<uint64_t> read_bytes{0}, reads{0}, read_ns{0}, max_ns{0}, buffered{0};
  std::atomic<uint64_t> bucket[kIqReadBuckets + 1];
  std::atomic<int> inflight{0};
  std::unique_ptr<model::KvIoPool> pool;
  Dev() {
    for (auto &b : bucket) b.store(0);
  }
  // One expert's read from this drive: `bytes` returned in `ns`.
  void observe(uint64_t bytes, uint64_t ns) {
    read_bytes.fetch_add(bytes, std::memory_order_relaxed);
    reads.fetch_add(1, std::memory_order_relaxed);
    read_ns.fetch_add(ns, std::memory_order_relaxed);
    for (uint64_t was = max_ns.load(std::memory_order_relaxed); ns > was && !max_ns.compare_exchange_weak(was, ns, std::memory_order_relaxed);) {
    }
    const double sec = static_cast<double>(ns) * 1e-9;
    int i = 0;
    while (i < kIqReadBuckets && sec > kIqReadBounds[i]) ++i;
    bucket[i].fetch_add(1, std::memory_order_relaxed);
  }
};

IqExpertStore::IqExpertStore(Fabric &fab, const IqStoreConfig &cfg) : fab_(&fab), cfg_(cfg), cards_(static_cast<int>(fab.size())) {
  if (cards_ != cfg.cards) fail("the fabric has " + std::to_string(cards_) + " cards, the config " + std::to_string(cfg.cards));
}

IqExpertStore::IqExpertStore(const IqStoreConfig &cfg) : cfg_(cfg), cards_(cfg.cards) {}

IqExpertStore::~IqExpertStore() { release_all(); }

void IqExpertStore::release_all() {
  stop_warm();
  direct_stop();        // after the warm read (it feeds the readers), before the shard fds close
  if (dfull_) std::fprintf(stderr, "iq store: at exit: %s\n", full_line().c_str());
  if (slab_ != nullptr) ::munmap(slab_, slab_bytes_);
  slab_ = nullptr;
  stop_cold_prewarm();  // before the shard fds close
  advise_.reset();      // also before: its thread advises on those fds
  if (fab_ != nullptr)
    for (int c = 0; c < cards_; ++c) try {
        settle(fab_->copy(static_cast<size_t>(c)), "store teardown");
      } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
      }
  for (auto *p : dev_)
    if (p != nullptr) fab_ != nullptr ? fab_->release(p) : std::free(p);
  dev_.clear();
  for (auto &sp : spare_pools_)
    for (auto *p : sp.base)
      if (p != nullptr) fab_ != nullptr ? fab_->release(p) : std::free(p);
  spare_pools_.clear();
  free_.clear();
  for (auto &s : shards_) {
    if (s.map != nullptr) ::munmap(s.map, s.size);
    if (s.fd >= 0) ::close(s.fd);
    if (s.fd_direct >= 0) ::close(s.fd_direct);
    s.map = nullptr;
    s.fd = s.fd_direct = -1;
  }
}

void IqExpertStore::read_manifest(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read " + path);
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  json::Value v;
  std::string err;
  if (!json::parse(text, v, &err) || !v.is_object()) fail(path + ": " + (err.empty() ? "not a JSON object" : err));
  const std::string *fmt = v.get_string("format");
  if (fmt == nullptr || *fmt != "XIQ1") fail(path + ": format is not XIQ1");
  auto want = [&](const char *k, int x) {
    const int64_t got = json_int(v.get(k), k);
    if (got != x) fail(path + ": " + k + " = " + std::to_string(got) + ", the config has " + std::to_string(x));
  };
  want("hidden", cfg_.hidden);
  want("inter", cfg_.inter);
  want("experts", cfg_.experts);
  want("first_layer", cfg_.first_layer);
  // An inter_c of 1,152 (4.5 super-blocks, DeepSeek-V4.1-Flash) is allowed on 2 cards (each card then takes 5 whole down
  // super-blocks), and one of 576 on 4 cards (3 super-blocks)
  if (cfg_.hidden % 256 != 0 || !kernels::iq_tp_split_ok(cfg_.inter, cards_))
    fail("needs hidden % 256 == 0, inter % 256 == 0, and inter / cards % 256 == 0 (or 128 on 2 cards, 64 or 128 on 4 cards)");

  const json::Value *sh = v.get_array("shards");
  if (sh == nullptr || sh->arr.empty()) fail(path + ": no shards");
  for (const auto &s : sh->arr) {
    if (!s.is_object()) fail(path + ": a shard is not an object");
    Shard d;
    d.path = json_str(s, "file", "a shard");
    d.size = static_cast<uint64_t>(json_int(s.get("size"), d.path + " size"));
    d.mtime = json_int(s.get("mtime"), d.path + " mtime");
    shards_.push_back(std::move(d));
  }
  auto shard_of = [&](const std::string &file) {
    for (size_t i = 0; i < shards_.size(); ++i)
      if (shards_[i].path == file) return static_cast<int>(i);
    fail(path + ": " + file + " is not in the shard list");
  };

  const json::Value *ls = v.get_array("layers");
  if (ls == nullptr || static_cast<int>(ls->arr.size()) != cfg_.layers)
    fail(path + ": wants " + std::to_string(cfg_.layers) + " layers entries");
  slots_.assign(static_cast<size_t>(cfg_.layers), Slot{});
  std::vector<uint8_t> seen(static_cast<size_t>(cfg_.layers), 0);
  for (const auto &o : ls->arr) {
    if (!o.is_object()) fail(path + ": a layers entry is not an object");
    const int64_t m = json_int(o.get("m"), "m");
    if (m < 0 || m >= cfg_.layers || seen[static_cast<size_t>(m)]) fail(path + ": bad or repeated m " + std::to_string(m));
    seen[static_cast<size_t>(m)] = 1;
    const std::string where = "m " + std::to_string(m);
    if (json_int(o.get("layer"), where + " layer") != cfg_.first_layer + m) fail(path + ": " + where + " is not layer first_layer + m");
    Slot &s = slots_[static_cast<size_t>(m)];
    s.lay = kernels::iq_tp_layout(cfg_.hidden, cfg_.inter, cards_, type_of(json_str(o, "gu", where)), type_of(json_str(o, "dn", where)));
    if (!kernels::iq_tp_down_runs(s.lay))
      fail(path + ": " + where + ": down type " + json_str(o, "dn", where) + " has no kernel for " + std::to_string(s.lay.dn_nb()) +
           " super-blocks per card row (" + std::to_string(cards_) + " cards); iq4_xs, q4_k and q6_k down run this model on 4 cards");
    s.gu_expert = static_cast<uint64_t>(cfg_.inter) * s.lay.gu_row_bytes();
    s.dn_expert = static_cast<uint64_t>(cfg_.hidden) * (cfg_.inter / 256) * kernels::iq_block_bytes(s.lay.dn);
    auto part = [&](const char *name, uint64_t per_expert) {
      const json::Value *p = o.get_object(name);
      if (p == nullptr) fail(path + ": " + where + " has no " + name);
      Part r;
      r.shard = shard_of(json_str(*p, "file", where + " " + name));
      r.offset = static_cast<uint64_t>(json_int(p->get("offset"), where + " " + name + " offset"));
      r.bytes = static_cast<uint64_t>(json_int(p->get("bytes"), where + " " + name + " bytes"));
      if (r.bytes != per_expert * cfg_.experts)
        fail(path + ": " + where + " " + name + " has " + std::to_string(r.bytes) + " bytes, the types give " + std::to_string(per_expert * cfg_.experts));
      if (r.offset + r.bytes > shards_[static_cast<size_t>(r.shard)].size) fail(path + ": " + where + " " + name + " ends after its shard");
      return r;
    };
    s.gate = part("gate", s.gu_expert);
    s.up = part("up", s.gu_expert);
    s.down = part("down", s.dn_expert);
  }
}

void IqExpertStore::open_shards(bool direct_io) {
  for (auto &s : shards_) {
    if (!s.used) continue;  // the stripes replace this GGUF shard
    struct stat st {};
    if (::stat(s.path.c_str(), &st) != 0) fail("cannot stat " + s.path);
    if (static_cast<uint64_t>(st.st_size) != s.size || static_cast<int64_t>(st.st_mtime) != s.mtime)
      fail(s.path + " changed: size " + std::to_string(st.st_size) + " mtime " + std::to_string(st.st_mtime) + ", XIQ.json has size " +
           std::to_string(s.size) + " mtime " + std::to_string(s.mtime) + " (pack the model again)");
    s.fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (s.fd < 0) fail("cannot open " + s.path);
    s.fd_direct = direct_io ? ::open(s.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC) : -1;  // -1: buffered reads (then the pages are dropped)
    void *p = ::mmap(nullptr, s.size, PROT_READ, MAP_SHARED, s.fd, 0);
    if (p == MAP_FAILED) fail("cannot map " + s.path);
    s.map = static_cast<uint8_t *>(p);
    s.mincore_ok = st.st_uid == ::geteuid() || ::access(s.path.c_str(), W_OK) == 0;
    stats_.mapped_bytes += s.size;
  }
}

void IqExpertStore::load(const IqStoreOptions &opt) {
  if (loaded_ || !slots_.empty()) fail("load() runs once");
  const auto t_all = clk::now();
  stats_ = {};
  const int L = cfg_.layers, E = cfg_.experts;
  read_manifest(opt.model_dir + "/native/XIQ.json");
  gguf_shards_ = static_cast<int>(shards_.size());
  read_hook_ = opt.read_hook;
  direct_io_ = opt.stripe.direct;
  if (opt.stripe.on()) stripe_open(opt);
  open_shards(direct_io_);
  if (devs_.empty()) {  // the GGUF in place: one drive's counters (the directory of its first shard)
    auto d = std::make_unique<Dev>();
    const std::string &f = shards_.front().path;
    d->path = f.find('/') == std::string::npos ? std::string(".") : f.substr(0, f.rfind('/'));
    devs_.push_back(std::move(d));
  }
  advised_ms_ = std::make_unique<std::atomic<uint64_t>[]>(static_cast<size_t>(L) * E);

  // ---- placement ----
  std::vector<size_t> bb(static_cast<size_t>(L));
  for (int m = 0; m < L; ++m) bb[static_cast<size_t>(m)] = slots_[static_cast<size_t>(m)].lay.stride;
  // live exchange: `spares` free blobs of each distinct blob size, out of the hot budget
  std::vector<size_t> sizes(bb);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (opt.spares < 0) fail("spares < 0");
  int64_t budget = opt.hot_bytes_per_card;
  if (opt.spares > 0) {
    int64_t spare_bytes = 0;
    for (const size_t z : sizes) spare_bytes += static_cast<int64_t>(opt.spares) * static_cast<int64_t>(z);
    if (budget >= 0 && budget < spare_bytes)
      fail("hot budget " + std::to_string(budget) + " B is smaller than the spares (" + std::to_string(spare_bytes) + " B)");
    if (budget >= 0) budget -= spare_bytes;
    stats_.spare_bytes = spare_bytes;
  }
  is_hot_ = iq_hot_set(bb, E, cards_, budget, opt.rank);
  if (opt.rank != nullptr) {
    order_key_.resize(is_hot_.size());
    for (size_t i = 0; i < order_key_.size(); ++i) order_key_[i] = (*opt.rank)[i] / (static_cast<double>(cards_) * bb[i / E]);
  }
  hot_.assign(static_cast<size_t>(L), 0);
  slot_.assign(is_hot_.size(), -1);
  for (int m = 0; m < L; ++m)
    for (int e = 0; e < E; ++e)
      if (is_hot_[key(m, e)]) slot_[key(m, e)] = hot_[static_cast<size_t>(m)]++;

  // ---- memory for the hot blobs: one allocation for each (card, slot) ----
  const auto t_alloc = clk::now();
  dev_.assign(static_cast<size_t>(cards_) * L, nullptr);
  for (int c = 0; c < cards_; ++c)
    for (int m = 0; m < L; ++m) {
      const size_t n = static_cast<size_t>(hot_[static_cast<size_t>(m)]) * bb[static_cast<size_t>(m)];
      if (n == 0) continue;
      void *p = fab_ != nullptr ? fab_->alloc(static_cast<size_t>(c), n) : std::aligned_alloc(kPage, n);
      if (p == nullptr) fail("cannot allocate " + std::to_string(n) + " bytes of hot blobs");
      dev_[static_cast<size_t>(c) * L + m] = static_cast<uint8_t *>(p);
    }
  alloc_n_ = hot_;
  if (opt.spares > 0)
    for (const size_t z : sizes) {
      SparePool sp;
      sp.stride = z;
      sp.count = opt.spares;
      const size_t n = static_cast<size_t>(opt.spares) * z;
      for (int c = 0; c < cards_; ++c) {
        void *p = fab_ != nullptr ? fab_->alloc(static_cast<size_t>(c), n) : std::aligned_alloc(kPage, n);
        if (p == nullptr) fail("cannot allocate " + std::to_string(n) + " bytes of spare blobs");
        sp.base.push_back(static_cast<uint8_t *>(p));
      }
      spare_pools_.push_back(std::move(sp));
      const SparePool &q = spare_pools_.back();
      for (int i = 0; i < q.count; ++i) {
        FreeBlob f;
        f.stride = z;
        for (int c = 0; c < cards_; ++c) f.p.push_back(q.base[static_cast<size_t>(c)] + static_cast<size_t>(i) * z);
        free_.push_back(std::move(f));
      }
    }
  stats_.alloc_s = secs(t_alloc);
  loc_.assign(static_cast<size_t>(cards_) * L * E, nullptr);
  for (int c = 0; c < cards_; ++c)
    for (int m = 0; m < L; ++m)
      for (int e = 0; e < E; ++e)
        if (is_hot_[key(m, e)])
          loc_[loc_idx(c, m, e)] = dev_[static_cast<size_t>(c) * L + m] + static_cast<size_t>(slot_[key(m, e)]) * bb[static_cast<size_t>(m)];
  if (opt.hash) hash_.assign(is_hot_.size() * cards_, 0);

  const auto t_g = clk::now();
  gather_hot(opt);
  stats_.gather_s = secs(t_g);
  for (int m = 0; m < L; ++m) {
    const Slot &s = slots_[static_cast<size_t>(m)];
    stats_.cold_bytes += static_cast<uint64_t>(E - hot_[static_cast<size_t>(m)]) * (2 * s.gu_expert + s.dn_expert);
  }
  if (opt.populate) {
    const auto t_p = clk::now();
    populate_cold(opt);
    stats_.populate_s = secs(t_p);
  }
  loaded_ = true;
  if (opt.direct_lru) direct_setup(opt);
  if (opt.direct_full && !direct_ && !opt.populate) {  // no direct cache came up: the page cache holds the cold experts
    const auto t_p = clk::now();
    populate_cold(opt);
    stats_.populate_s = secs(t_p);
  }
  stats_.load_s = secs(t_all);
  advise_ = std::make_unique<IqAdviseWorker>([this](const uint64_t *handles, int n) { advise_cold_now(handles, n); });
  if (dfull_) return;  // every cold expert is in the slab
  if (opt.warm_gib > 0) start_warm(opt);
  else if (opt.direct_full && direct_) {  // the full slab did not fit: the cache of slots, warm as deepseek41's
    IqStoreOptions w = opt;
    w.warm_gib = 1e9;  // the read's own bound: 80 % of the slots
    start_warm(w);
  }
}

// The cold experts (as at load), best rank first (else by m, expert), read into the page cache by warm_threads threads,
// each taking the next whole expert, until warm_gib (or min(MemAvailable, cgroup room) - 4 GiB) is taken.
void IqExpertStore::start_warm(const IqStoreOptions &opt) {
  std::vector<size_t> cold;
  for (size_t i = 0; i < is_hot_.size(); ++i)
    if (!is_hot_[i]) cold.push_back(i);
  if (!order_key_.empty()) {
    std::stable_sort(cold.begin(), cold.end(), [&](size_t a, size_t b) { return order_key_[a] > order_key_[b]; });
    // The read ends at the first expert that the route counts never picked (XEN_WARM_ZERO_COUNT=1: it goes on, as
    // before). core5, v3: 1,140 such experts took 25 GB, and the cgroup's limit then dropped the experts in use.
    if (!util::env_is_one("XEN_WARM_ZERO_COUNT"))
      cold.erase(std::find_if(cold.begin(), cold.end(), [&](size_t i) { return !(order_key_[i] > 0); }), cold.end());
  }
  const uint64_t avail = std::min(mem_available(), cgroup_room()), keep = 4ull << 30;
  // Direct cache: the slab has its memory bound already; the read fills at most 80 % of the slots, so a session's first
  // misses find free slots and evict no warm expert.
  const uint64_t budget = std::min(static_cast<uint64_t>(opt.warm_gib * static_cast<double>(1ull << 30)),
                                   direct_ ? std::numeric_limits<uint64_t>::max() : avail > keep ? avail - keep : 0);
  const size_t cap = direct_ ? static_cast<size_t>(dslots_n_) * 4 / 5 : cold.size();
  auto list = std::make_shared<std::vector<size_t>>();
  uint64_t total = 0;
  for (const size_t i : cold) {
    const Slot &s = slots_[i / static_cast<size_t>(cfg_.experts)];
    const uint64_t n = 2 * s.gu_expert + s.dn_expert;
    if (list->size() >= cap || total + n > budget) break;
    total += n;
    list->push_back(i);
  }
  if (direct_) {
    warm_stop_ = false;
    warm_left_ = 1;
    warm_.emplace_back([this, list] { warm_direct(list); });
    return;
  }
  const int threads = std::max(1, std::min<int>(opt.warm_threads, static_cast<int>(list->size())));
  auto next = std::make_shared<std::atomic<size_t>>(0);
  const auto t0 = clk::now();
  warm_stop_ = false;
  warm_left_ = threads;
  for (int t = 0; t < threads; ++t)
    warm_.emplace_back([this, list, next, t0] {
      for (size_t k;;) {
        while (!warm_stop_ && std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count() <
                                  warm_hold_ns_.load(std::memory_order_relaxed))
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (warm_stop_ || (k = next->fetch_add(1)) >= list->size()) break;
        const size_t i = (*list)[k];
        const int m = static_cast<int>(i / static_cast<size_t>(cfg_.experts)), e = static_cast<int>(i % static_cast<size_t>(cfg_.experts));
        const Slot &s = slots_[static_cast<size_t>(m)];
        if (!read_ahead(m, e)) ++warm_errors_;
        warm_bytes_ += 2 * s.gu_expert + s.dn_expert;
        warm_ns_ = ns_since(t0);
      }
      --warm_left_;
    });
}

void IqExpertStore::hold_warm(double ms) {
  const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
  warm_hold_ns_.store(now + static_cast<int64_t>(ms * 1e6), std::memory_order_relaxed);
}

// The warm read into the direct cache: one feeder for the readers. It takes free slots only and keeps at most one job for
// each reader in the warm queue, so a pin that finds its expert there waits for few reads.
void IqExpertStore::warm_direct(std::shared_ptr<std::vector<size_t>> list) {
  const auto t0 = clk::now();
  for (const size_t k : *list) {
    while (!warm_stop_ && std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count() <
                              warm_hold_ns_.load(std::memory_order_relaxed))
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::unique_lock<std::mutex> lk(dmu_);
    ddone_cv_.wait(lk, [&] { return warm_stop_ || dwarm_out_ < dreaders_n_; });
    if (warm_stop_) break;
    if (dslot_of_[k] >= 0) continue;  // a pin read it first
    if (direct_insert(k, DirectUse::warm, false) < 0) break;  // the pins took the free slots
  }
  uint64_t experts = 0;
  size_t free_slots = 0;
  {
    std::unique_lock<std::mutex> lk(dmu_);
    ddone_cv_.wait(lk, [&] { return warm_stop_ || dwarm_out_ == 0; });
    experts = dwarm_experts_, free_slots = dfree_.size();
  }
  warm_ns_ = ns_since(t0);
  const double sec = static_cast<double>(warm_ns_.load()) * 1e-9, bytes = static_cast<double>(warm_bytes_.load());
  std::fprintf(stderr, "iq store: direct cache: warm read %llu of %zu experts, %.2f GiB in %.1f s (%.0f MB/s), %zu of %d slots free%s\n",
               static_cast<unsigned long long>(experts), list->size(), bytes / static_cast<double>(1ull << 30), sec, sec > 0 ? bytes * 1e-6 / sec : 0.0,
               free_slots, dslots_n_, warm_stop_ ? " (stopped)" : "");
  --warm_left_;
}

void IqExpertStore::stop_warm() {
  warm_stop_ = true;
  { std::lock_guard<std::mutex> lk(dmu_); }  // the direct feeder reads warm_stop_ under dmu_
  ddone_cv_.notify_all();
  for (auto &t : warm_) t.join();
  warm_.clear();
}

uint64_t IqExpertStore::cold_prewarm_bound() {
  const uint64_t avail = mem_available(), room = cgroup_room(), keep = 4ull << 30;
  return std::min(avail > kIqPrewarmKeep ? avail - kIqPrewarmKeep : 0, room > keep ? room - keep : 0);
}

uint64_t IqExpertStore::start_cold_prewarm(uint64_t max_bytes, bool whole_only, const std::string &tag) {
  if (!loaded_) fail("not loaded");
  if (prewarm_.joinable()) {
    if (!prewarm_done_) return 0;
    prewarm_.join();
  }
  const size_t E = static_cast<size_t>(cfg_.experts);
  std::vector<size_t> cold;
  for (size_t i = 0; i < is_hot_.size(); ++i)
    if (!is_hot_[i]) cold.push_back(i);
  if (!order_key_.empty())
    std::stable_sort(cold.begin(), cold.end(), [&](size_t a, size_t b) { return order_key_[a] > order_key_[b]; });
  const auto pages = [](const IqFileRange &r) { return ((r.offset + r.bytes + kPage - 1) & ~(kPage - 1)) - (r.offset & ~(kPage - 1)); };
  std::vector<IqFileRange> ranges;
  uint64_t planned = 0;
  bool all = true;
  for (const size_t i : cold) {
    const Slot &s = slots_[i / E];
    const uint64_t e = i % E;
    (void)s;
    const int pm = static_cast<int>(i / E), pe = static_cast<int>(e);
    IqFileRange r[3];
    for (int k = 0; k < 3; ++k) {
      const Loc lc = loc(pm, pe, k);
      r[k] = {shards_[static_cast<size_t>(lc.shard)].fd, lc.off, part_bytes(pm, k)};
    }
    const uint64_t n = pages(r[0]) + pages(r[1]) + pages(r[2]);
    if (planned + n > max_bytes) {
      all = false;
      break;
    }
    planned += n;
    ranges.insert(ranges.end(), r, r + 3);
  }
  if (ranges.empty() || (whole_only && !all)) return 0;
  prewarm_planned_ = planned;
  prewarm_bytes_ = 0;
  prewarm_ns_ = 0;
  prewarm_stop_ = false;
  prewarm_done_ = false;
  prewarm_ = std::thread([this, ranges = std::move(ranges), max_bytes, tag] {
    const auto t0 = clk::now();
    const IqAdviseEnd end = iq_advise_ranges(ranges, max_bytes, kIqPrewarmKeep, prewarm_stop_, prewarm_bytes_);
    prewarm_ns_ = ns_since(t0);
    const char *const why = end == IqAdviseEnd::stopped ? " (stopped)" : end == IqAdviseEnd::low_memory ? " (MemAvailable fell below the keep)" : "";
    std::fprintf(stderr, "%s: cold pre-warm: advised %.2f GiB in %.1f s%s\n", tag.c_str(),
                 static_cast<double>(prewarm_bytes_.load()) / static_cast<double>(1ull << 30), static_cast<double>(prewarm_ns_.load()) / 1e9, why);
    prewarm_done_ = true;
  });
  return planned;
}

void IqExpertStore::stop_cold_prewarm() {
  prewarm_stop_ = true;
  if (prewarm_.joinable()) prewarm_.join();
}

bool IqExpertStore::wait_warm(double max_s, const std::string &tag) const {
  const auto t0 = clk::now();
  const auto running = [&] { return warm_left_ > 0 || (prewarm_.joinable() && !prewarm_done_); };
  while (running() && static_cast<double>(ns_since(t0)) * 1e-9 < max_s) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const bool ended = !running();
  std::fprintf(stderr, "%s: --wait-warm: background reads %s after %.1f s (limit %.0f s): warm read %.2f GB in %.1f s, %llu read errors; "
                       "cold pre-warm %.2f of %.2f GB advised\n",
               tag.c_str(), ended ? "ended" : "NOT ended", static_cast<double>(ns_since(t0)) * 1e-9, max_s, warm_bytes_.load() * 1e-9,
               warm_ns_.load() * 1e-9, static_cast<unsigned long long>(warm_errors_.load()), prewarm_bytes_.load() * 1e-9, prewarm_planned_.load() * 1e-9);
  return ended;
}

IqStoreStats IqExpertStore::stats() const {
  IqStoreStats s = stats_;
  s.prewarm_planned_bytes = prewarm_planned_;
  s.prewarm_bytes = prewarm_bytes_;
  s.prewarm_s = static_cast<double>(prewarm_ns_) / 1e9;
  s.prewarm_done = prewarm_done_;
  s.warm_bytes = warm_bytes_;
  s.warm_s = static_cast<double>(warm_ns_) / 1e9;
  s.warm_done = warm_left_ == 0;
  s.warm_errors = warm_errors_;
  s.prefetch_bytes = prefetch_bytes_;
  s.cold_advise_bytes = cold_advise_bytes_;
  s.prefetch_s = static_cast<double>(prefetch_ns_) / 1e9;
  s.dropped_bytes = dropped_bytes_;
  s.drop_s = static_cast<double>(drop_ns_) / 1e9;
  return s;
}

// The hot experts, in (m, expert) order. Each reader thread takes the next expert: it reads the expert's gate, up and
// down data (whole, for all cards) with O_DIRECT into its bounce buffer, drops those pages from the page cache, and cuts
// one card blob for each card into its place: the staging slot of its batch (cards), or the final host blob (host mode).
// Cards: a batch = the experts that fill one staging slot (kStage bytes for each card). The load thread waits for a
// batch's reads, then copies its staging to each card (one copy batch for each card, not blocking). Batch b + 1 reuses
// the slot of batch b - 1, so its reads start only after the copy of batch b - 1 is done (the copy of batch b waits
// for it). As qwen38's load_native.
void IqExpertStore::gather_hot(const IqStoreOptions &opt) {
  const int L = cfg_.layers, E = cfg_.experts;
  const bool host = fab_ == nullptr;
  struct Job {
    int m, e, batch;
    size_t stage_off;
  };
  std::vector<Job> jobs;
  std::vector<size_t> first{0};  // first job of each batch
  size_t fill = 0, stage_bytes = 0;
  for (int m = 0; m < L; ++m)
    for (int e = 0; e < E; ++e) {
      if (!is_hot_[key(m, e)]) continue;
      const size_t S = slots_[static_cast<size_t>(m)].lay.stride;
      if (!host && fill + S > kStage && fill > 0) {
        first.push_back(jobs.size());
        fill = 0;
      }
      jobs.push_back({m, e, static_cast<int>(first.size()) - 1, fill});
      fill += S;
      stage_bytes = std::max(stage_bytes, fill);
    }
  if (jobs.empty()) return;
  first.push_back(jobs.size());
  const int batches = static_cast<int>(first.size()) - 1;

  std::vector<uint8_t *> stage;  // [card][2]
  if (!host) {
    stage.assign(static_cast<size_t>(cards_) * 2, nullptr);
    for (auto &p : stage) p = static_cast<uint8_t *>(fab_->alloc_host(stage_bytes));
  }
  auto dst_of = [&](const Job &j, int c) {
    return host ? loc_[loc_idx(c, j.m, j.e)] : stage[static_cast<size_t>(c) * 2 + j.batch % 2] + j.stage_off;
  };
  uint64_t bounce_bytes = 0;
  for (const Slot &s : slots_) bounce_bytes = std::max({bounce_bytes, s.gu_expert, s.dn_expert});
  bounce_bytes = (bounce_bytes + 2 * kPage + kPage - 1) / kPage * kPage;

  std::mutex mu;
  std::condition_variable cv_slot, cv_done;
  int freed_upto = 1;  // jobs of batch b may start when b <= freed_upto (batches 0 and 1: free)
  std::vector<int> left(static_cast<size_t>(batches), 0);
  for (const Job &j : jobs) ++left[static_cast<size_t>(j.batch)];
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> read_bytes{0};
  std::atomic<int> buffered{0};
  std::string err;
  std::atomic<size_t> next{0};

  // Reads [off, off + len) of shard sh into bounce (4 KiB aligned range); returns the pointer to off.
  auto read_range = [&](const Shard &sh, uint64_t off, uint64_t len, uint8_t *bounce, uint64_t &got) {
    const uint64_t a0 = off & ~(kPage - 1), a1 = std::min<uint64_t>((off + len + kPage - 1) & ~(kPage - 1), (sh.size + kPage - 1) & ~(kPage - 1));
    const uint64_t need = off + len - a0;
    int fd = sh.fd_direct >= 0 ? sh.fd_direct : sh.fd;
    uint64_t done = 0;
    while (done < need) {
      const ssize_t r = ::pread(fd, bounce + done, a1 - a0 - done, static_cast<off_t>(a0 + done));
      if (r < 0 && errno == EINTR) continue;
      if (r < 0 && fd == sh.fd_direct) {  // O_DIRECT refused here: buffered
        fd = sh.fd;
        buffered.fetch_add(1);
        devs_[static_cast<size_t>(sh.dev)]->buffered.fetch_add(1);
        continue;
      }
      if (r <= 0) fail("short read of " + sh.path + " at " + std::to_string(a0 + done));
      done += static_cast<uint64_t>(r);
    }
    // Hot pages must not stay in the page cache: drop them (also when they were there before the load).
    ::posix_fadvise(sh.fd, static_cast<off_t>(a0), static_cast<off_t>(a1 - a0), POSIX_FADV_DONTNEED);
    read_bytes.fetch_add(done);
    got += done;
    return bounce + (off - a0);
  };
  auto do_job = [&](const Job &j, uint8_t *bounce) {
    const Slot &s = slots_[static_cast<size_t>(j.m)];
    const kernels::IqBlobLayout &l = s.lay;
    // the reads of the three parts are one read of the expert from its drive (the cuts between them are not the drive's time)
    uint64_t got = 0, drive_ns = 0;
    auto timed = [&](int k) {
      const Loc lc = loc(j.m, j.e, k);
      const auto t0 = clk::now();
      const uint8_t *p = read_range(shards_[static_cast<size_t>(lc.shard)], lc.off, part_bytes(j.m, k), bounce, got);
      drive_ns += ns_since(t0);
      return p;
    };
    const uint8_t *g = timed(0);
    for (int c = 0; c < cards_; ++c) cut_gu(l, c, g, dst_of(j, c) + l.gate);
    const uint8_t *u = timed(1);
    for (int c = 0; c < cards_; ++c) cut_gu(l, c, u, dst_of(j, c) + l.up);
    const uint8_t *d = timed(2);
    devs_[static_cast<size_t>(dev_of(j.m, j.e))]->observe(got, drive_ns);
    for (int c = 0; c < cards_; ++c) {
      uint8_t *dst = dst_of(j, c);
      cut_dn(l, c, d, dst + l.down);
      zero_pad(l, dst);
      if (!hash_.empty()) hash_[key(j.m, j.e) * cards_ + c] = blob_hash(dst, l.stride);
    }
  };
  auto reader = [&] {
    std::unique_ptr<uint8_t, decltype(&std::free)> bounce(static_cast<uint8_t *>(std::aligned_alloc(kPage, bounce_bytes)), &std::free);
    try {
      if (!bounce) fail("cannot allocate the read buffer");
      for (size_t i; !stop && (i = next.fetch_add(1)) < jobs.size();) {
        const Job &j = jobs[i];
        if (!host) {
          std::unique_lock<std::mutex> lk(mu);
          cv_slot.wait(lk, [&] { return stop || j.batch <= freed_upto; });
          if (stop) return;
        }
        do_job(j, bounce.get());
        std::lock_guard<std::mutex> lk(mu);
        if (--left[static_cast<size_t>(j.batch)] == 0) cv_done.notify_all();
      }
    } catch (const std::exception &e) {
      std::lock_guard<std::mutex> lk(mu);
      if (err.empty()) err = e.what();
      stop = true;
      cv_done.notify_all();
      cv_slot.notify_all();
    }
  };

  std::vector<std::thread> pool;
  auto shutdown = [&] {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_slot.notify_all();
    for (auto &t : pool) t.join();
    pool.clear();
  };
  auto free_stage = [&] {
    for (auto *p : stage)
      if (p != nullptr) fab_->release(p);
    stage.clear();
  };
  try {
    const int threads = std::max(1, std::min<int>(opt.threads, static_cast<int>(jobs.size())));
    for (int t = 0; t < threads; ++t) pool.emplace_back(reader);
    for (int b = 0; b < batches; ++b) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return !err.empty() || left[static_cast<size_t>(b)] == 0; });
        if (!err.empty()) fail(err);
      }
      for (size_t i = first[static_cast<size_t>(b)]; i < first[static_cast<size_t>(b) + 1]; ++i)
        stats_.h2d_bytes += static_cast<uint64_t>(cards_) * slots_[static_cast<size_t>(jobs[i].m)].lay.stride;
      if (host) continue;
      for (int c = 0; c < cards_; ++c) {
        // one run never spans two (card, slot) allocations, also when the driver put them next to each other
        std::vector<IqCopyBlob> blobs;
        for (size_t i = first[static_cast<size_t>(b)]; i < first[static_cast<size_t>(b) + 1]; ++i) {
          const Job &j = jobs[i];
          blobs.push_back({j.m, loc_[loc_idx(c, j.m, j.e)], dst_of(j, c), slots_[static_cast<size_t>(j.m)].lay.stride});
        }
        std::vector<l0::Queue::CopyOp> ops;
        for (const IqCopy &o : iq_copy_ops(blobs, kChunk)) ops.push_back({o.dst, o.src, o.bytes});
        const auto t0 = clk::now();
        settle(fab_->copy(static_cast<size_t>(c)), "staging copy of the previous batch");
        stats_.h2d_wait_s += secs(t0);
        fab_->copy(static_cast<size_t>(c)).copy_batch(ops, false);
      }
      {  // the copies of batch b - 1 are done (settled above): its slot is free for batch b + 1
        std::lock_guard<std::mutex> lk(mu);
        freed_upto = b + 1;
      }
      cv_slot.notify_all();
    }
    if (!host) {
      const auto t0 = clk::now();
      for (int c = 0; c < cards_; ++c) settle(fab_->copy(static_cast<size_t>(c)), "last staging copy");
      stats_.h2d_wait_s += secs(t0);
    }
    shutdown();
  } catch (...) {
    shutdown();
    if (!host) {
      try {
        for (int c = 0; c < cards_; ++c) settle(fab_->copy(static_cast<size_t>(c)), "staging copy after an error");
        free_stage();
      } catch (...) {
        stage.clear();  // a copy may still read the staging: leave it allocated
      }
    }
    throw;
  }
  free_stage();
  stats_.read_bytes = read_bytes.load();
  stats_.buffered_reads = buffered.load();
}

// The cold experts' pages into the page cache (MADV_POPULATE_READ: read from the drive when not there), on many
// threads, so that the CPU pool's first use takes no page faults. Order: best rank first (else by m, expert). Stops
// when the populated bytes would leave less than 4 GiB of MemAvailable, or less than 4 GiB below the limit of the
// process's cgroup or an ancestor (iq_cgroup_room). Above that limit the kernel reclaims the cgroup's oldest pages, which
// are the best-ranked experts: UD-IQ4_XS on 2 cards (88 GiB cold) in a 41 GiB unit lost them, and its first prompt step
// passed the CPU pool's wait bound on page reads.
void IqExpertStore::populate_cold(const IqStoreOptions &opt) {
  constexpr int kPopulateRead = 22;  // MADV_POPULATE_READ (Linux 5.14)
  const int E = cfg_.experts;
  std::vector<size_t> cold;
  for (size_t i = 0; i < is_hot_.size(); ++i)
    if (!is_hot_[i]) cold.push_back(i);
  if (!order_key_.empty())
    std::stable_sort(cold.begin(), cold.end(), [&](size_t a, size_t b) { return order_key_[a] > order_key_[b]; });
  const uint64_t avail = mem_available(), room = cgroup_room(), keep = 4ull << 30;
  const uint64_t budget = std::min(avail, room) > keep ? std::min(avail, room) - keep : 0;
  struct Range {
    const uint8_t *p;
    uint64_t n;
  };
  std::vector<Range> ranges;
  uint64_t total = 0;
  for (const size_t i : cold) {
    const int m = static_cast<int>(i / E), e = static_cast<int>(i % E);
    const Slot &s = slots_[static_cast<size_t>(m)];
    const uint64_t n = 2 * s.gu_expert + s.dn_expert;
    if (total + n > budget) break;
    total += n;
    ranges.push_back({map_at(m, e, 0), s.gu_expert});
    ranges.push_back({map_at(m, e, 1), s.gu_expert});
    ranges.push_back({map_at(m, e, 2), s.dn_expert});
  }
  std::atomic<int> errors{0};
  parallel_for(static_cast<int64_t>(ranges.size()), std::max(1, opt.threads), [&](int64_t k) {
    const Range &r = ranges[static_cast<size_t>(k)];
    const uintptr_t a = reinterpret_cast<uintptr_t>(r.p), lo = a & ~uintptr_t(kPage - 1), hi = a + r.n;
    if (::madvise(reinterpret_cast<void *>(lo), hi - lo, kPopulateRead) != 0) errors.fetch_add(1);
  });
  if (errors.load() > 0) std::fprintf(stderr, "iq expert store: MADV_POPULATE_READ failed on %d of %zu ranges\n", errors.load(), ranges.size());
  if (total < stats_.cold_bytes) {
    char rb[48] = "no limit";
    if (room != std::numeric_limits<uint64_t>::max()) std::snprintf(rb, sizeof rb, "%.2f GB", room / 1e9);
    std::fprintf(stderr, "iq expert store: populated %.2f of %.2f GB of cold experts (MemAvailable %.2f GB, room in this cgroup %s; 4 GiB kept); "
                         "the CPU pool reads the other cold experts from the drive at their first use\n",
                 total / 1e9, stats_.cold_bytes / 1e9, avail / 1e9, rb);
  }
  stats_.populated_bytes = total;
}

void IqExpertStore::check(int m, int e, int card) const {
  if (!loaded_) fail("not loaded");
  if (m < 0 || m >= cfg_.layers || e < 0 || e >= cfg_.experts || card < 0 || card >= cards_)
    fail("bad (m, expert, card) = (" + std::to_string(m) + ", " + std::to_string(e) + ", " + std::to_string(card) + ")");
}

const kernels::IqBlobLayout &IqExpertStore::layout(int m) const {
  if (m < 0 || m >= static_cast<int>(slots_.size())) fail("bad m " + std::to_string(m));
  return slots_[static_cast<size_t>(m)].lay;
}

int IqExpertStore::hot_count(int m) const {
  check(m, 0, 0);
  return hot_[static_cast<size_t>(m)];
}

int64_t IqExpertStore::hot_bytes(int card) const {
  check(0, 0, card);
  int64_t s = 0;
  for (int m = 0; m < cfg_.layers; ++m) s += static_cast<int64_t>(hot_[static_cast<size_t>(m)]) * static_cast<int64_t>(slots_[static_cast<size_t>(m)].lay.stride);
  return s;
}

int IqExpertStore::max_cold(int *mp) const {
  check(0, 0, 0);
  int most = -1, at = 0;
  for (int m = 0; m < cfg_.layers; ++m)
    if (cfg_.experts - hot_[static_cast<size_t>(m)] > most) most = cfg_.experts - hot_[static_cast<size_t>(m)], at = m;
  if (mp != nullptr) *mp = at;
  return most;
}

bool IqExpertStore::hot(int m, int e) const {
  check(m, e, 0);
  return is_hot_[key(m, e)] != 0;
}

const uint8_t *IqExpertStore::card_blob(int m, int e, int card) const {
  check(m, e, card);
  return loc_[loc_idx(card, m, e)];
}

// One card's view of an expert whose gate, up and down data (all cards, as in the GGUF) start at these addresses.
kernels::IqExpertView IqExpertStore::view_of(int m, int card, const uint8_t *gate, const uint8_t *up, const uint8_t *down) const {
  const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
  const size_t gu_card = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  kernels::IqExpertView v;
  v.gate = gate + card * gu_card;
  v.up = up + card * gu_card;
  v.down = down + static_cast<size_t>(l.dn_first(card)) * kernels::iq_block_bytes(l.dn);
  v.dn_stride = static_cast<uint32_t>(l.inter / 256 * kernels::iq_block_bytes(l.dn));
  return v;
}

kernels::IqExpertView IqExpertStore::cold_view(int m, int e, int card) const {
  check(m, e, card);
  const Slot &s = slots_[static_cast<size_t>(m)];
  (void)s;
  return view_of(m, card, map_at(m, e, 0), map_at(m, e, 1), map_at(m, e, 2));
}

// ---- the direct cache (the header comment) ------------------------------------------------------------------------

IqExpertStore::DirectParts IqExpertStore::direct_parts(int m, int e) const {
  DirectParts p;
  uint64_t at = 0;
  for (int k = 0; k < 3; ++k) {
    const Loc l = loc(m, e, k);
    const uint64_t per = part_bytes(m, k), a = l.off;
    p.shard[k] = l.shard;
    if (stripe_) {  // a record: each part starts on a border and is padded to the next one; the file holds the padding
      p.lo[k] = a;
      p.len[k] = iq_stripe_pad(per);
      p.lead[k] = 0;
      p.need[k] = p.len[k];
    } else {
      p.lo[k] = a & ~(kPage - 1);
      p.len[k] = ((a + per + kPage - 1) & ~(kPage - 1)) - p.lo[k];
      p.lead[k] = a - p.lo[k];
      p.need[k] = p.lead[k] + per;
    }
    p.at[k] = at;
    at += p.len[k];
  }
  return p;
}

void IqExpertStore::direct_setup(const IqStoreOptions &opt) {
  const std::optional<std::string_view> on = util::env_text("XEN_DIRECT_LRU");
  if (on == "0") return;
  const bool force = on == "1";
  uint64_t slot = 0, cold = 0;
  for (size_t m = 0; m < slots_.size(); ++m) {
    // a range that starts off a 4 KiB border takes one page more than its bytes
    const auto pages = [](uint64_t n) { return ((n + kPage - 1) & ~(kPage - 1)) + kPage; };
    slot = std::max(slot, 2 * pages(slots_[m].gu_expert) + pages(slots_[m].dn_expert));
    cold += static_cast<uint64_t>(cfg_.experts - hot_[m]);
  }
  constexpr uint64_t kRoomKeep = 10ull << 30, kAvailKeep = 22ull << 30;
  const uint64_t room = cgroup_room(), avail = mem_available();
  uint64_t bytes = std::min(room > kRoomKeep ? room - kRoomKeep : 0, avail > kAvailKeep ? avail - kAvailKeep : 0);
  const double gib = util::env_real("XEN_DIRECT_CACHE_GIB").value_or(0);
  const bool fixed = gib > 0;
  if (fixed) bytes = static_cast<uint64_t>(gib * static_cast<double>(1ull << 30));
  bytes -= std::min(bytes, opt.host_reserve_bytes);
  if (opt.direct_full && (cold == 0 || full_setup(opt, bytes, cold * slot))) return;
  // the cold experts fit the page cache: the map (direct_full: the full slab did not fit, so the cache of slots)
  if (!force && !opt.direct_full && stats_.cold_bytes <= bytes) return;
  const uint64_t n = std::min(bytes / slot, cold);
  const double g = static_cast<double>(1ull << 30);
  if (n < (force ? 1u : 256u)) {  // not forced: a cache below 256 experts (4 requests of 64) is no gain over the map
    std::fprintf(stderr, "iq store: direct cache off: %.2f GiB hold %llu experts (cgroup room %.2f GiB, MemAvailable %.2f GiB)\n",
                 static_cast<double>(bytes) / g, static_cast<unsigned long long>(n),
                 room == std::numeric_limits<uint64_t>::max() ? -1.0 : static_cast<double>(room) / g, static_cast<double>(avail) / g);
    return;
  }
  // NORESERVE: a page takes memory at its first read from the drive, not here
  void *p = ::mmap(nullptr, n * slot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) fail("cannot map " + std::to_string(n * slot) + " bytes for the direct cache");
  slab_ = static_cast<uint8_t *>(p), slab_bytes_ = n * slot, dslot_bytes_ = slot, dslots_n_ = static_cast<int>(n);
  dslots_ = std::make_unique<DirectSlot[]>(n);
  dslot_of_.assign(is_hot_.size(), -1);
  for (int s = dslots_n_ - 1; s >= 0; --s) dfree_.push_back(s);
  direct_ = true;
  start_readers(opt);  // XEN_DIRECT_READERS (default 4: 5,532 MB/s, longest read 17 ms, core5), for each drive when striped
  std::fprintf(stderr, "iq store: direct cache on: %d slots x %llu B = %.2f GiB (%s; cgroup room %.2f GiB - 10, MemAvailable %.2f GiB - 22), "
                       "%d O_DIRECT readers, %llu cold experts of %.2f GiB\n",
               dslots_n_, static_cast<unsigned long long>(slot), static_cast<double>(slab_bytes_) / g, fixed ? "XEN_DIRECT_CACHE_GIB" : "auto",
               room == std::numeric_limits<uint64_t>::max() ? -1.0 : static_cast<double>(room) / g, static_cast<double>(avail) / g, dreaders_n_,
               static_cast<unsigned long long>(cold), static_cast<double>(stats_.cold_bytes) / g);
}

// The full slab (the header comment): an extent for each cold expert and the spare extents, then the read of every cold
// expert. false: the extents do not fit `bound`. one_size_bytes: what slots of the largest expert's size would take.
bool IqExpertStore::full_setup(const IqStoreOptions &opt, uint64_t bound, uint64_t one_size_bytes) {
  const int L = cfg_.layers, E = cfg_.experts;
  const double g = static_cast<double>(1ull << 30);
  dclass_.assign(static_cast<size_t>(L), 0);
  for (int m = 0; m < L; ++m)
    for (int e = 0; e < E; ++e) {
      const DirectParts p = direct_parts(m, e);
      dclass_[static_cast<size_t>(m)] = std::max<size_t>(dclass_[static_cast<size_t>(m)], p.len[0] + p.len[1] + p.len[2]);
    }
  std::vector<size_t> sizes(dclass_);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  uint64_t need = 0;
  int cold = 0;
  for (int m = 0; m < L; ++m) {
    need += static_cast<uint64_t>(E - hot_[static_cast<size_t>(m)]) * dclass_[static_cast<size_t>(m)];
    cold += E - hot_[static_cast<size_t>(m)];
  }
  const uint64_t cold_bytes = need;
  for (const size_t z : sizes) need += static_cast<uint64_t>(opt.spares) * z;
  if (need > bound) {
    std::fprintf(stderr, "iq store: full slab off: %d cold experts and %d spare extents for each of %zu sizes take %.2f GiB, the cache's size is %.2f GiB "
                         "(XEN_DIRECT_CACHE_GIB, or cgroup room - 10 GiB and MemAvailable - 22 GiB; less %.2f GiB reserved): the cache of slots\n",
                 cold, opt.spares, sizes.size(), static_cast<double>(need) / g, static_cast<double>(bound) / g, static_cast<double>(opt.host_reserve_bytes) / g);
    return false;
  }
  // NORESERVE: a page takes memory at its first read from the drive, not here
  void *p = ::mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) fail("cannot map " + std::to_string(need) + " bytes for the full slab");
  slab_ = static_cast<uint8_t *>(p), slab_bytes_ = need, dslot_bytes_ = sizes.back();
  dslots_n_ = cold + opt.spares * static_cast<int>(sizes.size());
  dslots_ = std::make_unique<DirectSlot[]>(static_cast<size_t>(dslots_n_));
  dext_off_.resize(static_cast<size_t>(dslots_n_)), dext_bytes_.resize(static_cast<size_t>(dslots_n_));
  dslot_of_.assign(is_hot_.size(), -1);
  size_t at = 0;
  int s = 0;
  std::vector<int> order;
  for (int m = 0; m < L; ++m)
    for (int e = 0; e < E; ++e) {
      if (is_hot_[key(m, e)]) continue;
      dext_off_[static_cast<size_t>(s)] = at, dext_bytes_[static_cast<size_t>(s)] = dclass_[static_cast<size_t>(m)];
      dslots_[s].key = static_cast<int64_t>(key(m, e)), dslots_[s].pins = 1;  // the read's pin (direct_reader ends it)
      dslot_of_[key(m, e)] = s;
      order.push_back(s);
      at += dclass_[static_cast<size_t>(m)], ++s;
    }
  for (const size_t z : sizes)
    for (int i = 0; i < opt.spares; ++i) {
      dext_off_[static_cast<size_t>(s)] = at, dext_bytes_[static_cast<size_t>(s)] = z;
      dfree_.push_back(s);
      at += z, ++s;
    }
  if (!order_key_.empty())
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return order_key_[static_cast<size_t>(dslots_[a].key)] > order_key_[static_cast<size_t>(dslots_[b].key)]; });
  dfull_ = direct_ = true;
  // XEN_IQ_DN_PACK (default on; 0 = off): an extent holds its expert's down data as [card][output row][the card's bytes
  // of the row] in place of the GGUF order [output row][card], in the slots where the cards' parts tile a row (h_pad 0:
  // GLM). A card's pool then reads its rows next to each other: stride 272 B in place of 1,088 B (iq4_xs on 4 cards),
  // 420 B in place of 1,680 B (q6_k). The same bytes in the same memory: the readers repack each expert in place before
  // its `ready`. 0: every extent keeps the GGUF order, and a pin's view has the map's stride.
  dpack_ = util::env_unless_zero("XEN_IQ_DN_PACK");
  const auto t0 = clk::now();
  start_readers(opt);
  {
    std::unique_lock<std::mutex> lk(dmu_);
    dwarm_out_ = cold;
    for (const int x : order) {
      DirectSlot &d = dslots_[x];
      d.gen = 1, d.claimed = false, d.warm_queued = true;
      direct_submit({x, false, true, d.gen}, static_cast<size_t>(d.key), false);
    }
    ddone_cv_.wait(lk, [&] { return dwarm_out_ == 0; });  // a failed read ends the process (direct_run)
  }
  warm_ns_ = ns_since(t0);
  dready_calls_ = dread_calls_, dready_bytes_ = dread_bytes_;
  const double sec = static_cast<double>(warm_ns_.load()) * 1e-9;
  std::fprintf(stderr, "iq store: full slab on: %d cold experts in %.2f GiB of extents (%.2f GiB of GGUF bytes; slots of one size would take %.2f GiB), "
                       "%d spare extents (%.3f GiB), cache size %.2f GiB; all read in %.1f s with %d O_DIRECT readers (%.0f MB/s, %llu ranges buffered)\n",
               cold, static_cast<double>(cold_bytes) / g, static_cast<double>(stats_.cold_bytes) / g, static_cast<double>(one_size_bytes) / g,
               static_cast<int>(dfree_.size()), static_cast<double>(need - cold_bytes) / g, static_cast<double>(bound) / g, sec, dreaders_n_,
               sec > 0 ? static_cast<double>(dready_bytes_) * 1e-6 / sec : 0.0, static_cast<unsigned long long>(dbuffered_.load()));
  int packed = 0;
  for (int m = 0; m < L; ++m) packed += dn_packed(m) ? 1 : 0;
  std::fprintf(stderr, "iq store: full slab: down rows packed by card in %d of %d slots (XEN_IQ_DN_PACK)\n", packed, L);
  return true;
}

void IqExpertStore::direct_stop() {
  {
    std::lock_guard<std::mutex> lk(dmu_);
    dstop_ = true;
  }
  ddone_cv_.notify_all();
  for (auto &d : devs_) d->pool.reset();  // queued reads find dstop_ and do nothing; a read in flight ends first
}

// The direct cache's reader pools. One drive (the GGUF in place): XEN_DIRECT_READERS threads (default 4). Stripes: io_threads
// over all drives in proportion to their weights (at least 1 each), else XEN_DIRECT_READERS (default 4) for each drive.
void IqExpertStore::start_readers(const IqStoreOptions &opt) {
  const std::optional<long long> rd = util::env_int("XEN_DIRECT_READERS");
  const int each = rd ? static_cast<int>(std::clamp(*rd, 1LL, 64LL)) : 4;
  const size_t D = devs_.size();
  std::vector<int> n(D, each);
  if (D > 1 && opt.stripe.io_threads > 0) {
    double w = 0;
    for (const auto &d : devs_) w += d->weight;
    for (size_t i = 0; i < D; ++i) n[i] = std::max(1, static_cast<int>(std::lround(opt.stripe.io_threads * devs_[i]->weight / w)));
  } else if (D == 1 && opt.stripe.io_threads > 0) {
    n[0] = opt.stripe.io_threads;
  }
  dreaders_n_ = 0;
  for (size_t i = 0; i < D; ++i) {
    devs_[i]->pool = std::make_unique<model::KvIoPool>(n[i]);
    if (devs_[i]->pool->threads() < 1) fail("cannot start the direct cache's reader threads");
    devs_[i]->readers = devs_[i]->pool->threads();
    dreaders_n_ += devs_[i]->readers;
  }
}

// One expert into a slot (or a buffer of a slot's size): its three ranges, each one O_DIRECT pread from the 4 KiB border
// below its first byte to the border above its last (the ranges of a stripe record follow each other: one pread). The read
// of a shard's last range ends at the file's end (short).
bool IqExpertStore::direct_read(int m, int e, uint8_t *buf) const {
  const DirectParts p = direct_parts(m, e);
  ++dread_calls_;
  const int di = dev_of(m, e);
  Dev &dv = *devs_[static_cast<size_t>(di)];
  dv.inflight.fetch_add(1);
  if (read_hook_) read_hook_(di);
  const auto t_all = clk::now();
  uint64_t bytes = 0;
  for (int k = 0; k < 3;) {
    int j = k;  // ranges k..j are one read: the same file, one after the other in the file and in the slot, whole
    uint64_t len = p.len[k];
    while (j < 2 && p.shard[j + 1] == p.shard[k] && p.lo[j + 1] == p.lo[j] + p.len[j] && p.at[j + 1] == p.at[j] + p.len[j] && p.need[j] == p.len[j]) len += p.len[++j];
    const uint64_t need = len - p.len[j] + p.need[j];
    const Shard &sh = shards_[static_cast<size_t>(p.shard[k])];
    const auto t0 = clk::now();
    uint64_t got = 0;
    bool ok = sh.fd_direct >= 0;
    while (ok && got < need) {
      const ssize_t r = ::pread(sh.fd_direct, buf + p.at[k] + got, len - got, static_cast<off_t>(p.lo[k] + got));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) ok = false;
      else got += static_cast<uint64_t>(r);
    }
    if (ok) dread_bytes_ += got;
    else {  // O_DIRECT refused here (tmpfs), or not asked for: a buffered read of the same range
      if (direct_io_) ++dbuffered_, dv.buffered.fetch_add(1);
      for (got = 0; got < need;) {
        const ssize_t r = ::pread(sh.fd, buf + p.at[k] + got, need - got, static_cast<off_t>(p.lo[k] + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
          dv.inflight.fetch_sub(1);
          return false;
        }
        got += static_cast<uint64_t>(r);
      }
    }
    bytes += got;
    const uint64_t ns = ns_since(t0);
    for (uint64_t was = dmax_ns_.load(std::memory_order_relaxed); ns > was && !dmax_ns_.compare_exchange_weak(was, ns, std::memory_order_relaxed);) {
    }
    k = j + 1;
  }
  dv.inflight.fetch_sub(1);
  dv.observe(bytes, ns_since(t_all));
  return true;
}

// The job of one read, on a thread of its drive's pool. A job that was promoted (pin: a request waits for a read-ahead)
// has a second task in the first lane; whichever runs first takes the job (`claimed`), the other finds it taken, or the
// slot given to another expert (`gen`), and does nothing.
void IqExpertStore::direct_run(const DirectJob &j) {
  const size_t E = static_cast<size_t>(cfg_.experts);
  size_t k = 0;
  {
    std::lock_guard<std::mutex> lk(dmu_);
    DirectSlot &d = dslots_[j.slot];
    if (dstop_ || d.gen != j.gen || d.claimed || d.ready.load(std::memory_order_relaxed) != 0) return;
    d.claimed = true, d.warm_queued = false;
    k = static_cast<size_t>(d.key);
    if (dinflight_++ == 0) dbusy_t0_ = clk::now();
  }
  const int m = static_cast<int>(k / E), e = static_cast<int>(k % E);
  if (!direct_read(m, e, dslot_ptr(j.slot))) {
    // The CPU pool's workers wait for this expert and have no other source: as a failed read under the map (SIGBUS)
    std::fprintf(stderr, "iq store: direct cache: the read of slot %d expert %d failed (%s)\n", m, e, std::strerror(errno));
    std::abort();
  }
  if (dn_packed(m)) {
    const DirectParts dp = direct_parts(m, e);
    pack_dn(slots_[static_cast<size_t>(m)].lay, dslot_ptr(j.slot) + dp.at[2] + dp.lead[2]);
  }
  {
    std::lock_guard<std::mutex> lk(dmu_);
    DirectSlot &d = dslots_[j.slot];
    d.ready.store(1, std::memory_order_release);
    if (!j.hold) --d.pins;
    const Slot &s = slots_[static_cast<size_t>(m)];
    if (j.warm) {
      --dwarm_out_, ++dwarm_experts_;
      warm_bytes_ += 2 * s.gu_expert + s.dn_expert;
    } else if (!j.hold) {
      prefetch_bytes_ += 2 * s.gu_expert + s.dn_expert;  // the exchange's read (prefetch): off the step path
    }
    ++dreads_;
    if (--dinflight_ == 0) dbusy_ns_ += ns_since(dbusy_t0_);
  }
  ddone_cv_.notify_all();
}

// dmu_ held. The job on the pool of the drive that holds expert `key`. A first-lane job (a pin's or the exchange's read)
// runs before the read-ahead's.
void IqExpertStore::direct_submit(const DirectJob &j, size_t key, bool first) {
  const size_t E = static_cast<size_t>(cfg_.experts);
  devs_[static_cast<size_t>(dev_of(static_cast<int>(key / E), static_cast<int>(key % E)))]->pool->submit([this, j] { direct_run(j); }, first);
}

// dmu_ held. The clock: a slot that nobody holds and whose counter is 0 goes; the hand lowers the other counters on its
// way. scan: the slot with the lowest counter that nobody holds goes, and no counter falls. A prompt's reads enter with
// counter 0, so they reuse each other's slots and take a decode expert only while all their own slots are held.
int IqExpertStore::direct_victim(bool scan, bool free_only) {
  if (!dfree_.empty()) {
    const int s = dfree_.back();
    dfree_.pop_back();
    return s;
  }
  if (free_only) return -1;
  const int n = dslots_n_;
  const auto idle = [](const DirectSlot &d) { return d.pins == 0 && d.ready.load(std::memory_order_relaxed) != 0; };
  int found = -1;
  for (int i = 0; scan && i < n && (found < 0 || dslots_[found].ref > 0); ++i) {
    const int s = (dhand_ + i) % n;
    if (idle(dslots_[s]) && (found < 0 || dslots_[s].ref < dslots_[found].ref)) found = s;
  }
  for (int i = 0; !scan && found < 0 && i < 3 * n; ++i) {  // 3 rounds: a counter of 2 is at 0 after two
    const int s = (dhand_ + i) % n;
    DirectSlot &d = dslots_[s];
    if (!idle(d)) continue;
    if (d.ref > 0) --d.ref;
    else found = s;
  }
  if (found < 0) return -1;
  dhand_ = (found + 1) % n;
  dslot_of_[static_cast<size_t>(dslots_[found].key)] = -1;
  dslots_[found].key = -1;
  ++devictions_;
  return found;
}

// dmu_ held. A slot for expert k, which the cache does not hold, with one pin (hold: until the caller's unpin; else until
// the read ends), and its read in a queue. -1: no slot.
int IqExpertStore::direct_insert(size_t k, DirectUse use, bool hold) {
  const int s = direct_victim(use == DirectUse::scan, use == DirectUse::warm);
  if (s < 0) return -1;
  DirectSlot &d = dslots_[s];
  d.key = static_cast<int64_t>(k), d.pins = 1, d.ref = use == DirectUse::scan ? 0 : use == DirectUse::warm ? 2 : 1;
  d.ready.store(0, std::memory_order_relaxed);
  ++d.gen, d.claimed = false, d.warm_queued = use == DirectUse::warm;
  dslot_of_[k] = s;
  if (use == DirectUse::warm) ++dwarm_out_;
  direct_submit({s, hold, use == DirectUse::warm, d.gen}, k, use != DirectUse::warm);
  return s;
}

kernels::IqPin IqExpertStore::pin(uint64_t h, int card) {
  if ((h >> 63) == 0) fail("pin: not an expert handle");
  const int m = static_cast<int>((h >> 32) & 0x7FFFFFFFu), e = static_cast<int>(h & 0xFFFFFFFFu);
  kernels::IqPin p;
  p.view = cold_view(m, e, card);  // (checks m, e, card) cache off, or every slot held: the map
  if (!direct_) return p;
  const bool scan = scan_.load(std::memory_order_relaxed);
  int s = -1;
  {
    std::lock_guard<std::mutex> lk(dmu_);
    const size_t k = key(m, e);
    s = dslot_of_[k];
    if (s >= 0) {
      DirectSlot &d = dslots_[s];
      ++d.pins;
      if (d.ready.load(std::memory_order_relaxed) != 0) {
        ++dhits_;
        if (!scan) d.ref = 2;  // not for the other cards' pins of one miss: that expert keeps its 1
      } else {
        ++dshared_;
        // its read waits in the read-ahead lane: a second task for it in the first lane (the first to run takes the job)
        if (d.warm_queued && !d.claimed) {
          d.warm_queued = false;
          direct_submit({s, false, true, d.gen}, k, true);
        }
      }
    } else if (!dfull_ && (s = direct_insert(k, scan ? DirectUse::scan : DirectUse::decode, true)) >= 0) ++dmisses_;
    else ++doverflow_;  // full slab: a hot expert has no extent
  }
  if (s < 0) return p;
  const DirectParts dp = direct_parts(m, e);
  const uint8_t *b = dslot_ptr(s);
  p.view = view_of(m, card, b + dp.at[0] + dp.lead[0], b + dp.at[1] + dp.lead[1], b + dp.at[2] + dp.lead[2]);
  if (dn_packed(m)) {  // this card's rows, one after the other
    p.view.down = b + dp.at[2] + dp.lead[2] + static_cast<size_t>(card) * dn_card_bytes(m);
    p.view.dn_stride = static_cast<uint32_t>(slots_[static_cast<size_t>(m)].lay.dn_row_bytes());
  }
  p.ready = &dslots_[s].ready, p.slot = s;
  return p;
}

void IqExpertStore::unpin(int slot) {
  if (slot < 0 || slot >= dslots_n_) fail("unpin: not a slot of the direct cache");
  std::lock_guard<std::mutex> lk(dmu_);
  --dslots_[slot].pins;
}

IqDirectStats IqExpertStore::direct_stats(bool take_max) const {
  IqDirectStats s;
  if (!direct_) return s;
  std::lock_guard<std::mutex> lk(dmu_);
  s.on = true, s.slots = dslots_n_, s.free_slots = static_cast<int>(dfree_.size()), s.readers = dreaders_n_, s.slot_bytes = dslot_bytes_;
  s.hits = dhits_, s.shared = dshared_, s.misses = dmisses_, s.overflow = doverflow_, s.evictions = devictions_, s.reads = dreads_;
  s.read_bytes = dread_bytes_, s.buffered = dbuffered_, s.warm_experts = dwarm_experts_;
  s.busy_s = static_cast<double>(dbusy_ns_ + (dinflight_ > 0 ? ns_since(dbusy_t0_) : 0)) * 1e-9;
  s.max_read_ms = static_cast<double>(take_max ? dmax_ns_.exchange(0) : dmax_ns_.load()) * 1e-6;
  s.full = dfull_, s.slab_bytes = slab_bytes_, s.backs = dbacks_;
  if (dfull_) s.late_reads = dread_calls_ - dready_calls_, s.late_read_bytes = dread_bytes_ - dready_bytes_;
  return s;
}

std::string IqExpertStore::full_line() const {
  const IqDirectStats s = direct_stats();
  if (!s.full) return "full slab: off";
  char b[400];
  std::snprintf(b, sizeof b, "full slab: %d extents (%d spare) in %.2f GiB; after load: %llu experts read from the drive (%llu B), "
                             "%llu pins through the map, %llu experts back from VRAM; %llu pins from the slab",
                s.slots, s.free_slots, static_cast<double>(s.slab_bytes) / static_cast<double>(1ull << 30),
                static_cast<unsigned long long>(s.late_reads), static_cast<unsigned long long>(s.late_read_bytes),
                static_cast<unsigned long long>(s.overflow), static_cast<unsigned long long>(s.backs), static_cast<unsigned long long>(s.hits));
  return b;
}

int IqExpertStore::back_take(int m) {
  check(m, 0, 0);
  if (!dfull_) return -1;
  std::lock_guard<std::mutex> lk(dmu_);
  for (size_t i = 0; i < dfree_.size(); ++i) {
    const int s = dfree_[i];
    if (dext_bytes_[static_cast<size_t>(s)] != dclass_[static_cast<size_t>(m)] || dslots_[s].pins != 0) continue;  // the spare rule
    dfree_.erase(dfree_.begin() + static_cast<std::ptrdiff_t>(i));
    dslots_[s].ready.store(0, std::memory_order_relaxed);
    return s;
  }
  return -1;
}

void IqExpertStore::back_fill(int m, int e, int extent, const uint8_t *const *blobs) {
  check(m, e, 0);
  if (!dfull_ || extent < 0 || extent >= dslots_n_ || dext_bytes_[static_cast<size_t>(extent)] != dclass_[static_cast<size_t>(m)] || blobs == nullptr)
    fail("back_fill: not an extent of slot " + std::to_string(m));
  const DirectParts dp = direct_parts(m, e);
  const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
  uint8_t *b = dslot_ptr(extent);
  for (int c = 0; c < cards_; ++c) {
    uncut_gu(l, c, blobs[c] + l.gate, b + dp.at[0] + dp.lead[0]);
    uncut_gu(l, c, blobs[c] + l.up, b + dp.at[1] + dp.lead[1]);
    if (dn_packed(m)) std::memcpy(b + dp.at[2] + dp.lead[2] + static_cast<size_t>(c) * dn_card_bytes(m), blobs[c] + l.down, dn_card_bytes(m));
    else uncut_dn(l, c, blobs[c] + l.down, b + dp.at[2] + dp.lead[2]);
  }
  ++dbacks_;
}

bool IqExpertStore::gather_cards(int m, int e, uint8_t *const *dst) {
  check(m, e, 0);
  if (!direct_) {
    for (int c = 0; c < cards_; ++c) gather(m, e, c, dst[c]);
    return true;
  }
  int s = -1;
  {
    std::unique_lock<std::mutex> lk(dmu_);
    s = dslot_of_[key(m, e)];
    if (s >= 0) {
      DirectSlot &d = dslots_[s];
      ++d.pins;
      d.ref = 0;  // it goes to VRAM: the first slot to go
      ddone_cv_.wait(lk, [&] { return dstop_ || d.ready.load(std::memory_order_relaxed) != 0; });
      if (d.ready.load(std::memory_order_relaxed) == 0) {
        --d.pins;
        return false;
      }
    }
  }
  struct Free {
    void operator()(uint8_t *p) const { std::free(p); }
  };
  thread_local std::unique_ptr<uint8_t, Free> tmp;
  thread_local size_t tmp_bytes = 0;
  const uint8_t *b = s >= 0 ? dslot_ptr(s) : nullptr;
  if (b == nullptr) {
    if (tmp_bytes < dslot_bytes_) {
      tmp.reset(static_cast<uint8_t *>(std::aligned_alloc(kPage, dslot_bytes_)));
      tmp_bytes = tmp ? dslot_bytes_ : 0;
    }
    if (!tmp || !direct_read(m, e, tmp.get())) return false;
    b = tmp.get();
    prefetch_bytes_ += 2 * slots_[static_cast<size_t>(m)].gu_expert + slots_[static_cast<size_t>(m)].dn_expert;  // as prefetch
  }
  const DirectParts dp = direct_parts(m, e);
  const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
  for (int c = 0; c < cards_; ++c) {
    cut_gu(l, c, b + dp.at[0] + dp.lead[0], dst[c] + l.gate);
    cut_gu(l, c, b + dp.at[1] + dp.lead[1], dst[c] + l.up);
    // an extent's packed down data = the card blobs' down sections; the read buffer (s < 0) has the GGUF order
    if (s >= 0 && dn_packed(m)) std::memcpy(dst[c] + l.down, b + dp.at[2] + dp.lead[2] + static_cast<size_t>(c) * dn_card_bytes(m), dn_card_bytes(m));
    else cut_dn(l, c, b + dp.at[2] + dp.lead[2], dst[c] + l.down);
    zero_pad(l, dst[c]);
  }
  if (s >= 0) unpin(s);
  return true;
}

kernels::IqExpertView IqExpertStore::resolve(uint64_t h, int card) const {
  if ((h >> 63) == 0) fail("resolve: not an expert handle");
  return cold_view(static_cast<int>((h >> 32) & 0x7FFFFFFFu), static_cast<int>(h & 0xFFFFFFFFu), card);
}

void IqExpertStore::relocate(int m, int e, uint8_t *const *to, bool hot, int extent) {
  check(m, e, 0);
  if (hot && to == nullptr) fail("relocate: a hot expert needs its card blobs");
  if (dfull_) {
    std::lock_guard<std::mutex> lk(dmu_);
    const size_t k = key(m, e);
    const int s = dslot_of_[k];
    if (hot && s >= 0) {  // the extent is a spare from now; ready stays 1 for the pins that still read it
      dslots_[s].key = -1, dslot_of_[k] = -1;
      dfree_.push_back(s);
    } else if (!hot) {
      if (s >= 0 || extent < 0 || extent >= dslots_n_ || dslots_[extent].key != -1 || dext_bytes_[static_cast<size_t>(extent)] != dclass_[static_cast<size_t>(m)] ||
          std::find(dfree_.begin(), dfree_.end(), extent) != dfree_.end())
        fail("relocate: full slab: the leaving expert needs an extent from back_take, written by back_fill");
      dslots_[extent].key = static_cast<int64_t>(k), dslots_[extent].pins = 0, dslots_[extent].ref = 0;
      dslots_[extent].ready.store(1, std::memory_order_release);
      dslot_of_[k] = extent;
    }
  }
  for (int c = 0; c < cards_; ++c) loc_[loc_idx(c, m, e)] = hot ? to[c] : nullptr;
  uint8_t &f = is_hot_[key(m, e)];
  if ((f != 0) != hot) hot_[static_cast<size_t>(m)] += hot ? 1 : -1;
  f = hot ? 1 : 0;
  moved_ = true;
}

void IqExpertStore::gather(int m, int e, int card, uint8_t *dst) const {
  check(m, e, card);
  const Slot &s = slots_[static_cast<size_t>(m)];
  const kernels::IqBlobLayout &l = s.lay;
  cut_gu(l, card, map_at(m, e, 0), dst + l.gate);
  cut_gu(l, card, map_at(m, e, 1), dst + l.up);
  cut_dn(l, card, map_at(m, e, 2), dst + l.down);
  zero_pad(l, dst);
}

// The blob of this store that starts at p on this card: its stride, its index in its allocation, and an id that is the
// same for the same blob on every card. false: p is not the start of a blob.
bool IqExpertStore::blob_of(const uint8_t *p, int card, size_t *stride, size_t *index, int64_t *id) const {
  const int L = cfg_.layers;
  auto in = [&](const uint8_t *base, size_t z, int n, int64_t group) {
    if (base == nullptr || p < base || p >= base + static_cast<size_t>(n) * z) return false;
    const size_t off = static_cast<size_t>(p - base);
    if (off % z != 0) return false;
    *stride = z, *index = off / z, *id = (group << 32) | static_cast<int64_t>(off / z);
    return true;
  };
  for (int m = 0; m < L; ++m)
    if (in(dev_[static_cast<size_t>(card) * L + m], slots_[static_cast<size_t>(m)].lay.stride, alloc_n_[static_cast<size_t>(m)], m)) return true;
  for (size_t k = 0; k < spare_pools_.size(); ++k)
    if (in(spare_pools_[k].base[static_cast<size_t>(card)], spare_pools_[k].stride, spare_pools_[k].count, L + static_cast<int64_t>(k))) return true;
  return false;
}

bool IqExpertStore::spare_take(int m, uint8_t **to) {
  check(m, 0, 0);
  if (to == nullptr) fail("spare_take: to is null");
  const size_t S = slots_[static_cast<size_t>(m)].lay.stride;
  size_t best = free_.size();
  for (size_t i = 0; i < free_.size(); ++i)
    if (free_[i].stride >= S && (best == free_.size() || free_[i].stride < free_[best].stride)) best = i;
  if (best == free_.size()) return false;
  for (int c = 0; c < cards_; ++c) to[c] = free_[best].p[static_cast<size_t>(c)];
  free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(best));
  return true;
}

void IqExpertStore::spare_put(int m, uint8_t *const *blobs) {
  check(0, 0, 0);
  const std::string where = "spare_put (m " + std::to_string(m) + "): ";
  if (blobs == nullptr) fail(where + "blobs is null");
  FreeBlob f;
  int64_t id0 = -1;
  for (int c = 0; c < cards_; ++c) {
    size_t z = 0, idx = 0;
    int64_t id = 0;
    if (!blob_of(blobs[c], c, &z, &idx, &id)) fail(where + "card " + std::to_string(c) + ": not the start of a blob of this store");
    if (c == 0) id0 = id, f.stride = z;
    else if (id != id0) fail(where + "the cards' blobs are not the same blob index");
    f.p.push_back(blobs[c]);
  }
  for (const FreeBlob &x : free_)
    if (x.p[0] == f.p[0]) fail(where + "the blob is free already");
  for (size_t i = 0; i < is_hot_.size(); ++i)
    if (loc_[i] == f.p[0]) fail(where + "a hot expert uses the blob (m " + std::to_string(i / cfg_.experts) + ", expert " +
                                std::to_string(i % cfg_.experts) + ")");
  free_.push_back(std::move(f));
}

int IqExpertStore::spares_free(int64_t stride) const {
  int n = 0;
  for (const FreeBlob &x : free_)
    if (stride < 0 || x.stride == static_cast<size_t>(stride)) ++n;
  return n;
}

bool IqExpertStore::prefetch(int m, int e) {
  check(m, e, 0);
  if (direct_) {
    std::lock_guard<std::mutex> lk(dmu_);
    if (!dfull_ && dslot_of_[key(m, e)] < 0) direct_insert(key(m, e), DirectUse::exchange, false);
    return true;
  }
  const auto t0 = clk::now();
  const bool ok = read_ahead(m, e);
  const Slot &s = slots_[static_cast<size_t>(m)];
  prefetch_bytes_ += 2 * s.gu_expert + s.dn_expert;
  prefetch_ns_ += ns_since(t0);
  return ok;
}

int IqExpertStore::advise_cold_max() {
  static const int cap = static_cast<int>(std::max(0LL, util::env_int("XEN_COLD_PREFETCH_MAX").value_or(16)));
  return cap;
}

int IqExpertStore::advise_cold(const uint64_t *handles, int n) const { return !direct_ && advise_ && advise_->post(handles, n) ? n : 0; }

void IqExpertStore::advise_cold_now(const uint64_t *handles, int n) const {
  const int cap = advise_cold_max();
  // The cards of one step send the same list within a fraction of a ms. A later step that names the expert again
  // finds its pages in the page cache (mincore), so a longer window only loses a re-read of evicted pages.
  constexpr uint64_t kWindowMs = 50;
  thread_local std::vector<unsigned char> vec;
  const auto now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(clk::now().time_since_epoch()).count());
  int advised = 0;
  for (int i = 0; i < n && advised < cap; ++i) {
    const int m = static_cast<int>((handles[i] >> 32) & 0x7FFFFFFFu), e = static_cast<int>(handles[i] & 0xFFFFFFFFu);
    check(m, e, 0);
    std::atomic<uint64_t> &last = advised_ms_[key(m, e)];
    uint64_t was = last.load(std::memory_order_relaxed);
    if (was + kWindowMs > now || !last.compare_exchange_strong(was, now, std::memory_order_relaxed)) continue;  // another card has it
    const Slot &s = slots_[static_cast<size_t>(m)];
    Loc lc[3];
    uint64_t lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      lc[k] = loc(m, e, k);
      const uint64_t a = lc[k].off;
      lo[k] = a & ~(kPage - 1), hi[k] = (a + part_bytes(m, k) + kPage - 1) & ~(kPage - 1);
    }
    bool cached = true;
    for (int k = 0; k < 3 && cached; ++k) {
      const Shard &sh = shards_[static_cast<size_t>(lc[k].shard)];
      vec.resize((hi[k] - lo[k]) / kPage);
      cached = sh.mincore_ok && ::mincore(sh.map + lo[k], hi[k] - lo[k], vec.data()) == 0 &&
               std::all_of(vec.begin(), vec.end(), [](unsigned char b) { return (b & 1) != 0; });
    }
    if (cached) continue;
    for (int k = 0; k < 3; ++k)  // 128 KiB calls: one call reads at most read_ahead_kb of its range (iq_advise_ranges)
      for (uint64_t a = lo[k]; a < hi[k]; a += 128ull << 10)
        (void)::posix_fadvise(shards_[static_cast<size_t>(lc[k].shard)].fd, static_cast<off_t>(a),
                              static_cast<off_t>(std::min<uint64_t>(128ull << 10, hi[k] - a)), POSIX_FADV_WILLNEED);
    cold_advise_bytes_ += 2 * s.gu_expert + s.dn_expert;
    ++advised;
  }
}

// Buffered pread into a scratch buffer: the pages land in the page cache. Measured on one NVMe drive with 9.1 MB
// experts: pread 3.8 ms for one expert and 4.0 GB/s with 8 threads; MADV_POPULATE_READ 7.4 ms and 1.3 GB/s at any
// thread count.
bool IqExpertStore::read_ahead(int m, int e) const {
  constexpr size_t kBuf = 4u << 20;
  thread_local std::vector<uint8_t> buf(kBuf);
  const auto t0 = clk::now();
  uint64_t bytes = 0;
  for (int k = 0; k < 3; ++k) {
    const Loc l = loc(m, e, k);
    const int fd = shards_[static_cast<size_t>(l.shard)].fd;
    const uint64_t per = part_bytes(m, k), a = l.off;
    for (uint64_t d = 0; d < per;) {
      const ssize_t r = ::pread(fd, buf.data(), std::min<uint64_t>(kBuf, per - d), static_cast<off_t>(a + d));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) return false;
      d += static_cast<uint64_t>(r);
    }
    bytes += per;
  }
  devs_[static_cast<size_t>(dev_of(m, e))]->observe(bytes, ns_since(t0));
  return true;
}

void IqExpertStore::drop(int m, int e) const {
  check(m, e, 0);
  if (direct_) return;
  const auto t0 = clk::now();
  const Slot &s = slots_[static_cast<size_t>(m)];
  for (int k = 0; k < 3; ++k) {
    const Loc l = loc(m, e, k);
    const Shard &sh = shards_[static_cast<size_t>(l.shard)];
    const uint64_t a = l.off;
    const uint64_t lo = (a + kPage - 1) & ~(kPage - 1), hi = (a + part_bytes(m, k)) & ~(kPage - 1);  // whole pages inside
    if (hi <= lo) continue;
    ::madvise(sh.map + lo, hi - lo, MADV_DONTNEED);
    ::posix_fadvise(sh.fd, static_cast<off_t>(lo), static_cast<off_t>(hi - lo), POSIX_FADV_DONTNEED);
  }
  dropped_bytes_ += 2 * s.gu_expert + s.dn_expert;
  drop_ns_ += ns_since(t0);
}

int64_t IqExpertStore::verify(int threads) const {
  if (!loaded_) fail("not loaded");
  if (hash_.empty()) fail("verify() needs load(..., hash = true)");
  if (moved_) throw std::logic_error("iq expert store: verify() after the live exchange moved blobs");
  const int L = cfg_.layers, E = cfg_.experts;
  std::atomic<int64_t> bad{0};
  std::vector<uint8_t> back;
  for (int c = 0; c < cards_; ++c)
    for (int m = 0; m < L; ++m) {
      const int h = hot_[static_cast<size_t>(m)];
      if (h == 0) continue;
      const size_t S = slots_[static_cast<size_t>(m)].lay.stride;
      const uint8_t *base = dev_[static_cast<size_t>(c) * L + m];
      if (fab_ != nullptr) {
        back.resize(static_cast<size_t>(h) * S);
        std::vector<l0::Queue::CopyOp> ops;
        add_chunked(ops, back.data(), base, back.size());
        l0::Queue &q = fab_->copy(static_cast<size_t>(c));
        settle(q, "verify");
        q.copy_batch(ops, false);
        settle(q, "verify read back");
        base = back.data();
      }
      parallel_for(E, threads, [&](int64_t e) {
        const size_t k = key(m, static_cast<int>(e));
        if (is_hot_[k] && blob_hash(base + static_cast<size_t>(slot_[k]) * S, S) != hash_[k * cards_ + c]) bad.fetch_add(1);
      });
    }
  for (const auto &s : shards_) {
    if (!s.used) continue;
    struct stat st {};
    if (::stat(s.path.c_str(), &st) != 0 || static_cast<uint64_t>(st.st_size) != s.size || static_cast<int64_t>(st.st_mtime) != s.mtime) bad.fetch_add(1);
  }
  return bad.load();
}

// ---- stripes ---------------------------------------------------------------------------------------------------------

namespace {

constexpr const char *kStripePrefix = "xiqs-";

// The names in a directory that look like a stripe manifest.
std::vector<std::string> manifest_names(const std::string &dir) {
  std::vector<std::string> out;
  DIR *d = ::opendir(dir.c_str());
  if (d == nullptr) return out;
  while (const dirent *e = ::readdir(d)) {
    const std::string n = e->d_name;
    if (n.size() > 11 && n.compare(0, 5, kStripePrefix) == 0 && n.compare(n.size() - 5, 5, ".json") == 0) out.push_back(n);
  }
  ::closedir(d);
  std::sort(out.begin(), out.end());
  return out;
}

bool read_text(const std::string &path, std::string &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return true;
}

// Writes the whole buffer at `off`; false on an error.
bool pwrite_all(int fd, const uint8_t *p, size_t n, uint64_t off) {
  for (size_t done = 0; done < n;) {
    const ssize_t r = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}
bool pread_all(int fd, uint8_t *p, size_t n, uint64_t off) {
  for (size_t done = 0; done < n;) {
    const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

}  // namespace

// The manifest that fits this pack among the directories: built from this XIQ.json's shards (file, size, mtime), for this
// shape, with every stripe file in one of the directories at its size. The newest one wins. why: the reason the last
// candidate was refused (or "no stripe manifest in the dirs").
bool IqExpertStore::stripe_find(const std::vector<std::string> &dirs, IqStripeManifest &man, std::vector<int> &where, std::string &why) const {
  why = "no stripe manifest in the dirs";
  bool found = false;
  for (const std::string &dir : dirs)
    for (const std::string &name : manifest_names(dir)) {
      std::string text, err;
      IqStripeManifest m;
      if (!read_text(dir + "/" + name, text) || !iq_stripe_manifest_parse(text, m, err)) {
        why = dir + "/" + name + ": " + (err.empty() ? "cannot read" : err);
        continue;
      }
      if (m.hidden != cfg_.hidden || m.inter != cfg_.inter || m.experts != cfg_.experts || m.first_layer != cfg_.first_layer || m.layers != cfg_.layers) {
        why = name + " is for another shape (hidden " + std::to_string(m.hidden) + ", inter " + std::to_string(m.inter) + ", " + std::to_string(m.experts) +
              " experts, " + std::to_string(m.layers) + " layers)";
        continue;
      }
      bool same = m.source.size() == static_cast<size_t>(gguf_shards_);
      for (int i = 0; same && i < gguf_shards_; ++i) {
        const Shard &s = shards_[static_cast<size_t>(i)];
        same = m.source[static_cast<size_t>(i)].file == s.path && m.source[static_cast<size_t>(i)].size == s.size && m.source[static_cast<size_t>(i)].mtime == s.mtime;
      }
      if (!same) {
        why = name + " was built from other GGUF files than this pack's XIQ.json names (pack or stripe again)";
        continue;
      }
      std::vector<int> at(m.files.size(), -1);
      for (size_t k = 0; k < m.files.size(); ++k)
        for (size_t d = 0; d < dirs.size() && at[k] < 0; ++d) {
          struct stat st {};
          if (::stat((dirs[d] + "/" + m.files[k].name).c_str(), &st) == 0 && static_cast<uint64_t>(st.st_size) == m.files[k].size) at[k] = static_cast<int>(d);
        }
      const auto lost = std::find(at.begin(), at.end(), -1);
      if (lost != at.end()) {
        why = name + ": the stripe file " + m.files[static_cast<size_t>(lost - at.begin())].name + " is not in the dirs (or has another size)";
        continue;
      }
      if (!found || m.created > man.created || (m.created == man.created && m.build_id > man.build_id)) man = std::move(m), where = std::move(at), found = true;
    }
  return found;
}

void IqExpertStore::stripe_open(const IqStoreOptions &opt) {
  const IqStripeSpec &sp = opt.stripe;
  for (const std::string &d : sp.dirs) {
    struct stat st {};
    if (::stat(d.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) fail("--expert-store-config: " + d + " is not a directory");
  }
  IqStripeManifest man;
  std::vector<int> where;
  std::string why;
  bool found = sp.build != IqStripeSpec::Build::rebuild && stripe_find(sp.dirs, man, where, why);
  if (!found) {
    if (sp.build == IqStripeSpec::Build::never)
      fail("--expert-store-config build \"never\": " + why + ". Build them: xenithium-bake expert-stripe --model " + opt.model_dir + " --dirs " + sp.dirs.front() + ",...");
    std::fprintf(stderr, "iq store: stripes: %s; building them from the GGUF (--expert-store-config build \"%s\")\n",
                 sp.build == IqStripeSpec::Build::rebuild ? "rebuild asked" : why.c_str(), sp.build == IqStripeSpec::Build::rebuild ? "rebuild" : "auto");
    build_stripe(opt.model_dir, sp, opt.rank, false, [](const std::string &l) { std::fprintf(stderr, "iq store: stripes: %s\n", l.c_str()); });
    if (!stripe_find(sp.dirs, man, where, why)) fail("the stripes just built are not found: " + why);
  }
  const int E = cfg_.experts;
  const size_t n = static_cast<size_t>(cfg_.layers) * static_cast<size_t>(E);
  for (size_t k = 0; k < n; ++k) {  // every record lies inside its file
    const Slot &s = slots_[k / static_cast<size_t>(E)];
    if (man.off[k] % kPage != 0 || man.off[k] + iq_stripe_record_bytes(s.gu_expert, s.dn_expert) > man.files[static_cast<size_t>(man.dir[k])].size)
      fail("stripe manifest " + man.build_id + ": the expert (m " + std::to_string(k / static_cast<size_t>(E)) + ", " + std::to_string(k % static_cast<size_t>(E)) +
           ") has no whole record in its file");
  }
  for (int i = 0; i < gguf_shards_; ++i) shards_[static_cast<size_t>(i)].used = false;
  uint64_t total = 0;
  for (size_t d = 0; d < man.files.size(); ++d) {
    Shard sh;
    sh.path = sp.dirs[static_cast<size_t>(where[d])] + "/" + man.files[d].name;
    sh.size = man.files[d].size;
    sh.mtime = man.files[d].mtime;
    sh.dev = static_cast<int>(d);
    sshard_.push_back(static_cast<int>(shards_.size()));
    shards_.push_back(std::move(sh));
    auto dv = std::make_unique<Dev>();
    dv->path = sp.dirs[static_cast<size_t>(where[d])];
    dv->weight = man.files[d].weight;
    dv->placed_bytes = man.files[d].size;
    dv->experts = man.files[d].experts;
    total += man.files[d].size;
    devs_.push_back(std::move(dv));
  }
  sdev_ = std::move(man.dir);
  soff_ = std::move(man.off);
  stripe_ = true;
  std::string list;
  for (const auto &d : devs_) list += (list.empty() ? "" : ", ") + d->path + " (" + std::to_string(d->experts) + " experts, " + std::to_string(d->placed_bytes >> 20) + " MiB)";
  std::fprintf(stderr, "iq store: stripes: build %s, %.2f GiB of experts on %zu drives: %s; the GGUF is not read\n", man.build_id.c_str(),
               static_cast<double>(total) / static_cast<double>(1ull << 30), devs_.size(), list.c_str());
}

std::vector<IqDirStats> IqExpertStore::dir_stats() const {
  std::vector<IqDirStats> out;
  for (const auto &dp : devs_) {
    const Dev &d = *dp;
    IqDirStats s;
    s.path = d.path, s.weight = d.weight, s.placed_bytes = d.placed_bytes, s.experts = d.experts, s.readers = d.readers;
    s.read_bytes = d.read_bytes, s.reads = d.reads, s.read_s = static_cast<double>(d.read_ns.load()) * 1e-9, s.max_read_ms = static_cast<double>(d.max_ns.load()) * 1e-6;
    for (int i = 0; i <= kIqReadBuckets; ++i) s.buckets[i] = d.bucket[i].load();
    s.buffered = d.buffered, s.inflight = d.inflight.load(), s.queued = d.pool ? d.pool->queued() : 0;
    out.push_back(std::move(s));
  }
  return out;
}

// The build (see the header). The source is read through the page cache and dropped from it; the stripe files are written
// with pwrite on the pool of their drive and synced before they get their names.
std::string IqExpertStore::build_stripe(const std::string &model_dir, const IqStripeSpec &spec, const std::vector<double> *rank, bool verify,
                                        const std::function<void(const std::string &)> &log) {
  const auto say = [&](const std::string &l) {
    if (log) log(l);
  };
  if (!spec.on()) fail("build_stripe: no dirs");
  const std::string xiq = model_dir + "/native/XIQ.json";
  std::string text;
  if (!read_text(xiq, text)) fail("cannot read " + xiq);
  json::Value v;
  std::string perr;
  if (!json::parse(text, v, &perr) || !v.is_object()) fail(xiq + ": " + (perr.empty() ? "not a JSON object" : perr));
  IqStoreConfig cfg;
  cfg.cards = 1;  // the sizes of an expert's parts do not depend on the cards
  cfg.hidden = static_cast<int>(json_int(v.get("hidden"), "hidden"));
  cfg.inter = static_cast<int>(json_int(v.get("inter"), "inter"));
  cfg.experts = static_cast<int>(json_int(v.get("experts"), "experts"));
  cfg.first_layer = static_cast<int>(json_int(v.get("first_layer"), "first_layer"));
  const json::Value *ls = v.get_array("layers");
  if (ls == nullptr || ls->arr.empty()) fail(xiq + ": no layers");
  cfg.layers = static_cast<int>(ls->arr.size());
  IqExpertStore st(cfg);
  st.read_manifest(xiq);
  st.gguf_shards_ = static_cast<int>(st.shards_.size());
  st.open_shards(false);
  const int L = cfg.layers, E = cfg.experts, D = static_cast<int>(spec.dirs.size());
  const size_t n = static_cast<size_t>(L) * static_cast<size_t>(E);

  std::vector<uint64_t> rb(n), cap(static_cast<size_t>(D));
  for (size_t k = 0; k < n; ++k) {
    const Slot &s = st.slots_[k / static_cast<size_t>(E)];
    rb[k] = iq_stripe_record_bytes(s.gu_expert, s.dn_expert);
  }
  std::vector<double> weights(static_cast<size_t>(D), 1.0);
  if (!spec.weights.empty()) weights = spec.weights;
  for (int d = 0; d < D; ++d) {
    struct statvfs fs {};
    if (::statvfs(spec.dirs[static_cast<size_t>(d)].c_str(), &fs) != 0) fail("cannot stat the file system of " + spec.dirs[static_cast<size_t>(d)]);
    const uint64_t avail = static_cast<uint64_t>(fs.f_bavail) * fs.f_frsize, total = static_cast<uint64_t>(fs.f_blocks) * fs.f_frsize;
    const uint64_t reserve = std::max<uint64_t>(1ull << 30, total / 50);
    uint64_t c = avail > reserve ? avail - reserve : 0;
    if (!spec.max_gib.empty() && spec.max_gib[static_cast<size_t>(d)] > 0) c = std::min<uint64_t>(c, static_cast<uint64_t>(spec.max_gib[static_cast<size_t>(d)] * static_cast<double>(1ull << 30)));
    cap[static_cast<size_t>(d)] = c;
  }
  IqStripePlan plan;
  std::string err;
  if (!iq_stripe_plan(rb, rank != nullptr && rank->size() == n ? rank : nullptr, weights, cap, plan, err)) fail(err);

  std::random_device rd;
  char idb[24];
  std::snprintf(idb, sizeof idb, "%08x%08x", rd(), rd());
  const std::string id = idb;
  for (int d = 0; d < D; ++d) {
    char b[240];
    std::snprintf(b, sizeof b, "drive %d %s: %llu experts, %.2f GiB of %.2f GiB room (weight %.3g)", d, spec.dirs[static_cast<size_t>(d)].c_str(),
                  static_cast<unsigned long long>(plan.dir_experts[static_cast<size_t>(d)]), static_cast<double>(plan.dir_bytes[static_cast<size_t>(d)]) / static_cast<double>(1ull << 30),
                  static_cast<double>(cap[static_cast<size_t>(d)]) / static_cast<double>(1ull << 30), weights[static_cast<size_t>(d)]);
    say(b);
  }

  std::vector<std::string> part(static_cast<size_t>(D)), final_name(static_cast<size_t>(D)), man_tmp(static_cast<size_t>(D));
  std::vector<int> fds(static_cast<size_t>(D), -1);
  std::vector<bool> renamed(static_cast<size_t>(D), false);
  const auto cleanup = [&] {
    for (int d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(d);
      if (fds[i] >= 0) ::close(fds[i]), fds[i] = -1;
      if (!part[i].empty()) ::unlink(part[i].c_str());
      if (renamed[i]) ::unlink(final_name[i].c_str());
      if (!man_tmp[i].empty()) ::unlink(man_tmp[i].c_str());
    }
  };
  try {
    for (int d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(d);
      final_name[i] = spec.dirs[i] + "/" + iq_stripe_file_name(id, d);
      part[i] = final_name[i] + ".part";
      fds[i] = ::open(part[i].c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
      if (fds[i] < 0) fail("cannot create " + part[i] + ": " + std::strerror(errno));
      if (plan.dir_bytes[i] > 0 && ::posix_fallocate(fds[i], 0, static_cast<off_t>(plan.dir_bytes[i])) != 0 && ::ftruncate(fds[i], static_cast<off_t>(plan.dir_bytes[i])) != 0)
        fail("cannot size " + part[i] + " to " + std::to_string(plan.dir_bytes[i]) + " bytes: " + std::strerror(errno));
    }
    // the writes: one pool for each drive, an expert of the drive's list for each task, in key order
    const int threads = spec.build_threads > 0 ? spec.build_threads : 8;
    std::atomic<uint64_t> done_bytes{0}, done_n{0};
    std::atomic<bool> failed{false};
    std::mutex emu;
    std::string first_err;
    uint64_t total_bytes = 0;
    for (const uint64_t b : plan.dir_bytes) total_bytes += b;
    uint64_t max_rec = 0;
    for (const uint64_t b : rb) max_rec = std::max(max_rec, b);
    {
      std::vector<std::unique_ptr<model::KvIoPool>> pools;
      for (int d = 0; d < D; ++d) pools.push_back(std::make_unique<model::KvIoPool>(threads));
      for (size_t k = 0; k < n; ++k) {
        const size_t d = static_cast<size_t>(plan.dir[k]);
        pools[d]->submit([&, k, d] {
          if (failed.load()) return;
          try {
            thread_local std::vector<uint8_t> buf;
            if (buf.size() < max_rec) buf.assign(max_rec, 0);
            const int m = static_cast<int>(k / static_cast<size_t>(E)), e = static_cast<int>(k % static_cast<size_t>(E));
            const uint64_t gu = iq_stripe_pad(st.slots_[static_cast<size_t>(m)].gu_expert);
            uint64_t at = 0;
            for (int p = 0; p < 3; ++p) {
              const Loc l = st.loc(m, e, p);
              const uint64_t per = st.part_bytes(m, p), padded = iq_stripe_pad(per);
              if (!pread_all(st.shards_[static_cast<size_t>(l.shard)].fd, buf.data() + at, per, l.off)) fail("short read of " + st.shards_[static_cast<size_t>(l.shard)].path);
              std::memset(buf.data() + at + per, 0, padded - per);
              ::posix_fadvise(st.shards_[static_cast<size_t>(l.shard)].fd, static_cast<off_t>(l.off & ~(kPage - 1)), static_cast<off_t>(per + kPage), POSIX_FADV_DONTNEED);
              at += padded;
            }
            (void)gu;
            if (!pwrite_all(fds[d], buf.data(), rb[k], plan.off[k])) fail("cannot write " + part[d] + ": " + std::strerror(errno));
            done_bytes += rb[k];
            ++done_n;
          } catch (const std::exception &x) {
            std::lock_guard<std::mutex> lk(emu);
            if (first_err.empty()) first_err = x.what();
            failed = true;
          }
        });
      }
      const auto t0 = clk::now();
      double last = 0;
      while (done_n.load() < n && !failed.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        if (secs(t0) - last >= 30) {
          last = secs(t0);
          char b[160];
          std::snprintf(b, sizeof b, "written %.1f of %.1f GiB (%.0f MB/s)", static_cast<double>(done_bytes.load()) / static_cast<double>(1ull << 30),
                        static_cast<double>(total_bytes) / static_cast<double>(1ull << 30), static_cast<double>(done_bytes.load()) * 1e-6 / std::max(last, 1e-9));
          say(b);
        }
      }
      pools.clear();  // joins: every queued task has run (a failed build skips the rest)
      if (failed) fail(first_err);
      char b[160];
      std::snprintf(b, sizeof b, "written %.2f GiB in %.1f s; syncing", static_cast<double>(done_bytes.load()) / static_cast<double>(1ull << 30), secs(t0));
      say(b);
    }
    // sync every file and give it its name
    IqStripeManifest man;
    man.build_id = id;
    man.created = static_cast<int64_t>(::time(nullptr));
    man.hidden = cfg.hidden, man.inter = cfg.inter, man.experts = cfg.experts, man.first_layer = cfg.first_layer, man.layers = cfg.layers;
    for (int i = 0; i < st.gguf_shards_; ++i) man.source.push_back({st.shards_[static_cast<size_t>(i)].path, st.shards_[static_cast<size_t>(i)].size, st.shards_[static_cast<size_t>(i)].mtime});
    std::vector<std::thread> sync;
    std::vector<int> sync_ok(static_cast<size_t>(D), 1);
    for (int d = 0; d < D; ++d)
      sync.emplace_back([&, d] {
        const size_t i = static_cast<size_t>(d);
        if (::fdatasync(fds[i]) != 0) sync_ok[i] = 0;
        ::posix_fadvise(fds[i], 0, 0, POSIX_FADV_DONTNEED);
      });
    for (auto &t : sync) t.join();
    for (int d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(d);
      if (!sync_ok[i]) fail("cannot sync " + part[i] + ": " + std::strerror(errno));
      ::close(fds[i]);
      fds[i] = -1;
      if (::rename(part[i].c_str(), final_name[i].c_str()) != 0) fail("cannot rename " + part[i] + ": " + std::strerror(errno));
      part[i].clear();
      renamed[i] = true;
      struct stat fst {};
      if (::stat(final_name[i].c_str(), &fst) != 0) fail("cannot stat " + final_name[i]);
      man.files.push_back({iq_stripe_file_name(id, d), static_cast<uint64_t>(fst.st_size), static_cast<int64_t>(fst.st_mtime), weights[i], plan.dir_experts[i]});
    }
    man.dir = plan.dir;
    man.off = plan.off;
    if (verify) {  // every record back from its drive against the GGUF
      std::atomic<uint64_t> bad{0};
      std::atomic<size_t> next{0};
      std::vector<std::thread> th;
      for (int t = 0; t < std::max(1, threads * D); ++t)
        th.emplace_back([&] {
          std::vector<uint8_t> a(max_rec), b(max_rec);
          int fd_cache = -1;
          std::vector<int> rfd(static_cast<size_t>(D), -1);
          for (int d = 0; d < D; ++d) rfd[static_cast<size_t>(d)] = ::open(final_name[static_cast<size_t>(d)].c_str(), O_RDONLY | O_CLOEXEC);
          (void)fd_cache;
          for (size_t k; (k = next.fetch_add(1)) < n;) {
            const int m = static_cast<int>(k / static_cast<size_t>(E)), e = static_cast<int>(k % static_cast<size_t>(E));
            uint64_t at = 0;
            bool ok = pread_all(rfd[static_cast<size_t>(plan.dir[k])], b.data(), rb[k], plan.off[k]);
            for (int p = 0; ok && p < 3; ++p) {
              const Loc l = st.loc(m, e, p);
              const uint64_t per = st.part_bytes(m, p), padded = iq_stripe_pad(per);
              ok = pread_all(st.shards_[static_cast<size_t>(l.shard)].fd, a.data() + at, per, l.off);
              if (ok) std::memset(a.data() + at + per, 0, padded - per);
              at += padded;
            }
            if (!ok || std::memcmp(a.data(), b.data(), rb[k]) != 0) ++bad;
          }
          for (const int fd : rfd)
            if (fd >= 0) ::close(fd);
        });
      for (auto &t : th) t.join();
      if (bad.load() > 0) fail("verify: " + std::to_string(bad.load()) + " of " + std::to_string(n) + " records differ from the GGUF");
      say("verified: every record equals its GGUF bytes");
    }
    const std::string json = iq_stripe_manifest_json(man);
    for (int d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(d);
      man_tmp[i] = spec.dirs[i] + "/" + iq_stripe_manifest_name(id) + ".tmp";
      std::ofstream f(man_tmp[i], std::ios::binary);
      f << json;
      f.close();
      if (!f) fail("cannot write " + man_tmp[i]);
    }
    for (int d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(d);
      const std::string to = spec.dirs[i] + "/" + iq_stripe_manifest_name(id);
      if (::rename(man_tmp[i].c_str(), to.c_str()) != 0) fail("cannot rename " + man_tmp[i]);
      man_tmp[i].clear();
    }
    say("build " + id + " done");
  } catch (...) {
    cleanup();
    throw;
  }
  return id;
}

}  // namespace xenithium::arch::common
