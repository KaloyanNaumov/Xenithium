// The GGUF IQ expert store: see include/xenithium/arch/common/iq_expert_store.hpp.
#include "xenithium/arch/common/iq_expert_store.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "xenithium/rt/fabric.hpp"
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
    const char *v = std::getenv("XEN_STORE_COPY_WAIT_MS");
    const long ms = (v != nullptr && v[0] != '\0') ? std::strtol(v, nullptr, 10) : 10000;
    return static_cast<double>(std::clamp(ms, 1L, 600000L)) / 1000.0;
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
  static const std::pair<const char *, IqType> names[] = {{"iq2_xxs", IqType::iq2_xxs}, {"iq2_xs", IqType::iq2_xs}, {"iq2_s", IqType::iq2_s},
                                                          {"iq3_xxs", IqType::iq3_xxs}, {"iq3_s", IqType::iq3_s},   {"iq4_xs", IqType::iq4_xs},
                                                          {"iq1_s", IqType::iq1_s},     {"iq1_m", IqType::iq1_m},   {"q6_k", IqType::q6_k},
                                                          {"q4_k", IqType::q4_k}};
  for (const auto &[n, t] : names)
    if (s == n) return t;
  fail("XIQ.json: unknown type \"" + s + "\"");
}

// MemAvailable of /proc/meminfo in bytes (0 when it cannot be read).
uint64_t ns_since(clk::time_point t0) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count());
}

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

IqExpertStore::IqExpertStore(Fabric &fab, const IqStoreConfig &cfg) : fab_(&fab), cfg_(cfg), cards_(static_cast<int>(fab.size())) {
  if (cards_ != cfg.cards) fail("the fabric has " + std::to_string(cards_) + " cards, the config " + std::to_string(cfg.cards));
}

IqExpertStore::IqExpertStore(const IqStoreConfig &cfg) : cfg_(cfg), cards_(cfg.cards) {}

IqExpertStore::~IqExpertStore() { release_all(); }

void IqExpertStore::release_all() {
  stop_warm();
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
  // DS D3: an inter_c of 1,152 (4.5 super-blocks) is allowed on 2 cards (each card then takes 5 whole down super-blocks),
  // and one of 576 on 4 cards (3 super-blocks)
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

void IqExpertStore::open_shards() {
  for (auto &s : shards_) {
    struct stat st {};
    if (::stat(s.path.c_str(), &st) != 0) fail("cannot stat " + s.path);
    if (static_cast<uint64_t>(st.st_size) != s.size || static_cast<int64_t>(st.st_mtime) != s.mtime)
      fail(s.path + " changed: size " + std::to_string(st.st_size) + " mtime " + std::to_string(st.st_mtime) + ", XIQ.json has size " +
           std::to_string(s.size) + " mtime " + std::to_string(s.mtime) + " (pack the model again)");
    s.fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (s.fd < 0) fail("cannot open " + s.path);
    s.fd_direct = ::open(s.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);  // -1: buffered reads (then the pages are dropped)
    void *p = ::mmap(nullptr, s.size, PROT_READ, MAP_SHARED, s.fd, 0);
    if (p == MAP_FAILED) fail("cannot map " + s.path);
    s.map = static_cast<uint8_t *>(p);
    s.mincore_ok = st.st_uid == ::geteuid() || ::access(s.path.c_str(), W_OK) == 0;
    stats_.mapped_bytes += s.size;
  }
}

void IqExpertStore::load(const IqStoreOptions &opt) {
  if (loaded_ || !slots_.empty()) fail("load() runs once");
  if (opt.lock_gib > 0) fail("lock_gib > 0 is not done yet (package G14)");
  const auto t_all = clk::now();
  stats_ = {};
  const int L = cfg_.layers, E = cfg_.experts;
  read_manifest(opt.model_dir + "/native/XIQ.json");
  open_shards();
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
  stats_.load_s = secs(t_all);
  advise_ = std::make_unique<IqAdviseWorker>([this](const uint64_t *handles, int n) { advise_cold_now(handles, n); });
  if (opt.warm_gib > 0) start_warm(opt);
}

// DS spec D8 rule 3: the cold experts (as at load), best rank first (else by m, expert), read into the page cache by
// warm_threads threads, each taking the next whole expert, until warm_gib (or min(MemAvailable, cgroup room) - 4 GiB) is
// taken.
void IqExpertStore::start_warm(const IqStoreOptions &opt) {
  std::vector<size_t> cold;
  for (size_t i = 0; i < is_hot_.size(); ++i)
    if (!is_hot_[i]) cold.push_back(i);
  if (!order_key_.empty())
    std::stable_sort(cold.begin(), cold.end(), [&](size_t a, size_t b) { return order_key_[a] > order_key_[b]; });
  const uint64_t avail = std::min(mem_available(), cgroup_room()), keep = 4ull << 30;
  const uint64_t budget = std::min(static_cast<uint64_t>(opt.warm_gib * static_cast<double>(1ull << 30)), avail > keep ? avail - keep : 0);
  auto list = std::make_shared<std::vector<size_t>>();
  uint64_t total = 0;
  for (const size_t i : cold) {
    const Slot &s = slots_[i / static_cast<size_t>(cfg_.experts)];
    const uint64_t n = 2 * s.gu_expert + s.dn_expert;
    if (total + n > budget) break;
    total += n;
    list->push_back(i);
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

void IqExpertStore::stop_warm() {
  warm_stop_ = true;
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
    const IqFileRange r[3] = {{shards_[static_cast<size_t>(s.gate.shard)].fd, s.gate.offset + e * s.gu_expert, s.gu_expert},
                              {shards_[static_cast<size_t>(s.up.shard)].fd, s.up.offset + e * s.gu_expert, s.gu_expert},
                              {shards_[static_cast<size_t>(s.down.shard)].fd, s.down.offset + e * s.dn_expert, s.dn_expert}};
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
  auto read_range = [&](const Shard &sh, uint64_t off, uint64_t len, uint8_t *bounce) {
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
        continue;
      }
      if (r <= 0) fail("short read of " + sh.path + " at " + std::to_string(a0 + done));
      done += static_cast<uint64_t>(r);
    }
    // Hot pages must not stay in the page cache: drop them (also when they were there before the load).
    ::posix_fadvise(sh.fd, static_cast<off_t>(a0), static_cast<off_t>(a1 - a0), POSIX_FADV_DONTNEED);
    read_bytes.fetch_add(done);
    return bounce + (off - a0);
  };
  auto do_job = [&](const Job &j, uint8_t *bounce) {
    const Slot &s = slots_[static_cast<size_t>(j.m)];
    const kernels::IqBlobLayout &l = s.lay;
    const uint8_t *g = read_range(shards_[static_cast<size_t>(s.gate.shard)], s.gate.offset + j.e * s.gu_expert, s.gu_expert, bounce);
    for (int c = 0; c < cards_; ++c) cut_gu(l, c, g, dst_of(j, c) + l.gate);
    const uint8_t *u = read_range(shards_[static_cast<size_t>(s.up.shard)], s.up.offset + j.e * s.gu_expert, s.gu_expert, bounce);
    for (int c = 0; c < cards_; ++c) cut_gu(l, c, u, dst_of(j, c) + l.up);
    const uint8_t *d = read_range(shards_[static_cast<size_t>(s.down.shard)], s.down.offset + j.e * s.dn_expert, s.dn_expert, bounce);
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
    ranges.push_back({shards_[static_cast<size_t>(s.gate.shard)].map + s.gate.offset + e * s.gu_expert, s.gu_expert});
    ranges.push_back({shards_[static_cast<size_t>(s.up.shard)].map + s.up.offset + e * s.gu_expert, s.gu_expert});
    ranges.push_back({shards_[static_cast<size_t>(s.down.shard)].map + s.down.offset + e * s.dn_expert, s.dn_expert});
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

kernels::IqExpertView IqExpertStore::cold_view(int m, int e, int card) const {
  check(m, e, card);
  const Slot &s = slots_[static_cast<size_t>(m)];
  const kernels::IqBlobLayout &l = s.lay;
  const size_t gu_card = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  kernels::IqExpertView v;
  v.gate = shards_[static_cast<size_t>(s.gate.shard)].map + s.gate.offset + e * s.gu_expert + card * gu_card;
  v.up = shards_[static_cast<size_t>(s.up.shard)].map + s.up.offset + e * s.gu_expert + card * gu_card;
  v.down = shards_[static_cast<size_t>(s.down.shard)].map + s.down.offset + e * s.dn_expert +
           static_cast<size_t>(l.dn_first(card)) * kernels::iq_block_bytes(l.dn);
  v.dn_stride = static_cast<uint32_t>(l.inter / 256 * kernels::iq_block_bytes(l.dn));
  return v;
}

kernels::IqExpertView IqExpertStore::resolve(uint64_t h, int card) const {
  if ((h >> 63) == 0) fail("resolve: not an expert handle");
  return cold_view(static_cast<int>((h >> 32) & 0x7FFFFFFFu), static_cast<int>(h & 0xFFFFFFFFu), card);
}

void IqExpertStore::relocate(int m, int e, uint8_t *const *to, bool hot) {
  check(m, e, 0);
  if (hot && to == nullptr) fail("relocate: a hot expert needs its card blobs");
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
  cut_gu(l, card, shards_[static_cast<size_t>(s.gate.shard)].map + s.gate.offset + e * s.gu_expert, dst + l.gate);
  cut_gu(l, card, shards_[static_cast<size_t>(s.up.shard)].map + s.up.offset + e * s.gu_expert, dst + l.up);
  cut_dn(l, card, shards_[static_cast<size_t>(s.down.shard)].map + s.down.offset + e * s.dn_expert, dst + l.down);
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

bool IqExpertStore::prefetch(int m, int e) const {
  check(m, e, 0);
  const auto t0 = clk::now();
  const bool ok = read_ahead(m, e);
  const Slot &s = slots_[static_cast<size_t>(m)];
  prefetch_bytes_ += 2 * s.gu_expert + s.dn_expert;
  prefetch_ns_ += ns_since(t0);
  return ok;
}

int IqExpertStore::advise_cold_max() {
  static const int cap = [] {
    const char *v = std::getenv("XEN_COLD_PREFETCH_MAX");
    return v && *v ? std::max(0, std::atoi(v)) : 16;
  }();
  return cap;
}

int IqExpertStore::advise_cold(const uint64_t *handles, int n) const { return advise_ && advise_->post(handles, n) ? n : 0; }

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
    const Part *parts[3] = {&s.gate, &s.up, &s.down};
    const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
    uint64_t lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      const uint64_t a = parts[k]->offset + e * per[k];
      lo[k] = a & ~(kPage - 1), hi[k] = (a + per[k] + kPage - 1) & ~(kPage - 1);
    }
    bool cached = true;
    for (int k = 0; k < 3 && cached; ++k) {
      const Shard &sh = shards_[static_cast<size_t>(parts[k]->shard)];
      vec.resize((hi[k] - lo[k]) / kPage);
      cached = sh.mincore_ok && ::mincore(sh.map + lo[k], hi[k] - lo[k], vec.data()) == 0 &&
               std::all_of(vec.begin(), vec.end(), [](unsigned char b) { return (b & 1) != 0; });
    }
    if (cached) continue;
    for (int k = 0; k < 3; ++k)  // 128 KiB calls: one call reads at most read_ahead_kb of its range (iq_advise_ranges)
      for (uint64_t a = lo[k]; a < hi[k]; a += 128ull << 10)
        (void)::posix_fadvise(shards_[static_cast<size_t>(parts[k]->shard)].fd, static_cast<off_t>(a),
                              static_cast<off_t>(std::min<uint64_t>(128ull << 10, hi[k] - a)), POSIX_FADV_WILLNEED);
    cold_advise_bytes_ += 2 * s.gu_expert + s.dn_expert;
    ++advised;
  }
}

// Buffered pread into a scratch buffer: the pages land in the page cache. Measured on the DeepSeek drive (nvme1n1,
// 9.1 MB experts): pread 3.8 ms for one expert and 4.0 GB/s with 8 threads; MADV_POPULATE_READ 7.4 ms and 1.3 GB/s at
// any thread count.
bool IqExpertStore::read_ahead(int m, int e) const {
  constexpr size_t kBuf = 4u << 20;
  thread_local std::vector<uint8_t> buf(kBuf);
  const Slot &s = slots_[static_cast<size_t>(m)];
  const Part *parts[3] = {&s.gate, &s.up, &s.down};
  const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
  for (int k = 0; k < 3; ++k) {
    const int fd = shards_[static_cast<size_t>(parts[k]->shard)].fd;
    const uint64_t a = parts[k]->offset + e * per[k];
    for (uint64_t d = 0; d < per[k];) {
      const ssize_t r = ::pread(fd, buf.data(), std::min<uint64_t>(kBuf, per[k] - d), static_cast<off_t>(a + d));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) return false;
      d += static_cast<uint64_t>(r);
    }
  }
  return true;
}

void IqExpertStore::drop(int m, int e) const {
  check(m, e, 0);
  const auto t0 = clk::now();
  const Slot &s = slots_[static_cast<size_t>(m)];
  const Part *parts[3] = {&s.gate, &s.up, &s.down};
  const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
  for (int k = 0; k < 3; ++k) {
    const Shard &sh = shards_[static_cast<size_t>(parts[k]->shard)];
    const uint64_t a = parts[k]->offset + e * per[k];
    const uint64_t lo = (a + kPage - 1) & ~(kPage - 1), hi = (a + per[k]) & ~(kPage - 1);  // whole pages inside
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
    struct stat st {};
    if (::stat(s.path.c_str(), &st) != 0 || static_cast<uint64_t>(st.st_size) != s.size || static_cast<int64_t>(st.st_mtime) != s.mtime) bad.fetch_add(1);
  }
  return bad.load();
}

}  // namespace xenithium::arch::common
