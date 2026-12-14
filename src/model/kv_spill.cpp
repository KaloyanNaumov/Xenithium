// Xenithium · Tier-2 KV spillover (see include/xenithium/model/kv_spill.hpp).
//
// Plain POSIX file I/O: open / write / pwrite / read / fsync / rename / unlink, one record per file. Nothing is
// registered with a driver and nothing lives in /dev/shm (open() refuses such a directory): the payload is streamed
// through the caller's own buffer, so the tier costs no pinned memory beyond it, survives the server's restart, and
// every file stays a plain file another process can read.
//
// The write path is `<final>.tmp.<pid>` + fsync + rename: the rename is the commit point, so a reader either sees the
// whole record or none of it, and an interrupted write leaves a .tmp file that no lookup can reach and sweep() deletes.
// The read path checks the header's own CRC and the payload's CRC before finish() says the bytes are good; a truncated
// or corrupted record is dropped and reads as a miss, which is the engine's cold path (prefill from token 0).
// Directory trust (ours, on top of b-line's): open() refuses a directory path with a symlink component, a directory not
// owned by the server's uid or with any group/other permission, and a directory under /dev/shm; every file the store
// creates is created with O_EXCL | O_NOFOLLOW at mode 0600; reads use O_NOFOLLOW and sweep() leaves foreign files alone.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/model/kv_spill.hpp"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace xenithium::model {

namespace {
// The header's field offsets. A spill directory belongs to the host that wrote it, so the fields are that host's words.
constexpr size_t kOffMagic = 0, kOffVersion = 4, kOffKind = 6, kOffSlot = 8, kOffPos = 16, kOffBytes = 24, kOffAux = 32,
                 kOffCrc = 64,     // the payload's CRC
                 kOffHdrCrc = 68;  // the CRC of the header's first 68 bytes (the payload CRC field included)
template <class T>
void put(unsigned char *p, size_t off, T v) {
  std::memcpy(p + off, &v, sizeof(T));
}
template <class T>
T get(const unsigned char *p, size_t off) {
  T v;
  std::memcpy(&v, p + off, sizeof(T));
  return v;
}

// "<kind>-<key>.bin" from the two parts of a file name; false when the name is not a record's.
bool parse_name(const std::string &name, unsigned short &kind, unsigned long long &key) {
  return std::sscanf(name.c_str(), "%hu-%llu.bin", &kind, &key) == 2;
}

bool is_under(const std::string &path, const std::string &root) {
  return path.size() >= root.size() && path.compare(0, root.size(), root) == 0 &&
         (path.size() == root.size() || path[root.size()] == '/');
}

// The absolute path of `p` with no trailing slash. realpath needs the path to exist, so when it does not the parent is
// resolved and the last element appended (the /dev/shm guard must work for a directory about to be created).
std::string abspath(const std::string &p) {
  char buf[4096];
  if (::realpath(p.c_str(), buf)) return std::string(buf);
  const size_t slash = p.find_last_of('/');
  if (slash == std::string::npos) return p;
  const std::string head = p.substr(0, slash), tail = p.substr(slash + 1);
  if (::realpath(head.c_str(), buf)) return tail.empty() ? std::string(buf) : std::string(buf) + "/" + tail;
  return p;
}

// The directory holds users' prompts and replies (every record's KV image and state, and the index's token histories), so
// it is checked before the store trusts it. `p` is made absolute without resolving anything; false (with `err`) when a
// component is a symlink or the path climbs with "..". A component that does not exist yet is fine (mkdirs creates it;
// the caller checks again afterwards).
bool no_symlinks(const std::string &p, std::string *abs_out, std::string *err) {
  std::string abs = p;
  if (abs.empty() || abs[0] != '/') {
    char cwd[4096];
    if (!::getcwd(cwd, sizeof cwd)) {
      if (err) *err = "getcwd: " + std::string(std::strerror(errno));
      return false;
    }
    abs = std::string(cwd) + "/" + p;
  }
  std::string built, out;
  size_t i = 0;
  while (i < abs.size()) {
    while (i < abs.size() && abs[i] == '/') ++i;
    const size_t j = abs.find('/', i);
    const std::string comp = abs.substr(i, j == std::string::npos ? std::string::npos : j - i);
    if (comp.empty()) break;
    i = j == std::string::npos ? abs.size() : j;
    if (comp == ".") continue;
    if (comp == "..") {
      if (err) *err = "the spill directory " + p + " contains a '..' component";
      return false;
    }
    built += "/" + comp;
    struct stat sb;
    if (::lstat(built.c_str(), &sb) != 0) {
      if (errno == ENOENT) {  // the rest does not exist yet
        out = built;
        while (i < abs.size()) {
          while (i < abs.size() && abs[i] == '/') ++i;
          const size_t k = abs.find('/', i);
          const std::string rest = abs.substr(i, k == std::string::npos ? std::string::npos : k - i);
          i = k == std::string::npos ? abs.size() : k;
          if (rest.empty() || rest == ".") continue;
          if (rest == "..") {
            if (err) *err = "the spill directory " + p + " contains a '..' component";
            return false;
          }
          out += "/" + rest;
        }
        *abs_out = out;
        return true;
      }
      if (err) *err = "lstat " + built + ": " + std::strerror(errno);
      return false;
    }
    if (S_ISLNK(sb.st_mode)) {
      if (err) *err = "the spill directory path " + built + " is a symlink: refused (the directory holds users' conversations)";
      return false;
    }
  }
  *abs_out = built.empty() ? "/" : built;
  return true;
}

// The directory itself: opened without following a symlink, then judged by its fd (no window between check and use of
// the thing checked): a directory, owned by this process's effective uid, with no group or other access at all (its
// records are users' prompts and replies; mode 0700, which mkdirs creates).
bool check_dir(const std::string &p, std::string *err) {
  const int fd = ::open(p.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    if (err) *err = "open " + p + ": " + std::strerror(errno);
    return false;
  }
  struct stat sb;
  const int rc = ::fstat(fd, &sb);
  ::close(fd);
  if (rc != 0) {
    if (err) *err = "fstat " + p + ": " + std::strerror(errno);
    return false;
  }
  if (sb.st_uid != ::geteuid()) {
    if (err) *err = "the spill directory " + p + " is owned by uid " + std::to_string(sb.st_uid) + ", not by this server (uid " +
                    std::to_string(static_cast<unsigned>(::geteuid())) + "): refused";
    return false;
  }
  if ((sb.st_mode & 077) != 0) {
    char mode[16];
    std::snprintf(mode, sizeof mode, "%04o", static_cast<unsigned>(sb.st_mode & 07777));
    if (err) *err = "the spill directory " + p + " has mode " + mode + ": group/other access refused (chmod 700 it)";
    return false;
  }
  return true;
}

int mkdirs(const std::string &p, std::string *err) {
  std::string built;
  for (size_t i = 0; i < p.size(); ++i) {
    built += p[i];
    if (p[i] != '/' || i == 0) continue;
    if (::mkdir(built.c_str(), 0700) != 0 && errno != EEXIST) {
      if (err) *err = "mkdir " + built + ": " + std::strerror(errno);
      return -1;
    }
  }
  if (::mkdir(p.c_str(), 0700) != 0 && errno != EEXIST) {  // the last element: the loop above made the intermediate ones only
    if (err) *err = "mkdir " + p + ": " + std::strerror(errno);
    return -1;
  }
  struct stat sb;
  if (::stat(p.c_str(), &sb) != 0) {
    if (err) *err = "stat " + p + ": " + std::strerror(errno);
    return -1;
  }
  if (!S_ISDIR(sb.st_mode)) {
    if (err) *err = p + " is not a directory";
    return -1;
  }
  return 0;
}

bool read_all(int fd, unsigned char *p, size_t n) {  // loop over short reads
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd, p + got, n - got);
    if (r == 0) return false;
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(r);
  }
  return true;
}
bool write_all(int fd, const unsigned char *p, size_t n) {
  size_t done = 0;
  while (done < n) {
    const ssize_t w = ::write(fd, p + done, n - done);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
}
}  // namespace

namespace {
// The IEEE 802.3 polynomial, reflected: t[0] is the bytewise table, t[k][i] = the CRC of byte i followed by k zero bytes
// (slice-by-8). Built once, thread-safely (a function-local static: the engine thread and a KvSpillWriter thread both
// fold CRCs; an earlier `static bool init` table was a race between them).
struct CrcTables {
  uint32_t t[8][256];
  CrcTables() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[0][i] = c;
    }
    for (int k = 1; k < 8; ++k)
      for (uint32_t i = 0; i < 256; ++i) t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFF];
  }
};
const CrcTables &crc_tables() {
  static const CrcTables tabs;
  return tabs;
}
}  // namespace

uint32_t KvSpill::crc32_bytewise(uint32_t crc, const void *data, size_t bytes) {
  const uint32_t *tab = crc_tables().t[0];
  const unsigned char *p = static_cast<const unsigned char *>(data);
  uint32_t r = crc;
  for (size_t i = 0; i < bytes; ++i) r = tab[(r ^ p[i]) & 0xFF] ^ (r >> 8);
  return r;
}

uint32_t KvSpill::crc32(uint32_t crc, const void *data, size_t bytes) {
  // A raw accumulation (no pre/post inversion): crc32(crc32(0, a, n), b, m) == crc32(0, a ++ b, n + m), which is what
  // lets a GiB-scale payload be folded chunk by chunk through a small buffer.
  // eight bytes a step (the bytewise loop ran ~0.5 GB/s: ~10 s of a 5.8 GB image's 27.6 s on the engine thread).
  // The word loads below are little-endian; any other host takes the bytewise loop (the same value either way).
  if constexpr (std::endian::native != std::endian::little) return crc32_bytewise(crc, data, bytes);
  const CrcTables &T = crc_tables();
  const unsigned char *p = static_cast<const unsigned char *>(data);
  uint32_t r = crc;
  while (bytes >= 8) {
    uint32_t lo, hi;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
    lo ^= r;
    r = T.t[7][lo & 0xFF] ^ T.t[6][(lo >> 8) & 0xFF] ^ T.t[5][(lo >> 16) & 0xFF] ^ T.t[4][lo >> 24] ^ T.t[3][hi & 0xFF] ^
        T.t[2][(hi >> 8) & 0xFF] ^ T.t[1][(hi >> 16) & 0xFF] ^ T.t[0][hi >> 24];
    p += 8;
    bytes -= 8;
  }
  for (size_t i = 0; i < bytes; ++i) r = T.t[0][(r ^ p[i]) & 0xFF] ^ (r >> 8);
  return r;
}

// ---- the I/O machinery ----

namespace {
uint32_t gf2_times(const uint32_t *mat, uint32_t vec) {
  uint32_t sum = 0;
  while (vec) {
    if (vec & 1) sum ^= *mat;
    vec >>= 1;
    ++mat;
  }
  return sum;
}
void gf2_square(uint32_t *square, const uint32_t *mat) {
  for (int n = 0; n < 32; ++n) square[n] = gf2_times(mat, mat[n]);
}
}  // namespace

uint32_t kv_crc32_combine(uint32_t crc_a, uint32_t crc_b, uint64_t len_b) {
  if (len_b == 0) return crc_a;
  // The register after A||B (raw accumulation, init 0) is A's register fed |B| zero bytes, xor B's own: the operator "feed a
  // zero byte" is linear, so it is squared up to the length (zlib's crc32_combine, whose matrices act on this same register).
  uint32_t even[32], odd[32];
  odd[0] = 0xEDB88320u;  // one zero bit
  uint32_t row = 1;
  for (int n = 1; n < 32; ++n, row <<= 1) odd[n] = row;
  gf2_square(even, odd);  // two zero bits
  gf2_square(odd, even);  // four
  do {
    gf2_square(even, odd);  // the first pass: eight bits = one byte
    if (len_b & 1) crc_a = gf2_times(even, crc_a);
    len_b >>= 1;
    if (len_b == 0) break;
    gf2_square(odd, even);
    if (len_b & 1) crc_a = gf2_times(odd, crc_a);
    len_b >>= 1;
  } while (len_b != 0);
  return crc_a ^ crc_b;
}

KvIoPool::KvIoPool(int threads) {
  const int n = std::max(1, threads);
  for (int i = 0; i < n; ++i) {
    try {
      th_.emplace_back([this] { run(); });
    } catch (...) {
      break;  // no more threads (EAGAIN): the ones that started carry the load
    }
  }
}

KvIoPool::~KvIoPool() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (std::thread &t : th_)
    if (t.joinable()) t.join();  // run() leaves only when stopped and the queue is empty: every queued task ran
}

void KvIoPool::submit(std::function<void()> task, bool first) {
  if (th_.empty()) {  // no thread could start: run it here rather than lose it
    task();
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    (first ? qfirst_ : q_).push_back(std::move(task));
  }
  cv_.notify_one();
}

size_t KvIoPool::queued() const {
  std::lock_guard<std::mutex> lk(mu_);
  return q_.size() + qfirst_.size();
}

void KvIoPool::run() {
  for (;;) {
    std::function<void()> f;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !q_.empty() || !qfirst_.empty(); });
      if (q_.empty() && qfirst_.empty()) return;
      std::deque<std::function<void()>> &q = qfirst_.empty() ? q_ : qfirst_;
      f = std::move(q.front());
      q.pop_front();
    }
    f();
  }
}

KvStagePool::~KvStagePool() {
  for (unsigned char *p : free_) std::free(p);
}

void KvStagePool::configure(size_t chunk_bytes, size_t max_chunks) {
  std::lock_guard<std::mutex> lk(mu_);
  for (unsigned char *p : free_) std::free(p);
  free_.clear();
  chunk_ = chunk_bytes;
  max_ = max_chunks;
  out_ = made_ = 0;
}

bool KvStagePool::acquire(size_t n, std::vector<unsigned char *> *out) {
  std::lock_guard<std::mutex> lk(mu_);
  if (chunk_ == 0 || n > max_ - std::min(max_, out_)) return false;
  const size_t fresh = n > free_.size() ? n - free_.size() : 0;
  std::vector<unsigned char *> made;
  for (size_t i = 0; i < fresh; ++i) {
    void *p = nullptr;
    if (::posix_memalign(&p, 4096, chunk_) != 0 || !p) {
      for (unsigned char *q : made) std::free(q);
      return false;
    }
    made.push_back(static_cast<unsigned char *>(p));
  }
  for (unsigned char *p : made) out->push_back(p);
  made_ += made.size();
  for (size_t i = 0; i < n - fresh; ++i) {
    out->push_back(free_.back());
    free_.pop_back();
  }
  out_ += n;
  return true;
}

void KvStagePool::release(std::vector<unsigned char *> &chunks) {
  std::lock_guard<std::mutex> lk(mu_);
  out_ -= std::min(out_, chunks.size());
  for (unsigned char *p : chunks) free_.push_back(p);
  chunks.clear();
}

void KvSpill::set_io(const KvIoConfig &c) {
  shutdown_io();
  io_ = c;
  if (io_.chunk_bytes == 0) io_.chunk_bytes = 8u << 20;
  if (io_.queue_depth <= 0) io_.queue_depth = 16;
  if (io_.n_write > 0) {
    wstage_.configure(io_.chunk_bytes, std::max<size_t>(1, static_cast<size_t>(io_.write_stage_bytes / io_.chunk_bytes)));
    wpool_ = std::make_unique<KvIoPool>(io_.n_write);
  }
  if (io_.n_read > 0) {
    rstage_.configure(io_.chunk_bytes, std::max<size_t>(1, static_cast<size_t>(io_.read_stage_bytes / io_.chunk_bytes)));
    rpool_ = std::make_unique<KvIoPool>(io_.n_read);
  }
}

void KvSpill::shutdown_io() {
  drain();
  wpool_.reset();  // joins: every task queued ran
  rpool_.reset();
}

void KvSpill::drain() {
  std::unique_lock<std::mutex> lk(mu_);
  idle_cv_.wait(lk, [&] { return wq_records_ == 0 && rq_inflight_ == 0; });
}

KvSpill::IoGauges KvSpill::io_gauges() const {
  std::lock_guard<std::mutex> lk(mu_);
  IoGauges g;
  g.write_records = wq_records_;
  g.write_staged_bytes = wq_bytes_;
  uint64_t n = 0;
  for (const auto &kv : cat_)
    if (kv.second.pre) ++n;
  g.read_records = n;
  g.read_staged_bytes = static_cast<uint64_t>(rstage_.in_use()) * rstage_.chunk_bytes();
  return g;
}

KvSpill::Ready KvSpill::ready(uint64_t key) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return Ready::kMissing;
  if (it->second.pre && it->second.pre->state.load(std::memory_order_acquire) == 0) return Ready::kLoading;
  return Ready::kReady;  // (a demotion's staged copy is readable at once)
}

bool KvSpill::open(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  return open_dir(std::vector<std::string>{dir}, cap_bytes, err);
}

bool KvSpill::open(const std::vector<std::string> &dirs, uint64_t cap_bytes, std::string *err) { return open_dir(dirs, cap_bytes, err); }

bool KvSpill::open_dir(const std::vector<std::string> &dirs, uint64_t cap_bytes, std::string *err) {
  if (dirs.empty()) {
    if (err) *err = "the spill directory is empty";
    return false;
  }
  std::vector<std::string> abs_dirs;
  for (const std::string &dir : dirs) {
    if (dir.empty()) {
      if (err) *err = "the spill directory is empty";
      return false;
    }
    std::string lex;
    if (!no_symlinks(dir, &lex, err)) return false;
    const std::string abs = abspath(lex);  // no symlink in the path, so this is `lex` made canonical
    if (is_under(abs, "/dev/shm")) {  // this tier is a filesystem tier, not a shared-memory mapping the driver pins
      if (err) *err = "the spill directory " + abs + " is under /dev/shm: Tier-2 spill is a plain file store";
      return false;
    }
    if (std::find(abs_dirs.begin(), abs_dirs.end(), abs) != abs_dirs.end()) {
      if (err) *err = "the spill directory " + abs + " is named twice";
      return false;
    }
    if (mkdirs(abs, err) != 0) return false;
    // mkdirs may have created components, and a path can change between the two looks: check again, then judge the
    // directory (owner, mode) by an fd opened without following a symlink.
    std::string again;
    if (!no_symlinks(abs, &again, err) || again != abs || !check_dir(abs, err)) {
      if (err && err->empty()) *err = "the spill directory " + abs + " changed while it was being opened";
      return false;
    }
    abs_dirs.push_back(abs);
  }
  close();  // a reopen starts from the new directory's records (max_key_ stays: keys are never handed out twice)
  dirs_ = abs_dirs;
  dir_ = dirs_[0];
  cap_ = cap_bytes;  // 0 = uncapped
  open_.store(true, std::memory_order_release);
  std::string swe;
  sweep(&swe);  // the directories are the truth: an interrupted .tmp goes, an unreadable record goes, the cap is applied
  return true;
}

void KvSpill::close() {
  drain();  // a demotion being written or a record being read ahead finishes (or is dropped) before the catalog goes
  open_.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lk(mu_);
  cat_.clear();
  st_.bytes = 0;
  st_.ram_bytes = 0;
  ram_ = false;  // the caller owns the arena: nothing to release here
  chunk_ = 0;
  chunk_ptr_.clear();
  free_.clear();
  write_pinned_ = read_pinned_ = 0;
  cs_ = KvCpuTierStats{};
}

bool KvSpill::open_ram(const std::vector<RamRegion> &regions, size_t chunk_bytes, const std::string &fs_dir, uint64_t fs_cap, std::string *err) {
  return open_ram(regions, chunk_bytes, fs_dir.empty() ? std::vector<std::string>{} : std::vector<std::string>{fs_dir}, fs_cap, err);
}

bool KvSpill::open_ram(const std::vector<RamRegion> &regions, size_t chunk_bytes, const std::vector<std::string> &fs_dirs, uint64_t fs_cap, std::string *err) {
  if (chunk_bytes == 0) {
    if (err) *err = "the RAM tier's slot size is 0";
    return false;
  }
  size_t slots = 0;
  for (const RamRegion &r : regions) {
    if (!r.p) {
      if (err) *err = "the RAM tier's arena has a null region";
      return false;
    }
    slots += r.bytes / chunk_bytes;
  }
  if (slots < 2) {
    if (err) *err = "the RAM tier's arena holds fewer than two " + std::to_string(chunk_bytes >> 10) + " KiB slots";
    return false;
  }
  if (slots > 0xFFFFFFF0ull) {
    if (err) *err = "the RAM tier's arena has more slots than the store numbers";
    return false;
  }
  // the file-system tier first: it closes and reopens the store, so the RAM state is set up over what it left
  if (!fs_dirs.empty()) {
    if (!open_dir(fs_dirs, fs_cap, err)) return false;
  } else {
    close();
    dir_.clear();
    dirs_.clear();
    cap_ = 0;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    ram_ = true;
    chunk_ = chunk_bytes;
    chunk_ptr_.clear();
    chunk_ptr_.reserve(slots);
    for (const RamRegion &r : regions)
      for (size_t i = 0; i + chunk_bytes <= r.bytes; i += chunk_bytes) chunk_ptr_.push_back(static_cast<unsigned char *>(r.p) + i);
    free_.clear();
    free_.reserve(slots);
    for (size_t i = slots; i-- > 0;) free_.push_back(static_cast<uint32_t>(i));  // slot 0 is taken first
    write_pinned_ = read_pinned_ = 0;
    cs_ = KvCpuTierStats{};
    cs_.on = true;
    cs_.chunk_bytes = chunk_bytes;
    cs_.num_chunks = slots;
  }
  open_.store(true, std::memory_order_release);
  return true;
}

KvCpuTierStats KvSpill::cpu_stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  KvCpuTierStats s = cs_;
  s.on = ram_;
  if (ram_) {
    s.resident_chunks = chunk_ptr_.size() - free_.size();
    s.write_pinned_chunks = write_pinned_;
    s.read_pinned_chunks = read_pinned_;
  }
  return s;
}

std::string KvSpill::path_of(const Meta &m) const {
  char name[128];
  std::snprintf(name, sizeof name, "/%u-%llu.bin", static_cast<unsigned>(m.kind), static_cast<unsigned long long>(m.key));
  return dir_of(m.key) + name;
}

bool KvSpill::path_of_key(uint64_t key, std::string *p) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return false;
  *p = path_of(it->second.m);
  return true;
}

// ---- writing one record ----

bool KvSpill::save(const Meta &m, const void *data, size_t bytes, std::string *err) {
  Out out;
  if (!out.open(*this, m, err)) return false;
  if (!out.write(data, bytes)) {
    if (err) *err = "writing the spilled payload of record " + std::to_string(m.key) + ": " + std::strerror(errno);
    out.close();
    return false;
  }
  return out.finish(err);
}

bool KvSpill::Out::open(class KvSpill &s, const Meta &m, std::string *err, bool to_file) {
  close();
  if (!s.is_open()) {
    if (err) *err = "the spill store is not open";
    return false;
  }
  if (to_file && !s.has_fs()) {
    if (err) *err = "the spill store has no directory";
    return false;
  }
  sp_ = &s;
  m_ = m;
  m_.bytes = 0;
  off_ = 0;
  crc_ = 0;
  if (s.ram_ && !to_file) {  // the CPU primary tier: arena slots, taken as the payload grows
    chunks_.clear();
    ram_open_ = true;
    return true;
  }
  final_ = s.path_of(m);
  // a sequence after the pid. With the commit on its own thread, two writes of one key can be in flight at once
  // (the second being written while the first waits for its fsync), and a shared `.tmp.<pid>` was truncated under the
  // first by the second's open. sweep() removes any name with ".tmp." in it, so old and new names are swept alike.
  static std::atomic<uint64_t> tmp_seq{0};
  // O_EXCL | O_NOFOLLOW: the name must be new (a planted file or symlink at it is never written through), mode 0600. A
  // name already taken (a leftover of an earlier run with this pid) is skipped to the next sequence number.
  constexpr int kTmpTries = 16;
  for (int attempt = 0;; ++attempt) {
    tmp_ = final_ + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(tmp_seq.fetch_add(1) + 1);
    fd_ = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd_ >= 0) break;
    if (errno == EEXIST && attempt + 1 < kTmpTries) continue;
    if (err) *err = "open " + tmp_ + ": " + std::strerror(errno);
    sp_ = nullptr;
    return false;
  }
  const std::vector<unsigned char> head(KvSpill::kHeaderBytes, 0);  // its real content goes at finish()
  if (!write_all(fd_, head.data(), head.size())) {
    if (err) *err = "write " + tmp_ + ": " + std::strerror(errno);
    close();
    return false;
  }
  return true;
}

bool KvSpill::Out::write_ram(const void *data, size_t bytes) {
  KvSpill &s = *sp_;
  const size_t C = s.chunk_;
  const size_t need = static_cast<size_t>((off_ + bytes + C - 1) / C);
  if (need > chunks_.size()) {
    // the companion (the snapshot this KV image is useless without) is not a victim of its own image's room
    if (!s.ram_reserve(need - chunks_.size(), m_.companion, 0, &chunks_)) return false;
  }
  const unsigned char *src = static_cast<const unsigned char *>(data);
  uint64_t pos = off_;
  size_t left = bytes;
  while (left > 0) {
    const size_t ci = static_cast<size_t>(pos / C), co = static_cast<size_t>(pos % C), n = std::min(left, C - co);
    std::memcpy(s.slot(chunks_[ci]) + co, src, n);
    src += n;
    pos += n;
    left -= n;
  }
  off_ = pos;
  return true;
}

bool KvSpill::Out::reserve(uint64_t total_bytes) {
  if (!ram_open_) return fd_ >= 0;
  const size_t C = sp_->chunk_;
  const size_t need = static_cast<size_t>((total_bytes + C - 1) / C);
  if (need <= chunks_.size()) return true;
  return sp_->ram_reserve(need - chunks_.size(), m_.companion, 0, &chunks_);
}

bool KvSpill::Out::write(const void *data, size_t bytes) {
  if (ram_open_) return (bytes == 0 || data != nullptr) && write_ram(data, bytes);
  if (fd_ < 0 || (bytes != 0 && data == nullptr)) return false;
  if (!write_all(fd_, static_cast<const unsigned char *>(data), bytes)) return false;
  crc_ = KvSpill::crc32(crc_, data, bytes);
  off_ += bytes;
  return true;
}

bool KvSpill::Out::write_at(uint64_t off, const void *data, size_t bytes) {
  if (ram_open_) {  // arena slots: the record's whole size was reserved up front; bytes land at their offsets (disjoint ranges)
    if (bytes == 0) return true;
    const size_t C = sp_->chunk_;
    if (data == nullptr || off + bytes > static_cast<uint64_t>(chunks_.size()) * C) return false;
    const unsigned char *src = static_cast<const unsigned char *>(data);
    uint64_t pos = off;
    size_t left = bytes;
    while (left > 0) {
      const size_t ci = static_cast<size_t>(pos / C), co = static_cast<size_t>(pos % C), n = std::min(left, C - co);
      std::memcpy(sp_->slot(chunks_[ci]) + co, src, n);
      src += n;
      pos += n;
      left -= n;
    }
    return true;
  }
  if (fd_ < 0 || (bytes != 0 && data == nullptr)) return false;
  const unsigned char *p = static_cast<const unsigned char *>(data);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t w = ::pwrite(fd_, p + done, bytes - done, static_cast<off_t>(KvSpill::kHeaderBytes + off + done));
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
}

bool KvSpill::Out::finish_ram(std::string *err, const std::atomic<bool> *abandon) {
  KvSpill &s = *sp_;
  const bool gone_companion = m_.companion != 0 && !s.has(m_.companion);
  const bool was_dropped = abandon && abandon->load(std::memory_order_acquire);
  if (gone_companion || was_dropped) {
    if (err) *err = "record " + std::to_string(m_.key) + (was_dropped ? " was dropped" : "'s companion record " + std::to_string(m_.companion) + " is gone");
    close();
    return false;
  }
  m_.bytes = off_;
  std::vector<std::string> gone;  // files of a record this one replaced (a key written again)
  bool orphan = false, dropped = false;
  {
    std::lock_guard<std::mutex> lk(s.mu_);
    s.write_pinned_ -= chunks_.size();
    orphan = m_.companion != 0 && s.cat_.count(m_.companion) == 0;  // its partner left while this was written
    dropped = abandon && abandon->load(std::memory_order_acquire);
    orphan = orphan || dropped;
    if (const auto prev = s.cat_.find(m_.key); prev != s.cat_.end()) {
      if (prev->second.ram) {
        s.st_.ram_bytes -= std::min<uint64_t>(s.st_.ram_bytes, prev->second.m.bytes);
        s.ram_free_locked(prev->second.chunks);
      } else {
        s.note_bytes(-static_cast<int64_t>(prev->second.m.bytes));
        gone.push_back(s.path_of(prev->second.m));
      }
      s.cat_.erase(prev);
    }
    s.max_key_ = std::max(s.max_key_, m_.key);
    if (orphan) {
      s.ram_free_locked(chunks_);
    } else {
      Entry e;
      e.m = m_;
      e.seq = ++s.seq_;
      e.ram = true;
      s.cs_.allocation_size.observe(static_cast<double>(chunks_.size()));
      e.chunks = std::move(chunks_);
      e.ready_s = e.demand_s = now_s();
      s.st_.ram_bytes += off_;
      s.st_.saves++;
      s.cat_[m_.key] = std::move(e);
    }
  }
  for (const std::string &p : gone) ::unlink(p.c_str());
  chunks_.clear();
  ram_open_ = false;
  sp_ = nullptr;
  if (orphan && err)
    *err = "record " + std::to_string(m_.key) + (dropped ? " was dropped" : "'s companion record " + std::to_string(m_.companion) + " is gone");
  return !orphan;
}

bool KvSpill::Out::finish(std::string *err, const std::atomic<bool> *abandon) {
  if (ram_open_) return finish_ram(err, abandon);
  if (fd_ < 0) {
    if (err) *err = "no spill write in progress";
    return false;
  }
  // a KV image whose snapshot record is already gone (the cap took it while this one was written, or its write
  // failed) resumes nothing: it is not committed (and its fsync is not paid for). Checked again at the catalog insert,
  // with the abandon flag (a record the engine dropped meanwhile).
  if ((m_.companion != 0 && !sp_->has(m_.companion)) || (abandon && abandon->load(std::memory_order_acquire))) {
    if (err) *err = "record " + std::to_string(m_.key) + (abandon && abandon->load() ? " was dropped" : "'s companion record " + std::to_string(m_.companion) + " is gone");
    close();
    return false;
  }
  unsigned char head[KvSpill::kHeaderBytes] = {};
  put(head, kOffMagic, KvSpill::kMagic);
  put(head, kOffVersion, KvSpill::kVersion);
  put(head, kOffKind, m_.kind);
  put(head, kOffSlot, m_.slot);
  put(head, kOffPos, m_.pos);
  put(head, kOffBytes, off_);
  for (int i = 0; i < 4; ++i) put(head, kOffAux + 8 * static_cast<size_t>(i), m_.aux[i]);
  put(head, kOffCrc, crc_);
  put(head, kOffHdrCrc, KvSpill::crc32(0, head, kOffHdrCrc));
  if (::pwrite(fd_, head, sizeof head, 0) != static_cast<ssize_t>(sizeof head)) {
    if (err) *err = "pwrite the header of " + tmp_ + ": " + std::strerror(errno);
    close();
    return false;
  }
  if (::fsync(fd_) != 0) {  // the bytes are on the media before the rename: the rename is the commit point
    if (err) *err = "fsync " + tmp_ + ": " + std::strerror(errno);
    close();
    return false;
  }
  if (::close(fd_) != 0) {
    fd_ = -1;
    if (err) *err = "close " + tmp_ + ": " + std::strerror(errno);
    ::unlink(tmp_.c_str());  // was left behind (close() only unlinks while it holds the fd)
    return false;
  }
  fd_ = -1;
  if (::rename(tmp_.c_str(), final_.c_str()) != 0) {
    if (err) *err = "rename " + tmp_ + " -> " + final_ + ": " + std::strerror(errno);
    ::unlink(tmp_.c_str());
    return false;
  }
  // The rename made the record visible; syncing the directory makes that visibility survive a crash. Without it the
  // filesystem may come back with the bytes and no name (or the old .tmp name), which reads as a miss forever. Opened
  // here instead of held open for the store's life: one open per record is nothing beside the GiB-scale write it
  // follows, and a cached fd would need a destructor to close it (KvSpill has none, and open() is its only setup).
  const int dfd = ::open(sp_->dir_of(m_.key).c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  const bool synced = dfd >= 0 && ::fsync(dfd) == 0;
  if (dfd >= 0) ::close(dfd);
  m_.bytes = off_;
  std::vector<std::string> gone;  // the cap's victims: unlinked after the lock is let go (a GiB file's unlink takes a while)
  bool orphan = false, dropped = false;
  {
    std::lock_guard<std::mutex> lk(sp_->mu_);
    if (synced) ++sp_->st_.dir_syncs;
    else ++sp_->st_.dir_sync_failures;  // the record stands (the rename happened); only its durability is not guaranteed
    orphan = m_.companion != 0 && sp_->cat_.count(m_.companion) == 0;  // its partner left while it was synced
    dropped = abandon && abandon->load(std::memory_order_acquire);    // the engine dropped it while it was synced
    orphan = orphan || dropped;  // either way it does not enter the catalog, and the cap evicts nothing for it
    auto prev = sp_->cat_.find(m_.key);  // the same key rewritten: its bytes leave the total
    if (prev != sp_->cat_.end() && prev->second.ram) {
      // a record the arena gave up, written to a file (KvSpill::demote): a reload that pinned its slots meanwhile keeps
      // them (the file is dropped, the record stays in the arena); otherwise the file replaces it and the slots go back
      if (prev->second.readers > 0) {
        orphan = true;
        prev = sp_->cat_.end();
      } else {
        sp_->st_.ram_bytes -= std::min<uint64_t>(sp_->st_.ram_bytes, prev->second.m.bytes);
        sp_->ram_note_evict_locked(prev->second, true);
        sp_->ram_free_locked(prev->second.chunks);
        sp_->cat_.erase(prev);
        sp_->st_.demotions++;
        prev = sp_->cat_.end();
      }
    }
    if (prev != sp_->cat_.end() && prev->second.staged) {
      // a demotion's staged copy (async demotion): the file now stands for it. The copy is held by whoever still reads it and
      // by the writer's own tasks; the catalog's reference goes. (Its bytes were never counted against the cap: it was no file.)
      sp_->cat_.erase(prev);
      if (!orphan) sp_->st_.demotions++;
      prev = sp_->cat_.end();
    }
    if (prev != sp_->cat_.end()) {
      sp_->note_bytes(-static_cast<int64_t>(prev->second.m.bytes));
      // the rename replaced the old file only when it had the same name; one of another kind (`1-K.bin` under
      // `2-K.bin`) would stay on disk outside the catalog and come back as phantom bytes at the next sweep.
      if (prev->second.m.kind != m_.kind) gone.push_back(sp_->path_of(prev->second.m));
      sp_->cat_.erase(prev);
    }
    sp_->max_key_ = std::max(sp_->max_key_, m_.key);
    if (orphan) {
      gone.push_back(final_);
    } else {
      sp_->note_bytes(static_cast<int64_t>(off_));
      sp_->st_.saves++;
      sp_->cat_[m_.key] = Entry{m_, ++sp_->seq_};
      sp_->cap_victims_locked(m_.key, &gone);
    }
  }
  for (const std::string &p : gone) ::unlink(p.c_str());
  if (orphan && err)
    *err = "record " + std::to_string(m_.key) + (dropped ? " was dropped" : "'s companion record " + std::to_string(m_.companion) + " is gone");
  sp_ = nullptr;
  return !orphan;
}

void KvSpill::Out::close() {
  if (ram_open_) {  // an unfinished RAM write gives its slots back
    if (sp_) sp_->ram_give_back(chunks_);
    chunks_.clear();
    ram_open_ = false;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
    if (!tmp_.empty()) ::unlink(tmp_.c_str());  // an unfinished write leaves nothing a reader could mistake for a record
  }
  sp_ = nullptr;
}

// ---- reading one record ----

bool KvSpill::In::open(class KvSpill &s, uint64_t key, Meta *m, std::string *err) {
  close();
  if (!s.is_open()) {
    if (err) *err = "the spill store is not open";
    return false;
  }
  {  // a record in arena slots: pinned against eviction until close(); a demand (vllm's ever_used) for the age metrics
    std::lock_guard<std::mutex> lk(s.mu_);
    const auto it = s.cat_.find(key);
    if (it != s.cat_.end() && it->second.ram) {
      Entry &e = it->second;
      ++e.readers;
      s.read_pinned_ += e.chunks.size();
      const double t = now_s();
      if (!e.used) {
        e.used = true;
        s.cs_.time_to_first_demand.observe(t - e.ready_s);
      }
      e.demand_s = t;
      chunks_ = e.chunks;
      m_ = e.m;
      off_ = 0;
      fold_ = want_ = 0;
      short_read_ = false;
      ram_pinned_ = true;
      sp_ = &s;
      if (m) *m = m_;
      return true;
    }
  }
  // a record held in staging: a demotion whose file is not committed yet (its only copy), or a file read ahead. The copy is
  // shared, so it stays whole for this reader whatever the writer or the catalog does meanwhile.
  std::shared_ptr<KvStaged> st;
  {
    std::lock_guard<std::mutex> lk(s.mu_);
    const auto it = s.cat_.find(key);
    if (it != s.cat_.end()) st = it->second.staged ? it->second.staged : it->second.pre;
    if (st && it->second.pre && !it->second.staged && st->state.load(std::memory_order_acquire) == 2) {  // a read-ahead that failed: the file read decides
      it->second.pre.reset();
      st.reset();
    }
  }
  if (st) {
    if (st->state.load(std::memory_order_acquire) == 0) {  // being read ahead: this record's wait, and only this one's
      std::unique_lock<std::mutex> lk(st->mu);
      st->cv.wait(lk, [&] { return st->state.load(std::memory_order_acquire) != 0; });
    }
    if (st->state.load(std::memory_order_acquire) == 1) {
      std::lock_guard<std::mutex> lk(s.mu_);
      if (const auto it = s.cat_.find(key); it != s.cat_.end()) {
        m_ = it->second.m;
        m_.bytes = st->bytes;
        it->second.demand_s = now_s();
        ++s.st_.pre_hits;
        staged_ = std::move(st);
        off_ = 0;
        fold_ = want_ = 0;
        short_read_ = false;
        sp_ = &s;
        if (m) *m = m_;
        return true;
      }
    }
    // failed meanwhile (or the record left): the file's own read below answers (a miss when it is gone)
  }
  return open_file(s, key, m, err);
}

bool KvSpill::In::open_file(class KvSpill &s, uint64_t key, Meta *m, std::string *err) {
  Meta known;
  if (!s.meta(key, &known)) {
    s.count(&Stats::misses);
    if (err) *err = "no spilled record " + std::to_string(key);
    return false;
  }
  const std::string path = s.path_of(known);
  fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd_ < 0) {
    s.count(&Stats::misses);
    if (err) *err = "open " + path + ": " + std::strerror(errno);
    s.erase(key);
    return false;
  }
  struct stat fsb;
  if (::fstat(fd_, &fsb) != 0 || !S_ISREG(fsb.st_mode) || fsb.st_uid != ::geteuid()) {  // not a record this server wrote
    s.count(&Stats::misses);
    if (err) *err = path + " is not a regular file of this server's uid";
    ::close(fd_);
    fd_ = -1;
    s.erase(key);
    return false;
  }
  unsigned char head[KvSpill::kHeaderBytes];
  if (!read_all(fd_, head, sizeof head)) {
    s.count(&Stats::crc_failures);
    if (err) *err = "a short header in " + path;
    close();
    s.erase(key);
    return false;
  }
  if (get<uint32_t>(head, kOffMagic) != KvSpill::kMagic || get<uint16_t>(head, kOffVersion) != KvSpill::kVersion ||
      get<uint32_t>(head, kOffHdrCrc) != KvSpill::crc32(0, head, kOffHdrCrc)) {
    s.count(&Stats::crc_failures);
    if (err) *err = "not a whole spill record: " + path;
    close();
    s.erase(key);
    return false;
  }
  m_ = known;
  m_.kind = get<uint16_t>(head, kOffKind);
  m_.slot = get<int32_t>(head, kOffSlot);
  m_.pos = get<int64_t>(head, kOffPos);
  m_.bytes = get<uint64_t>(head, kOffBytes);
  for (int i = 0; i < 4; ++i) m_.aux[i] = get<int64_t>(head, kOffAux + 8 * static_cast<size_t>(i));
  want_ = get<uint32_t>(head, kOffCrc);  // the payload's CRC: finish() compares it against what read() folds
  fold_ = 0;
  short_read_ = false;
  off_ = 0;
  sp_ = &s;
  path_ = path;
  if (m) *m = m_;
  return true;
}

size_t KvSpill::In::read(void *data, size_t bytes) {
  if (staged_) {
    const size_t C = staged_->chunk;
    const size_t n = static_cast<size_t>(std::min<uint64_t>(bytes, m_.bytes - off_));
    unsigned char *dst = static_cast<unsigned char *>(data);
    size_t left = n;
    while (left > 0) {
      const size_t ci = static_cast<size_t>(off_ / C), co = static_cast<size_t>(off_ % C), k = std::min(left, C - co);
      std::memcpy(dst, staged_->chunks[ci] + co, k);
      dst += k;
      off_ += k;
      left -= k;
    }
    return n;
  }
  if (ram_pinned_) {
    const size_t C = sp_->chunk_;
    const size_t n = static_cast<size_t>(std::min<uint64_t>(bytes, m_.bytes - off_));
    unsigned char *dst = static_cast<unsigned char *>(data);
    size_t left = n;
    while (left > 0) {
      const size_t ci = static_cast<size_t>(off_ / C), co = static_cast<size_t>(off_ % C), k = std::min(left, C - co);
      std::memcpy(dst, sp_->slot(chunks_[ci]) + co, k);
      dst += k;
      off_ += k;
      left -= k;
    }
    return n;
  }
  if (fd_ < 0 || short_read_) return 0;
  const uint64_t n = std::min<uint64_t>(bytes, m_.bytes - off_);
  if (n == 0) return 0;
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd_, static_cast<char *>(data) + got, n - got);
    if (r == 0) {
      short_read_ = true;  // the file ends before the payload its header claims
      break;
    }
    if (r < 0) {
      if (errno == EINTR) continue;
      short_read_ = true;
      break;
    }
    got += static_cast<size_t>(r);
  }
  fold_ = KvSpill::crc32(fold_, data, got);
  off_ += got;
  return got;
}

bool KvSpill::In::finish(std::string *err) {
  if (staged_) {  // staging: the CRC was checked when it was read ahead, or the bytes are the engine's own copy; the length is the check
    const bool whole = off_ == m_.bytes;
    auto *store = sp_;
    close();
    if (!whole) {
      if (err) *err = "a short read of record " + std::to_string(m_.key);
      return false;
    }
    store->count(&Stats::loads);
    return true;
  }
  if (ram_pinned_) {  // no CRC over host memory: the length is the check
    const bool whole = off_ == m_.bytes;
    auto *store = sp_;
    close();
    if (!whole) {
      if (err) *err = "a short read of record " + std::to_string(m_.key);
      return false;
    }
    store->count(&Stats::loads);
    return true;
  }
  if (fd_ < 0) {
    if (err) *err = "no spill read in progress";
    return false;
  }
  const bool whole = off_ == m_.bytes && !short_read_;
  const bool same = fold_ == want_;
  auto *store = sp_;  // close() drops the reference, so keep it for the accounting below
  close();
  if (!whole) {
    store->count(&Stats::crc_failures);
    if (err) *err = "a short payload in " + path_ + ": " + std::to_string(off_) + " of " + std::to_string(m_.bytes);
    store->erase(m_.key);
    return false;
  }
  if (!same) {
    store->count(&Stats::crc_failures);
    if (err) *err = "the payload of " + path_ + " is not byte-identical to what was written";
    store->erase(m_.key);
    return false;
  }
  store->count(&Stats::loads);
  return true;
}

void KvSpill::In::close() {
  staged_.reset();
  if (ram_pinned_) {
    {
      std::lock_guard<std::mutex> lk(sp_->mu_);
      if (const auto it = sp_->cat_.find(m_.key); it != sp_->cat_.end() && it->second.readers > 0) --it->second.readers;
      sp_->read_pinned_ -= std::min<uint64_t>(sp_->read_pinned_, chunks_.size());
    }
    chunks_.clear();
    ram_pinned_ = false;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  sp_ = nullptr;
}

bool KvSpill::has(uint64_t key) const {
  std::lock_guard<std::mutex> lk(mu_);
  return cat_.count(key) != 0;
}

std::vector<uint64_t> KvSpill::keys() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<uint64_t> out;
  out.reserve(cat_.size());
  for (const auto &[k, _] : cat_) out.push_back(k);
  return out;
}

bool KvSpill::meta(uint64_t key, Meta *m) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return false;
  if (m) *m = it->second.m;
  return true;
}

bool KvSpill::forget(uint64_t key, std::string *path) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cat_.find(key);
  if (it == cat_.end()) return false;
  if (it->second.ram) {  // arena slots: they go back at once, nothing to unlink (a record being read or demoted stays)
    if (it->second.readers > 0 || it->second.demoting) return false;
    if (path) path->clear();
    st_.ram_bytes -= std::min<uint64_t>(st_.ram_bytes, it->second.m.bytes);
    ram_free_locked(it->second.chunks);
    cat_.erase(it);
    return true;
  }
  if (it->second.staged) {  // a demotion in flight: its write is abandoned (the writer sees the flag), no file name exists yet
    it->second.staged->cancelled.store(true, std::memory_order_release);
    if (path) path->clear();
    cat_.erase(it);
    return true;
  }
  if (path) *path = path_of(it->second.m);
  note_bytes(-static_cast<int64_t>(it->second.m.bytes));
  cat_.erase(it);  // (a read-ahead copy of the file goes with the entry; a reader holding it keeps it whole)
  return true;
}

bool KvSpill::erase(uint64_t key) {
  std::string p;
  if (!forget(key, &p)) return false;
  return p.empty() || ::unlink(p.c_str()) == 0;  // keys are never reused (next_key()), so no record can take this name between the two
}

// ---- the RAM backend's arena ----

void KvSpill::ram_free_locked(std::vector<uint32_t> &slots) {
  for (const uint32_t s : slots) free_.push_back(s);
  slots.clear();
}

void KvSpill::ram_give_back(std::vector<uint32_t> &slots) {
  std::lock_guard<std::mutex> lk(mu_);
  write_pinned_ -= std::min<uint64_t>(write_pinned_, slots.size());
  ram_free_locked(slots);
}

void KvSpill::ram_note_evict_locked(const Entry &e, bool demoted) {
  const uint64_t n = e.chunks.size();
  const double t = now_s();
  (e.used ? cs_.evicted_used_chunks : cs_.evicted_unused_chunks) += n;
  cs_.lifetime_eviction.observe(t - e.ready_s);
  if (e.used) cs_.idle_before_evict.observe(t - e.demand_s);
  if (demoted) cs_.demoted_chunks += n;
  else ++st_.ram_evictions;
}

bool KvSpill::demote(uint64_t key) {
  Meta m;
  std::vector<uint32_t> chunks;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = cat_.find(key);
    if (it == cat_.end() || !it->second.ram) return false;
    m = it->second.m;
    chunks = it->second.chunks;  // not freed while `demoting` is set: nothing else takes a record that is being moved
  }
  const auto t0 = Clock::now();
  Out out;
  std::string e;
  if (!out.open(*this, m, &e, /*to_file=*/true)) return false;
  uint64_t left = m.bytes;
  for (const uint32_t c : chunks) {
    const size_t n = static_cast<size_t>(std::min<uint64_t>(left, chunk_));
    if (!out.write(slot(c), n)) {
      out.close();
      return false;
    }
    left -= n;
  }
  // finish() swaps the catalog entry for the file's and gives the slots back (or, when a reload pinned the record
  // meanwhile, keeps the record in the arena and drops the file)
  if (!out.finish(&e)) return false;
  std::lock_guard<std::mutex> lk(mu_);
  st_.demote_bytes += m.bytes;
  st_.demote_s += std::chrono::duration<double>(Clock::now() - t0).count();
  return true;
}

// ---- the asynchronous demotion and the read-ahead ----

bool KvSpill::demote_async(uint64_t key) {
  Meta m;
  std::vector<uint32_t> slots;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = cat_.find(key);
    if (it == cat_.end() || !it->second.ram) return false;
    m = it->second.m;
    slots = it->second.chunks;  // held (demoting) until they are copied out: nothing else takes a record that is being moved
  }
  const size_t sc = io_.chunk_bytes;
  const size_t need = static_cast<size_t>((m.bytes + sc - 1) / sc);
  auto st = std::make_shared<KvStaged>();
  {
    std::lock_guard<std::mutex> lk(mu_);
    // backpressure: no room in staging or too many records in flight. The record is dropped by the caller (the cold path) and
    // counted; nothing here waits for the writers.
    if (wq_records_ >= static_cast<uint64_t>(io_.queue_depth) || !wstage_.acquire(need, &st->chunks)) {
      ++st_.backpressure_drops;
      return false;
    }
    st->pool = &wstage_;
    ++wq_records_;
    wq_bytes_ += static_cast<uint64_t>(need) * sc;
  }
  st->chunk = sc;
  st->bytes = m.bytes;
  // the one cost the saving thread pays: the record's bytes from the arena into staging (DRAM speed, no I/O)
  {
    uint64_t pos = 0;
    for (const uint32_t c : slots) {
      const unsigned char *src = slot(c);
      size_t left = static_cast<size_t>(std::min<uint64_t>(chunk_, m.bytes - pos));
      while (left > 0) {
        const size_t ci = static_cast<size_t>(pos / sc), co = static_cast<size_t>(pos % sc), k = std::min(left, sc - co);
        std::memcpy(st->chunks[ci] + co, src, k);
        src += k;
        pos += k;
        left -= k;
      }
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = cat_.find(key);
    if (it == cat_.end() || !it->second.ram) {  // not expected (the record was demoting); undo
      wq_bytes_ -= static_cast<uint64_t>(need) * sc;
      --wq_records_;
      idle_cv_.notify_all();
      return false;
    }
    Entry &e = it->second;
    ram_note_evict_locked(e, true);
    st_.ram_bytes -= std::min<uint64_t>(st_.ram_bytes, e.m.bytes);
    ram_free_locked(e.chunks);  // the slots are free for the save that needs them, before one byte is written
    e.ram = false;
    e.demoting = false;
    e.staged = st;
  }
  struct Job {
    std::shared_ptr<KvStaged> st;
    Meta m;
    Out out;
    std::vector<uint32_t> crcs;
    std::atomic<size_t> left{0};
    std::atomic<bool> bad{false};
    std::atomic<int64_t> ns{0};
    size_t need = 0;
  };
  auto job = std::make_shared<Job>();
  job->st = st;
  job->m = m;
  job->crcs.assign(need, 0);
  job->left.store(need);
  job->need = need;
  const auto since = [](Clock::time_point t0) { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count(); };
  // the end of the job, on whichever worker finished the last chunk: the CRC, the fsync and the rename that makes the file visible
  const auto conclude = [this, job, key, sc, since] {
    const auto t0 = Clock::now();
    KvStaged &s = *job->st;
    bool committed = false;
    if (!job->bad.load() && !s.cancelled.load(std::memory_order_acquire)) {
      uint32_t crc = 0;
      for (size_t i = 0; i < job->need; ++i) {
        const uint64_t len = std::min<uint64_t>(sc, job->m.bytes - static_cast<uint64_t>(i) * sc);
        crc = kv_crc32_combine(crc, job->crcs[i], len);
      }
      job->out.set_payload(job->m.bytes, crc);
      std::string e;
      committed = job->out.finish(&e, &s.cancelled);  // visible in the catalog as a file only from here
    }
    job->out.close();  // the .tmp of a write that did not commit goes (nothing was ever visible under the record's name)
    job->ns.fetch_add(since(t0));
    std::lock_guard<std::mutex> lk(mu_);
    if (committed) {
      st_.demote_bytes += job->m.bytes;
      st_.demote_s += static_cast<double>(job->ns.load()) / 1e9;
    } else {
      const auto it = cat_.find(key);
      if (it != cat_.end() && it->second.staged == job->st) cat_.erase(it);  // no file and no other copy: the record is gone
      if (!s.cancelled.load(std::memory_order_acquire)) ++st_.demote_failed;
    }
    wq_bytes_ -= static_cast<uint64_t>(job->need) * sc;
    --wq_records_;
    idle_cv_.notify_all();  // (under the lock: drain() may return, and the store be destroyed, only after this)
  };
  wpool_->submit([this, job, conclude, since, sc] {
    const auto t0 = Clock::now();
    std::string e;
    const bool opened = !job->st->cancelled.load(std::memory_order_acquire) && job->out.open(*this, job->m, &e, /*to_file=*/true);
    job->ns.fetch_add(since(t0));
    if (!opened) {
      job->bad.store(true);
      conclude();
      return;
    }
    for (size_t i = 0; i < job->need; ++i)
      wpool_->submit([this, job, conclude, since, sc, i] {
        const auto t1 = Clock::now();
        KvStaged &s = *job->st;
        if (!job->bad.load() && !s.cancelled.load(std::memory_order_acquire)) {
          const uint64_t off = static_cast<uint64_t>(i) * sc;
          const size_t n = static_cast<size_t>(std::min<uint64_t>(sc, job->m.bytes - off));
          if (io_probe) io_probe(true, job->m.key, off);
          if (!job->out.write_at(off, s.chunks[i], n)) job->bad.store(true);
          else job->crcs[i] = crc32(0, s.chunks[i], n);
        }
        job->ns.fetch_add(since(t1));
        if (job->left.fetch_sub(1, std::memory_order_acq_rel) == 1) conclude();
      });
  });
  return true;
}

bool KvSpill::prefetch(uint64_t key) {
  if (!rpool_ || key == 0 || !is_open()) return false;
  const size_t sc = io_.chunk_bytes;
  auto st = std::make_shared<KvStaged>();
  Meta m;
  size_t need = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = cat_.find(key);
    if (it == cat_.end() || it->second.ram || it->second.staged || it->second.pre) return false;  // not a file, or already read / being read
    m = it->second.m;
    need = static_cast<size_t>((m.bytes + sc - 1) / sc);
    if (need == 0 || !rstage_.acquire(need, &st->chunks)) {
      // the staging is full of read-ahead copies: the oldest one nobody is reading goes (its file is still there)
      auto victim = cat_.end();
      for (auto v = cat_.begin(); v != cat_.end(); ++v)
        if (v->second.pre && v->second.pre.use_count() == 1 && v->second.pre->state.load() == 1 &&
            (victim == cat_.end() || v->second.pre->ready_s < victim->second.pre->ready_s))
          victim = v;
      if (victim == cat_.end()) return false;
      victim->second.pre.reset();
      if (need == 0 || !rstage_.acquire(need, &st->chunks)) return false;
    }
    st->pool = &rstage_;
    st->chunk = sc;
    st->bytes = m.bytes;
    st->state.store(0);
    it->second.pre = st;
    ++rq_inflight_;
  }
  struct Job {
    std::shared_ptr<KvStaged> st;
    In in;
    std::vector<uint32_t> crcs;
    std::atomic<size_t> left{0};
    std::atomic<bool> bad{false};
    std::atomic<int64_t> ns{0};
    uint64_t key = 0;
    size_t need = 0;
  };
  auto job = std::make_shared<Job>();
  job->st = st;
  job->crcs.assign(need, 0);
  job->left.store(need);
  job->key = key;
  job->need = need;
  const auto since = [](Clock::time_point t0) { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count(); };
  const auto conclude = [this, job, since, sc](bool ok_open) {
    const auto t0 = Clock::now();
    KvStaged &s = *job->st;
    bool ok = ok_open && !job->bad.load();
    bool corrupt = false;
    if (ok) {
      uint32_t crc = 0;
      for (size_t i = 0; i < job->need; ++i) crc = kv_crc32_combine(crc, job->crcs[i], std::min<uint64_t>(sc, s.bytes - static_cast<uint64_t>(i) * sc));
      corrupt = crc != job->in.want_;
      ok = !corrupt;
    }
    job->in.close();
    job->ns.fetch_add(since(t0));
    {
      std::lock_guard<std::mutex> lk(s.mu);
      s.read_s = static_cast<double>(job->ns.load()) / 1e9;
      s.ready_s = now_s();
      s.state.store(ok ? 1 : 2, std::memory_order_release);
      s.cv.notify_all();
    }
    if (corrupt) {  // the bytes are not the ones that were written: the record is dropped, as a read of it would have
      count(&Stats::crc_failures);
      erase(job->key);
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (ok) {
      ++st_.pre_reads;
      st_.pre_bytes += s.bytes;
      st_.pre_s += s.read_s;
    } else {
      ++st_.pre_failed;
      const auto it = cat_.find(job->key);
      if (it != cat_.end() && it->second.pre == job->st) it->second.pre.reset();
    }
    --rq_inflight_;
    idle_cv_.notify_all();
  };
  rpool_->submit([this, job, conclude, since, sc, key] {
    const auto t0 = Clock::now();
    std::string e;
    Meta mm;
    const bool opened = job->in.open_file(*this, key, &mm, &e) && mm.bytes == job->st->bytes;
    job->ns.fetch_add(since(t0));
    if (!opened) {
      conclude(false);
      return;
    }
    for (size_t i = 0; i < job->need; ++i)
      rpool_->submit([this, job, conclude, since, sc, i] {
        const auto t1 = Clock::now();
        KvStaged &s = *job->st;
        if (!job->bad.load()) {
          const uint64_t off = static_cast<uint64_t>(i) * sc;
          const size_t n = static_cast<size_t>(std::min<uint64_t>(sc, s.bytes - off));
          if (io_probe) io_probe(false, job->key, off);
          size_t got = 0;
          while (got < n) {
            const ssize_t r = ::pread(job->in.fd_, s.chunks[i] + got, n - got, static_cast<off_t>(KvSpill::kHeaderBytes + off + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {  // an error, or the file ends before the payload its header claims
              job->bad.store(true);
              break;
            }
            got += static_cast<size_t>(r);
          }
          if (got == n) job->crcs[i] = crc32(0, s.chunks[i], n);
        }
        job->ns.fetch_add(since(t1));
        if (job->left.fetch_sub(1, std::memory_order_acq_rel) == 1) conclude(true);
      });
  });
  return true;
}

bool KvSpill::ram_reserve(size_t n, uint64_t keep_a, uint64_t keep_b, std::vector<uint32_t> *out) {
  bool judged = false;
  for (;;) {
    std::vector<uint64_t> moving;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!judged) {  // can it fit at all? Judged once, before any record is given up for it: a request that cannot fit evicts nothing
        judged = true;
        uint64_t room = free_.size();
        for (const auto &[k, e] : cat_)
          if (e.ram && e.readers == 0 && !e.demoting && k != keep_a && k != keep_b) room += e.chunks.size();
        if (room < n) {
          ++cs_.allocation_failures;
          return false;
        }
      }
      if (free_.size() >= n) {
        for (size_t i = 0; i < n; ++i) {
          out->push_back(free_.back());
          free_.pop_back();
        }
        write_pinned_ += n;
        return true;
      }
      // the oldest-written record the arena may give up: not one being read or moved, nor the writer's own companion
      const auto kept = [&](uint64_t k, const Entry &e) { return !e.ram || e.readers > 0 || e.demoting || k == keep_a || k == keep_b; };
      auto victim = cat_.end();
      for (auto it = cat_.begin(); it != cat_.end(); ++it) {
        if (kept(it->first, it->second)) continue;
        if (victim == cat_.end() || it->second.seq < victim->second.seq) victim = it;
      }
      if (victim == cat_.end()) {  // nothing left to give up: the record cannot fit
        ++cs_.allocation_failures;
        return false;
      }
      // a KV image and its snapshot are one resume: they go together
      std::vector<uint64_t> set{victim->first};
      const auto add = [&](uint64_t k) {
        const auto p = cat_.find(k);
        if (k != 0 && p != cat_.end() && !kept(k, p->second) && std::find(set.begin(), set.end(), k) == set.end()) set.push_back(k);
      };
      add(victim->second.m.companion);
      for (const auto &[k, e] : cat_)
        if (e.m.companion == victim->first) add(k);
      if (!has_fs()) {
        for (const uint64_t k : set) {
          const auto it = cat_.find(k);
          ram_note_evict_locked(it->second, false);
          st_.ram_bytes -= std::min<uint64_t>(st_.ram_bytes, it->second.m.bytes);
          ram_free_locked(it->second.chunks);
          cat_.erase(it);
        }
        continue;
      }
      for (const uint64_t k : set) cat_[k].demoting = true;
      moving = std::move(set);
    }
    for (const uint64_t k : moving) {  // outside the lock. With writer threads the record is staged and written in the background
      if (wpool_ ? demote_async(k) : demote(k)) continue;  // (without: it is written to its file here, on this thread)
      std::lock_guard<std::mutex> lk(mu_);  // the file could not be written (disk full, the companion gone): the record is dropped
      const auto it = cat_.find(k);
      if (it == cat_.end() || !it->second.ram) continue;
      it->second.demoting = false;
      if (it->second.readers > 0) continue;
      ram_note_evict_locked(it->second, false);
      st_.ram_bytes -= std::min<uint64_t>(st_.ram_bytes, it->second.m.bytes);
      ram_free_locked(it->second.chunks);
      cat_.erase(it);
    }
  }
}

void KvSpill::cap_victims_locked(uint64_t keep_key, std::vector<std::string> *gone) {
  if (cap_ == 0) return;
  // a KV image and its snapshot are one resume (an earlier version evicted a session's small, older snapshot record and kept
  // its multi-GiB image, which a resume then read whole before finding the snapshot gone). They stay or go together,
  // and the record just written keeps its partner.
  uint64_t keep_partner = 0;
  if (const auto it = cat_.find(keep_key); it != cat_.end()) keep_partner = it->second.m.companion;
  const auto kept = [&](uint64_t k, const Entry &e) {
    return e.ram || e.staged || k == keep_key || (keep_partner != 0 && k == keep_partner) || (keep_key != 0 && e.m.companion == keep_key);  // (the arena's records are not the directory's)
  };
  const auto evict = [&](std::unordered_map<uint64_t, Entry>::iterator it) {
    gone->push_back(path_of(it->second.m));
    note_bytes(-static_cast<int64_t>(it->second.m.bytes));
    ++st_.evictions;
    return cat_.erase(it);
  };
  while (st_.bytes > cap_) {
    auto victim = cat_.end();
    for (auto it = cat_.begin(); it != cat_.end(); ++it) {
      if (kept(it->first, it->second)) continue;
      if (victim == cat_.end() || it->second.seq < victim->second.seq) victim = it;
    }
    if (victim == cat_.end()) break;  // nothing but the record just written (and its partner): the cap is below one resume
    const uint64_t vkey = victim->first, vpartner = victim->second.m.companion;
    evict(victim);
    if (vpartner != 0)
      if (const auto p = cat_.find(vpartner); p != cat_.end() && !kept(p->first, p->second)) evict(p);
    for (auto it = cat_.begin(); it != cat_.end();) {  // the records that belong to the victim
      if (it->second.m.companion == vkey && !kept(it->first, it->second)) it = evict(it);
      else ++it;
    }
  }
}

int KvSpill::enforce_cap(uint64_t keep_key) {
  std::vector<std::string> gone;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cap_victims_locked(keep_key, &gone);
  }
  int dropped = 0;
  for (const std::string &p : gone)
    if (::unlink(p.c_str()) == 0) ++dropped;
  return dropped;
}

void KvSpill::sweep(std::string *err) {
  if (!open_) {
    if (err) *err = "the spill store is not open";
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    cat_.clear();
    st_.bytes = 0;
  }
  std::vector<std::pair<int64_t, Meta>> found;  // (mtime in ns, meta): the cap's order, oldest written first
  for (const std::string &dir : dirs_) {
  DIR *d = ::opendir(dir.c_str());
  if (!d) {
    if (err) *err = "opendir " + dir + ": " + std::strerror(errno);
    return;
  }
  while (struct dirent *de = ::readdir(d)) {
    const std::string name = de->d_name;
    const std::string path = dir + "/" + name;
    struct stat sb;
    if (::lstat(path.c_str(), &sb) != 0) continue;
    if (S_ISLNK(sb.st_mode) && name.find(".tmp.") != std::string::npos) {  // a planted link at a temp name: the link goes, never its target
      if (::unlink(path.c_str()) == 0) count(&Stats::tmp_swept);
      continue;
    }
    if (!S_ISREG(sb.st_mode) || sb.st_uid != ::geteuid()) continue;  // a symlink, a directory, or another user's file: not ours, left alone
    if (name.find(".tmp.") != std::string::npos) {  // an interrupted write: no reader can reach it, and it is garbage
      if (::unlink(path.c_str()) == 0) count(&Stats::tmp_swept);
      continue;
    }
    unsigned short kind = 0;
    unsigned long long key = 0;
    if (!parse_name(name, kind, key)) continue;  // not a record's file name
    if (dir_of(key) != dir) {  // striped to another directory by the list this run was given: a record the other list wrote
      count(&Stats::crc_failures);
      ::unlink(path.c_str());
      continue;
    }
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) continue;
    unsigned char head[KvSpill::kHeaderBytes];
    const bool ok = read_all(fd, head, sizeof head) && get<uint32_t>(head, kOffMagic) == kMagic &&
                    get<uint16_t>(head, kOffVersion) == kVersion &&
                    get<uint32_t>(head, kOffHdrCrc) == crc32(0, head, kOffHdrCrc) &&
                    get<uint64_t>(head, kOffBytes) + kHeaderBytes <= static_cast<uint64_t>(sb.st_size);
    ::close(fd);
    if (!ok) {  // not a whole record of this version: dropped; the engine's cold path covers the sequence
      count(&Stats::crc_failures);
      ::unlink(path.c_str());
      continue;
    }
    Meta m;
    m.key = key;
    m.kind = kind;
    m.slot = get<int32_t>(head, kOffSlot);
    m.pos = get<int64_t>(head, kOffPos);
    m.bytes = get<uint64_t>(head, kOffBytes);
    for (int i = 0; i < 4; ++i) m.aux[i] = get<int64_t>(head, kOffAux + 8 * static_cast<size_t>(i));
    // nanoseconds (records written in the same second sorted at random before), the key breaking a tie
    found.emplace_back(static_cast<int64_t>(sb.st_mtim.tv_sec) * 1000000000 + static_cast<int64_t>(sb.st_mtim.tv_nsec), m);
  }
  ::closedir(d);
  }
  std::sort(found.begin(), found.end(),
            [](const auto &a, const auto &b) { return a.first != b.first ? a.first < b.first : a.second.key < b.second.key; });
  std::vector<std::string> dup;  // an older file of a key a newer file also has (another kind): it goes
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto &f : found) {
      max_key_ = std::max(max_key_, f.second.key);  // next_key() starts above every key on disk
      if (const auto prev = cat_.find(f.second.key); prev != cat_.end()) {
        dup.push_back(path_of(prev->second.m));
        note_bytes(-static_cast<int64_t>(prev->second.m.bytes));
        cat_.erase(prev);
      }
      cat_[f.second.key] = Entry{f.second, ++seq_};  // ascending seq: the cap evicts the oldest of these first
      note_bytes(static_cast<int64_t>(f.second.bytes));
    }
  }
  for (const std::string &p : dup) ::unlink(p.c_str());
  enforce_cap(0);
}

// ---- KvSpillWriter (XEN_SPILL_ASYNC=1); a data thread and a commit thread ---------------------------

bool KvSpillWriter::start(KvSpill &store, std::vector<void *> chunks, size_t chunk_bytes) {
  if (running() || !store.is_open() || chunks.size() < 2 || chunk_bytes == 0) return false;
  for (void *c : chunks)
    if (!c) return false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    store_ = &store;
    chunk_bytes_ = chunk_bytes;
    nchunks_ = chunks.size();
    free_.clear();
    for (void *c : chunks) free_.push_back(static_cast<unsigned char *>(c));
    ops_.clear();
    commits_.clear();
    pending_.clear();
    cancel_upto_.clear();
    committing_key_ = committing_seq_ = 0;
    stop_data_ = stop_commit_ = hold_ = false;
    order_.clear();
  }
  // the writer threads: the store's pool when it has one (set_io), else one of our own (a record's chunks then go out one at a time)
  own_pool_.reset();
  pool_ = store.write_pool();
  if (!pool_) {
    own_pool_ = std::make_unique<KvIoPool>(1);
    pool_ = own_pool_.get();
  }
  failed_key_.store(0, std::memory_order_release);
  failed_seq_.store(0, std::memory_order_release);
  commit_abandon_.store(false, std::memory_order_release);
  open_key_ = open_seq_ = 0;
  part_ = nullptr;
  part_fill_ = 0;
  running_.store(true, std::memory_order_release);
  try {
    commit_th_ = std::thread([this] { run_commit(); });
    data_th_ = std::thread([this] { run_data(); });
  } catch (...) {  // no thread (EAGAIN): not running, nothing half started (stop() joins what did start)
    stop();
    return false;
  }
  return true;
}

void KvSpillWriter::stop() {
  if (!running()) return;
  abort();  // a record the engine never ended goes (and put_bytes' half-filled chunk with it)
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_data_ = true;
  }
  cv_op_.notify_all();
  if (data_th_.joinable()) data_th_.join();  // every queued op handled: every chunk is a task on the writer pool
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return order_.empty(); });  // every task back, every record handed to the commit thread
    stop_commit_ = true;
  }
  cv_commit_.notify_all();
  if (commit_th_.joinable()) commit_th_.join();  // every handed record committed or dropped, every unlink done
  running_.store(false, std::memory_order_release);
  own_pool_.reset();
  pool_ = nullptr;
  std::lock_guard<std::mutex> lk(mu_);
  pending_.clear();
  cancel_upto_.clear();
  cv_done_.notify_all();
}

void KvSpillWriter::push(Op op) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    ops_.push_back(std::move(op));
  }
  cv_op_.notify_one();
}

void KvSpillWriter::push_commit(Commit c) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    commits_.push_back(std::move(c));
  }
  cv_commit_.notify_one();
}

bool KvSpillWriter::begin(const KvSpill::Meta &m) {
  // key 0 is "no record" to end() / abort(), so a record begun under it could never settle and drain() would
  // wait for ever; and without the threads nothing would settle it either.
  if (!running() || m.key == 0) return false;
  abort();  // one record at a time: an unended one is dropped, never interleaved
  uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++pending_[m.key];
    seq = ++begin_seq_;
  }
  uint64_t was = m.key;  // an earlier failure of this key is not this record's
  failed_key_.compare_exchange_strong(was, 0, std::memory_order_acq_rel);
  open_key_ = m.key;
  open_seq_ = seq;
  Op op;
  op.kind = Op::kBegin;
  op.m = m;
  op.seq = seq;
  push(op);
  return true;
}

bool KvSpillWriter::begin(const KvSpill::Meta &m, size_t need_chunks) {
  if (!running() || m.key == 0) return false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    // The producer is one thread and takes at most need_chunks for this record; chunks only come back from here on, so
    // having them free now means no take() of this record ever waits.
    if (free_.size() < need_chunks || (depth_ != 0 && pending_.size() >= depth_)) {
      ++st_.dropped;
      return false;
    }
  }
  return begin(m);
}

unsigned char *KvSpillWriter::take(double *wait_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  if (free_.empty()) {
    const auto t0 = std::chrono::steady_clock::now();
    cv_free_.wait(lk, [&] { return !free_.empty(); });  // the data thread frees a chunk after each write
    if (wait_ms) *wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  unsigned char *c = free_.back();
  free_.pop_back();
  return c;
}

void KvSpillWriter::give_back(unsigned char *chunk) {
  if (!chunk) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    free_.push_back(chunk);
  }
  cv_free_.notify_one();
}

void KvSpillWriter::flush_part() {
  if (!part_) return;
  unsigned char *c = part_;
  const size_t n = part_fill_;
  part_ = nullptr;
  part_fill_ = 0;
  if (n == 0 || open_key_ == 0) {
    give_back(c);
    return;
  }
  Op op;
  op.kind = Op::kData;
  op.p = c;
  op.n = n;
  push(op);
}

void KvSpillWriter::put(unsigned char *chunk, size_t bytes) {
  if (open_key_ == 0) {  // no record open: nothing to write it to
    give_back(chunk);
    return;
  }
  flush_part();  // put_bytes' bytes come first: the payload stays in the order it was given
  Op op;
  op.kind = Op::kData;
  op.p = chunk;
  op.n = bytes;
  push(op);
}

void KvSpillWriter::put_bytes(const void *data, size_t bytes, double *wait_ms) {
  if (open_key_ == 0) return;
  const unsigned char *src = static_cast<const unsigned char *>(data);
  while (bytes > 0) {
    if (!part_) {
      part_ = take(wait_ms);
      part_fill_ = 0;
    }
    const size_t n = std::min(bytes, chunk_bytes_ - part_fill_);
    std::memcpy(part_ + part_fill_, src, n);
    part_fill_ += n;
    src += n;
    bytes -= n;
    if (part_fill_ == chunk_bytes_) flush_part();
  }
}

void KvSpillWriter::end() {
  if (open_key_ == 0) return;
  flush_part();
  Op op;
  op.kind = Op::kEnd;
  op.m.key = open_key_;
  op.seq = open_seq_;
  open_key_ = open_seq_ = 0;
  push(op);
}

void KvSpillWriter::abort() {
  if (part_) {
    give_back(part_);
    part_ = nullptr;
    part_fill_ = 0;
  }
  if (open_key_ == 0) return;
  Op op;
  op.kind = Op::kAbort;
  op.m.key = open_key_;
  op.seq = open_seq_;
  // an abort that is not the answer to a write failure (the snapshot is gone, an exception, a stop, a
  // begin over an open record) cancels the record, so the data thread hands its queued chunks back unwritten instead of
  // writing up to the whole staging of a record that will be deleted. (A failed record is already not being written.)
  if (failed_seq_.load(std::memory_order_acquire) != open_seq_) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t &upto = cancel_upto_[open_key_];
    upto = std::max(upto, open_seq_);
  }
  open_key_ = open_seq_ = 0;
  push(op);
}

void KvSpillWriter::drop(uint64_t key) {
  if (key == 0 || !running()) return;
  if (key == open_key_) abort();  // still being staged (the engine drops what it ended; this is the safe answer anyway)
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_.count(key) != 0) {  // the writer drops it: chunks handed back unwritten, never committed
      uint64_t &upto = cancel_upto_[key];  // every record of the key begun so far (not one begun after this drop)
      upto = std::max(upto, begin_seq_);
      // in its commit right now: it does not enter the catalog, so the cap evicts nothing for it
      if (committing_key_ == key && committing_seq_ <= upto) commit_abandon_.store(true, std::memory_order_release);
      return;
    }
  }
  // Settled: a committed record leaves the catalog now (the cap's room is back at once) and its file is unlinked on the
  // commit thread. Its settle already put it in the catalog, so nothing can add it after this.
  Commit c;
  if (!store_->forget(key, &c.unlink)) return;
  push_commit(std::move(c));
}

bool KvSpillWriter::pending(uint64_t key) const {
  std::lock_guard<std::mutex> lk(mu_);
  return pending_.count(key) != 0;
}

void KvSpillWriter::wait(uint64_t key) const {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return pending_.count(key) == 0; });
}

void KvSpillWriter::drain() const {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return pending_.empty(); });
}

void KvSpillWriter::hold_commits(bool on) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    hold_ = on;
  }
  cv_commit_.notify_all();
}

void KvSpillWriter::settle(uint64_t key, uint64_t seq, bool committed, bool cancelled, double write_ms, double commit_ms, uint64_t bytes) {
  while (true) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      cancelled = cancelled || cancelled_locked(key, seq);
      if (!(committed && cancelled)) {  // the record leaves pending: committed, or dropped
        if (const auto it = pending_.find(key); it != pending_.end() && --it->second == 0) {
          pending_.erase(it);
          cancel_upto_.erase(key);
        }
        if (committed) {
          st_.records++;
          st_.bytes += bytes;
        } else if (cancelled) {
          st_.cancelled++;
        } else {
          st_.failed++;
        }
        st_.write_ms += write_ms;
        st_.commit_ms += commit_ms;
        st_.max_commit_ms = std::max(st_.max_commit_ms, commit_ms);
        cv_done_.notify_all();
        return;
      }
    }
    // The engine dropped it while its commit ran: it goes now, from this thread, before anyone can see it settled.
    store_->erase(key);
    committed = false;
  }
}

// The chunk tasks. The data thread does not write: it hands every staging chunk to the writer pool with the chunk's payload offset,
// so the writes (and the CRCs) of one record run on several threads and the data thread is free to take the next record's ops.
void KvSpillWriter::chunk_task(const std::shared_ptr<Rec> &r, unsigned char *p, size_t n, uint64_t off) {
  using clk = std::chrono::steady_clock;
  bool bad = false;
  {
    std::lock_guard<std::mutex> lk(r->mu);
    bad = r->bad;
  }
  bool ok = true;
  uint32_t crc = 0;
  double ms = 0;
  int en = 0;
  if (!bad) {
    const auto t0 = clk::now();
    if (store_->io_probe) store_->io_probe(true, r->key, off);
    ok = r->out->write_at(off, p, n);
    en = errno;
    if (ok) crc = KvSpill::crc32(0, p, n);
    ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    if (!ok) {  // a full disk, an I/O error: the rest of the record is not written, and the engine is told
      std::fprintf(stderr, "spill writer: record %llu: a write failed: %s\n", static_cast<unsigned long long>(r->key), std::strerror(en));
      failed_seq_.store(r->seq, std::memory_order_release);
      failed_key_.store(r->key, std::memory_order_release);
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    free_.push_back(p);
    if (ok && !bad) st_.chunks++;
  }
  cv_free_.notify_one();
  bool last = false;
  {
    std::lock_guard<std::mutex> lk(r->mu);
    if (!bad && ok) r->parts.emplace_back(off, n, crc);
    if (!ok) r->bad = true;
    r->write_ms += ms;
    --r->outstanding;
    last = r->ended && r->outstanding == 0 && !r->done;
    if (last) r->done = true;
  }
  if (last) rec_done(r);
}

void KvSpillWriter::rec_ended(const std::shared_ptr<Rec> &r, bool whole) {
  bool last = false;
  {
    std::lock_guard<std::mutex> lk(r->mu);
    r->ended = true;
    r->whole = whole;
    last = r->outstanding == 0 && !r->done;
    if (last) r->done = true;
  }
  if (last) rec_done(r);
}

// The record's chunks are all written (or skipped): its CRC is the chunks' combined in payload order, and it waits its turn for the
// commit thread (records commit in begin() order: a KV image's snapshot has to be in the catalog first).
void KvSpillWriter::rec_done(const std::shared_ptr<Rec> &r) {
  {
    std::lock_guard<std::mutex> lk(r->mu);
    std::sort(r->parts.begin(), r->parts.end());
    uint32_t crc = 0;
    uint64_t total = 0;
    for (const auto &[off, len, c] : r->parts) {
      (void)off;
      crc = kv_crc32_combine(crc, c, len);
      total += len;
    }
    if (r->out && r->open_ok && !r->bad) r->out->set_payload(total, crc);
  }
  flush_commits();
}

void KvSpillWriter::flush_commits() {
  std::vector<Commit> ready;
  {
    std::lock_guard<std::mutex> lk(mu_);
    while (!order_.empty()) {
      const std::shared_ptr<Rec> &r = order_.front();
      {
        std::lock_guard<std::mutex> rl(r->mu);
        if (!r->done) break;
      }
      Commit c;
      {
        std::lock_guard<std::mutex> rl(r->mu);
        c.out = std::move(r->out);
        c.key = r->key;
        c.seq = r->seq;
        c.companion = r->companion;
        c.ok = r->whole && r->open_ok && !r->bad;
        c.write_ms = r->write_ms;
        for (const auto &p : r->parts) c.bytes += std::get<1>(p);
      }
      ready.push_back(std::move(c));
      order_.pop_front();
    }
  }
  for (Commit &c : ready) push_commit(std::move(c));
  std::lock_guard<std::mutex> lk(mu_);
  cv_done_.notify_all();  // (stop() waits for order_ to empty)
}

void KvSpillWriter::run_data() {
  std::shared_ptr<Rec> cur;  // the record the data thread has open
  while (true) {
    Op op;
    bool cancelled = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_op_.wait(lk, [&] { return stop_data_ || !ops_.empty(); });
      if (ops_.empty()) break;  // stop and drained
      op = std::move(ops_.front());
      ops_.pop_front();
      const bool b = op.kind == Op::kBegin;
      const uint64_t k = b ? op.m.key : (cur ? cur->key : 0), sq = b ? op.seq : (cur ? cur->seq : 0);
      cancelled = k != 0 && cancelled_locked(k, sq);
    }
    switch (op.kind) {
      case Op::kBegin: {
        if (cur) rec_ended(cur, false), cur.reset();  // a record with no end (not expected: begin() aborts first): it goes
        cur = std::make_shared<Rec>();
        cur->key = op.m.key;
        cur->seq = op.seq;
        cur->companion = op.m.companion;
        cur->out = std::make_unique<KvSpill::Out>();
        {
          std::lock_guard<std::mutex> lk(mu_);
          order_.push_back(cur);
        }
        if (cancelled) break;  // dropped before it was opened: nothing to write
        std::string e;
        cur->open_ok = cur->out->open(*store_, op.m, &e);
        if (!cur->open_ok) {
          std::fprintf(stderr, "spill writer: record %llu not opened: %s\n", static_cast<unsigned long long>(cur->key), e.c_str());
          failed_seq_.store(cur->seq, std::memory_order_release);  // the engine stops copying it (failed())
          failed_key_.store(cur->key, std::memory_order_release);
        }
        break;
      }
      case Op::kData: {
        const bool write = cur && cur->open_ok && !cancelled;
        if (!write) {  // the chunk goes straight back, unwritten
          {
            std::lock_guard<std::mutex> lk(mu_);
            free_.push_back(op.p);
          }
          cv_free_.notify_one();
          break;
        }
        const uint64_t off = cur->off;
        cur->off += op.n;
        {
          std::lock_guard<std::mutex> lk(cur->mu);
          ++cur->outstanding;
        }
        pool_->submit([this, r = cur, p = op.p, n = op.n, off] { chunk_task(r, p, n, off); });
        break;
      }
      case Op::kEnd:
        if (cur && op.seq == cur->seq) {  // (not the open record: an abort already handed it off)
          rec_ended(cur, !cancelled);
          cur.reset();
        }
        break;
      case Op::kAbort:
        if (cur && op.seq == cur->seq) {
          rec_ended(cur, false);
          cur.reset();
        }
        break;
    }
  }
  if (cur) rec_ended(cur, false);  // stopped inside a record: it goes
}

void KvSpillWriter::run_commit() {
  using clk = std::chrono::steady_clock;
  while (true) {
    Commit c;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_commit_.wait(lk, [&] { return stop_commit_ || (!hold_ && !commits_.empty()); });  // (stop overrides a hold)
      if (commits_.empty()) break;  // stop and drained
      c = std::move(commits_.front());
      commits_.pop_front();
    }
    if (!c.unlink.empty()) {  // a committed record the engine dropped (KvSpillWriter::drop)
      ::unlink(c.unlink.c_str());
      std::lock_guard<std::mutex> lk(mu_);
      st_.unlinks++;
      continue;
    }
    bool cancelled = false;
    const bool try_commit = c.ok && c.out;
    {
      std::lock_guard<std::mutex> lk(mu_);
      cancelled = cancelled_locked(c.key, c.seq);
      if (try_commit && !cancelled) {  // drop() may flag it while finish() runs (commit_abandon_)
        committing_key_ = c.key;
        committing_seq_ = c.seq;
        commit_abandon_.store(false, std::memory_order_release);
      }
    }
    const auto t0 = clk::now();
    bool committed = false;
    if (try_commit && !cancelled) {
      std::string e;
      committed = c.out->finish(&e, &commit_abandon_);
      if (!committed && !commit_abandon_.load(std::memory_order_acquire))
        std::fprintf(stderr, "spill writer: record %llu did not commit: %s\n", static_cast<unsigned long long>(c.key), e.c_str());
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      committing_key_ = committing_seq_ = 0;
      cancelled = cancelled || cancelled_locked(c.key, c.seq);
    }
    if (c.out) c.out->close();  // the .tmp of a record that did not commit goes here, off the data thread
    if (!committed) {
      // nothing stays readable under a key whose write did not commit (an earlier version left an older record of a reused
      // key in the catalog after the new write failed, and a resume read the other session's state).
      store_->erase(c.key);
      // a KV image that failed on its own (a full disk after spill_kv returned) takes its snapshot
      // record with it: the snapshot resumes nothing alone. (A cancelled one: the engine drops both itself.)
      if (!cancelled && c.companion != 0) store_->erase(c.companion);
    }
    settle(c.key, c.seq, committed, cancelled, c.write_ms, std::chrono::duration<double, std::milli>(clk::now() - t0).count(), c.bytes);
  }
}

}  // namespace xenithium::model
