// Xenithium · the prefix cache's optional disk tier.
#include "xenithium/core/prefix_disk.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xenithium::core {

namespace {

constexpr char kMagic[8] = {'X', 'E', 'N', 'P', 'C', 'D', '0', '1'};
constexpr uint32_t kVersion1 = 1;
constexpr uint32_t kVersion = 2;
constexpr char kPrefix[] = "ckpt-";
constexpr char kSuffix[] = ".bin";

struct HeaderV1 {
  char magic[8];
  uint32_t version;
  uint32_t key_len;
  uint64_t pos;
  uint64_t token_count;
  uint64_t payload_len;
  uint64_t checksum;
};
static_assert(sizeof(HeaderV1) == 48, "prefix disk v1 header layout");

struct Header {
  HeaderV1 h;
  uint32_t flags = 0;  // bit 0: guard present
  int32_t guard = 0;
  uint32_t tier = 0;   // YaRN tier the snapshot belongs to (0 for single-tier models and v1 files)
  uint32_t pad = 0;
};
static_assert(sizeof(Header) == 64, "prefix disk v2 header layout");
struct HeaderExtra {
  uint32_t flags = 0;
  int32_t guard = 0;
  uint32_t tier = 0;
  uint32_t pad = 0;
};
static_assert(sizeof(HeaderExtra) == 16, "prefix disk v2 header extra layout");

constexpr uint32_t kFlagGuard = 1;

uint64_t checksum_of(const uint8_t *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t token_checksum(const std::vector<int32_t> &tokens) {
  return checksum_of(reinterpret_cast<const uint8_t *>(tokens.data()), tokens.size() * sizeof(int32_t));
}

bool is_checkpoint_file(const std::filesystem::path &p) {
  const std::string name = p.filename().string();
  return p.extension() == kSuffix && name.rfind(kPrefix, 0) == 0;
}

std::string checkpoint_name(const std::string &key, int64_t pos, const std::vector<int32_t> &tokens) {
  const uint64_t a = checksum_of(reinterpret_cast<const uint8_t *>(key.data()), key.size());
  const uint64_t b = token_checksum(tokens);
  uint64_t h = a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2)) ^ static_cast<uint64_t>(pos) * 0xbf58476d1ce4e5b9ull;
  char name[64];
  std::snprintf(name, sizeof name, "ckpt-%016llx.bin", static_cast<unsigned long long>(h));
  return name;
}

// Reads the header, key and tokens (not the payload) of a checkpoint.
bool read_meta(const std::filesystem::path &p, Header &h, std::string &key, std::vector<int32_t> &tokens) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  if (!f.read(reinterpret_cast<char *>(&h.h), sizeof h.h)) return false;
  if (std::memcmp(h.h.magic, kMagic, sizeof kMagic) != 0) return false;
  if (h.h.version == kVersion) {
    HeaderExtra ex{};
    if (!f.read(reinterpret_cast<char *>(&ex), sizeof ex)) return false;
    if (ex.flags & ~kFlagGuard) return false;
    h.flags = ex.flags;
    h.guard = ex.guard;
    h.tier = ex.tier;
  } else if (h.h.version == kVersion1) {
    h.flags = 0;
    h.guard = 0;
    h.tier = 0;
  } else return false;
  if (h.h.key_len == 0 || h.h.key_len > 4096 || h.h.token_count != static_cast<uint64_t>(h.h.pos) || h.h.pos <= 0) return false;
  key.resize(h.h.key_len);
  if (!f.read(key.data(), static_cast<std::streamsize>(key.size()))) return false;
  tokens.resize(static_cast<size_t>(h.h.token_count));
  if (h.h.token_count > 0 && !f.read(reinterpret_cast<char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)))) return false;
  return true;
}

std::filesystem::file_time_type mtime_of(const std::filesystem::path &p) {
  std::error_code ec;
  const auto t = std::filesystem::last_write_time(p, ec);
  return ec ? std::filesystem::file_time_type::min() : t;
}

bool expired_at(const std::filesystem::path &p, int64_t max_age_s, std::filesystem::file_time_type now) {
  return max_age_s > 0 && mtime_of(p) < now - std::chrono::seconds(max_age_s);
}

}  // namespace

PrefixDiskCache::~PrefixDiskCache() {
  if (lock_fd_ >= 0) {
    (void)flock(lock_fd_, LOCK_UN);
    (void)::close(lock_fd_);
  }
}

void PrefixDiskCache::open(const std::string &dir, uint64_t cap_bytes, int64_t max_age_s, std::string key) {
  if (lock_fd_ >= 0) throw std::logic_error("prefix disk cache: already open");
  if (dir.empty()) throw std::invalid_argument("prefix disk cache: empty directory");
  if (key.empty()) throw std::invalid_argument("prefix disk cache: empty model key");
  dir_ = dir;
  key_ = std::move(key);
  cap_bytes_ = cap_bytes;
  max_age_s_ = std::max<int64_t>(0, max_age_s);
  std::error_code ec;
  const bool existed = std::filesystem::exists(dir_, ec);
  if (ec) throw std::runtime_error("prefix disk cache: cannot inspect " + dir_.string() + ": " + ec.message());
  std::filesystem::create_directories(dir_, ec);
  if (ec) throw std::runtime_error("prefix disk cache: cannot create " + dir_.string() + ": " + ec.message());
  if (!existed) std::filesystem::permissions(dir_, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
  const std::filesystem::path lock_path = dir_ / "lock";
  lock_fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
  if (lock_fd_ < 0) throw std::runtime_error("prefix disk cache: cannot open lock " + lock_path.string());
  if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
    const std::error_code e(errno, std::generic_category());
    (void)::close(lock_fd_);
    lock_fd_ = -1;
    throw std::runtime_error("prefix disk cache: directory is owned by another server: " + dir_.string() + " (" + e.message() + ")");
  }
  entries_.clear();
  for (const auto &de : std::filesystem::directory_iterator(dir_, ec)) {
    if (ec) break;
    if (!de.is_regular_file(ec) || !is_checkpoint_file(de.path())) continue;
    Header h{};
    std::string k;
    std::vector<int32_t> toks;
    if (!read_meta(de.path(), h, k, toks)) continue;
    if (k != key_) continue;
    Entry e;
    e.path = de.path();
    e.pos = static_cast<int64_t>(h.h.pos);
    e.tokens = std::move(toks);
    e.has_guard = (h.flags & kFlagGuard) != 0;
    e.guard = h.guard;
    e.tier = static_cast<int>(h.tier);
    e.bytes = de.file_size(ec);
    if (ec) continue;
    entries_.push_back(std::move(e));
  }
  if (ec) throw std::runtime_error("prefix disk cache: cannot scan " + dir_.string() + ": " + ec.message());
  maintain();
}

uint64_t PrefixDiskCache::total_bytes() const {
  uint64_t n = 0;
  for (const Entry &e : entries_) n += e.bytes;
  return n;
}

uint64_t PrefixDiskCache::file_bytes(size_t key_bytes, uint64_t payload_bytes, uint64_t token_count) {
  return sizeof(Header) + key_bytes + token_count * sizeof(int32_t) + payload_bytes;
}

bool PrefixDiskCache::fits(uint64_t payload_bytes, uint64_t token_count) const {
  return enabled() && file_bytes(key_.size(), payload_bytes, token_count) <= cap_bytes_;
}

const PrefixDiskCache::Entry *PrefixDiskCache::find(const std::vector<int32_t> &prompt, bool require_guard, int tier) const {
  const Entry *best = nullptr;
  const auto now = std::filesystem::file_time_type::clock::now();
  for (const Entry &e : entries_) {
    if (e.pos <= 0 || e.tokens.size() != static_cast<size_t>(e.pos) || static_cast<size_t>(e.pos) >= prompt.size()) continue;
    if (expired_at(e.path, max_age_s_, now)) continue;
    if (e.tier != tier) continue;
    if (require_guard && !e.has_guard) continue;
    if (e.has_guard && prompt[static_cast<size_t>(e.pos)] != e.guard) continue;
    if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin()) && (!best || e.pos > best->pos)) best = &e;
  }
  return best;
}

bool PrefixDiskCache::read_stream(const Entry &e, const std::function<bool(const uint8_t *, size_t)> &use) const {
  const int fd = ::open(e.path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct Close {
    int fd;
    ~Close() { if (fd >= 0) ::close(fd); }
  } close{fd};
  Header h{};
  if (::pread(fd, &h.h, sizeof h.h, 0) != static_cast<ssize_t>(sizeof h.h)) return false;
  if (std::memcmp(h.h.magic, kMagic, sizeof kMagic) != 0) return false;
  off_t off = static_cast<off_t>(sizeof h.h);
  if (h.h.version == kVersion) {
    HeaderExtra ex{};
    if (::pread(fd, &ex, sizeof ex, off) != static_cast<ssize_t>(sizeof ex)) return false;
    if (ex.flags & ~kFlagGuard) return false;
    h.flags = ex.flags;
    h.guard = ex.guard;
    h.tier = ex.tier;
    off += static_cast<off_t>(sizeof ex);
  } else if (h.h.version == kVersion1) {
    h.flags = 0;
    h.guard = 0;
    h.tier = 0;
  } else return false;
  if (h.h.key_len == 0 || h.h.key_len > 4096 || h.h.payload_len > cap_bytes_ || h.h.pos != static_cast<uint64_t>(e.pos) ||
      h.h.token_count != static_cast<uint64_t>(e.pos) || h.h.token_count != e.tokens.size()) return false;
  std::string k(h.h.key_len, '\0');
  if (::pread(fd, k.data(), k.size(), off) != static_cast<ssize_t>(k.size())) return false;
  off += static_cast<off_t>(k.size());
  std::vector<int32_t> toks(static_cast<size_t>(h.h.token_count));
  if (!toks.empty() && ::pread(fd, toks.data(), toks.size() * sizeof(int32_t), off) != static_cast<ssize_t>(toks.size() * sizeof(int32_t)))
    return false;
  off += static_cast<off_t>(toks.size() * sizeof(int32_t));
  if (k != key_ || toks != e.tokens || ((h.flags & kFlagGuard) != 0) != e.has_guard || (e.has_guard && h.guard != e.guard) ||
      static_cast<int>(h.tier) != e.tier) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < 0 || static_cast<uint64_t>(st.st_size) < static_cast<uint64_t>(off) + h.h.payload_len)
    return false;
  const size_t total = static_cast<size_t>(off) + static_cast<size_t>(h.h.payload_len);
  if (total == 0) return use(nullptr, 0);
  void *map = ::mmap(nullptr, total, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) return false;
  const auto *payload = static_cast<const uint8_t *>(map) + off;
  const bool checksum_ok = checksum_of(payload, static_cast<size_t>(h.h.payload_len)) == h.h.checksum;
  const bool used = checksum_ok && use(payload, static_cast<size_t>(h.h.payload_len));
  ::munmap(map, total);
  return used;
}

bool PrefixDiskCache::read(const Entry &e, std::vector<uint8_t> &payload) const {
  payload.clear();
  return read_stream(e, [&](const uint8_t *p, size_t n) {
    if (p && n) payload.assign(p, p + n);
    return true;
  });
}

bool PrefixDiskCache::write_stream(int64_t pos, const std::vector<int32_t> &tokens, size_t bytes,
                                   const std::function<bool(uint8_t *, size_t)> &fill,
                                   bool has_guard, int32_t guard, int tier) {
  if (!enabled() || pos <= 0 || tokens.size() != static_cast<size_t>(pos)) return false;
  if (!fits(bytes, tokens.size())) return false;
  const uint64_t total = file_bytes(key_.size(), bytes, tokens.size());
  if (total > std::numeric_limits<size_t>::max()) return false;
  const std::filesystem::path final = dir_ / checkpoint_name(key_, pos, tokens);
  const std::filesystem::path tmp = final.string() + ".tmp";
  const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
  if (fd < 0) return false;
  bool ok = true;
  void *map = MAP_FAILED;
  auto cleanup = [&] {
    if (map != MAP_FAILED) ::munmap(map, static_cast<size_t>(total));
    map = MAP_FAILED;
    ::close(fd);
    if (!ok) {
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
    }
  };
  // Blocks reserved now: a store through the mapping of a sparse file on a full filesystem is a SIGBUS, not an error.
  if (::posix_fallocate(fd, 0, static_cast<off_t>(total)) != 0) {
    ok = false;
    cleanup();
    return false;
  }
  map = ::mmap(nullptr, static_cast<size_t>(total), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) {
    ok = false;
    cleanup();
    return false;
  }
  auto *base = static_cast<uint8_t *>(map);
  uint8_t *payload = base + sizeof(Header) + key_.size() + tokens.size() * sizeof(int32_t);
  if (bytes > 0 && (!fill || !fill(payload, bytes))) {
    ok = false;
    cleanup();
    return false;
  }
  Header h{};
  std::memcpy(h.h.magic, kMagic, sizeof kMagic);
  h.h.version = kVersion;
  h.h.key_len = static_cast<uint32_t>(key_.size());
  h.h.pos = static_cast<uint64_t>(pos);
  h.h.token_count = static_cast<uint64_t>(tokens.size());
  h.h.payload_len = static_cast<uint64_t>(bytes);
  h.h.checksum = checksum_of(payload, bytes);
  h.flags = has_guard ? kFlagGuard : 0;
  h.guard = guard;
  h.tier = static_cast<uint32_t>(std::max(0, tier));
  std::memcpy(base, &h, sizeof h);
  std::memcpy(base + sizeof h, key_.data(), key_.size());
  if (!tokens.empty()) std::memcpy(base + sizeof h + key_.size(), tokens.data(), tokens.size() * sizeof(int32_t));
  if (::msync(map, static_cast<size_t>(total), MS_SYNC) != 0) ok = false;
  cleanup();
  if (!ok) return false;
  std::error_code ec;
  std::filesystem::rename(tmp, final, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return false;
  }
  std::filesystem::permissions(final, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry &e) { return e.path == final; }), entries_.end());
  Entry e;
  e.path = final;
  e.pos = pos;
  e.tokens = tokens;
  e.bytes = total;
  e.has_guard = has_guard;
  e.guard = guard;
  e.tier = std::max(0, tier);
  entries_.push_back(std::move(e));
  maintain();
  return true;
}

bool PrefixDiskCache::write(int64_t pos, const std::vector<int32_t> &tokens, const uint8_t *payload, size_t bytes,
                            bool has_guard, int32_t guard, int tier) {
  return write_stream(pos, tokens, bytes,
                      [&](uint8_t *dst, size_t n) {
                        if (n) std::memcpy(dst, payload, n);
                        return true;
                      },
                      has_guard, guard, tier);
}

void PrefixDiskCache::touch(const Entry &e) const {
  std::error_code ec;
  std::filesystem::last_write_time(e.path, std::filesystem::file_time_type::clock::now(), ec);
}

void PrefixDiskCache::remove(const Entry &e) {
  std::error_code ec;
  std::filesystem::remove(e.path, ec);
  entries_.erase(entries_.begin() + (&e - entries_.data()));
}

double PrefixDiskCache::next_expiry_s() const {
  if (max_age_s_ <= 0 || entries_.empty()) return -1.0;
  const auto now = std::filesystem::file_time_type::clock::now();
  const auto age = std::chrono::seconds(max_age_s_);
  double best = -1.0;
  for (const Entry &e : entries_) {
    const auto expires = mtime_of(e.path) + age;
    const double left = std::max(0.0, std::chrono::duration<double>(expires - now).count());
    if (best < 0.0 || left < best) best = left;
  }
  return best;
}

void PrefixDiskCache::maintain() {
  std::error_code ec;
  const auto now = std::filesystem::file_time_type::clock::now();
  if (max_age_s_ > 0) {
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry &e) {
      if (!expired_at(e.path, max_age_s_, now)) return false;
      std::error_code rm;
      std::filesystem::remove(e.path, rm);
      return true;
    }), entries_.end());
  }
  while (total_bytes() > cap_bytes_ && !entries_.empty()) {
    auto victim = std::min_element(entries_.begin(), entries_.end(),
                                   [](const Entry &a, const Entry &b) { return mtime_of(a.path) < mtime_of(b.path); });
    std::error_code rm;
    std::filesystem::remove(victim->path, rm);
    entries_.erase(victim);
  }
}

}  // namespace xenithium::core
