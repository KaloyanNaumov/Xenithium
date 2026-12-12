#include "xenithium/model/row_cache.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "xenithium/model/row_reader.hpp"

namespace xenithium::model {

namespace {
constexpr double kGib = 1073741824.0;
constexpr uint64_t kSlotBookkeepingBytes = 9;  // slot2row (8) + the reference bit (1)
constexpr uint64_t kRowMapBytes = 4;           // row2slot, per row of the table

std::string gib(uint64_t bytes) {
  char b[48];
  std::snprintf(b, sizeof b, "%.2f GiB", static_cast<double>(bytes) / kGib);
  return b;
}
}  // namespace

RowCache::Region::~Region() {
  if (p) ::munmap(p, bytes);
}

void RowCache::Region::map(size_t n, const char *what) {
  void *a = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (a == MAP_FAILED) throw std::runtime_error(std::string("ple row cache: mapping ") + what + " (" + gib(n) + ") failed: " + std::strerror(errno));
  p = a;
  bytes = n;
}

uint64_t RowCache::footprint(int64_t table_rows, size_t row_bytes, uint64_t capacity_rows) {
  return capacity_rows * (row_bytes + kSlotBookkeepingBytes) + static_cast<uint64_t>(table_rows) * kRowMapBytes;
}

uint64_t RowCache::max_capacity_bytes(int64_t table_rows, size_t row_bytes, uint64_t limit_bytes) {
  const uint64_t fixed = static_cast<uint64_t>(table_rows) * kRowMapBytes;
  if (limit_bytes <= fixed || row_bytes == 0) return 0;
  const uint64_t rows = (limit_bytes - fixed) / (row_bytes + kSlotBookkeepingBytes);
  return rows * row_bytes;
}

RowCache::RowCache(int64_t table_rows, size_t row_bytes, uint64_t capacity_bytes, double keep_gib, const util::HostMem *host)
    : table_rows_(table_rows), row_bytes_(row_bytes) {
  if (table_rows <= 0 || row_bytes == 0) throw std::invalid_argument("ple row cache: an empty table");
  if (capacity_bytes == 0) throw std::invalid_argument("ple row cache: a capacity of 0 bytes (leave the cache out instead)");
  uint64_t rows = capacity_bytes / row_bytes;
  if (rows < kMinRows)
    throw std::invalid_argument("ple row cache: " + gib(capacity_bytes) + " holds " + std::to_string(rows) + " rows of " + std::to_string(row_bytes) +
                                " bytes, below the floor of " + std::to_string(kMinRows) + " rows (" + gib(kMinRows * row_bytes) +
                                "); raise the size or set it to 0 for no cache");
  rows = std::min<uint64_t>(rows, static_cast<uint64_t>(table_rows));  // a cache past the table holds the table
  rows = std::min<uint64_t>(rows, std::numeric_limits<uint32_t>::max() - 1);
  cap_ = rows;
  const util::HostMem h = host ? *host : util::host_mem();
  if (!h.ok) throw std::invalid_argument("ple row cache: /proc/meminfo is unreadable, so the cache's fit in RAM cannot be judged; set the size to 0 for no cache");
  const uint64_t need = footprint(table_rows, row_bytes, cap_);
  const uint64_t keep = static_cast<uint64_t>(keep_gib * kGib);
  const uint64_t room = h.available > keep ? h.available - keep : 0;
  if (need > room) {
    const uint64_t fits = max_capacity_bytes(table_rows, row_bytes, room);
    throw std::invalid_argument("ple row cache: " + gib(cap_ * row_bytes) + " of rows (" + std::to_string(cap_) + " x " + std::to_string(row_bytes) +
                                " bytes) and " + gib(need - cap_ * row_bytes) + " of bookkeeping do not fit: the host has " + gib(h.available) +
                                " available of " + gib(h.total) + ", less " + gib(keep) + " kept for the system, leaving " + gib(room) + "; " +
                                (fits / row_bytes >= kMinRows ? "the largest cache that fits is " + gib(fits)
                                                              : std::string("no cache fits (the floor is ") + gib(kMinRows * row_bytes) + ")") +
                                ". Set the size at or below that, or to 0 for no cache");
  }
  slab_.map(cap_ * row_bytes, "the rows");
  row2slot_.map(static_cast<size_t>(table_rows) * sizeof(uint32_t), "the row map");
  slot2row_.map(cap_ * sizeof(int64_t), "the slot map");
  ref_.map(cap_, "the reference bits");
}

RowCache::~RowCache() = default;

uint64_t RowCache::alloc_slot() {
  if (used_ < cap_) return used_++;
  for (;;) {  // CLOCK: a set bit is cleared and passed; the first clear one is taken (a full turn clears them all)
    const uint64_t s = hand_;
    hand_ = hand_ + 1 == cap_ ? 0 : hand_ + 1;
    if (ref()[s]) {
      ref()[s] = 0;
      continue;
    }
    row2slot()[slot2row()[s] - 1] = 0;
    ++evictions_;
    return s;
  }
}

void RowCache::install(int64_t id, const uint8_t *row) {
  if (row2slot()[id]) return;  // a repeat within the gather, installed already
  const uint64_t s = alloc_slot();
  std::memcpy(slab() + s * row_bytes_, row, row_bytes_);
  slot2row()[s] = id + 1;
  ref()[s] = 0;
  row2slot()[id] = static_cast<uint32_t>(s + 1);
}

size_t RowCache::gather(RowReader &reader, const int64_t *ids, size_t n, uint8_t *out) {
  if (reader.row_bytes() != row_bytes_) throw std::invalid_argument("ple row cache: the reader's rows are not the cache's size");
  std::lock_guard<std::mutex> lk(mu_);
  miss_at_.clear();
  for (size_t i = 0; i < n; ++i) {
    const int64_t id = ids[i];
    if (id < 0 || id >= table_rows_) throw std::runtime_error("ple row cache: row id " + std::to_string(id) + " out of range");
    const uint32_t s = row2slot()[id];
    if (s) {
      std::memcpy(out + i * row_bytes_, slab() + static_cast<uint64_t>(s - 1) * row_bytes_, row_bytes_);
      ref()[s - 1] = 1;
      ++hits_;
    } else {
      miss_at_.push_back(i);
    }
  }
  if (miss_at_.empty()) return 0;
  misses_ += miss_at_.size();
  std::vector<int64_t> mids(miss_at_.size());
  for (size_t k = 0; k < miss_at_.size(); ++k) mids[k] = ids[miss_at_[k]];
  std::vector<uint8_t> rows(mids.size() * row_bytes_);
  const size_t read = reader.gather_distinct(mids.data(), mids.size(), rows.data());
  for (size_t k = 0; k < mids.size(); ++k) {
    const uint8_t *row = rows.data() + k * row_bytes_;
    std::memcpy(out + miss_at_[k] * row_bytes_, row, row_bytes_);
    install(mids[k], row);
  }
  return read;
}

RowCache::Stats RowCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  Stats st;
  st.hits = hits_, st.misses = misses_, st.evictions = evictions_;
  st.rows = used_;
  st.bytes = used_ * row_bytes_;
  st.capacity_rows = cap_, st.capacity_bytes = cap_ * row_bytes_;
  return st;
}

}  // namespace xenithium::model
