// Xenithium · a byte-capped row cache in front of a RowReader (a table that stays on disk).
// Model-agnostic, like RowReader: rows are `row_bytes` long and named by their id in the table. The cache holds up to
// `capacity_bytes` of rows in plain (not pinned) anonymous memory, mapped lazily, so the pages are taken as rows come in
// and an unused cache costs nothing. Eviction is CLOCK: a hit sets the row's reference bit, a new row enters with it
// clear, and the hand clears bits as it passes and takes the first slot whose bit is already clear (the policy of our
// vLLM line's PLE row cache; it has no step protection here because a gather copies its hits out before it installs
// anything). A gather asks the cache for every id; the misses are read from the reader in one distinct-row gather, copied
// out and installed.
// Sizing is explicit: `capacity_bytes` bounds the rows; the bookkeeping beside them is 9 bytes per cached row plus 4 bytes
// per row of the table (mapped lazily, so at most that), and footprint() gives the sum. The constructor refuses, with the
// numbers, a cache below kMinRows (too small to hold a prompt chunk's repeats) or one that does not fit in the host RAM
// available now less keep_gib, and says the largest size that would fit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "xenithium/util/host_mem.hpp"

namespace xenithium::model {

class RowReader;

class RowCache {
 public:
  // A cache below this many rows is refused: a decode step reads 16 rows a token and a prompt chunk thousands.
  static constexpr uint64_t kMinRows = 65536;
  struct Stats {
    uint64_t hits = 0;         // ids found in the cache
    uint64_t misses = 0;       // ids not found (each read from the reader, a repeat within one gather once)
    uint64_t evictions = 0;    // rows pushed out to make room
    uint64_t rows = 0;         // rows held now
    uint64_t bytes = 0;        // rows * row_bytes
    uint64_t capacity_rows = 0, capacity_bytes = 0;
  };

  // table_rows: the rows of the table (ids are [0, table_rows)). capacity_bytes > 0. A capacity past the table is cut to
  // it. `host`: the RAM figures to judge by (tests); null = the host's /proc/meminfo. Throws std::invalid_argument with the
  // numbers on a refusal, std::runtime_error when the mapping fails.
  RowCache(int64_t table_rows, size_t row_bytes, uint64_t capacity_bytes, double keep_gib = util::kHostKeepGib,
           const util::HostMem *host = nullptr);
  ~RowCache();
  RowCache(const RowCache &) = delete;
  RowCache &operator=(const RowCache &) = delete;

  // out[i * row_bytes] = row ids[i] (the reader's bytes). Returns the rows read from the reader. Throws as the reader does on
  // an id out of range.
  size_t gather(RowReader &reader, const int64_t *ids, size_t n, uint8_t *out);

  Stats stats() const;
  uint64_t capacity_rows() const { return cap_; }
  size_t row_bytes() const { return row_bytes_; }
  // Rows slab + bookkeeping, the most host RAM the cache can take.
  uint64_t footprint_bytes() const { return footprint(table_rows_, row_bytes_, cap_); }
  static uint64_t footprint(int64_t table_rows, size_t row_bytes, uint64_t capacity_rows);
  // The largest capacity in bytes whose footprint is within `limit_bytes` (0 when none).
  static uint64_t max_capacity_bytes(int64_t table_rows, size_t row_bytes, uint64_t limit_bytes);

 private:
  struct Region {
    void *p = nullptr;
    size_t bytes = 0;
    Region() = default;
    Region(const Region &) = delete;
    Region &operator=(const Region &) = delete;
    ~Region();
    void map(size_t n, const char *what);
  };
  uint64_t alloc_slot();  // a free slot, else the CLOCK victim's (its row is unmapped)
  void install(int64_t id, const uint8_t *row);

  int64_t table_rows_ = 0;
  size_t row_bytes_ = 0;
  uint64_t cap_ = 0;  // rows
  Region slab_, row2slot_, slot2row_, ref_;
  uint8_t *slab() { return static_cast<uint8_t *>(slab_.p); }
  uint32_t *row2slot() { return static_cast<uint32_t *>(row2slot_.p); }  // slot + 1; 0 = absent
  int64_t *slot2row() { return static_cast<int64_t *>(slot2row_.p); }    // row + 1; 0 = free
  uint8_t *ref() { return static_cast<uint8_t *>(ref_.p); }
  uint64_t used_ = 0, hand_ = 0;

  mutable std::mutex mu_;
  uint64_t hits_ = 0, misses_ = 0, evictions_ = 0;
  std::vector<size_t> miss_at_;
};

}  // namespace xenithium::model
