// Xenithium · what the PLE row cache reports to the engine's stats (the server turns it into xenithium:ple_cache_*).
#pragma once

#include <cstdint>

namespace xenithium::core {

struct PleCacheInfo {
  bool on = false;  // a row cache is in front of the n-gram table's reads
  uint64_t hits = 0, misses = 0, evictions = 0;  // cumulative, in rows (ids asked for)
  uint64_t bytes = 0;           // the rows held now
  uint64_t capacity_bytes = 0;  // the cap
};

}  // namespace xenithium::core
