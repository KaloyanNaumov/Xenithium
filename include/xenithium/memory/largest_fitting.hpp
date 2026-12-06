// Xenithium · the largest value of a setting at which a load still fits its cards: what a refused memory plan names.
#pragma once

#include <concepts>
#include <cstdint>
#include <optional>

namespace xenithium::memory {

// The largest multiple of `step` below `value` at which `fits` holds: nullopt = none does (or `value` <= `step`).
// `fits` must be monotone the way memory is: once it holds at some value it holds at every smaller one (fewer slots, a
// shorter max context, a smaller pool all take less VRAM), so a binary search finds the edge in log2(value / step) calls.
template <std::predicate<int64_t> Fits>
[[nodiscard]] std::optional<int64_t> largest_fitting(int64_t value, int64_t step, Fits &&fits) {
  if (step <= 0 || value <= step) return std::nullopt;
  int64_t lo = 0, hi = (value - 1) / step;  // in steps; lo = 0: nothing found yet
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid * step)) lo = mid;
    else hi = mid - 1;
  }
  if (lo == 0) return std::nullopt;
  return lo * step;
}

}  // namespace xenithium::memory
