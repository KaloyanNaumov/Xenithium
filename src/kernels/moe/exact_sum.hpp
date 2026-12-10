// Xenithium · sums formed exactly on the host, for the references of kernels whose DPAS chain's internal order is the
// hardware's: the sum in double and whether every order of it gives the same fp32 bits (fp8_experts.cpp,
// i8_experts.cpp). Host only.
#pragma once

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>

namespace xenithium::kernels {

inline constexpr int kFp32Significand = 24;
inline constexpr int kDoubleSignificand = 53;

// The exponent of a nonzero finite v's lowest set bit.
inline int lowest_bit_exponent(double v) {
  int e = 0;
  const double m = std::frexp(std::fabs(v), &e);  // |v| = m 2^e, m in [0.5, 1)
  const auto bits = static_cast<uint64_t>(std::ldexp(m, kDoubleSignificand));
  return e - kDoubleSignificand + std::countr_zero(bits);
}

// A sum formed exactly in double, and whether every order of it in fp32 gives the same bits: true with at most one
// nonzero term, or with every term a multiple of a common 2^L and the magnitudes adding to at most 2^24 of those, so
// every partial sum is an integer multiple of 2^L inside fp32's significand.
struct ExactSum {
  double sum = 0, magnitude = 0;
  int lowest = INT_MAX, nonzero = 0;
  void add(double term, int lowest_bit) {
    if (term == 0) return;
    sum += term;
    magnitude += std::fabs(term);
    lowest = std::min(lowest, lowest_bit);
    ++nonzero;
  }
  void add(double term) {
    if (term != 0) add(term, lowest_bit_exponent(term));
  }
  [[nodiscard]] bool order_free() const { return nonzero <= 1 || magnitude <= std::ldexp(1.0, kFp32Significand + lowest); }
};

}  // namespace xenithium::kernels
