// Xenithium · row helpers shared by the 8-bit routed-expert kernels (moe_fp8.cpp, moe_i8.cpp): which rows a DPAS call
// of repeat count M carries, their A operand, and the row tiers. Device code, private to src/kernels/moe.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/moe.hpp"

namespace xenithium::kernels::w8 {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

inline constexpr int kW = 16;      // columns per tile
inline constexpr int kGroup = 128;  // k per block
inline constexpr int kR = 8;       // rows per DPAS chain at the most

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// Row tiers: a block of c <= 8 rows computes on the DPAS repeat count of its tier - 1, 2, 4 or 8 rows - not always 8:
// fewer x / h row loads (a 1-row block loaded its one row eight times), a smaller part sum and epilogue. A row's sums
// do not depend on the other rows of its bf16 DPAS call (moe.cpp's by_row_tier), so every row keeps its bits whatever
// tier carries it. bf16 operands only: the integer DPAS changed bits at repeat counts 1-3 (moe.cpp), so the s8 x s8
// bodies stay on 8 rows. body: a generic lambda called as body.template operator()<rows of the tier>().
template <typename Body>
inline void by_row_tier(int c, Body &&body) SYCL_ESIMD_FUNCTION {
  if (c <= 1) body.template operator()<1>();
  else if (c <= 2) body.template operator()<2>();
  else if (c <= 4) body.template operator()<4>();
  else body.template operator()<kR>();
}

// The M rows of a slot's mask after its first `skip` rows, ascending; past the last row the last row repeats.
template <int M>
inline void mask_rows(uint32_t mask, int skip, int (&rows)[M]) SYCL_ESIMD_FUNCTION {
  for (int i = 0; i < skip && mask != 0u; ++i) mask &= mask - 1u;
  int last = 0;
#pragma unroll
  for (int i = 0; i < M; ++i) {
    last = mask != 0u ? __builtin_ctz(mask) : last;
    rows[i] = last;
    mask &= mask - 1u;  // 0 stays 0
  }
}

// The rows of 8-row half hb of a segment [p0, p0 + n): M list positions, past the last the last repeats.
template <int M>
inline void seg_rows(int p0, int n, int hb, int (&pos)[M]) SYCL_ESIMD_FUNCTION {
  const int m = n - hb * kR;
#pragma unroll
  for (int r = 0; r < M; ++r) pos[r] = p0 + hb * kR + (r < m ? r : m - 1);
}

// M rows of a bf16 matrix (row r at p + rows[r] * ld) -> one 128-k A operand.
template <int M>
inline esimd::simd<bf16, M * kGroup> a_rows(const bf16 *p, size_t ld, const int (&rows)[M]) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, M * kGroup> a;
#pragma unroll
  for (int r = 0; r < M; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(p + static_cast<size_t>(rows[r]) * ld);
  return a;
}

// One 16-column vector repeated for each of M rows (a per-column scale over an M x 16 tile).
template <int M>
inline esimd::simd<float, M * kW> per_row(esimd::simd<float, kW> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, M * kW> o;
#pragma unroll
  for (int r = 0; r < M; ++r) o.template select<kW, 1>(r * kW) = v;
  return o;
}

struct Geo {
  int H, I, TI, G, CB, HB, T, HW;
};
inline Geo geo_of(const MoeShape &s) {
  Geo g;
  g.H = s.hidden, g.I = s.inter_local(), g.TI = g.I / kW, g.G = g.H / kGroup, g.CB = g.I / kGroup, g.HB = g.H / kGroup, g.T = g.H / kW;
  g.HW = std::max(s.inter, s.shared_inter);
  return g;
}

}  // namespace xenithium::kernels::w8
