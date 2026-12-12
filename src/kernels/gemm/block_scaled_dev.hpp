// Xenithium · the device side of the Inkling 2 block-scaled rows (private to src/kernels): the decoders of a packed row
// (tile/inkling2.hpp) in registers, the row dots, tanh and sigmoid for the epilogues.
// A row is read in segments of 64 columns, four segments (16 scale bytes) a scale load:
//   NVFP4: a segment is one block: 32 code bytes, the low nibbles for columns [0, 32), the high ones for [32, 64); the
//          four UE4M3 scales cover 16 columns each.
//   Q8_0:  a segment is two blocks: 64 code bytes in column order, two FP16 scales.
// A decoded weight is exact in FP32 (a small integer times its block scale). cols % 64 == 0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "common/exp_cw.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

namespace xenithium::kernels::i2dev {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;

inline constexpr int kL = 32;  // lane sums of a row dot

// UE4M3 scale bytes -> FP32, i2_e4m3_scale's values (half the UE4M3 value; 0 and 0x7F are 0; bit 7 ignored).
template <int N>
inline simd<float, N> e4m3(simd<uint8_t, N> b) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, N> wide = b;
  const simd<uint32_t, N> v = wide & 0x7Fu;
  const simd<uint32_t, N> e = v >> 3, m = v & 7u;
  simd<uint32_t, N> bits = ((e + 119u) << 23) | (m << 20);
  simd<float, N> f = bits.template bit_cast_view<float>();
  const simd<float, N> mf = m;
  f.merge(mf * (1.f / 1024.f), e == 0u);
  f.merge(simd<float, N>(0.f), v == 0x7Fu);
  return f;
}

// E2M1 codes (one per lane, 0..15) -> the doubled value {0, 1, 2, 3, 4, 6, 8, 12}, negative with bit 3 (kI2Fp4).
template <int N>
inline simd<float, N> fp4(simd<uint32_t, N> c) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, N> mag = (simd<uint32_t, N>(0xC8643210u) >> ((c & 7u) << 2)) & 15u;
  simd<int32_t, N> v = mag;
  const simd<int32_t, N> neg = -v;
  v.merge(neg, (c & 8u) != 0u);
  return v;
}

// The scales of four segments at p (16 bytes; past the scale plane they are the row's code bytes, not used).
template <int TYPE>
inline simd<float, 16> load_scales(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  if constexpr (TYPE == kI2PackNvfp4) {
    return e4m3<16>(esimd::block_load<uint8_t, 16>(p));
  } else {
    const simd<sycl::half, 8> h = esimd::block_load<sycl::half, 8>(reinterpret_cast<const sycl::half *>(p));
    const simd<float, 8> f8 = h;
    simd<float, 16> f(0.f);
    f.template select<8, 1>(0) = f8;
    return f;
  }
}
inline constexpr size_t seg_code_bytes(int type) { return type == kI2PackNvfp4 ? 32 : 64; }

// Segment j (0..3) of a scale load: the decoded weights of its columns [0, 32) (wa) and [32, 64) (wb). cp: its code bytes.
template <int TYPE>
inline void seg_weights(simd<float, 16> sc, int j, const uint8_t *cp, simd<float, kL> &wa, simd<float, kL> &wb) SYCL_ESIMD_FUNCTION {
  if constexpr (TYPE == kI2PackNvfp4) {
    const simd<uint8_t, 32> codes = esimd::block_load<uint8_t, 32>(cp);
    const simd<uint32_t, 32> cw = codes;
    wa = fp4<32>(cw & 15u) * sc.template replicate_vs_w_hs<2, 1, 16, 0>(static_cast<uint16_t>(4 * j));
    wb = fp4<32>(cw >> 4) * sc.template replicate_vs_w_hs<2, 1, 16, 0>(static_cast<uint16_t>(4 * j + 2));
  } else {
    simd<int8_t, 64> codes = esimd::block_load<int8_t, 64>(reinterpret_cast<const int8_t *>(cp));
    const simd<int8_t, 32> ca = codes.template select<32, 1>(0), cb = codes.template select<32, 1>(32);
    const simd<float, 32> fa = ca, fb = cb;
    wa = fa * sc.template replicate_w<32, 1>(static_cast<uint16_t>(2 * j));
    wb = fb * sc.template replicate_w<32, 1>(static_cast<uint16_t>(2 * j + 1));
  }
}

// acc[r x TT + tt] += (row r of the R packed rows at rp) . (the activation row at xp[tt]), `cols` columns: the lane sums.
// A weight segment is decoded once for its TT activation rows.
template <int TYPE, int R, int TT>
inline void rows_dot(const uint8_t *const (&rp)[R], int cols, const float *const (&xp)[TT], simd<float, kL> (&acc)[R * TT]) SYCL_ESIMD_FUNCTION {
  const int nseg = cols / 64;
  const size_t scale_bytes = static_cast<size_t>(cols) / 16, cb = seg_code_bytes(TYPE);
  for (int s0 = 0; s0 < nseg; s0 += 4) {
    simd<float, 16> sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = load_scales<TYPE>(rp[r] + static_cast<size_t>(s0) * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = s0 + j;
      if (s < nseg) {
        simd<float, kL> x0[TT], x1[TT];
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
          x0[tt] = esimd::block_load<float, kL>(xp[tt] + static_cast<size_t>(s) * 64);
          x1[tt] = esimd::block_load<float, kL>(xp[tt] + static_cast<size_t>(s) * 64 + 32);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          simd<float, kL> wa, wb;
          seg_weights<TYPE>(sc[r], j, rp[r] + scale_bytes + static_cast<size_t>(s) * cb, wa, wb);
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) {
            acc[r * TT + tt] = acc[r * TT + tt] + wa * x0[tt];
            acc[r * TT + tt] = acc[r * TT + tt] + wb * x1[tt];
          }
        }
      }
    }
  }
}

template <int N>
inline float lane_sum(simd<float, N> v) SYCL_ESIMD_FUNCTION { return esimd::reduce<float>(v, std::plus<>()); }

// tanh(x): the odd series below |x| = 0.25 (its next term is under 1e-8 of x there), (1 - e) / (1 + e) with
// e = exp(-2 |x|) above. Within a few ulp of std::tanh.
template <int N>
inline simd<float, N> tanh_dev(simd<float, N> x) SYCL_ESIMD_FUNCTION {
  const simd<float, N> ax = esimd::abs(x);
  const simd<float, N> e = expdev::exp_cw<N>(ax * -2.f);
  simd<float, N> r = esimd::div_ieee(simd<float, N>(1.f) - e, simd<float, N>(1.f) + e);
  const simd<float, N> nr = -r;
  r.merge(nr, x < 0.f);
  const simd<float, N> x2 = x * x;
  const simd<float, N> p = x * (x2 * (x2 * (x2 * (x2 * (62.f / 2835.f) - 17.f / 315.f) + 2.f / 15.f) - 1.f / 3.f) + 1.f);
  r.merge(p, ax < 0.25f);
  return r;
}
template <int N>
inline simd<float, N> sigmoid_dev(simd<float, N> x) SYCL_ESIMD_FUNCTION {
  const simd<float, N> nx = -x;
  return esimd::div_ieee(simd<float, N>(1.f), simd<float, N>(1.f) + expdev::exp_cw<N>(nx));
}

// Q8_0 rows: y[t][yc0 + r] = W[row0 + r] . x[t] (CAP: 30 tanh(. / 30)). One work-item = R output rows x TT activation
// rows (R x TT == 8). Rows past the last repeat it and are not stored.
template <int R, int TT, bool CAP>
class I2Q8RowsK;

template <int R, int TT, bool CAP>
sycl::event q8_rows(sycl::queue &q, int T, const float *x, size_t xs, const uint8_t *W, int row0, int nrows, int cols, float *y, size_t ys,
                    int yc0) {
  static_assert(R * TT == 8, "a work-item's 8 results are one epilogue vector");
  const int groups = (nrows + R - 1) / R, chunks = (T + TT - 1) / TT;
  const size_t rb = i2_q8_packed_row_bytes(cols);
  return q.parallel_for<I2Q8RowsK<R, TT, CAP>>(
      sycl::nd_range<2>({static_cast<size_t>(chunks), static_cast<size_t>(groups)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int t0 = static_cast<int>(it.get_global_id(0)) * TT, r0 = static_cast<int>(it.get_global_id(1)) * R;
        const uint8_t *rp[R];
        const float *xp[TT];
#pragma unroll
        for (int r = 0; r < R; ++r) rp[r] = W + static_cast<size_t>(row0 + (r0 + r < nrows ? r0 + r : nrows - 1)) * rb;
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) xp[tt] = x + static_cast<size_t>(t0 + tt < T ? t0 + tt : T - 1) * xs;
        simd<float, kL> acc[R * TT];
#pragma unroll
        for (int i = 0; i < R * TT; ++i) acc[i] = 0.f;
        rows_dot<kI2PackQ8, R, TT>(rp, cols, xp, acc);
        simd<float, 8> v;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = lane_sum<kL>(acc[i]);
        if constexpr (CAP) v = tanh_dev<8>(esimd::div_ieee(v, simd<float, 8>(30.f))) * 30.f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
          for (int tt = 0; tt < TT; ++tt)
            if (r0 + r < nrows && t0 + tt < T) y[static_cast<size_t>(t0 + tt) * ys + static_cast<size_t>(yc0 + r0 + r)] = v[r * TT + tt];
        }
      });
}

inline void check_q8_rows(const char *what, int T, int nrows, int cols) {
  if (T < 1 || nrows < 1 || cols < 64 || cols % 64) throw std::invalid_argument(std::string(what) + ": T, nrows or cols (cols % 64 == 0)");
}

}  // namespace xenithium::kernels::i2dev
