// Xenithium · the decode MoE's routed experts over GGUF IQ card blobs (MoeShape::iq, spec 6): gate_up and down.
// Decoders after llama.cpp's ESIMD MoE GEMV v2 (session 17afe2f6, ggml-sycl/moe-gemv-v2.cpp): one work-item computes R
// weight rows over NB super-blocks of k, decodes in registers and uses dp4a on int8 activations (the Q8 rule of
// llama.cpp's quantize_q8_1: one scale per 32 values). Grid types put the signs on the weight bytes with
// (g ^ m) + (m & 1): grid values are never 0, so no carry crosses a byte.
// Each work-item quantises the activations of its own k range (x for gate_up, h for down) for every row it computes,
// so no extra launch runs. A slot's rows (its route mask) run in passes of MR rows: every pass decodes the weights
// again and reuses them for MR rows.
// gate_up work-group = one tile of R h columns of one slot: S work-items along k for the gate rows, S for the up rows;
// item 0 sums the parts through SLM and stores h. down work-group = G row groups of R output rows x S items along k.
#include "moe/moe_iq_launch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::kernels {

IqConfig iq_config_from_env(const char *name, IqConfig def) {
  const char *e = std::getenv(name);
  if (!e || !*e) return def;
  IqConfig c = def;
  std::sscanf(e, "%d,%d,%d,%d,%d", &c.lookup, &c.signs, &c.rows, &c.nb, &c.groups);
  return c;
}

namespace {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kQK = 256;  // weights of one super-block
constexpr int kIqSMax = 16;  // gate_up: work-items along k of gate or up, at most (SLM sizing)
constexpr int kIqDnItems = 32;  // down: work-items of a work-group (groups x k items), at most (SLM sizing)

// N dwords from a 4-byte aligned address, as block loads of at most 64 dwords. The weights are read once per step:
// L1 streaming, L2 cached (V2's default).
template <int N>
inline simd<uint32_t, N> iq_load(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : N >= 8 ? 8 : N >= 4 ? 4 : N >= 3 ? 3 : N >= 2 ? 2 : 1;
  simd<uint32_t, N> v;
  v.template select<P, 1>(0) =
      esimd::block_load<uint32_t, P>(p, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
  if constexpr (N > P) v.template select<N - P, 1>(P) = iq_load<N - P>(p + P);
  return v;
}

template <int G, int W>
inline simd<float, G *W / 2> half_max(simd<float, G * W> v) SYCL_ESIMD_FUNCTION {
  auto v2 = v.template bit_cast_view<float, G, W>();
  const simd<float, G * W / 2> a = v2.template select<G, 1, W / 2, 1>(0, 0);
  const simd<float, G * W / 2> b = v2.template select<G, 1, W / 2, 1>(0, W / 2);
  return esimd::max<float>(a, b);
}
template <int G, int W>
inline simd<float, G *W / 2> half_sum(simd<float, G * W> v) SYCL_ESIMD_FUNCTION {
  auto v2 = v.template bit_cast_view<float, G, W>();
  const simd<float, G * W / 2> a = v2.template select<G, 1, W / 2, 1>(0, 0);
  const simd<float, G * W / 2> b = v2.template select<G, 1, W / 2, 1>(0, W / 2);
  return a + b;
}

// NB x 256 bf16 values -> int8 per 32-group (q, 4 per dword) and the group scales d (v = d q).
// IL: each 32-group in pair order (v0, v16, v1, v17, ...), the order of IQ4_XS's pair table.
template <int NB, bool IL>
inline void iq_quant(const bf16 *src, simd<int32_t, NB * 64> &q, simd<float, NB * 8> &d) SYCL_ESIMD_FUNCTION {
  constexpr int N = NB * kQK, G = NB * 8;
  simd<float, N> v;
#pragma unroll
  for (int i = 0; i < N / 128; ++i) v.template select<128, 1>(128 * i) = simd<float, 128>(esimd::block_load<bf16, 128>(src + 128 * i));
  const simd<float, G> amax = half_max<G, 2>(half_max<G, 4>(half_max<G, 8>(half_max<G, 16>(half_max<G, 32>(esimd::abs(v))))));
  d = amax * (1.f / 127.f);
  simd<float, G> id = 127.f / amax;
  id.merge(0.f, amax == 0.f);
  simd<float, N> r = esimd::rnde<float, N>(v * id.template replicate_vs_w_hs<G, 1, 32, 0>(0));
  if constexpr (IL) {
    simd<float, N> p;
    auto s2 = r.template bit_cast_view<float, G, 32>();
    auto d2 = p.template bit_cast_view<float, G, 32>();
    d2.template select<G, 1, 16, 2>(0, 0) = s2.template select<G, 1, 16, 1>(0, 0);
    d2.template select<G, 1, 16, 2>(0, 1) = s2.template select<G, 1, 16, 1>(0, 16);
    r = p;
  }
  simd<int8_t, N> q8 = r;
  q = q8.template bit_cast_view<int32_t>();
}

// ---- decoders: one super-block -> 64 dwords of signed int8 weights + scales ------------------------------------------
// LK (lookup): 1 = global 32-bit gathers, 2 = global 64-bit gathers, 3 = the table in SLM at byte 0 (32-bit gathers).
// SG (signs): 1 = 16-entry register table, 2 = multiply / mask arithmetic.

struct IqCtx {
  simd<uint32_t, 16> m16;  // m16[n] = 0xFF in byte k where bit k of n is set (the signs of 4 values)
  simd<uint16_t, 256> t4;  // IQ4_XS: t4[byte] = kv[byte & 15] | kv[byte >> 4] << 8
};
template <bool IQ4>
inline IqCtx iq_ctx() SYCL_ESIMD_FUNCTION {
  IqCtx c;
  simd<uint32_t, 16> n(0, 1);
  c.m16 = ((n & 1u) * 0xFFu) | (((n >> 1) & 1u) * 0xFF00u) | (((n >> 2) & 1u) * 0xFF0000u) | (((n >> 3) & 1u) * 0xFF000000u);
  if constexpr (IQ4) {
    simd<uint16_t, 16> lo;
#pragma unroll
    for (int i = 0; i < 16; ++i) lo[i] = static_cast<uint8_t>(iq::kvalues_iq4nl[i]);
#pragma unroll
    for (int h = 0; h < 16; ++h) c.t4.template select<16, 1>(16 * h) = lo | static_cast<uint16_t>(static_cast<uint8_t>(iq::kvalues_iq4nl[h]) << 8);
  }
  return c;
}

// The signs of 8 values per byte of sb (bit j = value j) onto 64 dwords of magnitudes.
template <int SG>
inline simd<int32_t, 64> iq_signs(simd<uint32_t, 64> g, simd<uint16_t, 32> sb, IqCtx &c) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, 64> t;  // the sign nibble of each dword of 4 values
  t.template select<32, 2>(0) = sb & static_cast<uint16_t>(0xF);
  t.template select<32, 2>(1) = sb >> static_cast<uint16_t>(4);
  simd<uint32_t, 64> w;
  if constexpr (SG == 1) {
    simd<uint32_t, 64> m;
#pragma unroll
    for (int q = 0; q < 4; ++q) m.template select<16, 1>(16 * q) = c.m16.iselect(simd<uint16_t, 16>(t.template select<16, 1>(16 * q)));
    w = (g ^ m) + (m & 0x01010101u);
  } else {
    // bit k of the nibble -> bit 8 k (the four shifted copies do not overlap, so no carry)
    const simd<uint32_t, 64> b = (simd<uint32_t, 64>(t) * 0x00204081u) & 0x01010101u;
    w = (g ^ (b * 0xFFu)) + b;
  }
  return w.template bit_cast_view<int32_t>();
}

// 64 dwords from a table of 32-bit words, by index (64 lanes).
template <int LK>
inline simd<uint32_t, 64> iq_lookup32(simd<uint16_t, 64> idx, const uint32_t *tab) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 64> g;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const simd<uint32_t, 16> offs = simd<uint32_t, 16>(idx.template select<16, 1>(16 * q)) * 4u;
    if constexpr (LK == 3) g.template select<16, 1>(16 * q) = esimd::slm_gather<uint32_t, 16>(offs);
    else g.template select<16, 1>(16 * q) = esimd::gather<uint32_t, 16>(tab, offs);
  }
  return g;
}
// 64 dwords from a table of 64-bit entries, by index (32 lanes): dwords 2i, 2i + 1 = entry idx[i].
template <int LK>
inline simd<uint32_t, 64> iq_lookup64(simd<uint16_t, 32> idx, const uint64_t *tab) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 64> g;
  if constexpr (LK == 2) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const simd<uint32_t, 16> offs = simd<uint32_t, 16>(idx.template select<16, 1>(16 * q)) * 8u;
      g.template bit_cast_view<uint64_t>().template select<16, 1>(16 * q) = esimd::gather<uint64_t, 16>(tab, offs);
    }
  } else {
    simd<uint16_t, 64> i2 = idx.template replicate_vs_w_hs<32, 1, 2, 0>(0);
    i2 = (i2 << static_cast<uint16_t>(1)) | (simd<uint16_t, 64>(0, 1) & static_cast<uint16_t>(1));
    g = iq_lookup32<LK>(i2, reinterpret_cast<const uint32_t *>(tab));
  }
  return g;
}

// IQ2_XXS: d, then per 32 values 4 grid index bytes and a dword aux (4 x 7-bit sign index, 4-bit scale).
struct DecIq2xxs {
  static constexpr IqType kType = IqType::iq2_xxs;
  static constexpr int BX = 66, NS = 8, kTableBytes = 256 * 8;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint32_t *>(iq::iq2xxs_grid); }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    // 16-bit words of group ib: o / 2 + 1 + 4 ib + (0, 1) = grid bytes, + (2, 3) = aux
    const simd<uint32_t, 8> glo = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 1));
    const simd<uint32_t, 8> ghi = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 2));
    const simd<uint32_t, 8> alo = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 3));
    const simd<uint32_t, 8> ahi = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 4));
    simd<uint32_t, 8> gw = glo | (ghi << 16);
    simd<uint32_t, 8> aux = alo | (ahi << 16);
    const simd<uint32_t, 32> l4 = simd<uint32_t, 32>(0, 1) & 3u;
    const simd<uint32_t, 32> gwb = gw.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint16_t, 32> idx = (gwb >> (l4 * 8u)) & 255u;
    // sign index 4 ib + l = bits 7l..7l+6 of aux[ib]; bit 7 = parity (ksigns_iq2xs)
    const simd<uint32_t, 32> auxb = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint32_t, 32> s7 = (auxb >> (l4 * 7u)) & 127u;
    const simd<uint16_t, 32> sb = s7 | ((esimd::cbit(s7) & 1u) << 7);
    sc = (simd<float, 8>(aux >> 28u) + 0.5f) * (0.25f * d);
    w = iq_signs<SG>(iq_lookup64<LK>(idx, iq::iq2xxs_grid), sb, c);
  }
};

// IQ2_S: d, qs[32] grid index low bits, signs[32], qh[8] (2 high index bits each), scales[8] (4 bits per 16 values).
struct DecIq2s {
  static constexpr IqType kType = IqType::iq2_s;
  static constexpr int BX = 82, NS = 16, kTableBytes = 1024 * 8;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint32_t *>(iq::iq2s_grid); }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    simd<uint16_t, 32> idx = simd<uint8_t, 32>(x8.template select<32, 1>(o + 2));
    // index 4 ib + l gets bits 2l, 2l + 1 of qh[ib] as bits 8, 9
    simd<uint16_t, 8> qh = simd<uint8_t, 8>(x8.template select<8, 1>(o + 66));
    const simd<uint16_t, 32> qhb = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint16_t, 32> sh = (simd<uint16_t, 32>(0, 1) & static_cast<uint16_t>(3)) << static_cast<uint16_t>(1);
    idx |= ((qhb >> sh) & static_cast<uint16_t>(3)) << static_cast<uint16_t>(8);
    const simd<uint16_t, 32> sb = simd<uint8_t, 32>(x8.template select<32, 1>(o + 34));
    const simd<uint32_t, 8> ls = simd<uint8_t, 8>(x8.template select<8, 1>(o + 74));
    sc.template select<8, 2>(0) = (simd<float, 8>(ls & 15u) + 0.5f) * (0.25f * d);
    sc.template select<8, 2>(1) = (simd<float, 8>(ls >> 4u) + 0.5f) * (0.25f * d);
    w = iq_signs<SG>(iq_lookup64<LK>(idx, iq::iq2s_grid), sb, c);
  }
};

// IQ3_XXS: d, qs[64] grid indices (4 values each), then per 32 values a dword aux (4 x 7-bit sign index, 4-bit scale).
struct DecIq3xxs {
  static constexpr IqType kType = IqType::iq3_xxs;
  static constexpr int BX = 98, NS = 8, kTableBytes = 256 * 4;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return iq::iq3xxs_grid; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    const simd<uint16_t, 64> idx = simd<uint8_t, 64>(x8.template select<64, 1>(o + 2));
    const simd<uint32_t, 8> alo = simd<uint16_t, 8>(x16.template select<8, 2>(o / 2 + 33));
    const simd<uint32_t, 8> ahi = simd<uint16_t, 8>(x16.template select<8, 2>(o / 2 + 34));
    simd<uint32_t, 8> aux = alo | (ahi << 16);
    const simd<uint32_t, 32> auxb = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint32_t, 32> sh = (simd<uint32_t, 32>(0, 1) & 3u) * 7u;
    const simd<uint32_t, 32> s7 = (auxb >> sh) & 127u;
    const simd<uint16_t, 32> sb = s7 | ((esimd::cbit(s7) & 1u) << 7);
    sc = (simd<float, 8>(aux >> 28u) + 0.5f) * (0.5f * d);
    w = iq_signs<SG>(iq_lookup32<LK == 2 ? 1 : LK>(idx, iq::iq3xxs_grid), sb, c);
  }
};

// IQ4_XS: d, scales_h (2 bits per 32 values), scales_l[4] (4 bits per 32 values), qs[128] (two 4-bit codes per byte:
// value j and value j + 16 of a 32-group). One lookup of the pair table per byte gives both values: the weights come
// in pair order, the activations are put in the same order (iq_quant IL).
struct DecIq4xs {
  static constexpr IqType kType = IqType::iq4_xs;
  static constexpr int BX = 136, NS = 8, kTableBytes = 0;
  static constexpr bool kIL = true;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    const uint32_t sh = static_cast<uint16_t>(x16[o / 2 + 1]);
    simd<uint32_t, 4> sl4 = simd<uint8_t, 4>(x8.template select<4, 1>(o + 4));
    const simd<uint32_t, 8> slb = sl4.template replicate_vs_w_hs<4, 1, 2, 0>(0);
    const simd<uint32_t, 8> ib(0, 1);
    const simd<uint32_t, 8> ls = ((slb >> ((ib & 1u) * 4u)) & 15u) | (((simd<uint32_t, 8>(sh) >> (ib * 2u)) & 3u) << 4);
    sc = (simd<float, 8>(ls) - 32.f) * d;
    simd<uint16_t, 128> pr;
#pragma unroll
    for (int q = 0; q < 8; ++q) pr.template select<16, 1>(16 * q) = c.t4.iselect(simd<uint16_t, 16>(x8.template select<16, 1>(o + 8 + 16 * q)));
    w = pr.template bit_cast_view<int32_t>();
  }
};

template <typename DEC>
inline void iq_slm_table(int lid, int items) SYCL_ESIMD_FUNCTION {
  constexpr int TB = DEC::kTableBytes;
  const uint32_t *t = DEC::table32();
  for (int off = lid * 256; off < TB; off += items * 256)
    esimd::slm_block_store<uint32_t, 64>(off, esimd::block_load<uint32_t, 64>(t + off / 4, esimd::properties{esimd::alignment<4>}));
  esimd::barrier();
}

// acc [MR][R][8] (per 32-group partial sums) += block b of weight row r against the pass's MR activation rows.
template <typename DEC, int NB, int R, int MR>
inline void iq_dot(const simd<int32_t, 64> &w, const simd<float, DEC::NS> &sc, simd<int32_t, MR * NB * 64> &aq, simd<float, MR * NB * 8> &ad, int r,
                   int b, simd<float, MR * R * 8> &acc) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const simd<int32_t, 64> a = aq.template select<64, 1>((m * NB + b) * 64);
    simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), w, a);
    simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
    simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
    simd<float, 8> dy = ad.template select<8, 1>((m * NB + b) * 8);
    if constexpr (DEC::NS == 16) {
      simd<float, 16> t = simd<float, 16>(p4) * sc * dy.template replicate_vs_w_hs<8, 1, 2, 0>(0);
      acc.template select<8, 1>((m * R + r) * 8) += t.template select<8, 2>(0) + t.template select<8, 2>(1);
    } else {
      const simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
      acc.template select<8, 1>((m * R + r) * 8) += simd<float, 8>(p8) * sc * dy;
    }
  }
}

// The next MR rows of a slot's mask (ascending); entries past the last row repeat it (computed, not stored).
template <int MR>
inline void iq_next_rows(uint32_t &mm, int (&row)[MR]) SYCL_ESIMD_FUNCTION {
  int last = 0;
#pragma unroll
  for (int i = 0; i < MR; ++i) {
    last = mm ? __builtin_ctz(mm) : last;
    row[i] = last;
    mm &= mm - 1u;  // 0 stays 0
  }
}

// R weight rows x NB blocks (row stride rb) against MR activation rows -> sums [MR][R].
template <typename DEC, int LK, int SG, int NB, int R, int MR>
inline simd<float, MR * R> iq_rows(simd<uint32_t, NB * DEC::BX / 4> (&raw)[R], IqCtx &c, simd<int32_t, MR * NB * 64> &aq, simd<float, MR * NB * 8> &ad)
    SYCL_ESIMD_FUNCTION {
  simd<float, MR * R * 8> acc(0.f);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    auto x8 = raw[r].template bit_cast_view<uint8_t>();
    auto x16 = raw[r].template bit_cast_view<uint16_t>();
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      simd<int32_t, 64> w;
      simd<float, DEC::NS> sc;
      DEC::template weights<LK, SG>(x8, x16, b * DEC::BX, c, w, sc);
      iq_dot<DEC, NB, R, MR>(w, sc, aq, ad, r, b, acc);
    }
  }
  return half_sum<MR * R, 2>(half_sum<MR * R, 4>(half_sum<MR * R, 8>(acc)));
}

template <int N>
inline simd<float, N> iq_sigmoid(simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(simd<float, N>(1.f) + esimd::exp(-x));
}

// ---- gate_up ---------------------------------------------------------------------------------------------------------
// Two row sources. Decode (LIST false): work-group row 0 = slot u of the route record, rows = its mask, h at
// (u kM + row) HW, down's out = fp32 partial at (u kM + row) H. List (LIST true, moe_rows): work-group row 0 = segment
// u of moe_rows' expert list (expert, first list position, <= 16 rows), x row = rowmap[position], h at position x HW
// (HW = inter_local), down's out = bf16 y at position x H.
struct IqGuArgs {
  const MoeRoute *rt;
  const uint8_t *const *blobs;  // list: the layer's blob table
  const int32_t *seg, *seg_n, *rowmap;  // list
  const bf16 *x;
  bf16 *h;
  int H, HW, kM, S;
  uint32_t row_bytes, gate_off, up_off;
  float clamp;
};

// The work-group's rows: blob, row count and (decode) the mask. False = no work.
template <bool LIST>
inline bool iq_wg_rows(const MoeRoute *rt, const uint8_t *const *blobs, const int32_t *seg, const int32_t *seg_n, int u, const uint8_t *&blob,
                       uint32_t &mm, int &first, int &n) SYCL_ESIMD_FUNCTION {
  if constexpr (LIST) {
    if (u >= seg_n[0]) return false;
    const simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(u) * 4);
    blob = blobs[sp[0]], first = sp[1], n = sp[2], mm = 0;
  } else {
    if (u >= rt->count) return false;
    blob = rt->blob[u], mm = rt->mask[u], first = 0, n = __builtin_popcount(mm);
  }
  return blob != nullptr && n > 0;  // null = a host-pool expert (decode) or the other pass of a split call (list)
}
// The pass's MR rows: idx = the h / out row index (decode: the row; list: the list position), xr = the x row.
// Entries past the last row repeat it (computed, not stored).
template <bool LIST, int MR>
inline void iq_pass_rows(const int32_t *rowmap, uint32_t &mm, int first, int n, int p0, int (&idx)[MR], int (&xr)[MR]) SYCL_ESIMD_FUNCTION {
  if constexpr (LIST) {
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      idx[m] = first + (p0 + m < n ? p0 + m : n - 1);
      xr[m] = rowmap ? rowmap[idx[m]] : idx[m];
    }
  } else {
    iq_next_rows<MR>(mm, idx);
#pragma unroll
    for (int m = 0; m < MR; ++m) xr[m] = idx[m];
  }
}

template <int T, int LK, int SG, int NB, int R, int MR, bool LIST>
class IqGateUpK;

template <typename DEC, int LK, int SG, int NB, int R, int MR, bool LIST = false>
sycl::event iq_gate_up(sycl::queue &q, const IqGuArgs a, int nl, int tiles) {
  constexpr int kTab = LK == 3 ? DEC::kTableBytes : 0;
  constexpr int kRed = 2 * kIqSMax * MR * R * static_cast<int>(sizeof(float));
  constexpr int NW = NB * DEC::BX / 4;
  static_assert(NB * DEC::BX % 4 == 0, "a work-item's row segment must be whole dwords");
  const int items = 2 * a.S;
  return q.parallel_for<IqGateUpK<static_cast<int>(DEC::kType), LK, SG, NB, R, MR, LIST>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int u = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        const uint8_t *blob = nullptr;
        uint32_t mm = 0;
        int first = 0, n = 0;
        if (!iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, blob, mm, first, n)) return;  // uniform per work-group
        if constexpr (LK == 3) iq_slm_table<DEC>(lid, items);
        const int g = lid >= a.S ? 1 : 0, s = lid - g * a.S;
        const uint8_t *wp = blob + (g ? a.up_off : a.gate_off) + static_cast<size_t>(j) * R * a.row_bytes + s * (NB * DEC::BX);
        simd<uint32_t, NW> raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + static_cast<size_t>(r) * a.row_bytes));
        IqCtx c = iq_ctx<DEC::kIL>();
        const size_t hbase = LIST ? 0 : static_cast<size_t>(u) * a.kM;
        for (int p0 = 0; p0 < n; p0 += MR) {
          int idx[MR], xr[MR];
          iq_pass_rows<LIST, MR>(a.rowmap, mm, first, n, p0, idx, xr);
          simd<int32_t, MR * NB * 64> aq;
          simd<float, MR * NB * 8> ad;
#pragma unroll
          for (int m = 0; m < MR; ++m) {
            simd<int32_t, NB * 64> qm;
            simd<float, NB * 8> dm;
            iq_quant<NB, DEC::kIL>(a.x + static_cast<size_t>(xr[m]) * a.H + s * NB * kQK, qm, dm);
            aq.template select<NB * 64, 1>(m * NB * 64) = qm;
            ad.template select<NB * 8, 1>(m * NB * 8) = dm;
          }
          const simd<float, MR * R> sums = iq_rows<DEC, LK, SG, NB, R, MR>(raw, c, aq, ad);
          esimd::slm_block_store<float, MR * R>(kTab + lid * MR * R * 4, sums);
          esimd::barrier();
          if (lid == 0) {
            simd<float, MR * R> gs(0.f), us(0.f);
            for (int p = 0; p < a.S; ++p) {
              gs += esimd::slm_block_load<float, MR * R>(kTab + p * MR * R * 4);
              us += esimd::slm_block_load<float, MR * R>(kTab + (a.S + p) * MR * R * 4);
            }
            simd<float, MR * R> gb = simd<bf16, MR * R>(gs), ub = simd<bf16, MR * R>(us);
            if (a.clamp > 0.f) {
              gb = esimd::min<float>(gb, simd<float, MR * R>(a.clamp));
              ub = esimd::max<float>(esimd::min<float>(ub, simd<float, MR * R>(a.clamp)), simd<float, MR * R>(-a.clamp));
            }
            simd<bf16, MR * R> hv = gb * iq_sigmoid<MR * R>(gb) * ub;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
              if (p0 + m >= n) break;
              bf16 *hp = a.h + (hbase + idx[m]) * a.HW + j * R;
              simd<bf16, R> hr = hv.template select<R, 1>(m * R);
              esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(hp), hr.template bit_cast_view<uint32_t>().read());
            }
          }
          esimd::barrier();  // the SLM sums are free again
        }
      });
}

// ---- down ------------------------------------------------------------------------------------------------------------
struct IqDnArgs {
  const MoeRoute *rt;
  const uint8_t *const *blobs;
  const int32_t *seg, *seg_n;
  const bf16 *h;
  float *partial;  // decode
  bf16 *y;  // list
  int H, HW, kM, S, G;
  uint32_t row_bytes, down_off;
};

template <int T, int LK, int SG, int NB, int R, int MR, bool LIST>
class IqDownK;

template <typename DEC, int LK, int SG, int NB, int R, int MR, bool LIST = false>
sycl::event iq_down(sycl::queue &q, const IqDnArgs a, int nl) {
  constexpr int kTab = LK == 3 ? DEC::kTableBytes : 0;
  constexpr int kRed = kIqDnItems * MR * R * static_cast<int>(sizeof(float));
  constexpr int NW = NB * DEC::BX / 4;
  static_assert(NB * DEC::BX % 4 == 0, "a work-item's row segment must be whole dwords");
  const int items = a.G * a.S, tiles = a.H / (R * a.G);
  return q.parallel_for<IqDownK<static_cast<int>(DEC::kType), LK, SG, NB, R, MR, LIST>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int u = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        const uint8_t *blob = nullptr;
        uint32_t mm = 0;
        int first = 0, n = 0;
        if (!iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, blob, mm, first, n)) return;
        if constexpr (LK == 3) iq_slm_table<DEC>(lid, items);
        const int g = lid / a.S, s = lid - g * a.S;
        const int n0 = (j * a.G + g) * R;
        const uint8_t *wp = blob + a.down_off + static_cast<size_t>(n0) * a.row_bytes + s * (NB * DEC::BX);
        simd<uint32_t, NW> raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + static_cast<size_t>(r) * a.row_bytes));
        IqCtx c = iq_ctx<DEC::kIL>();
        const size_t hbase = LIST ? 0 : static_cast<size_t>(u) * a.kM;
        const bf16 *hs = a.h + s * NB * kQK;
        for (int p0 = 0; p0 < n; p0 += MR) {
          int idx[MR], xr[MR];
          iq_pass_rows<LIST, MR>(nullptr, mm, first, n, p0, idx, xr);  // (xr unused: no row map read)
          simd<int32_t, MR * NB * 64> aq;
          simd<float, MR * NB * 8> ad;
#pragma unroll
          for (int m = 0; m < MR; ++m) {
            simd<int32_t, NB * 64> qm;
            simd<float, NB * 8> dm;
            iq_quant<NB, DEC::kIL>(hs + (hbase + idx[m]) * a.HW, qm, dm);
            aq.template select<NB * 64, 1>(m * NB * 64) = qm;
            ad.template select<NB * 8, 1>(m * NB * 8) = dm;
          }
          simd<float, MR * R> sums = iq_rows<DEC, LK, SG, NB, R, MR>(raw, c, aq, ad);
          if (a.S > 1) {
            esimd::slm_block_store<float, MR * R>(kTab + lid * MR * R * 4, sums);
            esimd::barrier();
            if (s == 0) {
              for (int p = 1; p < a.S; ++p) sums += esimd::slm_block_load<float, MR * R>(kTab + (lid + p) * MR * R * 4);
            }
          }
          if (s == 0) {
#pragma unroll
            for (int m = 0; m < MR; ++m) {
              if (p0 + m >= n) break;
              const simd<float, R> v = sums.template select<R, 1>(m * R);
              if constexpr (LIST) {
                simd<bf16, R> yb = v;
                esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(a.y + static_cast<size_t>(idx[m]) * a.H + n0),
                                                    yb.template bit_cast_view<uint32_t>().read());
              } else {
                esimd::block_store<float, R>(a.partial + (hbase + idx[m]) * a.H + n0, v);
              }
            }
          }
          if (a.S > 1) esimd::barrier();
        }
      });
}

// ---- dispatch --------------------------------------------------------------------------------------------------------
void iq_check(const MoeShape &s, const MoeWeights &w, int kM) {
  const IqBlobLayout &l = w.iq;
  if (!s.iq || !s.tp || s.rot || s.a8 || s.down_bf16 || kM > kStepRows32 || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards ||
      s.hidden % 512 || s.hidden / 512 > kIqSMax || l.inter_c() % 512)
    throw std::invalid_argument("moe_iq: needs MoeShape iq + tp (no rot / a8 / down_bf16), steps of up to 32 rows, MoeWeights::iq of this shape, hidden and inter / cards multiples of 512");
}

template <typename DEC, int NB, int R, int MR>
sycl::event gu_by_variant(sycl::queue &q, const IqGuArgs &a, int nl, int tiles, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecIq2xxs>) {  // the common layers' gate_up: every lookup and sign variant for the sweep
    if (c.lookup == 2 && c.signs == 1) return iq_gate_up<DEC, 2, 1, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 2 && c.signs == 2) return iq_gate_up<DEC, 2, 2, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 3 && c.signs == 1) return iq_gate_up<DEC, 3, 1, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 3 && c.signs == 2) return iq_gate_up<DEC, 3, 2, NB, R, MR>(q, a, nl, tiles);
    if (c.lookup == 1 && c.signs == 2) return iq_gate_up<DEC, 1, 2, NB, R, MR>(q, a, nl, tiles);
  }
  return iq_gate_up<DEC, 1, 1, NB, R, MR>(q, a, nl, tiles);
}
template <typename DEC, int NB, int R, int MR>
sycl::event dn_by_variant(sycl::queue &q, const IqDnArgs &a, int nl, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecIq3xxs>) {
    if (c.lookup == 3 && c.signs == 1) return iq_down<DEC, 3, 1, NB, R, MR>(q, a, nl);
    if (c.lookup == 3 && c.signs == 2) return iq_down<DEC, 3, 2, NB, R, MR>(q, a, nl);
    if (c.lookup == 1 && c.signs == 2) return iq_down<DEC, 1, 2, NB, R, MR>(q, a, nl);
  }
  return iq_down<DEC, 1, 1, NB, R, MR>(q, a, nl);
}

template <typename DEC>
sycl::event gu_by_type(sycl::queue &q, const IqGuArgs &a, int nl, int inter_c, int rows, IqConfig c) {
  if (c.rows == 16) {  // the default lookup and signs only
    if (rows == 1) return iq_gate_up<DEC, 1, 1, 2, 16, 1>(q, a, nl, inter_c / 16);
    return iq_gate_up<DEC, 1, 1, 2, 16, 4>(q, a, nl, inter_c / 16);
  }
  if (rows == 1) return gu_by_variant<DEC, 2, 8, 1>(q, a, nl, inter_c / 8, c);
  return gu_by_variant<DEC, 2, 8, 4>(q, a, nl, inter_c / 8, c);
}
template <typename DEC>
sycl::event dn_by_type(sycl::queue &q, IqDnArgs a, int nl, int inter_c, int rows, IqConfig c) {
  if (c.nb == 4 && rows == 1 && inter_c % (4 * kQK) == 0) {  // 1-row steps only (4 rows x 4 blocks spill)
    a.S = inter_c / (4 * kQK);
    return dn_by_variant<DEC, 4, 8, 1>(q, a, nl, c);
  }
  a.S = inter_c / (2 * kQK);
  if (rows == 1) return dn_by_variant<DEC, 2, 8, 1>(q, a, nl, c);
  return dn_by_variant<DEC, 2, 8, 4>(q, a, nl, c);
}

// moe_rows (list rows): <= 16 rows per segment, passes of 4 rows, the default lookup and signs.
template <typename DEC>
sycl::event gu_list(sycl::queue &q, const IqGuArgs &a, int segs, int inter_c) {
  return iq_gate_up<DEC, 1, 1, 2, 8, 4, true>(q, a, segs, inter_c / 8);
}
template <typename DEC>
sycl::event dn_list(sycl::queue &q, IqDnArgs a, int segs, int inter_c) {
  a.S = inter_c / (2 * kQK);
  return iq_down<DEC, 1, 1, 2, 8, 4, true>(q, a, segs);
}

void iq_rows_check(const MoeShape &s, const MoeWeights &w, const MoeRowsScratch &sc) {
  const IqBlobLayout &l = w.iq;
  if (!s.iq || !s.tp || s.rot || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards || s.hidden % 512 || s.hidden / 512 > kIqSMax ||
      l.inter_c() % 512 || 4 * (l.inter_c() / 512) > kIqDnItems || !w.blobs || !sc.seg || !sc.seg_n || !sc.row || !sc.h || !sc.y)
    throw std::invalid_argument("moe_iq_rows: needs MoeShape iq + tp (no rot), MoeWeights::iq of this shape and blobs, the segment list, h and y");
}

}  // namespace

sycl::event moe_iq_rows_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  iq_rows_check(s, w, sc);
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.blobs = w.blobs, a.seg = sc.seg, a.seg_n = sc.seg_n, a.rowmap = sc.row, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = s.inter_local(), a.kM = 0, a.S = s.hidden / (2 * kQK);
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  switch (l.gu) {
    case IqType::iq2_xxs: return gu_list<DecIq2xxs>(q, a, max_segs, l.inter_c());
    case IqType::iq2_s: return gu_list<DecIq2s>(q, a, max_segs, l.inter_c());
    default: throw std::invalid_argument("moe_iq_rows_gate_up: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_s)");
  }
}

sycl::event moe_iq_rows_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  iq_rows_check(s, w, sc);
  const IqBlobLayout &l = w.iq;
  IqDnArgs a{};
  a.blobs = w.blobs, a.seg = sc.seg, a.seg_n = sc.seg_n, a.h = sc.h, a.y = sc.y;
  a.H = s.hidden, a.HW = s.inter_local(), a.kM = 0, a.G = 4;
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  switch (l.dn) {
    case IqType::iq3_xxs: return dn_list<DecIq3xxs>(q, a, max_segs, l.inter_c());
    case IqType::iq4_xs: return dn_list<DecIq4xs>(q, a, max_segs, l.inter_c());
    default: throw std::invalid_argument("moe_iq_rows_down: down type " + std::to_string(static_cast<int>(l.dn)) + " has no kernel (iq3_xxs, iq4_xs)");
  }
}

sycl::event moe_iq_gate_up(sycl::queue &q, const MoeShape &s, int kM, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, int live,
                           IqConfig cfg) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.rt = sc.route, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.S = s.hidden / (2 * kQK);
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  const IqConfig c = iq_config_from_env("XEN_IQ_GU", cfg);
  switch (l.gu) {
    case IqType::iq2_xxs: return gu_by_type<DecIq2xxs>(q, a, nl, l.inter_c(), rows, c);
    case IqType::iq2_s: return gu_by_type<DecIq2s>(q, a, nl, l.inter_c(), rows, c);
    default: throw std::invalid_argument("moe_iq_gate_up: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_s)");
  }
}

sycl::event moe_iq_down(sycl::queue &q, const MoeShape &s, int kM, int rows, const MoeWeights &w, const MoeScratch &sc, int live, IqConfig cfg) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  const IqConfig c = iq_config_from_env("XEN_IQ_DN", cfg);
  IqDnArgs a{};
  a.rt = sc.route, a.h = sc.h, a.partial = sc.partial;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.G = c.groups > 0 ? c.groups : 4;
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  if (s.hidden % (8 * a.G) || a.G * (l.inter_c() / (2 * kQK)) > kIqDnItems)
    throw std::invalid_argument("moe_iq_down: hidden must be a multiple of 8 x groups, and groups x k items at most 32");
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  switch (l.dn) {
    case IqType::iq3_xxs: return dn_by_type<DecIq3xxs>(q, a, nl, l.inter_c(), rows, c);
    case IqType::iq4_xs: return dn_by_type<DecIq4xs>(q, a, nl, l.inter_c(), rows, c);
    default: throw std::invalid_argument("moe_iq_down: down type " + std::to_string(static_cast<int>(l.dn)) + " has no kernel (iq3_xxs, iq4_xs)");
  }
}

}  // namespace xenithium::kernels
