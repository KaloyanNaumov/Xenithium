// Xenithium · the vision tower's arithmetic on the host CPU (xenithium/kernels/encoder/vit_host.hpp).
#include "xenithium/kernels/encoder/vit_host.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {

// A product's rows x inner columns at a time: 16 output columns of it (kInner x 64 B) stay in a 32 KB L1 beside the
// strip's rows, a block of rows (kBlockRows x kInner x 4 B) in a 512 KB L2.
constexpr int kInner = 384;

struct Ops {
  void (*product)(int rows, int kc, const float *a, size_t lda, const float *w, float *c, size_t ldc, bool first);
  void (*gelu_tanh)(float *x);                // 16 floats
  void (*add_to)(float *x, const float *y);   // 16 floats
  void (*widen)(const uint16_t *b, size_t n, float *f);
  void (*softmax)(float *s, int n, float scale);
  void (*norm_row)(int n, const float *x, const float *gamma, const float *beta, float eps, float *y);
};

// ---- scalar ----
namespace scalar {
using V = float;
constexpr int kLanes = 1, kLanes16 = 16, kStripRows = 6;
inline V load(const float *p) { return *p; }
inline V load_bf16(const uint16_t *p) { return bf16_value(*p); }
inline void store(float *p, V x) { *p = x; }
inline V set1(float x) { return x; }
inline V fmadd(V a, V b, V c) { return std::fma(a, b, c); }
inline V add(V a, V b) { return a + b; }
inline V sub(V a, V b) { return a - b; }
inline V mul(V a, V b) { return a * b; }
inline V div(V a, V b) { return a / b; }
inline V max_of(V a, V b) { return a > b ? a : b; }
inline V round_of(V x) { return std::nearbyint(x); }
inline V scale2(V x, V n) { return n < -126.f || n > 127.f ? 0.f : std::ldexp(x, static_cast<int>(n)); }
inline V zero_below(V x, float lo, V y) { return x < lo ? 0.f : y; }
}  // namespace scalar
#define XEN_VIT_NS scalar
#define XEN_VIT_TARGET
#include "vit_host_isa.inc"
#undef XEN_VIT_NS
#undef XEN_VIT_TARGET

// ---- AVX2 + FMA ----
#define XEN_VIT_TARGET __attribute__((target("avx2,fma")))
namespace avx2 {
using V = __m256;
constexpr int kLanes = 8, kLanes16 = 2, kStripRows = 6;
XEN_VIT_TARGET inline V load(const float *p) { return _mm256_loadu_ps(p); }
XEN_VIT_TARGET inline V load_bf16(const uint16_t *p) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))), 16));
}
XEN_VIT_TARGET inline void store(float *p, V x) { _mm256_storeu_ps(p, x); }
XEN_VIT_TARGET inline V set1(float x) { return _mm256_set1_ps(x); }
XEN_VIT_TARGET inline V fmadd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
XEN_VIT_TARGET inline V add(V a, V b) { return _mm256_add_ps(a, b); }
XEN_VIT_TARGET inline V sub(V a, V b) { return _mm256_sub_ps(a, b); }
XEN_VIT_TARGET inline V mul(V a, V b) { return _mm256_mul_ps(a, b); }
XEN_VIT_TARGET inline V div(V a, V b) { return _mm256_div_ps(a, b); }
XEN_VIT_TARGET inline V max_of(V a, V b) { return _mm256_max_ps(a, b); }
XEN_VIT_TARGET inline V round_of(V x) { return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
XEN_VIT_TARGET inline V scale2(V x, V n) {  // x 2^n by the exponent's bits; 0 where 2^n is not a normal float
  const __m256 in = _mm256_and_ps(_mm256_cmp_ps(n, set1(-126.f), _CMP_GE_OQ), _mm256_cmp_ps(n, set1(127.f), _CMP_LE_OQ));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(in, mul(x, _mm256_castsi256_ps(e)));
}
XEN_VIT_TARGET inline V zero_below(V x, float lo, V y) { return _mm256_and_ps(_mm256_cmp_ps(x, set1(lo), _CMP_GE_OQ), y); }
}  // namespace avx2
#define XEN_VIT_NS avx2
#include "vit_host_isa.inc"
#undef XEN_VIT_NS
#undef XEN_VIT_TARGET

// ---- AVX-512 ----
#define XEN_VIT_TARGET __attribute__((target("avx512f,avx512bw,avx2,fma")))
namespace avx512 {
using V = __m512;
constexpr int kLanes = 16, kLanes16 = 1, kStripRows = 14;
XEN_VIT_TARGET inline V load(const float *p) { return _mm512_loadu_ps(p); }
XEN_VIT_TARGET inline V load_bf16(const uint16_t *p) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))), 16));
}
XEN_VIT_TARGET inline void store(float *p, V x) { _mm512_storeu_ps(p, x); }
XEN_VIT_TARGET inline V set1(float x) { return _mm512_set1_ps(x); }
XEN_VIT_TARGET inline V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
XEN_VIT_TARGET inline V add(V a, V b) { return _mm512_add_ps(a, b); }
XEN_VIT_TARGET inline V sub(V a, V b) { return _mm512_sub_ps(a, b); }
XEN_VIT_TARGET inline V mul(V a, V b) { return _mm512_mul_ps(a, b); }
XEN_VIT_TARGET inline V div(V a, V b) { return _mm512_div_ps(a, b); }
XEN_VIT_TARGET inline V max_of(V a, V b) { return _mm512_max_ps(a, b); }
XEN_VIT_TARGET inline V round_of(V x) { return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
XEN_VIT_TARGET inline V scale2(V x, V n) {
  const __mmask16 in = _mm512_cmp_ps_mask(n, set1(-126.f), _CMP_GE_OQ) & _mm512_cmp_ps_mask(n, set1(127.f), _CMP_LE_OQ);
  const __m512i e = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
  return _mm512_maskz_mul_ps(in, x, _mm512_castsi512_ps(e));
}
XEN_VIT_TARGET inline V zero_below(V x, float lo, V y) { return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, set1(lo), _CMP_GE_OQ), y); }
}  // namespace avx512
#define XEN_VIT_NS avx512
#include "vit_host_isa.inc"
#undef XEN_VIT_NS
#undef XEN_VIT_TARGET

const Ops &ops_of(VitHostIsa isa) {
  switch (isa) {
    case VitHostIsa::avx512: return avx512::kOps;
    case VitHostIsa::avx2: return avx2::kOps;
    case VitHostIsa::scalar: break;
  }
  return scalar::kOps;
}

int panels_of(int n) { return (n + kVitHostPanel - 1) / kVitHostPanel; }

// The product's 16 columns at `panel`, whole: into out when it has them, else through a buffer.
struct Columns {
  float buf[128][kVitHostPanel];
};
constexpr int kBlockRows = 96;  // a multiple of both strips' rows would save little: a strip's tail is one call
static_assert(kBlockRows <= 128);

}  // namespace

VitHostIsa vit_host_isa() {
  __builtin_cpu_init();
  const bool a2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (a2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return VitHostIsa::avx512;
  return a2 ? VitHostIsa::avx2 : VitHostIsa::scalar;
}

const char *vit_host_isa_name(VitHostIsa isa) { return isa == VitHostIsa::avx512 ? "AVX-512" : isa == VitHostIsa::avx2 ? "AVX2" : "scalar"; }

size_t VitHostLinear::bytes(int n, int k) {
  const size_t cols = static_cast<size_t>(panels_of(n)) * kVitHostPanel;
  return cols * static_cast<size_t>(k) * sizeof(uint16_t) + cols * sizeof(float);
}

VitHostLinear::VitHostLinear(int n_, int k_, std::span<const uint16_t> w_, std::span<const uint16_t> b_) : n(n_), k(k_) {
  if (n < 1 || k < 1 || w_.size() != static_cast<size_t>(n) * static_cast<size_t>(k) || b_.size() != static_cast<size_t>(n))
    throw std::invalid_argument("vit host linear: " + std::to_string(w_.size()) + " weights and " + std::to_string(b_.size()) + " biases for " + std::to_string(n) +
                                " x " + std::to_string(k));
  const size_t cols = static_cast<size_t>(panels()) * kVitHostPanel, K = static_cast<size_t>(k);
  w.resize(cols * K);
  b.assign(cols, 0.f);
  for (size_t c = 0; c < cols; ++c) {
    uint16_t *to = w.data() + c / kVitHostPanel * kVitHostPanel * K + c % kVitHostPanel;
    const bool real = c < static_cast<size_t>(n);
    if (real) b[c] = bf16_value(b_[c]);
    for (size_t i = 0; i < K; ++i) to[i * kVitHostPanel] = real ? w_[c * K + i] : uint16_t{0};
  }
}

void vit_host_linear(VitHostIsa isa, const VitHostLinear &l, VitHostAct act, const float *a, const float *res, float *out, int r0, int r1, int p0, int p1) {
  const Ops &op = ops_of(isa);
  const size_t N = static_cast<size_t>(l.n), K = static_cast<size_t>(l.k);
  alignas(64) float w[kInner * kVitHostPanel];
  alignas(64) Columns t;
  for (int b0 = r0; b0 < r1; b0 += kBlockRows) {
    const int rows = std::min(kBlockRows, r1 - b0);
    for (int p = p0; p < p1; ++p) {
      const size_t c0 = static_cast<size_t>(p) * kVitHostPanel, width = std::min<size_t>(kVitHostPanel, N - c0);
      for (int k0 = 0; k0 < l.k; k0 += kInner) {
        const int kc = std::min(kInner, l.k - k0);
        op.widen(l.w.data() + c0 * K + static_cast<size_t>(k0) * kVitHostPanel, static_cast<size_t>(kc) * kVitHostPanel, w);
        op.product(rows, kc, a + static_cast<size_t>(b0) * K + k0, K, w, t.buf[0], kVitHostPanel, k0 == 0);
      }
      for (int r = 0; r < rows; ++r) {
        float *x = t.buf[r], *to = out + static_cast<size_t>(b0 + r) * N + c0;
        op.add_to(x, l.b.data() + c0);
        if (act == VitHostAct::gelu_tanh) op.gelu_tanh(x);
        if (act == VitHostAct::gelu_erf)
          for (size_t c = 0; c < width; ++c) x[c] = 0.5f * x[c] * (1.f + std::erf(x[c] * 0.7071067811865476f));
        if (res)
          for (size_t c = 0; c < width; ++c) x[c] += res[static_cast<size_t>(b0 + r) * N + c0 + c];
        std::memcpy(to, x, width * sizeof(float));
      }
    }
  }
}

void vit_host_layer_norm(VitHostIsa isa, int n, const float *x, const float *gamma, const float *beta, float eps, float *y, int r0, int r1) {
  const Ops &op = ops_of(isa);
  for (int r = r0; r < r1; ++r) op.norm_row(n, x + static_cast<size_t>(r) * static_cast<size_t>(n), gamma, beta, eps, y + static_cast<size_t>(r) * static_cast<size_t>(n));
}

size_t VitHostAttention::k_floats() const { return static_cast<size_t>(panels_of(seq)) * kVitHostPanel * static_cast<size_t>(hd); }
size_t VitHostAttention::v_floats() const { return static_cast<size_t>(panels_of(hd)) * kVitHostPanel * static_cast<size_t>(seq); }

void VitHostAttention::resize(int seq_, int heads_, int hd_) {
  seq = seq_, heads = heads_, hd = hd_;
  k.resize(k_floats() * static_cast<size_t>(heads));
  v.resize(v_floats() * static_cast<size_t>(heads));
}

void VitHostAttention::pack(const float *qkv, int h0, int h1) {
  const size_t S = static_cast<size_t>(seq), D = static_cast<size_t>(hd), H = static_cast<size_t>(heads) * D, P = kVitHostPanel;
  for (int h = h0; h < h1; ++h) {
    float *kh = k.data() + static_cast<size_t>(h) * k_floats(), *vh = v.data() + static_cast<size_t>(h) * v_floats();
    std::fill(kh, kh + k_floats(), 0.f);
    std::fill(vh, vh + v_floats(), 0.f);
    for (size_t r = 0; r < S; ++r) {
      const float *kr = qkv + r * 3 * H + H + static_cast<size_t>(h) * D, *vr = kr + H;
      for (size_t d = 0; d < D; ++d) {
        kh[(r / P * D + d) * P + r % P] = kr[d];
        vh[(d / P * S + r) * P + d % P] = vr[d];
      }
    }
  }
}

void VitHostAttention::attend(VitHostIsa isa, const float *qkv, float *o, int h, int r0, int r1) const {
  const Ops &op = ops_of(isa);
  const size_t S = static_cast<size_t>(seq), D = static_cast<size_t>(hd), H = static_cast<size_t>(heads) * D, P = kVitHostPanel, wide = static_cast<size_t>(panels_of(seq)) * P;
  const float *kh = k.data() + static_cast<size_t>(h) * k_floats(), *vh = v.data() + static_cast<size_t>(h) * v_floats();
  const float scale = 1.f / std::sqrt(static_cast<float>(hd));
  constexpr int kRows = 48;  // their scores over 4,096 rows: 768 KB
  thread_local util::UninitVector<float> s;
  s.resize(kRows * wide);
  alignas(64) Columns t;
  for (int b0 = r0; b0 < r1; b0 += kRows) {
    const int rows = std::min(kRows, r1 - b0);
    const float *q = qkv + static_cast<size_t>(b0) * 3 * H + static_cast<size_t>(h) * D;
    for (size_t c = 0; c < wide; c += P) op.product(rows, hd, q, 3 * H, kh + c * D, s.data() + c, wide, true);
    for (int r = 0; r < rows; ++r) {
      float *row = s.data() + static_cast<size_t>(r) * wide;
      std::fill(row + S, row + wide, -INFINITY);
      op.softmax(row, static_cast<int>(wide), scale);
    }
    for (size_t d = 0; d < D; d += P) {
      for (int k0 = 0; k0 < seq; k0 += kInner)
        op.product(rows, std::min(kInner, seq - k0), s.data() + k0, wide, vh + (d * S + static_cast<size_t>(k0) * P), t.buf[0], P, k0 == 0);
      for (int r = 0; r < rows; ++r) std::memcpy(o + static_cast<size_t>(b0 + r) * H + static_cast<size_t>(h) * D + d, t.buf[r], std::min(P, D - d) * sizeof(float));
    }
  }
}

}  // namespace xenithium::kernels
