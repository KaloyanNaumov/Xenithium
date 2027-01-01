// Xenithium · the vision tower's arithmetic on the host CPU, for a tower that takes no VRAM (arch/common/vision_host.hpp).
//
// The ops of kernels/encoder/vit.hpp in fp32: the same formulas with no rounding to bf16 between them, so a row differs
// from a card's by the card's rounding. Weights stay bf16 as stored, packed for the product (half of fp32's RAM and reads).
//
// Every op is one fixed sequence of IEEE operations per element, the same in the scalar, AVX2 and AVX-512 code and
// whatever range of rows or columns a call takes: bits depend neither on the CPU nor on how the work is split over
// threads (tests/test_vit_host.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "xenithium/util/uninit_vector.hpp"

namespace xenithium::kernels {

enum class VitHostIsa : uint8_t { scalar, avx2, avx512 };  // scalar: the tests' reference, far too slow to serve
[[nodiscard]] VitHostIsa vit_host_isa();  // the widest this CPU has; avx2 needs FMA beside it
[[nodiscard]] const char *vit_host_isa_name(VitHostIsa isa);

inline constexpr int kVitHostPanel = 16;  // output columns of a weight panel

enum class VitHostAct : uint8_t { none, gelu_tanh, gelu_erf };

// A linear layer: w [n][k] bf16 in panels of kVitHostPanel output columns, [panel][k][column] (the last one padded with
// zeros), b [n] fp32 (padded likewise).
struct VitHostLinear {
  int n = 0, k = 0;
  util::UninitVector<uint16_t> w;
  std::vector<float> b;
  VitHostLinear() = default;
  VitHostLinear(int n, int k, std::span<const uint16_t> w, std::span<const uint16_t> b);  // bf16 [n][k], [n]
  [[nodiscard]] int panels() const { return (n + kVitHostPanel - 1) / kVitHostPanel; }
  [[nodiscard]] static size_t bytes(int n, int k);
};

// out [m][n] = act(a [m][k] . w^T + b) [+ res [m][n]], for rows [r0, r1) and the columns of panels [p0, p1). a, res and out
// are contiguous rows; out is neither a nor res.
void vit_host_linear(VitHostIsa isa, const VitHostLinear &l, VitHostAct act, const float *a, const float *res, float *out, int r0, int r1, int p0, int p1);

// y = (x - mean) / sqrt(variance + eps) * gamma + beta per row of n, rows [r0, r1)
void vit_host_layer_norm(VitHostIsa isa, int n, const float *x, const float *gamma, const float *beta, float eps, float *y, int r0, int r1);

// Attention of one image of `seq` rows, q / k / v in rows [seq][3][heads][hd] (rotated). Two passes: pack (heads
// [h0, h1)), then attend: o [seq][heads][hd] = softmax(q . k^T / sqrt(hd)) . v of head h, query rows [r0, r1).
struct VitHostAttention {
  int seq = 0, heads = 0, hd = 0;
  util::UninitVector<float> k, v;  // per head: k by panels of 16 rows [panel][hd][16], v by panels of 16 dims [panel][seq][16]
  void resize(int seq, int heads, int hd);
  void pack(const float *qkv, int h0, int h1);
  void attend(VitHostIsa isa, const float *qkv, float *o, int h, int r0, int r1) const;

 private:
  [[nodiscard]] size_t k_floats() const;
  [[nodiscard]] size_t v_floats() const;
};

}  // namespace xenithium::kernels
