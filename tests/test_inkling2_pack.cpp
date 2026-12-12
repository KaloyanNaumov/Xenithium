// Inkling 2 pack layouts (tile/inkling2.hpp): a packed row decodes to the values of an independent decode of the source
// bytes for hand-indexed NVFP4 and Q8_0 blocks, the F / 2 channel split packs the same values, and the host twins of
// the device kernels (experts, router, head) equal the plain dense formulas on a tiny layer.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "xenithium/kernels/tile/inkling2.hpp"

using namespace xenithium::kernels;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
  if (!ok) ++g_fail, std::printf("[FAIL] %s\n", what);
}
bool close(float a, float b, float rel = 2e-5f) { return std::fabs(a - b) <= rel * std::fmax(1.f, std::fmax(std::fabs(a), std::fabs(b))); }

uint32_t g_seed = 12345;
uint32_t rnd() { return g_seed = g_seed * 1664525u + 1013904223u, g_seed >> 8; }
float frand() { return static_cast<float>(rnd() % 2001) / 1000.f - 1.f; }

// ---- the source formats, decoded as the blueprint states them (not through the header's tables) ----
const float kE2M1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
// the UE4M3 value: (1 + m / 8) 2^(e - 7), subnormal m / 8 x 2^-6; 0x7F and 0 decode as 0 (ggml), bit 7 ignored
float ue4m3(uint8_t x) {
  const int v = x & 0x7F, e = v >> 3, m = v & 7;
  if (v == 0 || v == 0x7F) return 0.f;
  return e == 0 ? std::ldexp(static_cast<float>(m) / 8.f, -6) : std::ldexp(1.f + static_cast<float>(m) / 8.f, e - 7);
}
// value c of a source NVFP4 row (36-byte blocks): sub-block s = (c % 64) / 16, j = c % 16; byte 4 + 8 s + (j % 8),
// low nibble for j < 8
float nvfp4_native(const uint8_t *row, int c) {
  const uint8_t *blk = row + (c / 64) * 36;
  const int s = (c % 64) / 16, j = c % 16;
  const uint8_t byte = blk[4 + 8 * s + (j % 8)], code = j < 8 ? byte & 15 : byte >> 4;
  const float mag = kE2M1[code & 7];
  return (code & 8 ? -mag : mag) * ue4m3(blk[s]);
}
float half_native(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(1.f + static_cast<float>(m) / 1024.f, e - 15);
  return h & 0x8000 ? -v : v;
}
float q8_native(const uint8_t *row, int c) {
  const uint8_t *blk = row + (c / 32) * 34;
  uint16_t h;
  std::memcpy(&h, blk, 2);
  return half_native(h) * static_cast<float>(static_cast<int8_t>(blk[2 + c % 32]));
}
void set_nvfp4(uint8_t *row, int c, uint8_t code) {
  uint8_t &byte = row[(c / 64) * 36 + 4 + 8 * ((c % 64) / 16) + (c % 16) % 8];
  byte = c % 16 < 8 ? static_cast<uint8_t>((byte & 0xF0) | code) : static_cast<uint8_t>((byte & 0x0F) | (code << 4));
}

void test_scales() {
  for (uint16_t byte = 0; byte < 256; ++byte) {
    check(half_native(i2_fp4_half_bits(byte)) == kI2Fp4[byte & 15] &&
          half_native(i2_fp4_half_bits(static_cast<uint16_t>(byte >> 4))) == kI2Fp4[byte >> 4],
          "DPAS low and high half operands match the signed NVFP4 codebook");
  }
  bool ok = true;
  for (int x = 0; x < 256; ++x) ok = ok && i2_e4m3_scale(static_cast<uint8_t>(x)) * 2.f == ue4m3(static_cast<uint8_t>(x));
  check(ok, "UE4M3: the decoder's scale is half the UE4M3 value for every byte");
  check(i2_e4m3_scale(0x7F) == 0.f && i2_e4m3_scale(0) == 0.f && i2_e4m3_scale(0x80 | 0x38) == i2_e4m3_scale(0x38), "UE4M3: 0, 0x7F and bit 7");
  ok = true;
  for (int h = 0; h < 0x7C00; ++h) ok = ok && i2_half_to_float(static_cast<uint16_t>(h)) == half_native(static_cast<uint16_t>(h));
  check(ok && i2_half_to_float(0x8000 | 0x3C00) == -1.f, "FP16: every finite value");
}

void test_nvfp4_hand() {
  const int cols = 128, rows = 2;  // two blocks a row
  std::vector<uint8_t> src(rows * i2_nvfp4_packed_row_bytes(cols), 0), packed(i2_nvfp4_packed_bytes(rows, cols));
  uint8_t *r1 = src.data() + i2_nvfp4_packed_row_bytes(cols);
  // row 1, block 0: four different scales (one zero); block 1: scale 0x38 (UE4M3 1.0) everywhere
  r1[0] = 0x38, r1[1] = 0x41, r1[2] = 0x00, r1[3] = 0x05;
  r1[36] = r1[37] = r1[38] = r1[39] = 0x38;
  set_nvfp4(r1, 0, 7);        // sub-block 0, low nibble of byte 0: +6
  set_nvfp4(r1, 8, 9);        // sub-block 0, high nibble of byte 0: -0.5
  set_nvfp4(r1, 15, 15);      // sub-block 0, high nibble of byte 7: -6
  set_nvfp4(r1, 16 + 3, 5);   // sub-block 1: +3 x scale 0x41
  set_nvfp4(r1, 32 + 9, 4);   // sub-block 2: the zero scale
  set_nvfp4(r1, 48 + 7, 1);   // sub-block 3: +0.5 x the subnormal scale
  set_nvfp4(r1, 63, 12);      // the last value of block 0: -2
  set_nvfp4(r1, 64, 2);       // the first value of block 1: +1
  set_nvfp4(r1, 127, 14);     // the last value of the row: -4
  i2_nvfp4_pack(src.data(), rows, cols, packed.data());
  std::vector<float> out(cols);
  i2_nvfp4_unpack_row(packed.data(), rows, cols, 1, out.data());
  check(out[0] == 6.f && out[8] == -.5f && out[15] == -6.f, "NVFP4: nibble halves and the sign in sub-block 0");
  check(out[19] == 3.f * ue4m3(0x41) && out[41] == 0.f && out[55] == .5f * ue4m3(0x05) && out[63] == -2.f * ue4m3(0x05), "NVFP4: each of the four scales");
  check(out[64] == 1.f && out[127] == -4.f, "NVFP4: block 1 and the row's last value");
  bool ok = true;
  for (int c = 0; c < cols; ++c) ok = ok && out[c] == nvfp4_native(r1, c);
  i2_nvfp4_unpack_row(packed.data(), rows, cols, 0, out.data());
  for (int c = 0; c < cols; ++c) ok = ok && out[c] == 0.f;
  check(ok, "NVFP4: every value of both rows equals the source decode");
}

void test_random_rows() {
  const int cols = 192, rows = 5;
  std::vector<uint8_t> src(rows * i2_nvfp4_packed_row_bytes(cols)), packed(src.size());
  for (auto &b : src) b = static_cast<uint8_t>(rnd());
  i2_nvfp4_pack(src.data(), rows, cols, packed.data());
  std::vector<float> out(cols), x(cols);
  for (auto &v : x) v = frand();
  bool ok = true, dot = true;
  for (int r = 0; r < rows; ++r) {
    const uint8_t *row = src.data() + r * i2_nvfp4_packed_row_bytes(cols);
    i2_nvfp4_unpack_row(packed.data(), rows, cols, r, out.data());
    double ref = 0;
    for (int c = 0; c < cols; ++c) ok = ok && out[c] == nvfp4_native(row, c), ref += static_cast<double>(nvfp4_native(row, c)) * x[c];
    dot = dot && close(i2_row_dot_ref(kI2PackNvfp4, packed.data() + r * i2_nvfp4_packed_row_bytes(cols), cols, x.data()), static_cast<float>(ref), 1e-4f);
  }
  check(ok, "NVFP4: random rows equal the source decode");
  check(dot, "NVFP4: the row dot twin equals the dense dot");

  std::vector<uint8_t> qs(rows * i2_q8_packed_row_bytes(cols)), qp(qs.size());
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < cols / 32; ++b) {
      uint8_t *blk = qs.data() + r * i2_q8_packed_row_bytes(cols) + b * 34;
      const uint16_t h = static_cast<uint16_t>(0x2000 + rnd() % 0x1800);  // a positive finite FP16 scale
      std::memcpy(blk, &h, 2);
      for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(rnd());
    }
  // hand-indexed: row 2, block 1 has scale 0 (codes kept), block 0 has -128 and 127 at its ends
  uint8_t *q2 = qs.data() + 2 * i2_q8_packed_row_bytes(cols);
  q2[34] = q2[35] = 0, q2[2] = 0x80, q2[2 + 31] = 0x7F;
  i2_q8_pack(qs.data(), rows, cols, qp.data());
  ok = dot = true;
  for (int r = 0; r < rows; ++r) {
    const uint8_t *row = qs.data() + r * i2_q8_packed_row_bytes(cols);
    i2_q8_unpack_row(qp.data(), rows, cols, r, out.data());
    double ref = 0;
    for (int c = 0; c < cols; ++c) ok = ok && out[c] == q8_native(row, c), ref += static_cast<double>(q8_native(row, c)) * x[c];
    dot = dot && close(i2_row_dot_ref(kI2PackQ8, qp.data() + r * i2_q8_packed_row_bytes(cols), cols, x.data()), static_cast<float>(ref), 1e-4f);
  }
  check(ok, "Q8_0: random rows equal the source decode");
  i2_q8_unpack_row(qp.data(), rows, cols, 2, out.data());
  check(out[0] == -128.f * q8_native(q2, 0) / -128.f && out[32] == 0.f && out[63] == 0.f && out[31] == q8_native(q2, 31), "Q8_0: the code range and a zero scale");
  check(dot, "Q8_0: the row dot twin equals the dense dot");
}

// One weight as an XMX instruction sees it: B VNNI pair, then the lane's group scale.
float xmx_weight(int type, const uint8_t *tile, int lane, int c) {
  const uint8_t *b = tile + (c / 64) * i2_dpas_block_bytes(type);
  const int k = c % 64, pair = (k / 2) * 16 + lane;
  if (type == kI2PackNvfp4) {
    const uint8_t byte = b[64 + pair];
    const int code = (k & 1) ? byte >> 4 : byte & 15;
    return (code & 8 ? -1.f : 1.f) * kE2M1[code & 7] * ue4m3(b[(k / 16) * 16 + lane]);
  }
  uint16_t h;
  std::memcpy(&h, b + 2 * ((k / 32) * 16 + lane), 2);
  return half_native(h) * static_cast<int8_t>(b[64 + 2 * pair + (k & 1)]);
}

// A tiny layer: E = 128, F = 128 (two NVFP4 blocks, four Q8_0 blocks), 4 experts, top-2. The dense reference decodes the
// source blobs with the test's own decoders.
void test_experts(int type) {
  const int E = 128, F = 128, experts = 4, topk = 2, T = 3;
  const size_t nb = i2_expert_native_bytes(type, F, E), stride = i2_expert_packed_bytes(type, F, E);
  const size_t rbE = i2_packed_row_bytes(type, E), rbF = i2_packed_row_bytes(type, F);
  check(type == kI2PackNvfp4 ? i2_expert_native_bytes(type, 1152, 2304) == 4478992 : i2_expert_native_bytes(type, 1152, 2304) == 8460288,
        "experts: the source blob size of the real shape");
  check(i2_expert_packed_bytes(type, 1152, 2304) % 64 == 0 && i2_expert_packed_bytes(type, 576, 2304) % 64 == 0, "experts: the packed stride is a multiple of 64");
  std::vector<uint8_t> src(experts * nb), layer(experts * stride), half(experts * i2_expert_packed_bytes(type, F / 2, E));
  for (int e = 0; e < experts; ++e) {
    uint8_t *blob = src.data() + e * nb;
    if (type == kI2PackNvfp4) {
      for (size_t i = 0; i < nb - 16; ++i) blob[i] = static_cast<uint8_t>(rnd());
      for (size_t r = 0; r < static_cast<size_t>(2 * F); ++r)  // scales near 1/8 .. 1/2: keep g and u in SiTU's curved range
        for (int b = 0; b < E / 64; ++b)
          for (int s = 0; s < 4; ++s) blob[r * rbE + b * 36 + s] = static_cast<uint8_t>(0x20 + rnd() % 16);
      const float tail[4] = {0.5f + 0.01f * static_cast<float>(e), 0.25f, 0.05f, 0.f};
      std::memcpy(blob + nb - 16, tail, 16);
    } else {
      for (size_t i = 0; i < nb; i += 34) {
        const uint16_t h = static_cast<uint16_t>(0x1C00 + rnd() % 0x400);  // 2^-8 .. 2^-7
        std::memcpy(blob + i, &h, 2);
        for (int j = 0; j < 32; ++j) blob[i + 2 + j] = static_cast<uint8_t>(rnd());
      }
    }
    i2_expert_pack(type, blob, F, E, layer.data() + e * stride);
  }
  auto weight = [&](int e, int m, int r, int c) {  // matrix m (0 gate, 1 up, 2 down) with its FP32 scale
    const uint8_t *blob = src.data() + e * nb;
    const uint8_t *row = m < 2 ? blob + (static_cast<size_t>(m) * F + r) * rbE : blob + 2 * F * rbE + r * rbF;
    float s = 1.f;
    if (type == kI2PackNvfp4) std::memcpy(&s, blob + nb - 16 + 4 * m, 4);
    return static_cast<double>(type == kI2PackNvfp4 ? nvfp4_native(row, c) : q8_native(row, c)) * s;
  };
  // A whole expert and both TP shards: check every DPAS output lane and K pair against the native format.
  for (int slice = 0; slice < 3; ++slice) {
    const int f0 = slice == 2 ? F / 2 : 0, count = slice == 0 ? F : F / 2;
    std::vector<uint8_t> tiled(i2_expert_packed_bytes(type, count, E));
    i2_expert_dpas_pack(type, src.data(), F, E, tiled.data(), f0, f0 + count);
    float scales[3];
    std::memcpy(scales, tiled.data(), sizeof(scales));
    bool exact = true;
    for (int m = 0; m < 3; ++m) {
      const int rows = m == 2 ? E : count, cols = m == 2 ? count : E;
      const size_t base = m == 2 ? i2_expert_down_off(type, count, E) : i2_expert_gate_off();
      for (int r = 0; r < rows; ++r) {
        const int pos = m == 2 ? r / 16 : r / 8, lane = m == 2 ? r % 16 : 8 * m + r % 8;
        const uint8_t *tile = tiled.data() + base + pos * 16 * i2_packed_row_bytes(type, cols);
        for (int c = 0; c < cols; ++c) {
          const double native = weight(0, m, m == 2 ? r : r + f0, m == 2 ? c + f0 : c);
          exact = exact && static_cast<double>(xmx_weight(type, tile, lane, c)) * scales[m] == native;
        }
      }
    }
    check(exact, "expert XMX tile: gate, up, down and shard columns equal native weights");
  }
  std::vector<float> x(T * E), sum(T * E), scratch(i2_experts_scratch_floats(T, topk, F));
  for (auto &v : x) v = frand();
  const int32_t ids[T * topk] = {2, 0, 1, 3, 3, 2};
  const float w[T * topk] = {1.25f, 0.75f, 0.5f, 1.5f, 1.f, 1.f};
  i2_experts_ref(T, x.data(), ids, w, layer.data(), stride, type, E, F, topk, sum.data(), scratch.data());
  bool ok = true, curved = false;
  std::vector<double> dense(T * E, 0.0);
  for (int t = 0; t < T; ++t)
    for (int k = 0; k < topk; ++k) {
      const int e = ids[t * topk + k];
      std::vector<double> h(F);
      for (int r = 0; r < F; ++r) {
        double g = 0, u = 0;
        for (int c = 0; c < E; ++c) g += weight(e, 0, r, c) * x[t * E + c], u += weight(e, 1, r, c) * x[t * E + c];
        h[r] = 4.0 * std::tanh(g / 4.0) / (1.0 + std::exp(-g)) * 25.0 * std::tanh(u / 25.0);
        curved = curved || std::fabs(g) > 2.0;
      }
      for (int o = 0; o < E; ++o) {
        double d = 0;
        for (int r = 0; r < F; ++r) d += weight(e, 2, o, r) * h[r];
        dense[t * E + o] += w[t * topk + k] * d;
      }
    }
  double scale = 0;
  for (double v : dense) scale = std::fmax(scale, std::fabs(v));
  for (int i = 0; i < T * E; ++i) ok = ok && std::fabs(sum[i] - dense[i]) <= 1e-4 * scale;
  check(ok && scale > 0, type == kI2PackNvfp4 ? "experts NVFP4: the twin equals the dense formula" : "experts Q8_0: the twin equals the dense formula");
  check(curved, "experts: the test reaches SiTU's curved range");

  // the F / 2 split: the two half experts' partial sums add to the whole (the same h, the down columns split)
  const size_t hstride = i2_expert_packed_bytes(type, F / 2, E);
  std::vector<float> part(T * E), total(T * E, 0.f), hs(i2_experts_scratch_floats(T, topk, F / 2));
  for (int shard = 0; shard < 2; ++shard) {
    for (int e = 0; e < experts; ++e) i2_expert_pack(type, src.data() + e * nb, F, E, half.data() + e * hstride, shard * F / 2, (shard + 1) * F / 2);
    i2_experts_ref(T, x.data(), ids, w, half.data(), hstride, type, E, F / 2, topk, part.data(), hs.data());
    bool same_h = true;
    for (int p = 0; p < T * topk; ++p)
      for (int r = 0; r < F / 2; ++r) same_h = same_h && hs[p * (F / 2) + r] == scratch[p * F + shard * F / 2 + r];
    check(same_h, "experts: a half shard has the whole expert's h on its channels");
    for (int i = 0; i < T * E; ++i) total[i] += part[i];
  }
  ok = true;
  for (int i = 0; i < T * E; ++i) ok = ok && std::fabs(total[i] - sum[i]) <= 1e-4 * scale;
  check(ok, "experts: the two F / 2 shards add to the whole sum");
}

void test_route_head() {
  const int E = 64, experts = 32, topk = 8, T = 2;
  std::vector<float> router(experts * E), bias(experts, 0.f), x(T * E), w(T * topk), scratch(i2_route_scratch_floats(T, experts, topk));
  std::vector<int32_t> ids(T * topk, -1);
  for (auto &v : router) v = frand() * 0.2f;
  for (auto &v : x) v = frand();
  for (int c = 0; c < E; ++c) router[5 * E + c] = router[3 * E + c];  // experts 3 and 5 tie: 3 ranks first
  bias[9] = 10.f;                                                     // the bias ranks 9 first; its weight uses the unbiased s
  i2_route_ref(T, x.data(), router.data(), bias.data(), experts, E, topk, ids.data(), w.data(), scratch.data());
  bool ok = true;
  for (int t = 0; t < T; ++t) {
    std::vector<double> s(experts);
    for (int e = 0; e < experts; ++e) {
      double l = 0;
      for (int c = 0; c < E; ++c) l += static_cast<double>(router[e * E + c]) * x[t * E + c];
      s[e] = 1.0 / (1.0 + std::exp(-l));
    }
    double sum = 0, wsum = 0;
    for (int k = 0; k < topk; ++k) sum += s[ids[t * topk + k]], wsum += w[t * topk + k];
    ok = ok && ids[t * topk] == 9 && std::fabs(wsum - topk) < 1e-4;
    for (int k = 0; k < topk; ++k) {
      const int e = ids[t * topk + k];
      ok = ok && std::fabs(w[t * topk + k] - topk * s[e] / sum) < 1e-4;
      if (k) {
        const int p = ids[t * topk + k - 1];
        const double bp = s[p] + bias[p], be = s[e] + bias[e];
        ok = ok && (bp > be - 1e-6);
      }
      if (e == 5) ok = ok && k > 0 && ids[t * topk + k - 1] == 3;
    }
  }
  check(ok, "router: the bias ranks, the unbiased weights sum to topk, a tie goes to the lower id");

  const int vocab = 70;  // not a multiple of 8 or 32
  std::vector<uint8_t> src(vocab * i2_q8_packed_row_bytes(E)), head(src.size());
  for (size_t i = 0; i < src.size(); i += 34) {
    const uint16_t h = static_cast<uint16_t>(0x3800 + rnd() % 1024);
    std::memcpy(src.data() + i, &h, 2);
    for (int j = 0; j < 32; ++j) src[i + 2 + j] = static_cast<uint8_t>(rnd());
  }
  i2_q8_pack(src.data(), vocab, E, head.data());
  std::vector<uint8_t> tiled(i2_head_tile_bytes(vocab, E));
  i2_head_pack(src.data(), vocab, E, tiled.data());
  bool same_bytes = true;
  for (int r = 0; r < (vocab + 7) / 8 * 8; ++r) {
    const int src_row = r < vocab ? r : vocab - 1;
    for (int b = 0; b < E / 32; ++b) {
      const uint8_t *native = src.data() + (src_row * (E / 32) + b) * 34;
      const uint8_t *block = tiled.data() + (r / 8 * (E / 32) + b) * 272;
      same_bytes &= std::memcmp(native, block + (r % 8) * 2, 2) == 0;
      same_bytes &= std::memcmp(native + 2, block + 16 + (r % 8) * 32, 32) == 0;
    }
  }
  check(same_bytes, "head tile: native scales and signed codes, including the partial vocabulary tile");
  std::vector<float> logits(T * vocab), y(T * vocab);
  i2_head_ref(T, x.data(), head.data(), 0, vocab, E, logits.data(), vocab, 0);
  i2_q8_gemv_ref(T, x.data(), E, head.data(), 0, vocab, E, y.data(), vocab, 0);
  ok = true;
  bool capped = false;
  for (int i = 0; i < T * vocab; ++i) {
    double ref = 0;
    for (int c = 0; c < E; ++c) ref += static_cast<double>(q8_native(src.data() + (i % vocab) * i2_q8_packed_row_bytes(E), c)) * x[(i / vocab) * E + c];
    ok = ok && close(y[i], static_cast<float>(ref), 1e-4f) && close(logits[i], static_cast<float>(30.0 * std::tanh(ref / 30.0)), 1e-4f) && std::fabs(logits[i]) <= 30.f;
    capped = capped || std::fabs(ref) > 30.0;
  }
  check(ok && capped, "head: Q8_0 rows and the 30 tanh(l / 30) softcap, past the cap");
  logits[vocab + 69] = logits[vocab + 11] = 31.f;  // row 1: the same maximum twice (above every capped logit)
  check(i2_head_pick_key(1.00002f, 42) > i2_head_pick_key(1.f, 17) &&
        i2_head_pick_key(-2.f, 9) > i2_head_pick_key(-3.f, 1) &&
        i2_head_pick_key(-0.f, 1) > i2_head_pick_key(+0.f, 2) &&
        i2_head_pick_key(3.f, 11) > i2_head_pick_key(3.f, 69), "tiled head: FP32 order and lowest ID on ties");
  int32_t pick[T];
  i2_head_argmax_ref(T, logits.data(), vocab, vocab, pick);
  check(pick[1] == 11, "head: the first maximum wins a tie");
}

}  // namespace

int main() {
  test_scales();
  test_nvfp4_hand();
  test_random_rows();
  test_experts(kI2PackNvfp4);
  test_experts(kI2PackQ8);
  test_route_head();
  if (g_fail) return std::printf("%d checks failed\n", g_fail), 1;
  std::printf("inkling2 pack: all checks passed\n");
  return 0;
}
