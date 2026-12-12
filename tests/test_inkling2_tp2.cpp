// Inkling 2 Mini TP2 shards, host only: what each rank loads and computes, against the single-card result.
//   attention  heads [0, 12) / [12, 24) and KV heads [0, 4) / [4, 8): each rank's heads have the bits of the same heads
//              on one card. O columns [0, 1536) / [1536, 3072): rank 0's partial + rank 1's == the full projection.
//   experts    intermediate channels [0, 576) / [576, 1152) of NVFP4 and Q8_0 experts: the shard packs (row and DPAS)
//              of the full blob == the packs of a half-width blob, the SiTU outputs keep their bits, and the two
//              partial sums add to the full sum.
//   LM head    rows [0, 100029) / [100029, 200058): each rank's logits have the bits of the full head's, and the larger
//              of the two ranks' pick keys is the full argmax (ties to the lower id).
// The all-reduce sum p0 + p1 is the same on both ranks and on every run: checked bit for bit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "xenithium/kernels/moe/inkling2_ref.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

using namespace xenithium::kernels;

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("[FAIL] %s\n", what);
    ++failures;
  }
}

constexpr int kE = 2304, kHq = 24, kHkv = 8, kD = 128, kR = 16, kRel = 1024, kF = 1152, kVocab = 200058;
constexpr int kRanks = 2;

std::mt19937 rng(20261212);

std::vector<float> normal(size_t n, float sd) {
  std::normal_distribution<float> dist(0.f, sd);
  std::vector<float> v(n);
  for (float &x : v) x = dist(rng);
  return v;
}

std::vector<uint8_t> q8_rows(int rows, int cols, float sd) {
  std::vector<uint8_t> out(static_cast<size_t>(rows) * i2_q8_0_row_bytes(cols));
  for (int r = 0; r < rows; ++r) i2_q8_0_quantize_row(normal(static_cast<size_t>(cols), sd).data(), cols, out.data() + r * i2_q8_0_row_bytes(cols));
  return out;
}

std::vector<uint8_t> nvfp4_rows(int rows, int cols) {
  std::uniform_int_distribution<int> scale(0x28, 0x3C), code(0, 255);
  std::vector<uint8_t> out(static_cast<size_t>(rows) * i2_nvfp4_row_bytes(cols));
  for (size_t b = 0; b < out.size(); b += 36) {
    for (int s = 0; s < 4; ++s) out[b + s] = static_cast<uint8_t>(scale(rng));
    for (int j = 4; j < 36; ++j) out[b + j] = static_cast<uint8_t>(code(rng));
  }
  return out;
}

bool same_bits(const float *a, const float *b, size_t n) { return !std::memcmp(a, b, n * sizeof(float)); }

double rms(const std::vector<float> &v) {
  double s = 0;
  for (float x : v) s += static_cast<double>(x) * x;
  return std::sqrt(s / static_cast<double>(v.size()));
}

// |p0 + p1 - full| <= 1e-5 x RMS(full) everywhere, and p0 + p1 has the same bits in either order and on a second run.
void check_rank_sum(const std::vector<float> &full, const std::vector<float> &p0, const std::vector<float> &p1, const char *what) {
  std::vector<float> s01(full.size()), s10(full.size()), again(full.size());
  for (size_t i = 0; i < full.size(); ++i) s01[i] = p0[i] + p1[i];
  for (size_t i = 0; i < full.size(); ++i) s10[i] = p1[i] + p0[i];
  for (size_t i = 0; i < full.size(); ++i) again[i] = p0[i] + p1[i];
  const double tol = 1e-5 * rms(full);
  double worst = 0;
  for (size_t i = 0; i < full.size(); ++i) worst = std::fmax(worst, std::fabs(static_cast<double>(s01[i]) - full[i]));
  std::printf("%s: max |rank0 + rank1 - tp1| = %.3g (tolerance %.3g)\n", what, worst, tol);
  check(worst <= tol, what);
  check(same_bits(s01.data(), s10.data(), s01.size()) && same_bits(s01.data(), again.data(), s01.size()),
        "the rank sum has the same bits on both ranks and on every run");
}

// ---- attention ------------------------------------------------------------------------------------------------------
void test_attention(int window) {
  const int cap = 64, pos = 50, QD = kHq * kD;
  const std::vector<float> q = normal(static_cast<size_t>(QD), 0.1f), r = normal(static_cast<size_t>(kHq) * kR, 0.1f);
  const std::vector<float> sink = normal(kHq, 1.f), gate = normal(static_cast<size_t>(QD), 1.f), table = normal(static_cast<size_t>(kR) * kRel, 0.1f);
  std::vector<uint16_t> k(static_cast<size_t>(cap) * kHkv * kD), v(k.size());
  const std::vector<float> kf = normal(k.size(), 1.f), vf = normal(v.size(), 1.f);
  for (size_t i = 0; i < k.size(); ++i) k[i] = i2_to_fp16(kf[i]), v[i] = i2_to_fp16(vf[i]);

  I2AttnRow a;
  a.q = q.data(), a.r = r.data(), a.sink = sink.data(), a.gate = gate.data(), a.rel_table = table.data();
  a.k_cache = k.data(), a.v_cache = v.data(), a.cap = cap, a.pos = pos, a.window = window;
  a.Hq = kHq, a.Hkv = kHkv, a.D = kD, a.R = kR, a.rel = kRel;
  std::vector<float> full(static_cast<size_t>(QD));
  i2_attention_row(a, full.data());

  // O: native Q8_0 [E][QD]; rank r takes columns [r QD / 2, (r + 1) QD / 2) of every row
  const int half = QD / kRanks;
  const std::vector<uint8_t> wo = q8_rows(kE, QD, 0.05f);
  std::vector<uint8_t> wo_packed(i2_q8_packed_bytes(kE, QD));
  i2_q8_pack(wo.data(), kE, QD, wo_packed.data());
  std::vector<float> o_full(static_cast<size_t>(kE));
  i2_q8_gemv_ref(1, full.data(), QD, wo_packed.data(), 0, kE, QD, o_full.data(), kE, 0);

  const int hq = kHq / kRanks, hkv = kHkv / kRanks;
  std::vector<float> o_part[kRanks];
  for (int rank = 0; rank < kRanks; ++rank) {
    std::vector<uint16_t> ks(static_cast<size_t>(cap) * hkv * kD), vs(ks.size());
    for (int c = 0; c < cap; ++c) {
      const size_t from = (static_cast<size_t>(c) * kHkv + rank * hkv) * kD, to = static_cast<size_t>(c) * hkv * kD;
      std::memcpy(ks.data() + to, k.data() + from, static_cast<size_t>(hkv) * kD * 2);
      std::memcpy(vs.data() + to, v.data() + from, static_cast<size_t>(hkv) * kD * 2);
    }
    I2AttnRow s = a;
    s.q = q.data() + static_cast<size_t>(rank) * hq * kD, s.r = r.data() + static_cast<size_t>(rank) * hq * kR;
    s.sink = sink.data() + rank * hq, s.gate = gate.data() + static_cast<size_t>(rank) * hq * kD;
    s.k_cache = ks.data(), s.v_cache = vs.data(), s.Hq = hq, s.Hkv = hkv;
    std::vector<float> out(static_cast<size_t>(hq) * kD);
    i2_attention_row(s, out.data());
    check(same_bits(out.data(), full.data() + static_cast<size_t>(rank) * hq * kD, out.size()),
          "attention: a rank's 12 query heads over its 4 KV heads have the bits of those heads on one card");

    std::vector<uint8_t> shard(i2_q8_packed_bytes(kE, half));
    for (int row = 0; row < kE; ++row)
      i2_q8_pack_row(wo.data() + row * i2_q8_0_row_bytes(QD), rank * half, (rank + 1) * half, shard.data() + row * i2_q8_packed_row_bytes(half));
    o_part[rank].resize(static_cast<size_t>(kE));
    i2_q8_gemv_ref(1, full.data() + rank * half, half, shard.data(), 0, kE, half, o_part[rank].data(), kE, 0);

    // the DPAS tiles of the O columns: the column range of the full rows == the tiles of the rows' half alone
    const uint8_t *rows[16], *half_rows[16];
    std::vector<uint8_t> halves(16 * i2_q8_0_row_bytes(half));
    for (int j = 0; j < 16; ++j) {
      rows[j] = wo.data() + j * i2_q8_0_row_bytes(QD);
      std::memcpy(halves.data() + j * i2_q8_0_row_bytes(half), rows[j] + (rank * half / 32) * 34, i2_q8_0_row_bytes(half));
      half_rows[j] = halves.data() + j * i2_q8_0_row_bytes(half);
    }
    const size_t tile = static_cast<size_t>(half / 64) * i2_dpas_block_bytes(kI2PackQ8);
    std::vector<uint8_t> t_range(tile), t_half(tile);
    i2_pack_dpas_tile(kI2PackQ8, rows, rank * half, half, t_range.data());
    i2_pack_dpas_tile(kI2PackQ8, half_rows, 0, half, t_half.data());
    check(t_range == t_half, "O projection: the DPAS tile of a column range == the tile of those columns alone");
  }
  check_rank_sum(o_full, o_part[0], o_part[1], window ? "attention O projection (window)" : "attention O projection (global)");
}

// ---- experts --------------------------------------------------------------------------------------------------------
// The native blob of channels [f0, f1) of a native expert of kF channels.
std::vector<uint8_t> native_half(int type, const std::vector<uint8_t> &full, int f0, int f1) {
  const int blk = type == kI2PackNvfp4 ? 64 : 32;
  const size_t blk_bytes = type == kI2PackNvfp4 ? 36 : 34;
  const size_t rbE = i2_packed_row_bytes(type, kE), rbF = i2_packed_row_bytes(type, kF), rbH = i2_packed_row_bytes(type, f1 - f0);
  std::vector<uint8_t> out(i2_expert_native_bytes(type, f1 - f0, kE));
  uint8_t *o = out.data();
  for (int m = 0; m < 2; ++m) {  // gate rows, then up rows
    std::memcpy(o, full.data() + (static_cast<size_t>(m) * kF + f0) * rbE, (f1 - f0) * rbE);
    o += (f1 - f0) * rbE;
  }
  const uint8_t *down = full.data() + 2 * static_cast<size_t>(kF) * rbE;
  for (int e = 0; e < kE; ++e, o += rbH) std::memcpy(o, down + e * rbF + (f0 / blk) * blk_bytes, rbH);
  if (type == kI2PackNvfp4) std::memcpy(o, down + kE * rbF, 16);
  return out;
}

void test_experts(int type) {
  const char *name = type == kI2PackNvfp4 ? "NVFP4" : "Q8_0";
  const int experts = 2, topk = 2, T = 2, fh = kF / kRanks;
  std::vector<uint8_t> native[experts];
  for (std::vector<uint8_t> &blob : native) {
    if (type == kI2PackNvfp4) {
      const std::vector<uint8_t> gu = nvfp4_rows(2 * kF, kE), down = nvfp4_rows(kE, kF);
      const float tail[4] = {0.02f, 0.05f, 0.01f, 0.f};
      blob = gu;
      blob.insert(blob.end(), down.begin(), down.end());
      blob.insert(blob.end(), reinterpret_cast<const uint8_t *>(tail), reinterpret_cast<const uint8_t *>(tail) + 16);
    } else {
      const std::vector<uint8_t> gu = q8_rows(2 * kF, kE, 0.05f), down = q8_rows(kE, kF, 0.05f);
      blob = gu;
      blob.insert(blob.end(), down.begin(), down.end());
    }
    check(blob.size() == i2_expert_native_bytes(type, kF, kE), "synthetic native expert size");
  }
  const std::vector<float> x = normal(static_cast<size_t>(T) * kE, 1.f);
  const int32_t ids[T * topk] = {0, 1, 1, 0};
  const float w[T * topk] = {0.75f, 1.25f, 1.5f, 0.5f};

  const size_t stride_full = i2_expert_packed_bytes(type, kF, kE), stride_half = i2_expert_packed_bytes(type, fh, kE);
  std::vector<uint8_t> layer(experts * stride_full);
  for (int e = 0; e < experts; ++e) i2_expert_pack(type, native[e].data(), kF, kE, layer.data() + e * stride_full);
  std::vector<float> full(static_cast<size_t>(T) * kE), h_full(i2_experts_scratch_floats(T, topk, kF));
  i2_experts_ref(T, x.data(), ids, w, layer.data(), stride_full, type, kE, kF, topk, full.data(), h_full.data());

  std::vector<float> part[kRanks];
  bool row_packs = true, dpas_packs = true, h_bits = true;
  for (int rank = 0; rank < kRanks; ++rank) {
    const int f0 = rank * fh, f1 = f0 + fh;
    std::vector<uint8_t> shard(experts * stride_half, 0), alone(stride_half, 0), d_range(stride_half, 0), d_alone(stride_half, 0);
    for (int e = 0; e < experts; ++e) {
      const std::vector<uint8_t> half = native_half(type, native[e], f0, f1);
      i2_expert_pack(type, native[e].data(), kF, kE, shard.data() + e * stride_half, f0, f1);
      i2_expert_pack(type, half.data(), fh, kE, alone.data());
      row_packs &= !std::memcmp(shard.data() + e * stride_half, alone.data(), stride_half);
      i2_expert_dpas_pack(type, native[e].data(), kF, kE, d_range.data(), f0, f1);
      i2_expert_dpas_pack(type, half.data(), fh, kE, d_alone.data(), 0, fh);
      dpas_packs &= d_range == d_alone;
    }
    part[rank].resize(full.size());
    std::vector<float> h(i2_experts_scratch_floats(T, topk, fh));
    i2_experts_ref(T, x.data(), ids, w, shard.data(), stride_half, type, kE, fh, topk, part[rank].data(), h.data());
    for (int p = 0; p < T * topk; ++p)
      h_bits &= same_bits(h.data() + static_cast<size_t>(p) * fh, h_full.data() + static_cast<size_t>(p) * kF + f0, fh);
  }
  std::printf("%s experts: F %d -> %d + %d\n", name, kF, fh, fh);
  check(row_packs, "experts: the row pack of a channel range == the row pack of the half-width expert");
  check(dpas_packs, "experts: the DPAS pack of a channel range == the DPAS pack of the half-width expert");
  check(h_bits, "experts: each rank's SiTU outputs have the bits of those channels on one card");
  check_rank_sum(full, part[0], part[1], type == kI2PackNvfp4 ? "NVFP4 experts" : "Q8_0 experts");
}

// ---- LM head --------------------------------------------------------------------------------------------------------
int32_t merged_pick(const float *lg0, const float *lg1, int n) {
  uint64_t best = 0;
  const float *lg[kRanks] = {lg0, lg1};
  for (int rank = 0; rank < kRanks; ++rank) {
    int32_t id = 0;
    i2_head_argmax_ref(1, lg[rank], n, n, &id);
    best = std::max(best, i2_head_pick_key(lg[rank][id], static_cast<uint32_t>(rank * n + id)));
  }
  return static_cast<int32_t>(~static_cast<uint32_t>(best));
}

void test_head() {
  const int E = 256, n = kVocab / kRanks;  // E 256 keeps the full head at 54 MB; the row split does not depend on E
  const std::vector<uint8_t> native = q8_rows(kVocab, E, 0.05f);
  std::vector<uint8_t> packed(i2_q8_packed_bytes(kVocab, E));
  i2_q8_pack(native.data(), kVocab, E, packed.data());
  const std::vector<float> x = normal(static_cast<size_t>(E), 1.f);
  std::vector<float> full(static_cast<size_t>(kVocab)), lg[kRanks];
  i2_head_ref(1, x.data(), packed.data(), 0, kVocab, E, full.data(), kVocab, 0);
  for (int rank = 0; rank < kRanks; ++rank) {
    lg[rank].resize(static_cast<size_t>(n));
    i2_head_ref(1, x.data(), packed.data(), rank * n, n, E, lg[rank].data(), n, 0);
    check(same_bits(lg[rank].data(), full.data() + static_cast<size_t>(rank) * n, static_cast<size_t>(n)),
          "LM head: a rank's 100,029 logits have the bits of those rows on one card");
  }
  int32_t want = 0;
  i2_head_argmax_ref(1, full.data(), kVocab, kVocab, &want);
  check(merged_pick(lg[0].data(), lg[1].data(), n) == want, "LM head: the larger rank pick key == the single-card argmax");

  std::vector<float> a(static_cast<size_t>(n), 0.f), b(static_cast<size_t>(n), 0.f);
  a[7] = 3.f, b[3] = 3.f;
  check(merged_pick(a.data(), b.data(), n) == 7, "LM head: a tie across the ranks goes to rank 0's lower id");
  b[3] = 3.5f;
  check(merged_pick(a.data(), b.data(), n) == n + 3, "LM head: rank 1's larger logit wins with its global id");
}

}  // namespace

int main() {
  test_attention(0);
  test_attention(32);
  test_experts(kI2PackNvfp4);
  test_experts(kI2PackQ8);
  test_head();
  if (failures) {
    std::printf("inkling2-tp2: %d failures\n", failures);
    return 1;
  }
  std::printf("inkling2-tp2: all checks pass\n");
  return 0;
}
