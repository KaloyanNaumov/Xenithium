// Host gate of the glm53 MTP drafter (block 45):
//   (a) the expert repack: Q2_K / Q3_K / Q4_K blocks -> the types of the three sidecar formats -> fp32 against the
//       source's fp32 values;
//   (b) mtp_ref_step and mtp_ref_rollback against a plain fp32 pass written here (full attention, dense experts);
//   (c) the pass on each format's packed experts against the plain pass on the same experts before the pack;
//   (d) the host side of a draft_segs graph: the key, the MLA bound buckets, the wire parities and the row map.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/kernels/linear_attention/kda_ref.hpp"

namespace g = xenithium::arch::glm53;
namespace k = xenithium::kernels;
namespace xm = xenithium::model;

namespace {

int g_fail = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) {                                                        \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);         \
      ++g_fail;                                                        \
    }                                                                  \
  } while (0)

std::mt19937_64 rng(20261209);

uint16_t half_bits(float f) {
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
int pick(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

// Blocks with the level layout that llama.cpp's quantisers give a zero-mean row: the affine types' offset sits near
// the middle of their levels.
void make_block(xm::GgmlType t, uint8_t *b) {
  for (int i = 0; i < xm::ggml_block_bytes(t); ++i) b[i] = static_cast<uint8_t>(rng());
  const uint16_t d = half_bits(uni(0.002f, 0.02f));
  if (t == xm::GgmlType::q2_k) {  // scales[16] (scale | min << 4), qs[64], d, dmin: w = d sc q - dmin m, q 0..3
    for (int j = 0; j < 16; ++j) {
      const int sc = pick(1, 10);
      b[j] = static_cast<uint8_t>(sc | std::clamp((3 * sc + 1) / 2 + pick(-1, 1), 0, 15) << 4);
    }
    std::memcpy(b + 80, &d, 2), std::memcpy(b + 82, &d, 2);
  } else if (t == xm::GgmlType::q3_k) {  // hmask[32], qs[64], scales[12], d: w = d (sc - 32) (q - 4), any bytes
    std::memcpy(b + 108, &d, 2);
  } else {  // q4_k: d, dmin, scales[12], qs[128]: w = d sc q - dmin m, q 0..15; dmin = 8 d and m near sc
    int sc[8], m[8];
    for (int j = 0; j < 8; ++j) sc[j] = pick(4, 59), m[j] = sc[j] + pick(-3, 3);
    for (int j = 0; j < 4; ++j) {
      b[4 + j] = static_cast<uint8_t>(sc[j] | (sc[j + 4] >> 4) << 6);
      b[8 + j] = static_cast<uint8_t>(m[j] | (m[j + 4] >> 4) << 6);
      b[12 + j] = static_cast<uint8_t>((sc[j + 4] & 15) | (m[j + 4] & 15) << 4);
    }
    const uint16_t dmin = half_bits(8.f * static_cast<float>(static_cast<_Float16>(uni(0.002f, 0.02f))));
    std::memcpy(b, &d, 2), std::memcpy(b + 2, &dmin, 2);
  }
}

g::MtpRepackStats repack(xm::GgmlType src, k::IqType dst, int rows, int n) {
  g::MtpRepackStats st;
  std::vector<uint8_t> in(xm::ggml_row_bytes(src, n)), out(static_cast<size_t>(n) / 256 * k::iq_block_bytes(dst));
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < n / 256; ++b) make_block(src, in.data() + static_cast<size_t>(b) * xm::ggml_block_bytes(src));
    g::mtp_repack_row(src, in.data(), n, dst, out.data(), &st);
    if (dst == k::IqType::q6_k && r == 0) {  // the blocks are GGUF Q6_K: the GGUF reader's decoder gives the same bits
      std::vector<float> a(static_cast<size_t>(n)), c(static_cast<size_t>(n));
      k::iq_dequant_row(dst, out.data(), a.data(), n);
      xm::gguf_dequant_row(xm::GgmlType::q6_k, out.data(), c.data(), n);
      CHECK(std::memcmp(a.data(), c.data(), a.size() * 4) == 0);
    }
  }
  std::printf("repack %s -> %s: %lld weights, rel rms %.5f, max abs %.3g of max |w| %.3g, not finite %lld\n", xm::ggml_type_name(src),
              g::mtp_type_name(dst), static_cast<long long>(st.n), st.rel_rms(), st.max_abs, st.max_val, static_cast<long long>(st.bad));
  CHECK(st.bad == 0 && st.n == static_cast<int64_t>(rows) * n && std::isfinite(st.err2));
  return st;
}

void test_repack() {
  using T = xm::GgmlType;
  const int rows = 48, n = 4096;
  // down: Q6_K. A Q3_K source is on Q6_K's grid: bit-exact. Q2_K / Q4_K: 64 levels per 16 weights against 4 / 16.
  const auto q3 = repack(T::q3_k, k::IqType::q6_k, rows, n);
  CHECK(q3.max_abs == 0 && q3.err2 == 0);
  auto bounded = [&](T src, k::IqType dst, double rms, double max_frac) {
    const auto st = repack(src, dst, rows, n);
    CHECK(st.rel_rms() < rms && st.max_abs < max_frac * st.max_val);
  };
  bounded(T::q4_k, k::IqType::q6_k, 0.02, 0.03);
  bounded(T::q2_k, k::IqType::q6_k, 0.012, 0.03);
  // gate / up: IQ4_XS (16 levels of a fixed table per 32 weights): lossy, bounded
  bounded(T::q2_k, k::IqType::iq4_xs, 0.07, 0.12);
  bounded(T::q3_k, k::IqType::iq4_xs, 0.09, 0.12);
  // format iq3: gate / up IQ3_S, down IQ4_XS. Format iq2: gate / up IQ2_XXS, down IQ3_XXS
  // (measured 2026-12-09: 0.127, 0.135, 0.059, 0.349, 0.348, 0.184, 0.159; a lost sign bit of the 7-bit codes gives
  // 0.5 or more). The 7-bit sign codes flip one weight of 8 in half of the groups: their largest error is near max |w|.
  bounded(T::q2_k, k::IqType::iq3_s, 0.16, 0.4);
  bounded(T::q3_k, k::IqType::iq3_s, 0.16, 0.4);
  bounded(T::q4_k, k::IqType::iq4_xs, 0.08, 0.12);
  bounded(T::q2_k, k::IqType::iq2_xxs, 0.42, 1.2);
  bounded(T::q3_k, k::IqType::iq2_xxs, 0.42, 1.2);
  bounded(T::q3_k, k::IqType::iq3_xxs, 0.22, 0.75);
  bounded(T::q4_k, k::IqType::iq3_xxs, 0.22, 0.75);
  // zero, tiny and large blocks stay finite
  std::vector<float> v(256, 0.f), back(256);
  uint8_t blk[210];
  for (const auto t : {k::IqType::q6_k, k::IqType::iq4_xs, k::IqType::iq3_s, k::IqType::iq3_xxs, k::IqType::iq2_xxs}) {
    for (const float amp : {0.f, 1e-7f, 3e3f}) {
      for (int i = 0; i < 256; ++i) v[static_cast<size_t>(i)] = amp * uni(-1.f, 1.f);
      g::mtp_encode_block(t, v.data(), blk);
      k::iq_dequant_row(t, blk, back.data(), 256);
      double err = 0;
      for (int i = 0; i < 256; ++i) {
        CHECK(std::isfinite(back[static_cast<size_t>(i)]));
        err = std::max<double>(err, std::fabs(back[static_cast<size_t>(i)] - v[static_cast<size_t>(i)]));
      }
      CHECK(err <= amp + 1e-7);  // never worse than zero weights (1e-7: the fp16 block scale's floor)
    }
  }
  // encode speed of one thread (the pack: 7.25e9 weights)
  std::normal_distribution<float> nd(0.f, 0.05f);
  std::vector<float> w(256 * 256);
  for (auto &x : w) x = nd(rng);
  for (const auto t : {k::IqType::iq4_xs, k::IqType::iq3_s, k::IqType::iq3_xxs, k::IqType::iq2_xxs}) {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t b = 0; b < w.size() / 256; ++b) g::mtp_encode_block(t, w.data() + b * 256, blk);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("encode %s: %.2f M weights/s on one thread\n", g::mtp_type_name(t), static_cast<double>(w.size()) / sec / 1e6);
  }
  bool threw = false;
  try {
    g::mtp_repack_row(T::q8_0, blk, 256, k::IqType::q6_k, blk);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

// ---- (b) the pass ------------------------------------------------------------------------------------------------------
constexpr int H = 256, HEADS = 4, QR = 64, E = 8, TOPK = 2, I = 256, S = 256, LAT = 512, QK = 256;

std::vector<float> randn(size_t n, float scale) {
  std::normal_distribution<float> nd(0.f, scale);
  std::vector<float> v(n);
  for (auto &x : v) x = nd(rng);
  return v;
}
std::vector<float> norm_w(size_t n) {
  std::vector<float> v(n);
  for (auto &x : v) x = uni(0.6f, 1.4f);
  return v;
}

struct Net {
  std::vector<float> enorm = norm_w(H), hnorm = norm_w(H), head_norm = norm_w(H), attn_norm = norm_w(H), ffn_norm = norm_w(H);
  std::vector<float> eh = randn(size_t{H} * 2 * H, 0.06f);
  std::vector<float> q_a = randn(size_t{QR} * H, 0.08f), q_norm = norm_w(QR), q_b = randn(size_t{HEADS} * QK * QR, 0.15f);
  std::vector<float> kv_a = randn(size_t{LAT} * H, 0.08f), kv_norm = norm_w(LAT);
  std::vector<float> k_b = randn(size_t{HEADS} * LAT * QK, 0.08f), v_b = randn(size_t{HEADS} * QK * LAT, 0.05f);
  std::vector<float> o = randn(size_t{H} * HEADS * QK, 0.04f);
  std::vector<float> ik = randn(size_t{128} * H, 0.08f), ik_w = norm_w(128), ik_b = randn(128, 0.1f), gate = randn(size_t{128} * H, 0.08f);
  std::vector<float> ape = randn(4 * 128, 0.2f), proj = randn(size_t{32} * H, 0.08f), iq_b = randn(size_t{32} * 128 * QR, 0.1f);
  std::vector<float> router = randn(size_t{E} * H, 0.08f), bias = randn(E, 0.05f);
  std::vector<float> sh_gate = randn(size_t{S} * H, 0.07f), sh_up = randn(size_t{S} * H, 0.07f), sh_down = randn(size_t{H} * S, 0.07f);
  std::vector<float> sg = randn(size_t{E} * I * H, 0.06f), su = randn(size_t{E} * I * H, 0.06f), sd = randn(size_t{E} * H * I, 0.06f);  // the experts before the pack
  std::vector<uint8_t> xg, xu, xd;        // XIQ blocks of a sidecar format (iq4: gate / up IQ4_XS, down Q6_K)
  std::vector<float> wg, wu, wd;          // their fp32 values: [E][I][H], [E][I][H], [E][H][I]
  g::MtpRefWeights w;

  void pack(const g::MtpFormat &f) {
    auto one = [](k::IqType t, const std::vector<float> &src, std::vector<uint8_t> &blocks, std::vector<float> &vals) {
      blocks.resize(src.size() / 256 * k::iq_block_bytes(t));
      vals.resize(src.size());
      for (size_t b = 0; b < src.size() / 256; ++b) g::mtp_encode_block(t, src.data() + b * 256, blocks.data() + b * k::iq_block_bytes(t));
      k::iq_dequant_row(t, blocks.data(), vals.data(), static_cast<int>(src.size()));
    };
    one(f.gu, sg, xg, wg), one(f.gu, su, xu, wu), one(f.dn, sd, xd, wd);
    w.gu = f.gu, w.dn = f.dn, w.gate = xg.data(), w.up = xu.data(), w.down = xd.data();
  }

  Net() {
    w.hidden = H, w.experts = E, w.topk = TOPK, w.inter = I, w.shared_inter = S;
    w.eps = 1e-5f, w.route_scale = 2.5f, w.route_floor = 6.1035e-5f, w.act_clamp = 10.f;
    w.enorm = enorm.data(), w.hnorm = hnorm.data(), w.head_norm = head_norm.data(), w.eh_proj = eh.data();
    w.attn_norm = attn_norm.data(), w.ffn_norm = ffn_norm.data();
    w.mla.hidden = H, w.mla.heads = HEADS, w.mla.q_rank = QR;
    w.mla.q_a = q_a.data(), w.mla.q_norm = q_norm.data(), w.mla.q_b = q_b.data(), w.mla.kv_a = kv_a.data(), w.mla.kv_norm = kv_norm.data();
    w.mla.k_b = k_b.data(), w.mla.v_b = v_b.data(), w.mla.o = o.data(), w.mla.ik = ik.data(), w.mla.ik_w = ik_w.data(), w.mla.ik_b = ik_b.data();
    w.mla.gate = gate.data(), w.mla.ape = ape.data(), w.mla.proj = proj.data(), w.mla.iq_b = iq_b.data();
    w.router = router.data(), w.route_bias = bias.data(), w.sh_gate = sh_gate.data(), w.sh_up = sh_up.data(), w.sh_down = sh_down.data();
    pack(g::kMtpFormats[0]);
  }
};

// The plain pass: every earlier position attended (the indexer selects all of them below 2,052 positions).
struct Plain {
  const Net &n;
  std::vector<std::vector<double>> lat;  // [position][512]
  bool source = false;                   // the experts before the pack (n.sg, n.su, n.sd)

  static std::vector<double> norm(const std::vector<double> &x, const std::vector<float> &w, double eps) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
    return y;
  }
  static std::vector<double> mul(const float *m, int rows, int cols, const std::vector<double> &x) {
    std::vector<double> y(static_cast<size_t>(rows), 0.0);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) y[static_cast<size_t>(r)] += static_cast<double>(m[static_cast<size_t>(r) * cols + c]) * x[static_cast<size_t>(c)];
    return y;
  }
  static double act(double gv, double uv, double c) {
    gv = std::min(gv, c), uv = std::clamp(uv, -c, c);
    return gv / (1.0 + std::exp(-gv)) * uv;
  }

  void step(const float *embed, const float *hidden, std::vector<double> &x2, std::vector<double> &head_in) {
    const std::vector<double> e(embed, embed + H), h(hidden, hidden + H);
    std::vector<double> eh = norm(e, n.enorm, 1e-5);
    const auto hn = norm(h, n.hnorm, 1e-5);
    eh.insert(eh.end(), hn.begin(), hn.end());
    auto x = mul(n.eh.data(), H, 2 * H, eh);
    // attention
    const auto xa = norm(x, n.attn_norm, 1e-5);
    const auto qr = norm(mul(n.q_a.data(), QR, H, xa), n.q_norm, 1e-5);
    lat.push_back(norm(mul(n.kv_a.data(), LAT, H, xa), n.kv_norm, 1e-5));
    std::vector<double> heads_out;
    for (int hd = 0; hd < HEADS; ++hd) {
      const auto q = mul(n.q_b.data() + static_cast<size_t>(hd) * QK * QR, QK, QR, qr);
      const auto qabs = mul(n.k_b.data() + static_cast<size_t>(hd) * LAT * QK, LAT, QK, q);
      std::vector<double> sc(lat.size());
      double mx = -1e300, sum = 0;
      for (size_t t = 0; t < lat.size(); ++t) {
        sc[t] = 0;
        for (int d = 0; d < LAT; ++d) sc[t] += qabs[static_cast<size_t>(d)] * lat[t][static_cast<size_t>(d)];
        sc[t] /= 16.0;
        mx = std::max(mx, sc[t]);
      }
      for (auto &s : sc) s = std::exp(s - mx), sum += s;
      std::vector<double> ol(LAT, 0.0);
      for (size_t t = 0; t < lat.size(); ++t)
        for (int d = 0; d < LAT; ++d) ol[static_cast<size_t>(d)] += sc[t] / sum * lat[t][static_cast<size_t>(d)];
      const auto oh = mul(n.v_b.data() + static_cast<size_t>(hd) * QK * LAT, QK, LAT, ol);
      heads_out.insert(heads_out.end(), oh.begin(), oh.end());
    }
    const auto a = mul(n.o.data(), H, HEADS * QK, heads_out);
    for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += a[static_cast<size_t>(i)];
    // MoE
    const auto xf = norm(x, n.ffn_norm, 1e-5);
    const auto logit = mul(n.router.data(), E, H, xf);
    std::vector<double> p(E), key(E);
    for (int ex = 0; ex < E; ++ex) p[static_cast<size_t>(ex)] = 1.0 / (1.0 + std::exp(-logit[static_cast<size_t>(ex)])), key[static_cast<size_t>(ex)] = p[static_cast<size_t>(ex)] + n.bias[static_cast<size_t>(ex)];
    std::vector<int> top;
    double psum = 0;
    for (int t = 0; t < TOPK; ++t) {
      int best = -1;
      for (int ex = 0; ex < E; ++ex)
        if (std::find(top.begin(), top.end(), ex) == top.end() && (best < 0 || key[static_cast<size_t>(ex)] > key[static_cast<size_t>(best)])) best = ex;
      top.push_back(best);
      psum += p[static_cast<size_t>(best)];
    }
    std::vector<double> f(H, 0.0);
    for (int ex : top) {
      const double weight = p[static_cast<size_t>(ex)] / std::max(psum, 6.1035e-5) * 2.5;
      const auto gv = mul((source ? n.sg : n.wg).data() + static_cast<size_t>(ex) * I * H, I, H, xf), uv = mul((source ? n.su : n.wu).data() + static_cast<size_t>(ex) * I * H, I, H, xf);
      std::vector<double> hh(I);
      for (int j = 0; j < I; ++j) hh[static_cast<size_t>(j)] = act(gv[static_cast<size_t>(j)], uv[static_cast<size_t>(j)], 10.0);
      const auto y = mul((source ? n.sd : n.wd).data() + static_cast<size_t>(ex) * H * I, H, I, hh);
      for (int i = 0; i < H; ++i) f[static_cast<size_t>(i)] += weight * y[static_cast<size_t>(i)];
    }
    const auto gv = mul(n.sh_gate.data(), S, H, xf), uv = mul(n.sh_up.data(), S, H, xf);
    std::vector<double> hh(S);
    for (int j = 0; j < S; ++j) hh[static_cast<size_t>(j)] = act(gv[static_cast<size_t>(j)], uv[static_cast<size_t>(j)], 10.0);
    const auto y = mul(n.sh_down.data(), H, S, hh);
    x2.resize(H);
    for (int i = 0; i < H; ++i) x2[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + f[static_cast<size_t>(i)] + y[static_cast<size_t>(i)];
    head_in = norm(x2, n.head_norm, 1e-5);
  }
};

// max |a - b| over the rms of b
double rel_err(const std::vector<float> &a, const std::vector<double> &b) {
  double mx = 0, ss = 0;
  for (size_t i = 0; i < b.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i])), ss += b[i] * b[i];
  return mx / std::sqrt(ss / static_cast<double>(b.size()));
}

void test_pass() {
  const Net net;
  const int P = 7;
  std::vector<std::vector<float>> emb, hid;
  for (int p = 0; p <= P; ++p) emb.push_back(randn(H, 0.8f)), hid.push_back(randn(H, 2.f));
  g::MtpRefState st;
  Plain plain{net, {}, false};
  std::vector<std::vector<float>> x2(P), hin(P);
  double worst = 0, rms = 0;
  for (int p = 0; p < P; ++p) {
    x2[static_cast<size_t>(p)].resize(H), hin[static_cast<size_t>(p)].resize(H);
    g::mtp_ref_step(net.w, emb[static_cast<size_t>(p)].data(), hid[static_cast<size_t>(p)].data(), st, x2[static_cast<size_t>(p)].data(), hin[static_cast<size_t>(p)].data());
    std::vector<double> px, ph;
    plain.step(emb[static_cast<size_t>(p)].data(), hid[static_cast<size_t>(p)].data(), px, ph);
    worst = std::max({worst, rel_err(x2[static_cast<size_t>(p)], px), rel_err(hin[static_cast<size_t>(p)], ph)});
    for (double v : px) rms += v * v / (H * P);
    for (float v : x2[static_cast<size_t>(p)]) CHECK(std::isfinite(v));
  }
  std::printf("pass: %d positions, worst |ref - plain| / rms %.3g, x2 rms %.3g\n", P, worst, std::sqrt(rms));
  CHECK(st.position() == P && worst < 2e-4 && rms > 1e-6);

  // rollback: the same inputs again give the same bits (positions 3 .. 6: the pool of positions 0 .. 3 is rebuilt)
  g::mtp_ref_rollback(st, 3);
  CHECK(st.position() == 3 && st.mla.pooled.empty());
  std::vector<float> a(H), b(H);
  for (int p = 3; p < P; ++p) {
    g::mtp_ref_step(net.w, emb[static_cast<size_t>(p)].data(), hid[static_cast<size_t>(p)].data(), st, a.data(), b.data());
    CHECK(a == x2[static_cast<size_t>(p)] && b == hin[static_cast<size_t>(p)]);
  }
  // rollback, then another token at position 5: as the plain pass with positions 0 .. 4 kept
  g::mtp_ref_rollback(st, 5);
  CHECK(st.mla.pooled.size() == size_t{k::kMlaIdxDim});
  plain.lat.resize(5);
  std::vector<double> px, ph;
  g::mtp_ref_step(net.w, emb[static_cast<size_t>(P)].data(), hid[static_cast<size_t>(P)].data(), st, a.data(), b.data());
  plain.step(emb[static_cast<size_t>(P)].data(), hid[static_cast<size_t>(P)].data(), px, ph);
  CHECK(st.position() == 6 && rel_err(a, px) < 2e-4 && rel_err(b, ph) < 2e-4);
  CHECK(a != x2[5]);
  bool threw = false;
  try {
    g::mtp_ref_rollback(st, 7);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

// (c) Each format's packed experts: the reference pass decodes them as the plain pass on their fp32 values, and its
// output stays near the plain pass on the experts before the pack.
void test_formats() {
  Net net;
  const int P = 3;
  std::vector<std::vector<float>> emb, hid;
  for (int p = 0; p < P; ++p) emb.push_back(randn(H, 0.8f)), hid.push_back(randn(H, 2.f));
  const double bound[3] = {0.07, 0.12, 0.30};  // measured 2026-12-09: 0.048, 0.088, 0.220
  for (int f = 0; f < 3; ++f) {
    net.pack(g::kMtpFormats[f]);
    g::MtpRefState st;
    Plain packed{net, {}, false}, source{net, {}, true};
    std::vector<float> x2(H), hin(H);
    double worst = 0, err2 = 0, val2 = 0;
    for (int p = 0; p < P; ++p) {
      g::mtp_ref_step(net.w, emb[static_cast<size_t>(p)].data(), hid[static_cast<size_t>(p)].data(), st, x2.data(), hin.data());
      std::vector<double> px, ph, sx, sh;
      packed.step(emb[static_cast<size_t>(p)].data(), hid[static_cast<size_t>(p)].data(), px, ph);
      source.step(emb[static_cast<size_t>(p)].data(), hid[static_cast<size_t>(p)].data(), sx, sh);
      worst = std::max({worst, rel_err(x2, px), rel_err(hin, ph)});
      for (int i = 0; i < H; ++i) err2 += (hin[static_cast<size_t>(i)] - sh[static_cast<size_t>(i)]) * (hin[static_cast<size_t>(i)] - sh[static_cast<size_t>(i)]), val2 += sh[static_cast<size_t>(i)] * sh[static_cast<size_t>(i)];
    }
    const double q = std::sqrt(err2 / val2);
    std::printf("format %s (%s / %s): worst |ref - plain| / rms %.3g, head input rel rms against the unpacked experts %.4f\n", g::kMtpFormats[f].name,
                g::mtp_type_name(g::kMtpFormats[f].gu), g::mtp_type_name(g::kMtpFormats[f].dn), worst, q);
    CHECK(worst < 2e-4 && q < bound[f]);
  }
}

// ---- (d) a verify step's KDA states: the inline save and recovery against the copy commands ----------------------------
// XEN_KDA_INLINE_SAVE (model.cpp, kda.hpp KdaSnap): a verify-shaped step's cores write each state to the snapshot as they
// first load it, and the recovery's cores load the snapshot and store the live state once. =0: spec_save copies the
// states to the snapshot, spec_recover copies them back, then the cores run. The cards are not here, so this is a host
// model of both sequences on the KDA host reference (one layer, one head) with Model's bookkeeping (spec_save, run_step,
// spec_recover, slot_replaced), driven as StepModel::verify / accept drive the model: steps of 1..4 sequences x 1..3
// rows that keep all rows or some, a save whose verify never runs (cancel), a verify without an accept, a prefix fork
// between the save and the step, steps without a save. After each round both models hold, bit for bit, the states of
// a model that ran only the kept rows, and the inline one sent no copy command.
struct KdaSpecSim {
  static constexpr int kSlots = 4;
  bool inl = false, batch = false;
  k::KdaShape sh;
  const k::KdaRefWeights *w = nullptr;
  std::vector<k::KdaRefState> live, snap;  // snap: one copy per slot (batch), else one
  int64_t pos[kSlots] = {}, spec_pos[kSlots] = {};
  int run[kSlots] = {-1, -1, -1, -1}, seg[kSlots] = {};
  std::vector<float> kq, kl;  // the last verify-shaped step's projection rows (Card::kproj, klr)
  int copies = 0;             // copy commands (per layer and card: 2 per saved or restored state)

  KdaSpecSim(bool inl_, bool batch_, const k::KdaShape &s, const k::KdaRefWeights &w_) : inl(inl_), batch(batch_), sh(s), w(&w_) {
    live.resize(kSlots);
    snap.resize(batch ? kSlots : 1);
    for (auto &st : live) st.reset(s);
    for (auto &st : snap) st.reset(s);
  }
  k::KdaRefState &snap_of(int slot) { return snap[batch ? static_cast<size_t>(slot) : 0]; }
  // One core launch (kda.cpp): each segment loads its slot's state once, runs its rows and stores the live state once.
  // mode 0: no snapshot; 1: the loaded state goes to the snapshot (kda_decode); 2: the load is the snapshot (kda_replay).
  void core(const int *slot, int n, int rows, const float *q, const float *l, int row_stride, int mode) {
    const size_t CC = static_cast<size_t>(sh.qkv_n()), LR = static_cast<size_t>(2 * sh.rank + sh.hc());
    std::vector<float> o(static_cast<size_t>(sh.width())), y(o.size());
    for (int g = 0; g < n; ++g) {
      k::KdaRefState reg = mode == 2 ? snap_of(slot[g]) : live[static_cast<size_t>(slot[g])];
      if (mode == 1) snap_of(slot[g]) = reg;
      for (int r = 0; r < rows; ++r) {
        const size_t at = static_cast<size_t>(g) * row_stride + r;
        k::kda_ref_core(sh, *w, reg, q + at * CC, l + at * LR, o.data(), y.data());
      }
      live[static_cast<size_t>(slot[g])] = reg;
    }
  }
  void spec_save(int slot) {
    if (!inl) snap_of(slot) = live[static_cast<size_t>(slot)], copies += 2;
    if (!batch) std::fill(std::begin(run), std::end(run), -1);
    spec_pos[slot] = pos[slot];
    run[slot] = 0;
  }
  // run_step: n sequences x `per` rows; q, l: the rows' projections. A step of more than one row keeps them (kda_keep).
  void step(const int *slot, int n, int per, const std::vector<float> &q, const std::vector<float> &l) {
    const bool keep = per > 1;
    core(slot, n, per, q.data(), l.data(), per, keep && inl ? 1 : 0);
    if (keep) kq = q, kl = l;
    for (int g = 0; g < n; ++g) pos[slot[g]] += per;
    for (int s = 0; s < kSlots; ++s) {
      const int g = static_cast<int>(std::find(slot, slot + n, s) - slot);
      run[s] = keep && g < n && run[s] == 0 ? per : -1;
      seg[s] = g < n ? g : 0;
    }
  }
  // spec_recover; false = the model refuses it (no verify step after a spec_save of the slot)
  bool recover(int slot, int kept) {
    const int r = run[slot];
    if (r < 2 || pos[slot] != spec_pos[slot] + r || kept < 1 || kept >= r) return false;
    const size_t CC = static_cast<size_t>(sh.qkv_n()), LR = static_cast<size_t>(2 * sh.rank + sh.hc()), row0 = static_cast<size_t>(seg[slot]) * r;
    if (!inl) live[static_cast<size_t>(slot)] = snap_of(slot), copies += 2;
    core(&slot, 1, kept, kq.data() + row0 * CC, kl.data() + row0 * LR, r, inl ? 2 : 0);
    pos[slot] = spec_pos[slot] + kept;
    run[slot] = -1;
    return true;
  }
  // snap_save of src's boundary, then snap_fork into dst (slot_replaced)
  void fork(int dst, int src) {
    live[static_cast<size_t>(dst)] = live[static_cast<size_t>(src)];
    pos[dst] = pos[src];
    run[dst] = -1;
  }
};

void test_kda_inline_save() {
  constexpr int NS = KdaSpecSim::kSlots;
  k::KdaShape sh;
  sh.hidden = 64, sh.heads = 1, sh.cards = 1, sh.card = 0;
  const size_t W = static_cast<size_t>(sh.width()), CC = static_cast<size_t>(sh.qkv_n()), LR = static_cast<size_t>(2 * sh.rank + sh.hc());
  k::KdaRefWeights w;
  w.conv = randn(CC * static_cast<size_t>(sh.taps), 0.5f);
  w.fb = randn(W * static_cast<size_t>(sh.rank), 0.1f);
  w.gb = randn(W * static_cast<size_t>(sh.rank), 0.1f);
  w.a = {1.3f};
  w.dt_bias = randn(W, 0.5f);
  w.norm = norm_w(static_cast<size_t>(sh.dim));
  for (const bool batch : {true, false}) {
    KdaSpecSim old(false, batch, sh, w), inl(true, batch, sh, w);
    std::vector<k::KdaRefState> truth(NS);  // the kept rows only, no snapshot
    for (auto &st : truth) st.reset(sh);
    int64_t tpos[NS] = {};
    bool armed[NS] = {};  // the slot has a spec_save, and no step, fork or (one snapshot) other save since
    int recovers = 0, refused = 0, saves = 0;
    std::vector<float> o(W), y(W);
    for (int round = 0; round < 240; ++round) {
      int slot[NS] = {0, 1, 2, 3};
      std::shuffle(slot, slot + NS, rng);
      const int n = batch || pick(0, 3) == 0 ? pick(1, NS) : 1, kind = pick(0, 9);
      int per = pick(1, 3);
      if (!batch && n > 1) per = 1;  // (step_segs: several sequences x several rows need the batched drafting)
      if (kind != 2 && per > 1)  // StepModel::verify; kind 2: a step without a save
        for (int g = 0; g < n; ++g) {
          old.spec_save(slot[g]), inl.spec_save(slot[g]), ++saves;
          if (!batch) std::fill(std::begin(armed), std::end(armed), false);
          armed[slot[g]] = true;
        }
      if (kind != 0) {  // kind 0: cancel, the verify never runs
        if (kind == 1) {  // a prefix fork into the step's first slot between its save and the step
          const int src = slot[n < NS ? n : 1];
          old.fork(slot[0], src), inl.fork(slot[0], src);
          truth[static_cast<size_t>(slot[0])] = truth[static_cast<size_t>(src)], tpos[slot[0]] = tpos[src];
          armed[slot[0]] = false;
        }
        const std::vector<float> q = randn(static_cast<size_t>(n * per) * CC, 1.f), l = randn(static_cast<size_t>(n * per) * LR, 1.f);
        old.step(slot, n, per, q, l), inl.step(slot, n, per, q, l);
        bool verify[NS] = {};  // the step was the slot's verify step
        for (int g = 0; g < n; ++g) verify[g] = armed[slot[g]];
        std::fill(std::begin(armed), std::end(armed), false);
        for (int g = 0; g < n; ++g) {  // StepModel::accept (kind 3: no accept, the rows stay)
          int kept = kind == 3 || pick(0, 1) ? per : pick(1, per);
          if (kept < per) {
            const bool ro = old.recover(slot[g], kept), ri = inl.recover(slot[g], kept);
            CHECK(ro == verify[g] && ri == verify[g]);
            if (ro && ri) ++recovers;
            else ++refused, kept = per;
          }
          for (int r = 0; r < kept; ++r) {
            const size_t at = static_cast<size_t>(g * per + r);
            k::kda_ref_core(sh, w, truth[static_cast<size_t>(slot[g])], q.data() + at * CC, l.data() + at * LR, o.data(), y.data());
          }
          tpos[slot[g]] += kept;
        }
      }
      for (int s = 0; s < NS; ++s) {
        const size_t i = static_cast<size_t>(s);
        CHECK(old.pos[s] == tpos[s] && inl.pos[s] == tpos[s]);
        CHECK(old.live[i].S == truth[i].S && old.live[i].win == truth[i].win);
        CHECK(inl.live[i].S == truth[i].S && inl.live[i].win == truth[i].win);
      }
    }
    std::printf("kda inline save (%s): %d saves, %d recoveries, %d refused; copy commands per layer and card: %d with the copies, %d inline\n",
                batch ? "a snapshot per slot" : "one snapshot", saves, recovers, refused, old.copies, inl.copies);
    CHECK(recovers > 10 && refused > 0 && old.copies == 2 * (saves + recovers) && inl.copies == 0);
  }
}

// (e) A draft_segs graph replays for every call of its key: the key must hold each host value of the launches, and the
// row map what the cards read in place of the segments.
void test_segs_graph() {
  const int32_t tok[4] = {1, 2, 3, 4};
  const int64_t cap = 8192;
  // four sequences: 1, 3 and 2 rows of the head that draft, and a kept row that does not
  const std::vector<g::MtpSeg> segs = {{0, 100, 1, 5, tok, true}, {1, 40, 3, 8, tok, true}, {2, 7, 2, 12, tok, true}, {3, 900, 1, -1, tok, false}};
  const g::MtpGraphKey key = g::mtp_graph_key(segs, 2, 0, 0, cap);
  CHECK(key.segs == 4 && key.seg_rows == 3 && key.drafting == 3 && key.depth == 2 && key.bounds == std::vector<int64_t>({2048, 2048}));
  const auto same = [&](std::vector<g::MtpSeg> v, int depth, int pair, int moe) {
    const g::MtpGraphKey o = g::mtp_graph_key(v, depth, pair, moe, cap);
    return !(key < o) && !(o < key);
  };
  CHECK(same(segs, 2, 0, 0));
  // other states, positions, head rows, short lengths and drafting places: the same graph
  CHECK(same({{3, 0, 2, 0, tok, true}, {2, 1500, 3, 4, tok, false}, {1, 0, 1, -1, tok, true}, {0, 64, 3, 20, tok, true}}, 2, 0, 0));
  // each field of the key
  CHECK(!same({segs[0], segs[1], segs[2]}, 2, 0, 0));
  CHECK(!same({segs[0], {1, 40, 4, 8, tok, true}, segs[2], segs[3]}, 2, 0, 0));
  CHECK(!same({segs[0], segs[1], segs[2], {3, 900, 1, -1, tok, true}}, 2, 0, 0));
  CHECK(!same(segs, 3, 0, 0));
  CHECK(!same(segs, 2, 1, 0));
  CHECK(!same(segs, 2, 0, 1));
  CHECK(!same({segs[0], segs[1], segs[2], {3, 3000, 1, -1, tok, false}}, 2, 0, 0));  // the first pass past the select's start
  const g::MtpGraphKey late = g::mtp_graph_key({segs[0], {1, 2045, 3, 8, tok, true}, segs[2], segs[3]}, 2, 0, 0, cap);
  CHECK(late.bounds == std::vector<int64_t>({2048, cap}) && (key < late || late < key));  // the chain pass alone past it
  CHECK(g::mtp_graph_key(segs, 0, 0, 0, cap).depth == 0 && g::mtp_graph_key({segs[3]}, 4, 0, 0, cap).bounds.size() == 1);  // nothing drafts: one block

  // A bucket never changes what mla_decode launches for the eager bound (a page): it is at or above it, inside the
  // cache, and on the same side of the select's start.
  for (const int64_t c : {int64_t{64}, int64_t{2048}, int64_t{8192}, int64_t{131072}, int64_t{200000 / 64 * 64}})
    for (int64_t need = 1; need <= c; need += need < 4200 ? 1 : 997) {
      const int64_t eager = std::min<int64_t>(c, (need + 63) / 64 * 64), b = g::mtp_bound_bucket(need, c);
      CHECK(b >= eager && b <= c && (b > k::kMlaMaxSel) == (eager > k::kMlaMaxSel));
    }

  // A replay moves the wires' parities as the eager launches do: each block flips both once (the first pass, then one
  // chain pass per further draft).
  for (int depth = 0; depth <= 5; ++depth)
    for (int start = 0; start < 4; ++start) {
      int pair = start & 1, moe = start >> 1;
      const g::MtpGraphKey kd = g::mtp_graph_key(segs, depth, pair, moe, cap);
      for (int block = 0; block < std::max(depth, 1); ++block) pair ^= 1, moe ^= 1;
      CHECK(kd.end_pair() == pair && kd.end_moe() == moe);
    }
  CHECK(g::mtp_graph_key({segs[3]}, 4, 1, 0, cap).end_pair() == 0);

  // The row map: a padding row repeats its segment's last row, a kept row is -1 - state; then the drafting segments'
  // last rows in the padded step.
  std::vector<int32_t> map(g::kMtpMapInts, 77);
  g::mtp_seg_map(segs, key.seg_rows, true, map.data());
  const int32_t src[12] = {5, 5, 5, 8, 9, 10, 12, 13, 13, -4, -4, -4};
  CHECK(std::equal(src, src + 12, map.begin()) && map[12] == 77);
  CHECK(map[g::kMtpMapLast] == 0 && map[g::kMtpMapLast + 1] == 5 && map[g::kMtpMapLast + 2] == 7 && map[g::kMtpMapLast + 3] == 77);
  std::fill(map.begin(), map.end(), 77);
  g::mtp_seg_map(segs, key.seg_rows, false, map.data());  // depth 0: no last rows
  CHECK(std::equal(src, src + 12, map.begin()) && map[g::kMtpMapLast] == 77);
}

}  // namespace

int main() {
  test_repack();
  test_pass();
  test_formats();
  test_kda_inline_save();
  test_segs_graph();
  if (g_fail) {
    std::printf("glm53-mtp-host: %d checks failed\n", g_fail);
    return 1;
  }
  std::printf("glm53-mtp-host: ok\n");
  return 0;
}
