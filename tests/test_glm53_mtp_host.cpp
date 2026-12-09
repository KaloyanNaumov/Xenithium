// Host gate of the glm53 MTP drafter (block 45):
//   (a) the expert repack: Q2_K / Q3_K / Q4_K blocks -> the types of the three sidecar formats -> fp32 against the
//       source's fp32 values;
//   (b) mtp_ref_step and mtp_ref_rollback against a plain fp32 pass written here (full attention, dense experts);
//   (c) the pass on each format's packed experts against the plain pass on the same experts before the pack.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "xenithium/arch/glm53/mtp_drafter.hpp"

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

}  // namespace

int main() {
  test_repack();
  test_pass();
  test_formats();
  if (g_fail) {
    std::printf("glm53-mtp-host: %d checks failed\n", g_fail);
    return 1;
  }
  std::printf("glm53-mtp-host: ok\n");
  return 0;
}
