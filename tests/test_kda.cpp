// Gate for the KDA decode block (kernels/linear_attention/kda.hpp) on the real GLM-5.3-Flash layer 0 weights (the fp32
// dump of kda_dump.py, $XEN_KDA_DATA/L0; skipped without it), packed as the arch packs them: int8 qkv and out (per row),
// bf16 lr (fa | ga | beta), fb and gb. 64 tokens of one sequence from a zero state, at two input scales (1 and 30 x the
// attn_norm weights: at 30 the output norm's sum counts and the decay and beta saturate), on one card (64 heads) and on
// two cards (32 heads each and the pair sum). Each case runs as 64 steps of 1 row, 16 of 4 rows and 2 of 32 rows of
// kda_decode, and through kda_rows (the prompt path) as one call of 64 rows, as 40 + 24 rows, and as 40 rows then 24
// decode steps of 1 row.
// - steps: the three decode runs give the same bits (row r's bits do not depend on the step's rows); so do the 64 and
//   the 40 + 24 kda_rows runs (pf_dense: a row's result does not depend on the chunk). kda_rows is not compared bit for
//   bit with kda_decode (the GEMMs sum in another order): every run is checked against the reference.
// - against the host reference on the same quantised weights (fp64, free-running from x; each head's y does not depend
//   on the card count, so one reference serves both):
//   y (bf16): within 2^-7 of max(|ref|, head rms), <= 1 % of the elements differ;
//   S after 64 tokens: max |dS| <= 1e-4 max |S|;
//   out: against the sum over cards of kda_ref_out of each card's device y: within 2^-7 of max(|ref|, row rms), <= 1 %
//   differ (each card quantises its own attn_output slice, so a one-card run is a different model: no comparison).
// - two cards: both cards' out are the same bits.
// - several sequences in one call (KdaSegs): 4 sequences on 4 state slots, one step of 4 segments of 1, 2 and 3 rows.
//   One work-group per (segment, head) (XEN_KDA_SEG_GRID, the default) and one per head give the same bits (y, out,
//   every slot's S and conv tail), and both give the bits of each sequence's rows in a call of their own.
// - a verify step's snapshot and recovery in the cores (KdaSnap, glm53 XEN_KDA_INLINE_SAVE) against the copies' way
//   (test_inline_save): the same snapshot, step and recovered states, bit for bit.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/linear_attention/kda.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }

struct BoundCmp {
  double scaled = 0;
  size_t off = 0, n = 0;
  void add_row(const float *dev, const double *ref, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += ref[i] * ref[i];
    const double rms = std::sqrt(ss / len);
    for (int i = 0; i < len; ++i) {
      ++n;
      off += dev[i] != bfr(static_cast<float>(ref[i]));
      scaled = std::max(scaled, std::fabs(dev[i] - ref[i]) / std::max({std::fabs(ref[i]), rms, 1e-30}));
    }
  }
  bool ok() const { return scaled <= 1.0 / 128 && off * 100 <= n; }
  std::string text() const {
    char b[128];
    std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms), %zu / %zu differ (%.3f %%)", scaled, off, n, 100.0 * off / std::max<size_t>(1, n));
    return b;
  }
};

// ---- the whole layer (fp32 from the dump) ----
std::string data_dir() {
  const char *e = std::getenv("XEN_KDA_DATA");
  return e && *e ? e : "/srv/storage4b/coordinator-data/xen-glm-950c8047/data";
}
std::vector<float> read_f32(const std::string &p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  std::vector<float> v(n);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 4));
  if (!f || f.peek() != EOF) throw std::runtime_error("read_f32: " + p + " does not hold " + std::to_string(n) + " floats");
  return v;
}
struct Layer {
  k::KdaShape s;  // cards = 1
  std::vector<float> q, kk, v, fa, ga, beta, fb, gb, out, cq, ck, cv, a, dt, norm, attn_norm;
};
Layer load_layer(int layer) {
  Layer m;
  m.s = k::KdaShape{4096, 64, 128, 4, 128, -5.0f, 1, 0};
  const size_t H = 4096, W = 8192, R = 128;
  const std::string pre = data_dir() + "/L" + std::to_string(layer) + "/blk." + std::to_string(layer) + ".";
  auto t = [&](const char *name, size_t n) { return read_f32(pre + name + ".f32", n); };
  m.q = t("attn_q.weight", W * H);
  m.kk = t("attn_k.weight", W * H);
  m.v = t("attn_v.weight", W * H);
  m.fa = t("ssm_f_a.weight", R * H);
  m.ga = t("ssm_g_a.weight", R * H);
  m.beta = t("ssm_beta.weight", 64 * H);
  m.fb = t("ssm_f_b.weight", W * R);
  m.gb = t("ssm_g_b.weight", W * R);
  m.out = t("attn_output.weight", H * W);
  m.cq = t("ssm_conv1d_q.weight", W * 4);
  m.ck = t("ssm_conv1d_k.weight", W * 4);
  m.cv = t("ssm_conv1d_v.weight", W * 4);
  m.a = t("ssm_a", 64);
  m.dt = t("ssm_dt.bias", W);
  m.norm = t("ssm_norm.weight", 128);
  m.attn_norm = t("attn_norm.weight", H);
  return m;
}

// ---- one card's buffers ----
constexpr int kTokens = 64;
constexpr int kSlots = 4;  // state copies (KdaSegs); the runs of one sequence use copy 0

struct Card {
  sycl::queue *q = nullptr;
  k::KdaShape s;
  k::KdaWeights w;
  k::KdaRefWeights ref;
  k::KdaState st;
  k::KdaScratch sc;
  k::PairWire wire;
  k::PairRowsWire rwire;  // kda_rows' sum
  bf16 *x = nullptr, *out = nullptr;
  int32_t *seg = nullptr;  // [kSlots][kSegRec]: the segment records
  float *snap = nullptr;   // [kSlots][S | conv tail]: KdaSnap
  k::KdaSnap snap_of() const { return k::KdaSnap{snap, snap + k::kda_S_elems(s), k::kda_S_elems(s) + k::kda_win_elems(s)}; }
  std::vector<void *> mem;
};
template <typename T>
T *up(xenithium::Fabric &f, int c, const std::vector<T> &v, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(f.alloc(c, std::max<size_t>(64, v.size() * sizeof(T))));
  f.compute(c).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  mem.push_back(p);
  return p;
}
std::vector<uint16_t> bits(const std::vector<float> &v) {
  std::vector<uint16_t> b(v.size());
  for (size_t i = 0; i < v.size(); ++i) b[i] = k::bf16_bits(v[i]);
  return b;
}
std::vector<float> bf16_values(const std::vector<float> &v) {
  std::vector<float> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = bfr(v[i]);
  return r;
}
// int8 matrix [n][kk] (n % 16 == 0) -> device weights + dequantised reference.
k::DenseWeights i8_matrix(xenithium::Fabric &f, int c, const std::vector<float> &w, int n, int kk, std::vector<float> &deq, std::vector<void *> &mem) {
  const auto wb = bits(w);
  std::vector<int8_t> codes(wb.size());
  std::vector<float> sc(n);
  k::quantize_i8_rows(wb.data(), n, kk, codes.data(), sc.data(), 1);
  deq.resize(static_cast<size_t>(n) * kk);
  for (int r = 0; r < n; ++r)
    for (int j = 0; j < kk; ++j) deq[static_cast<size_t>(r) * kk + j] = codes[static_cast<size_t>(r) * kk + j] * sc[r];
  std::vector<int8_t> packed(k::dense_packed_elems(n, kk));
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  return k::DenseWeights{up(f, c, packed, mem), up(f, c, sc, mem), k::DenseKind::i8, n, kk};
}
k::DenseWeights bf16_matrix(xenithium::Fabric &f, int c, const std::vector<float> &w, int n, int kk, std::vector<void *> &mem) {
  const auto wb = bits(w);
  std::vector<uint16_t> packed(k::dense_packed_elems(n, kk));
  k::pack_dense_bf16(wb.data(), n, kk, packed.data());
  return k::DenseWeights{up(f, c, packed, mem), nullptr, k::DenseKind::bf16, n, kk};
}
// rows [r0, r0 + n) of a [.][cols] matrix
std::vector<float> rows_of(const std::vector<float> &src, size_t r0, size_t n, size_t cols) {
  return std::vector<float>(src.begin() + r0 * cols, src.begin() + (r0 + n) * cols);
}

Card make_card(xenithium::Fabric &f, int c, const Layer &m, int cards) {
  Card d;
  d.q = &f.compute(c);
  d.s = m.s;
  d.s.cards = cards;
  d.s.card = c;
  const auto &s = d.s;
  const size_t H = s.hidden, W = s.width(), R = s.rank, hc = s.hc(), h0 = c * hc, w0 = c * W;
  std::vector<float> qkv = rows_of(m.q, w0, W, H), t;
  t = rows_of(m.kk, w0, W, H);
  qkv.insert(qkv.end(), t.begin(), t.end());
  t = rows_of(m.v, w0, W, H);
  qkv.insert(qkv.end(), t.begin(), t.end());
  d.w.qkv = i8_matrix(f, c, qkv, s.qkv_n(), H, d.ref.qkv, d.mem);
  std::vector<float> lr = m.fa;
  lr.insert(lr.end(), m.ga.begin(), m.ga.end());
  t = rows_of(m.beta, h0, hc, H);
  lr.insert(lr.end(), t.begin(), t.end());
  lr = bf16_values(lr);
  d.ref.lr = lr;
  lr.resize(static_cast<size_t>(s.lr_n()) * H, 0.f);
  d.w.lr = bf16_matrix(f, c, lr, s.lr_n(), H, d.mem);
  d.ref.fb = bf16_values(rows_of(m.fb, w0, W, R));
  d.ref.gb = bf16_values(rows_of(m.gb, w0, W, R));
  d.w.fb = reinterpret_cast<const bf16 *>(up(f, c, bits(d.ref.fb), d.mem));
  d.w.gb = reinterpret_cast<const bf16 *>(up(f, c, bits(d.ref.gb), d.mem));
  std::vector<float> out(H * W);
  for (size_t n = 0; n < H; ++n) std::memcpy(&out[n * W], &m.out[n * 8192 + w0], W * 4);
  d.w.out = i8_matrix(f, c, out, H, W, d.ref.out, d.mem);
  d.ref.conv = rows_of(m.cq, w0, W, 4);
  t = rows_of(m.ck, w0, W, 4);
  d.ref.conv.insert(d.ref.conv.end(), t.begin(), t.end());
  t = rows_of(m.cv, w0, W, 4);
  d.ref.conv.insert(d.ref.conv.end(), t.begin(), t.end());
  d.ref.a = rows_of(m.a, h0, hc, 1);
  d.ref.dt_bias = rows_of(m.dt, w0, W, 1);
  d.ref.norm = m.norm;
  d.w.conv = up(f, c, d.ref.conv, d.mem);
  d.w.a = up(f, c, d.ref.a, d.mem);
  d.w.dt_bias = up(f, c, d.ref.dt_bias, d.mem);
  d.w.norm = up(f, c, d.ref.norm, d.mem);
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(c, bytes);
    d.mem.push_back(p);
    return p;
  };
  constexpr size_t kR = kTokens;  // kda_rows takes up to all the tokens in one call
  d.st.S = static_cast<float *>(dev(kSlots * k::kda_S_elems(s) * 4));
  d.st.win = static_cast<float *>(dev(kSlots * k::kda_win_elems(s) * 4));
  d.seg = static_cast<int32_t *>(dev(kSlots * k::kSegRec * 4));
  d.snap = static_cast<float *>(dev(kSlots * (k::kda_S_elems(s) + k::kda_win_elems(s)) * 4));
  d.sc.proj = static_cast<float *>(dev(kR * s.qkv_n() * 4));
  d.sc.lr = static_cast<float *>(dev(kR * s.lr_n() * 4));
  d.sc.core = static_cast<bf16 *>(dev(kR * W * 2));
  d.sc.partial = static_cast<float *>(dev(kR * H * 4));
  d.x = static_cast<bf16 *>(dev(kR * H * 2));
  d.out = static_cast<bf16 *>(dev(kR * H * 2));
  if (cards > 1) {
    d.wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(H, cards) * 4));
    d.mem.push_back(d.wire.inbox);
    d.wire.error = static_cast<uint32_t *>(dev(4096));
    k::pair_wire_init(*d.q, H, d.wire.inbox, cards).wait();
    d.q->memset(d.wire.error, 0, 4).wait();
    d.rwire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_rows_wire_words(kTokens, H, cards) * 4));
    d.mem.push_back(d.rwire.inbox);
    d.rwire.error = d.wire.error;
    d.rwire.rows_max = kTokens;
    d.rwire.n_max = H;
    k::pair_rows_wire_init(*d.q, kTokens, H, d.rwire.inbox, cards).wait();
  }
  return d;
}
void free_card(xenithium::Fabric &f, Card &d) {
  for (void *p : d.mem) f.release(p);
  d.mem.clear();
}

template <typename T>
std::vector<T> rd(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}
std::vector<float> rd16(sycl::queue &q, const bf16 *p, size_t n) {
  const auto b = rd(q, reinterpret_cast<const uint16_t *>(p), n);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = k::bf16_value(b[i]);
  return v;
}

// x [kTokens][hidden]: N(0, 1) x attn_norm weight x scale, bf16 values
std::vector<float> make_x(const Layer &m, float scale, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int H = m.s.hidden;
  std::vector<float> x(static_cast<size_t>(kTokens) * H);
  for (int t = 0; t < kTokens; ++t)
    for (int i = 0; i < H; ++i) x[static_cast<size_t>(t) * H + i] = bfr(nd(rng) * m.attn_norm[i] * scale);
  return x;
}

// What a run produced: per card, y [kTokens][width], out [kTokens][hidden], S after the last token.
struct Trace {
  std::vector<std::vector<float>> y, out, S;
};
// One call of a run: `rows` tokens through kda_rows (prompt) or kda_decode.
struct Step {
  int rows;
  bool prompt;
};
std::vector<Step> decode_steps(int rows) { return std::vector<Step>(kTokens / rows, Step{rows, false}); }

Trace run(std::vector<Card> &cards, const std::vector<float> &x, const std::vector<Step> &steps) {
  const int C = static_cast<int>(cards.size()), H = cards[0].s.hidden, W = cards[0].s.width();
  Trace t;
  t.y.assign(C, std::vector<float>(static_cast<size_t>(kTokens) * W));
  t.out.assign(C, std::vector<float>(static_cast<size_t>(kTokens) * H));
  for (auto &d : cards) k::kda_state_reset(*d.q, d.s, d.st).wait();
  int parity = 0, rparity = 0, t0 = 0;
  for (const Step &st : steps) {
    const int step_rows = st.rows;
    const auto xb = bits(std::vector<float>(x.begin() + static_cast<size_t>(t0) * H, x.begin() + static_cast<size_t>(t0 + step_rows) * H));
    for (auto &d : cards) d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    for (auto &d : cards) {
      if (st.prompt) k::kda_rows(*d.q, d.s, step_rows, d.x, d.w, d.st, d.sc, C > 1 ? &d.rwire : nullptr, rparity, d.out);
      else k::kda_decode(*d.q, d.s, step_rows, d.x, d.w, d.st, d.sc, C > 1 ? &d.wire : nullptr, parity, d.out);
    }
    (st.prompt ? rparity : parity) ^= 1;
    for (int c = 0; c < C; ++c) {
      cards[c].q->wait_and_throw();
      const auto y = rd16(*cards[c].q, cards[c].sc.core, static_cast<size_t>(step_rows) * W);
      const auto o = rd16(*cards[c].q, cards[c].out, static_cast<size_t>(step_rows) * H);
      std::copy(y.begin(), y.end(), t.y[c].begin() + static_cast<size_t>(t0) * W);
      std::copy(o.begin(), o.end(), t.out[c].begin() + static_cast<size_t>(t0) * H);
    }
    t0 += step_rows;
  }
  for (auto &d : cards) t.S.push_back(rd(*d.q, d.st.S, k::kda_S_elems(d.s)));
  for (auto &d : cards)
    if (d.wire.error) expect(rd(*d.q, d.wire.error, 1)[0] == 0, "wire: no timed-out wait");
  return t;
}

// The reference over all heads (one card's weights = the whole layer; qkv rows are quantised per row, so every card count
// sees the same values): y [kTokens][8192] and S [64][128][128].
struct Ref {
  std::vector<double> y, S;
};
Ref run_ref(const Card &one, const std::vector<float> &x) {
  const auto &s = one.s;
  const int H = s.hidden, W = s.width();
  k::KdaRefState st;
  st.reset(s);
  Ref r;
  r.y.resize(static_cast<size_t>(kTokens) * W);
  std::vector<float> qkv(s.qkv_n()), lr(2 * s.rank + s.hc()), o(W), y(W);
  for (int t = 0; t < kTokens; ++t) {
    k::kda_ref_proj(s, one.ref, &x[static_cast<size_t>(t) * H], qkv.data(), lr.data());
    for (int i = 0; i < 2 * s.rank; ++i) lr[i] = bfr(lr[i]);  // the core rounds fa and ga to bf16 (kda.hpp)
    k::kda_ref_core(s, one.ref, st, qkv.data(), lr.data(), o.data(), y.data(), false);
    for (int i = 0; i < W; ++i) r.y[static_cast<size_t>(t) * W + i] = y[i];
  }
  r.S = st.S;
  return r;
}

void check(const char *tag, std::vector<Card> &cards, const Ref &ref, const Trace &t) {
  const int C = static_cast<int>(cards.size()), H = cards[0].s.hidden, W = cards[0].s.width(), D = 128;
  char what[512];
  BoundCmp yc, oc;
  double s_err = 0, s_max = 0;
  for (int c = 0; c < C; ++c) {
    for (int tk = 0; tk < kTokens; ++tk)
      for (int h = 0; h < cards[c].s.hc(); ++h)
        yc.add_row(&t.y[c][static_cast<size_t>(tk) * W + h * D], &ref.y[static_cast<size_t>(tk) * 8192 + c * W + h * D], D);
    const size_t s0 = static_cast<size_t>(c) * k::kda_S_elems(cards[c].s);
    for (size_t i = 0; i < t.S[c].size(); ++i) {
      s_err = std::max(s_err, std::fabs(t.S[c][i] - ref.S[s0 + i]));
      s_max = std::max(s_max, std::fabs(ref.S[s0 + i]));
    }
  }
  std::snprintf(what, sizeof what, "%s: y vs reference, %s", tag, yc.text().c_str());
  expect(yc.ok(), what);
  std::snprintf(what, sizeof what, "%s: S after %d tokens, max |dS| %.2e of max |S| %.2e (bound 1e-4)", tag, kTokens, s_err / s_max, s_max);
  expect(s_err <= 1e-4 * s_max, what);
  std::vector<double> sum(H), part(H);
  for (int tk = 0; tk < kTokens; ++tk) {
    std::fill(sum.begin(), sum.end(), 0.0);
    for (int c = 0; c < C; ++c) {
      k::kda_ref_out(cards[c].s, cards[c].ref, &t.y[c][static_cast<size_t>(tk) * W], part.data());
      for (int n = 0; n < H; ++n) sum[n] += part[n];
    }
    oc.add_row(&t.out[0][static_cast<size_t>(tk) * H], sum.data(), H);
  }
  std::snprintf(what, sizeof what, "%s: out vs reference from the device y, %s", tag, oc.text().c_str());
  expect(oc.ok(), what);
  if (C > 1) {
    std::snprintf(what, sizeof what, "%s: both cards' out are the same bits", tag);
    expect(t.out[0] == t.out[1], what);
  }
}

// ---- several sequences in one call ----
// Sequence g: the tokens [g x kSeqTok, ...) of x on state slot kSeqSlot[g]: 8 tokens of history (one call of one
// segment), then the step's `sr` rows. What the step left: its y and out rows (segment g = rows [g sr, + sr)) and
// every slot's S and conv tail, per card.
constexpr int kSeqTok = 12, kSeqHist = 8;
constexpr int kSeqSlot[kSlots] = {2, 0, 3, 1};
constexpr int kAlone = -2;  // run_segs' grid: each sequence's rows in a call of their own (one segment)
struct SegRun {
  std::vector<std::vector<float>> y, out, S, win;
  bool operator==(const SegRun &o) const { return y == o.y && out == o.out && S == o.S && win == o.win; }
};
// One kda_decode on every card: the rows of the tokens `tok`, the segments from record seg0 on. parity: the wire's.
// save: the cores write the states before the call to the cards' snapshots (KdaSnap).
void segs_call(std::vector<Card> &cards, const std::vector<float> &x, const std::vector<int> &tok, int seg0, int seg_rows, int grid, int &parity,
               bool save = false) {
  const int C = static_cast<int>(cards.size()), H = cards[0].s.hidden;
  std::vector<float> xs;
  for (const int t : tok) xs.insert(xs.end(), x.begin() + static_cast<size_t>(t) * H, x.begin() + static_cast<size_t>(t + 1) * H);
  const auto xb = bits(xs);
  for (auto &d : cards) d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
  for (auto &d : cards)
    k::kda_decode(*d.q, d.s, static_cast<int>(tok.size()), d.x, d.w, d.st, d.sc, C > 1 ? &d.wire : nullptr, parity, d.out,
                  k::KdaSegs{d.seg + static_cast<size_t>(seg0) * k::kSegRec, k::kSegRec, seg_rows, grid}, save ? d.snap_of() : k::KdaSnap{});
  for (auto &d : cards) d.q->wait_and_throw();
  parity ^= 1;
}
// The 4 sequences' histories from empty states (the records go to the cards first).
void segs_history(std::vector<Card> &cards, const std::vector<float> &x, int &parity) {
  std::vector<int32_t> rec(static_cast<size_t>(kSlots) * k::kSegRec, 0);
  for (int g = 0; g < kSlots; ++g) rec[static_cast<size_t>(g) * k::kSegRec + k::kSegSlot] = kSeqSlot[g];
  for (auto &d : cards) {
    d.q->memcpy(d.seg, rec.data(), rec.size() * 4).wait();
    for (int sl = 0; sl < kSlots; ++sl) k::kda_state_reset(*d.q, d.s, d.st, sl).wait();
  }
  for (int g = 0; g < kSlots; ++g) {
    std::vector<int> tok(kSeqHist);
    for (int j = 0; j < kSeqHist; ++j) tok[static_cast<size_t>(j)] = g * kSeqTok + j;
    segs_call(cards, x, tok, g, 0, -1, parity);
  }
}
std::vector<int> segs_tokens(int g0, int n, int sr) {  // the step's rows of sequences [g0, g0 + n)
  std::vector<int> tok;
  for (int g = g0; g < g0 + n; ++g)
    for (int j = 0; j < sr; ++j) tok.push_back(g * kSeqTok + kSeqHist + j);
  return tok;
}
void segs_states(std::vector<Card> &cards, SegRun &r) {
  r.S.clear(), r.win.clear();
  for (auto &d : cards) {
    r.S.push_back(rd(*d.q, d.st.S, kSlots * k::kda_S_elems(d.s)));
    r.win.push_back(rd(*d.q, d.st.win, kSlots * k::kda_win_elems(d.s)));
  }
}
// before: the states before the step, when asked for. save: the step's cores write the snapshots (KdaSnap).
SegRun run_segs(std::vector<Card> &cards, const std::vector<float> &x, int sr, int grid, int &parity, SegRun *before = nullptr, bool save = false) {
  const int C = static_cast<int>(cards.size()), H = cards[0].s.hidden, W = cards[0].s.width();
  segs_history(cards, x, parity);
  if (before) segs_states(cards, *before);
  SegRun r;
  r.y.assign(C, std::vector<float>(static_cast<size_t>(kSlots) * sr * W));
  r.out.assign(C, std::vector<float>(static_cast<size_t>(kSlots) * sr * H));
  const auto take = [&](int row0, int rows) {  // the last call's rows -> the run's rows from row0
    for (int c = 0; c < C; ++c) {
      const auto y = rd16(*cards[c].q, cards[c].sc.core, static_cast<size_t>(rows) * W);
      const auto o = rd16(*cards[c].q, cards[c].out, static_cast<size_t>(rows) * H);
      std::copy(y.begin(), y.end(), r.y[c].begin() + static_cast<size_t>(row0) * W);
      std::copy(o.begin(), o.end(), r.out[c].begin() + static_cast<size_t>(row0) * H);
    }
  };
  if (grid == kAlone) {
    for (int g = 0; g < kSlots; ++g) {
      segs_call(cards, x, segs_tokens(g, 1, sr), g, 0, -1, parity);
      take(g * sr, sr);
    }
  } else {
    segs_call(cards, x, segs_tokens(0, kSlots, sr), 0, sr, grid, parity, save);
    take(0, kSlots * sr);
  }
  segs_states(cards, r);
  return r;
}

// A verify step's snapshot and recovery in the cores (KdaSnap; glm53 XEN_KDA_INLINE_SAVE) against the copies' way: a
// step of 4 sequences x sr rows, then sequence g keeps 1 + g % sr rows (sr rows: all of them, no recovery).
//   the copies   the states before the step (read here), the step, then per recovered sequence its state back and
//                kda_replay of its kept rows
//   inline       the step's cores write the snapshots; kda_replay loads a slot's snapshot and stores the live state
// The same bits: the snapshots = the states before the step, the step's y and out, every slot's S and conv tail after
// the step and after the recoveries. The inline step runs on both grids.
void test_inline_save(std::vector<Card> &cards, const std::vector<float> &x, const char *tag, int sr, int &parity) {
  const int C = static_cast<int>(cards.size());
  char what[320];
  const auto replay = [&](int g, bool from_snap) {
    for (auto &d : cards) {
      k::KdaScratch ks = d.sc;  // the step's projection rows of segment g
      ks.proj = d.sc.proj + static_cast<size_t>(g) * sr * d.s.qkv_n(), ks.lr = d.sc.lr + static_cast<size_t>(g) * sr * d.s.lr_n();
      k::kda_replay(*d.q, d.s, 1 + g % sr, d.w, d.st, ks, k::KdaSegs{d.seg + static_cast<size_t>(g) * k::kSegRec, k::kSegRec, 0}, from_snap ? d.snap_of() : k::KdaSnap{})
          .wait();
    }
  };
  SegRun before, want;
  const SegRun plain = run_segs(cards, x, sr, 0, parity, &before);
  for (int g = 0; g < kSlots; ++g) {
    if (1 + g % sr == sr) continue;
    for (int c = 0; c < C; ++c) {  // the slot's state back
      const Card &d = cards[c];
      const size_t ns = k::kda_S_elems(d.s), nw = k::kda_win_elems(d.s), sl = static_cast<size_t>(kSeqSlot[g]);
      d.q->memcpy(d.st.S + sl * ns, before.S[c].data() + sl * ns, ns * 4).wait();
      d.q->memcpy(d.st.win + sl * nw, before.win[c].data() + sl * nw, nw * 4).wait();
    }
    replay(g, false);
  }
  segs_states(cards, want);
  for (const int grid : {0, 1}) {
    for (auto &d : cards) d.q->memset(d.snap, 0, kSlots * (k::kda_S_elems(d.s) + k::kda_win_elems(d.s)) * 4).wait();
    SegRun before2, got;
    const SegRun step = run_segs(cards, x, sr, grid, parity, &before2, true);
    bool snap_ok = before2.S == before.S && before2.win == before.win;
    for (int c = 0; c < C; ++c) {
      const Card &d = cards[c];
      const size_t ns = k::kda_S_elems(d.s), nw = k::kda_win_elems(d.s);
      const auto sn = rd(*d.q, d.snap, kSlots * (ns + nw));
      for (size_t sl = 0; sl < kSlots; ++sl)
        snap_ok = snap_ok && std::equal(sn.begin() + sl * (ns + nw), sn.begin() + sl * (ns + nw) + ns, before.S[c].begin() + sl * ns) &&
                  std::equal(sn.begin() + sl * (ns + nw) + ns, sn.begin() + (sl + 1) * (ns + nw), before.win[c].begin() + sl * nw);
    }
    std::snprintf(what, sizeof what, "%s: %d sequences x %d rows, grid %d: the cores' snapshots hold the states before the step (S, conv tail)", tag, kSlots, sr, grid);
    expect(snap_ok, what);
    std::snprintf(what, sizeof what, "%s: %d sequences x %d rows, grid %d: the step with the snapshots gives the bits of the step without (y, out, S, conv tail)", tag, kSlots, sr, grid);
    expect(step == plain, what);
    for (int g = 0; g < kSlots; ++g)
      if (1 + g % sr < sr) replay(g, true);
    segs_states(cards, got);
    std::snprintf(what, sizeof what, "%s: %d sequences x %d rows, grid %d: kda_replay from the snapshot gives the bits of the state back + kda_replay (every slot's S, conv tail)", tag,
                  kSlots, sr, grid);
    expect(want.S != plain.S && got.S == want.S && got.win == want.win, what);
  }
}

// The last test of a case: it leaves the wire's parity as it comes.
void test_segs(std::vector<Card> &cards, const std::vector<float> &x, const char *tag) {
  char what[256];
  int parity = 0;
  for (int sr = 1; sr <= 3; ++sr) {
    const SegRun alone = run_segs(cards, x, sr, kAlone, parity), heads = run_segs(cards, x, sr, 0, parity), grid = run_segs(cards, x, sr, 1, parity);
    std::snprintf(what, sizeof what, "%s: %d sequences x %d row(s), one work-group per head: each sequence's bits of a call of its own (y, out, S, conv tail)", tag, kSlots, sr);
    expect(heads == alone, what);
    std::snprintf(what, sizeof what, "%s: %d sequences x %d row(s), one work-group per (segment, head): the bits of one per head (y, out, S, conv tail)", tag, kSlots, sr);
    expect(grid == heads, what);
  }
  for (int sr = 2; sr <= 3; ++sr) test_inline_save(cards, x, tag, sr, parity);
  for (auto &d : cards)
    if (d.wire.error) expect(rd(*d.q, d.wire.error, 1)[0] == 0, "segments: no timed-out wait");
}

void test_case(xenithium::Fabric &f, const Layer &m, int C, float scale, const Ref &ref, const std::vector<float> &x) {
  std::vector<Card> cards;
  for (int c = 0; c < C; ++c) cards.push_back(make_card(f, c, m, C));
  for (int c = 0; c < C; ++c)
    if (C == 2) {
      cards[c].wire.peer_inbox = cards[1 - c].wire.inbox;
      cards[c].rwire.peer_inbox = cards[1 - c].rwire.inbox;
    }
  char tag[128];
  std::snprintf(tag, sizeof tag, "layer 0, %d card(s), x scale %g", C, scale);
  char what[256];
  const Trace t1 = run(cards, x, decode_steps(1));
  check(tag, cards, ref, t1);
  for (int R : {4, 32}) {
    const Trace tr = run(cards, x, decode_steps(R));
    std::snprintf(what, sizeof what, "%s: steps of %d rows give the bits of 1-row steps (y, out, S)", tag, R);
    expect(tr.y == t1.y && tr.out == t1.out && tr.S == t1.S, what);
  }
  std::snprintf(what, sizeof what, "%s, kda_rows 64", tag);
  const Trace p1 = run(cards, x, {{kTokens, true}});
  check(what, cards, ref, p1);
  const Trace p2 = run(cards, x, {{40, true}, {24, true}});
  std::snprintf(what, sizeof what, "%s: kda_rows 40 + 24 gives the bits of kda_rows 64 (y, out, S)", tag);
  expect(p2.y == p1.y && p2.out == p1.out && p2.S == p1.S, what);
  std::vector<Step> mixed{{40, true}};
  mixed.insert(mixed.end(), 24, Step{1, false});
  std::snprintf(what, sizeof what, "%s, kda_rows 40 then 24 decode steps", tag);
  check(what, cards, ref, run(cards, x, mixed));
  // A verify step's partial acceptance (glm53 Model::spec_recover): the state from before a 4-row step, then kda_replay
  // of the step's first `kept` rows, gives the bits of a step of those rows alone (S and the conv tail).
  const int H = cards[0].s.hidden;
  for (int kept = 1; kept < 4; ++kept) {
    run(cards, x, std::vector<Step>(8, Step{1, false}));  // 8 tokens of history; the wire parity is 0 again
    std::vector<std::vector<float>> s0, w0;
    for (auto &d : cards) s0.push_back(rd(*d.q, d.st.S, k::kda_S_elems(d.s))), w0.push_back(rd(*d.q, d.st.win, k::kda_win_elems(d.s)));
    const auto step = [&](int rows, int parity) {  // tokens 8 .. 8 + rows - 1
      const auto xb = bits(std::vector<float>(x.begin() + static_cast<size_t>(8) * H, x.begin() + static_cast<size_t>(8 + rows) * H));
      for (auto &d : cards) d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
      for (auto &d : cards) k::kda_decode(*d.q, d.s, rows, d.x, d.w, d.st, d.sc, C > 1 ? &d.wire : nullptr, parity, d.out);
      for (auto &d : cards) d.q->wait_and_throw();
    };
    const auto put_back = [&] {
      for (int c = 0; c < C; ++c) {
        cards[c].q->memcpy(cards[c].st.S, s0[c].data(), s0[c].size() * 4).wait();
        cards[c].q->memcpy(cards[c].st.win, w0[c].data(), w0[c].size() * 4).wait();
      }
    };
    const auto state = [&] {
      std::vector<std::vector<float>> v;
      for (auto &d : cards) v.push_back(rd(*d.q, d.st.S, k::kda_S_elems(d.s))), v.push_back(rd(*d.q, d.st.win, k::kda_win_elems(d.s)));
      return v;
    };
    step(kept, 0);
    const auto want = state();
    put_back();
    step(4, 1);
    const bool moved = state() != want;
    put_back();
    for (auto &d : cards) k::kda_replay(*d.q, d.s, kept, d.w, d.st, d.sc).wait();
    std::snprintf(what, sizeof what, "%s: the state before a 4-row step + kda_replay of %d rows gives the bits of a %d-row step (S, conv tail)", tag, kept, kept);
    expect(moved && state() == want, what);
  }
  test_segs(cards, x, tag);
  for (auto &d : cards) free_card(f, d);
}

}  // namespace

int main() {
  try {
    if (!std::ifstream(data_dir() + "/L0/blk.0.attn_q.weight.f32").good()) {
      std::printf("[SKIP] no layer 0 weight dump in %s\n", data_dir().c_str());
      return 0;
    }
    const auto loader = xenithium::l0::Loader::open();
    const bool two = loader.size() > 1;
    xenithium::Fabric f(loader, two ? std::vector<size_t>{0, 1} : std::vector<size_t>{0});
    const Layer m = load_layer(0);
    for (float scale : {1.f, 30.f}) {
      const auto x = make_x(m, scale, 7);
      Ref ref;
      {
        Card one = make_card(f, 0, m, 1);
        ref = run_ref(one, x);
        test_case(f, m, 1, scale, ref, x);
        free_card(f, one);
      }
      if (f.size() > 1) test_case(f, m, 2, scale, ref, x);
      else std::printf("[SKIP] two cards: 1 card visible\n");
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
