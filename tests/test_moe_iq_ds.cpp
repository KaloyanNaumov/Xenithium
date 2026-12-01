// Xenithium · gate moe-iq-ds (GPU): the decode MoE's ESIMD IQ launches (moe_iq.cpp) on DeepSeek-V4.1-Flash's experts
// (ds spec D3): hidden 5120, inter 2304 at TP2 (1,152 per card: 5 down super-blocks per card row, h padded to 1,280),
// types iq1_m (layer 0), iq2_xxs (layer 10), iq2_xxs / iq2_xs (layer 23), iq2_xs (layer 39). Data: $XEN_DS_IQ_DATA
// (made by tools/extract_iq_ds.py of session 82b6443d): 2 experts per layer and 32 rows of x.
// One device runs card 0's and card 1's blobs (MoeShape::card 0, then 1) and adds the two partials, then compares with
// moe_iq_ref's y. Steps of 1 and 8 rows (shapes 4 and 8). 7 slots: 6 over the 2 experts with different row masks,
// slot 6 a host-pool expert (null blob: its partial must stay untouched). h is filled with 7 before each card's run,
// so a pad column that gate_up does not zero changes y. Every lookup / sign / tile variant.
// Bounds (NMSE over every computed row): y <= 2.5e-4 vs moe_iq_ref and <= 5e-5 vs ref_q8 (the same math with the
// kernels' int8 rounding of x and h). The brief's 1e-4 is below the int8 floor: --q8-host gives 1.31e-4 to 1.67e-4
// for the rounding alone (GLM's moe-iq uses 2.5e-4 too). Every variant's y <= 1e-9 vs the default's.
// --q8-host (no GPU): the NMSE of the int8 rounding alone vs moe_iq_ref.
// --bench [layer]: gate_up + down (each with its pre-quant launch), 1 row x 6 experts, every variant. Two sets of 6
// distinct blob copies used in turn, so the L2 cache does not hold a step's weights.
// --bench-decode [layer]: the whole moe_decode of card 0's TP2 half on one device: cards = 1 with inter = 1152 (card
// 0's TP2 blob is bit-equal to a 1-card blob of inter 1152), 384 distinct expert blobs (copies of the 2 test experts),
// bf16 router of random weights (sqrt_softplus_norm, bias, scale 1.5, floor 1e-20), int8 shared expert of 2,304
// columns (the whole shared expert: at TP2 a card computes 1,152 of them), local combine (no wire).
// Device: the first GPU of the SYCL selector (ZE_AFFINITY_MASK picks card B). No data: prints [SKIP] and passes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../src/kernels/moe/moe_iq_launch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;
using bf16 = k::moe_bf16;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr int H = 5120, I = 2304, Ic = I / 2, GB = H / 256, DB = I / 256, kXRows = 32, kTopk = 6, kSlots = 7, kE = 384;
constexpr uint32_t kMagic = 0x45514958;  // "XIQE"
constexpr int kHdrBytes = 128;
constexpr double kBound = 2.5e-4, kBoundQ8 = 5e-5, kBoundVar = 1e-9;
constexpr float kClamp = 10.f;

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? static_cast<size_t>(n) : 0);
  const bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

const char *type_name(k::IqType t) {
  switch (t) {
    case k::IqType::iq2_xxs: return "iq2_xxs";
    case k::IqType::iq2_xs: return "iq2_xs";
    case k::IqType::iq1_m: return "iq1_m";
    default: return "?";
  }
}

// The GGUF bytes of one expert (gate | up | down, whole rows: gate / up 20 blocks, down 9 blocks).
struct Expert {
  k::IqType gu = k::IqType::none, dn = k::IqType::none;
  std::vector<uint8_t> raw;
  uint64_t off[3] = {0, 0, 0};
  const uint8_t *G() const { return raw.data() + off[0]; }
  const uint8_t *U() const { return raw.data() + off[1]; }
  const uint8_t *D() const { return raw.data() + off[2]; }
  int gbs() const { return k::iq_block_bytes(gu); }
  int dbs() const { return k::iq_block_bytes(dn); }
};

bool load_expert(const std::string &dir, int layer, int e, Expert &x) {
  char stem[64];
  std::snprintf(stem, sizeof stem, "/L%02d_e%03d.xiq", layer, e);
  if (!read_file(dir + stem, x.raw) || x.raw.size() < kHdrBytes) return false;
  uint32_t h32[14];
  uint64_t h64[9];
  std::memcpy(h32, x.raw.data(), sizeof h32);
  std::memcpy(h64, x.raw.data() + 56, sizeof h64);
  if (h32[0] != kMagic || h32[10] != H || h32[11] != I) return false;
  x.gu = static_cast<k::IqType>(h32[6]);
  x.dn = static_cast<k::IqType>(h32[7]);
  for (int i = 0; i < 3; ++i) x.off[i] = h64[3 + i];
  return x.off[2] + h64[2] == x.raw.size();
}

// The card blob of card c: gate and up rows c x 1152 .. + 1151, and of every down row the 5 blocks from dn_first(c).
std::vector<uint8_t> card_blob(const Expert &e, const k::IqBlobLayout &l, int c) {
  std::vector<uint8_t> b(l.stride, 0);
  const size_t gub = static_cast<size_t>(Ic) * l.gu_row_bytes();
  std::memcpy(b.data() + l.gate, e.G() + static_cast<size_t>(c) * Ic * GB * e.gbs(), gub);
  std::memcpy(b.data() + l.up, e.U() + static_cast<size_t>(c) * Ic * GB * e.gbs(), gub);
  for (int n = 0; n < H; ++n)
    std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), e.D() + (static_cast<size_t>(n) * DB + l.dn_first(c)) * e.dbs(),
                l.dn_row_bytes());
  return b;
}

std::vector<float> read_x(const std::string &dir, int layer) {
  char stem[32];
  std::snprintf(stem, sizeof stem, "/L%02d.x", layer);
  std::vector<uint8_t> b;
  if (!read_file(dir + stem, b) || b.size() != static_cast<size_t>(kXRows) * H * 4) return {};
  std::vector<float> x(static_cast<size_t>(kXRows) * H);
  std::memcpy(x.data(), b.data(), b.size());
  return x;
}

k::MoeShape ds_shape() {
  k::MoeShape s;
  s.hidden = H, s.inter = I, s.experts = kE, s.topk = kTopk, s.shared_inter = I;
  s.cards = 2, s.tp = true, s.iq = true, s.act_clamp = kClamp;
  return s;
}

std::string cfg_name(const k::IqConfig &c) {
  char b[64];
  std::snprintf(b, sizeof b, "%d,%d,%d,%d,%d", c.lookup, c.signs, c.rows, c.nb, c.groups);
  return b;
}

// The variants of a type (lookup 1 / 3 only for iq1_m: it has no sign bits).
std::vector<k::IqConfig> gu_cfgs(k::IqType t) {
  if (t == k::IqType::iq1_m) return {{}, {1, 1}, {0, 0, 16}};
  return {{}, {1, 1}, {2, 1}, {3, 1}, {1, 2}, {3, 2}, {4, 2}, {0, 0, 16}};
}
std::vector<k::IqConfig> dn_cfgs(k::IqType t) {
  std::vector<k::IqConfig> v = t == k::IqType::iq1_m ? std::vector<k::IqConfig>{{}, {3, 1}}
                                                     : std::vector<k::IqConfig>{{}, {1, 1}, {1, 2}, {2, 1}, {3, 1}, {3, 2}, {4, 2}};
  // The lookup / sign variants run 8 rows per work-item. Geometry: rows 2 (default) / 4 / 8, groups 4 (default) / 2 / 8 / 16.
  const std::vector<k::IqConfig> geo = {{0, 0, 0, 0, 2}, {0, 0, 0, 0, 8}, {0, 0, 0, 0, 16}, {0, 0, 4}, {0, 0, 4, 0, 8},
                                        {0, 0, 8}, {0, 0, 8, 0, 2}, {0, 0, 8, 0, 8}};
  v.insert(v.end(), geo.begin(), geo.end());
  return v;
}

// ---- moe_iq_ref with int8 activations (groups of 32: the kernels' rule) --------------------------------------------
void quant_groups(float *v, int n, int g) {
  for (int b = 0; b < n; b += g) {
    float amax = 0.f;
    for (int i = 0; i < g; ++i) amax = std::max(amax, std::fabs(v[b + i]));
    if (amax == 0.f) continue;
    const float d = amax * (1.f / 127.f), id = 127.f / amax;
    for (int i = 0; i < g; ++i) v[b + i] = d * std::nearbyint(v[b + i] * id);
  }
}
float bfr(float v) { return static_cast<float>(bf16(v)); }

// moe_iq_ref's math with x and h rounded to int8 in groups of 32. A card's 1,152 h values start a 32-group (card 1's
// window starts with 128 zeros), so the global h in groups of 32 gives the same codes. Card c's down columns: the
// 1,280 values of its 5 blocks, from column c x h_pad.
void ref_q8(const k::IqBlobLayout &l, const k::IqExpertView &c0, const k::IqExpertView &c1, int rows, const float *x, float *y) {
  std::vector<float> xq(static_cast<size_t>(rows) * H), h(static_cast<size_t>(rows) * I), wg(H), wu(H), wd(I), w5(l.dn_k());
  for (size_t i = 0; i < xq.size(); ++i) xq[i] = bfr(x[i]);
  for (int r = 0; r < rows; ++r) quant_groups(xq.data() + static_cast<size_t>(r) * H, H, 32);
  const k::IqExpertView *v[2] = {&c0, &c1};
  const size_t gub = static_cast<size_t>(l.gu_row_bytes());
  const double c = kClamp;
  for (int cd = 0; cd < 2; ++cd)
    for (int j = 0; j < Ic; ++j) {
      k::iq_dequant_row(l.gu, v[cd]->gate + j * gub, wg.data(), H);
      k::iq_dequant_row(l.gu, v[cd]->up + j * gub, wu.data(), H);
      for (int r = 0; r < rows; ++r) {
        const float *xr = xq.data() + static_cast<size_t>(r) * H;
        double ag = 0, au = 0;
        for (int kk = 0; kk < H; ++kk) ag += static_cast<double>(xr[kk]) * wg[kk], au += static_cast<double>(xr[kk]) * wu[kk];
        double gg = bfr(static_cast<float>(ag)), uu = bfr(static_cast<float>(au));
        gg = std::min(gg, c), uu = std::min(std::max(uu, -c), c);
        h[static_cast<size_t>(r) * I + cd * Ic + j] = bfr(static_cast<float>(gg / (1.0 + std::exp(-gg)) * uu));
      }
    }
  for (int r = 0; r < rows; ++r) quant_groups(h.data() + static_cast<size_t>(r) * I, I, 32);
  for (int n = 0; n < H; ++n) {
    for (int cd = 0; cd < 2; ++cd) {
      k::iq_dequant_row(l.dn, v[cd]->down + static_cast<size_t>(n) * v[cd]->dn_stride, w5.data(), l.dn_k());
      std::copy_n(w5.data() + cd * l.h_pad, Ic, wd.data() + cd * Ic);
    }
    for (int r = 0; r < rows; ++r) {
      const float *hr = h.data() + static_cast<size_t>(r) * I;
      double a = 0;
      for (int kk = 0; kk < I; ++kk) a += static_cast<double>(hr[kk]) * wd[kk];
      y[static_cast<size_t>(r) * H + n] = static_cast<float>(a);
    }
  }
}

double nmse_of(const float *a, const float *ref, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d, den += static_cast<double>(ref[i]) * ref[i];
  }
  return den > 0 ? num / den : num;
}

const int kLayers[4] = {0, 10, 23, 39};

int run_q8_host(const std::string &dir) {
  for (int layer : kLayers) {
    const std::vector<float> x = read_x(dir, layer);
    Expert ex;
    if (!load_expert(dir, layer, 0, ex) || x.empty()) {
      std::printf("[SKIP] q8-host: no test data for layer %d\n", layer);
      continue;
    }
    const k::IqBlobLayout l = k::iq_tp_layout(H, I, 2, ex.gu, ex.dn);
    const auto b0 = card_blob(ex, l, 0), b1 = card_blob(ex, l, 1);
    const auto v0 = k::iq_view(l, b0.data()), v1 = k::iq_view(l, b1.data());
    for (int rows : {1, 8, 32}) {
      const size_t n = static_cast<size_t>(rows) * H;
      std::vector<float> yref(n), y8(n);
      k::moe_iq_ref(l, v0, v1, kClamp, rows, x.data(), yref.data());
      ref_q8(l, v0, v1, rows, x.data(), y8.data());
      std::printf("q8-host layer %d expert 0 (%s / %s) rows %d: NMSE of int8 x, h (groups of 32) vs moe_iq_ref %.3g\n", layer, type_name(ex.gu),
                  type_name(ex.dn), rows, nmse_of(y8.data(), yref.data(), n));
    }
  }
  return 0;
}

// The device buffers of one shape.
struct Dev {
  sycl::queue &q;
  int kM;
  k::MoeScratch sc;
  bf16 *x = nullptr;
  size_t h_elems = 0, p_elems = 0;
  int HW = 0;
  Dev(sycl::queue &qq, const k::MoeShape &s, int km) : q(qq), kM(km) {
    HW = std::max(s.inter, s.shared_inter);
    const int slots = km * s.topk + 1;
    h_elems = static_cast<size_t>(slots) * km * HW, p_elems = static_cast<size_t>(slots) * km * H;
    sc.route = sycl::malloc_device<k::MoeRoute>(1, q);
    sc.h = sycl::malloc_device<bf16>(h_elems, q);
    sc.partial = sycl::malloc_device<float>(p_elems, q);
    x = sycl::malloc_device<bf16>(static_cast<size_t>(km) * H, q);
  }
  ~Dev() { sycl::free(sc.route, q), sycl::free(sc.h, q), sycl::free(sc.partial, q), sycl::free(x, q); }
};

void set_x(Dev &d, const std::vector<float> &x, int rows) {
  std::vector<bf16> xb(static_cast<size_t>(d.kM) * H, bf16(0.f));
  for (size_t i = 0; i < static_cast<size_t>(rows) * H; ++i) xb[i] = bf16(x[i]);
  d.q.memcpy(d.x, xb.data(), xb.size() * sizeof(bf16)).wait();
}

// ---- the test ------------------------------------------------------------------------------------------------------
int run_test(sycl::queue &q, const std::string &dir) {
  const int exps[2] = {0, 200}, steps[2] = {1, 8};
  bool any = false;
  for (int layer : kLayers) {
    Expert ex[2];
    const std::vector<float> x = read_x(dir, layer);
    if (!load_expert(dir, layer, exps[0], ex[0]) || !load_expert(dir, layer, exps[1], ex[1]) || x.empty()) {
      std::printf("[SKIP] layer %d: no test data in %s\n", layer, dir.c_str());
      continue;
    }
    any = true;
    k::MoeShape s = ds_shape();
    k::MoeWeights w;
    w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
    std::vector<float> yref[2], yq8[2];
    for (int e = 0; e < 2; ++e) {
      const auto b0 = card_blob(ex[e], w.iq, 0), b1 = card_blob(ex[e], w.iq, 1);
      const auto v0 = k::iq_view(w.iq, b0.data()), v1 = k::iq_view(w.iq, b1.data());
      yref[e].resize(static_cast<size_t>(8) * H);
      yq8[e].resize(yref[e].size());
      k::moe_iq_ref(w.iq, v0, v1, kClamp, 8, x.data(), yref[e].data());
      ref_q8(w.iq, v0, v1, 8, x.data(), yq8[e].data());
    }
    uint8_t *blob[2][2];
    for (int c = 0; c < 2; ++c)
      for (int e = 0; e < 2; ++e) {
        const auto b = card_blob(ex[e], w.iq, c);
        blob[c][e] = sycl::malloc_device<uint8_t>(b.size(), q);
        q.memcpy(blob[c][e], b.data(), b.size()).wait();
      }
    std::printf("layer %d: gate/up %s, down %s (dn_nb %d, h_pad %d)\n", layer, type_name(w.iq.gu), type_name(w.iq.dn), w.iq.dn_nb(), w.iq.h_pad);
    for (int rows : steps) {
      const int kM = rows <= 4 ? 4 : 8;
      Dev d(q, s, kM);
      set_x(d, x, rows);
      // 7 slots: expert u % 2; slot u takes row r when (r + u) % 3 != 2 (every row when rows == 1); slot 6 = pool
      k::MoeRoute rt{};
      rt.count = kSlots;
      uint32_t mask[kSlots];
      for (int u = 0; u < kSlots; ++u) {
        mask[u] = 0;
        for (int r = 0; r < rows; ++r)
          if (rows == 1 || (r + u) % 3 != 2) mask[u] |= 1u << r;
        rt.mask[u] = mask[u];
        rt.expert[u] = exps[u % 2];
      }
      int pad_bad = 0;
      auto run = [&](const k::IqConfig &gc, const k::IqConfig &dc, std::vector<float> &part) {
        part.assign(d.p_elems, 0.f);
        std::vector<float> one(d.p_elems);
        std::vector<bf16> hb(static_cast<size_t>(kSlots - 1) * kM * d.HW);
        for (int c = 0; c < 2; ++c) {
          s.card = c;
          for (int u = 0; u < kSlots; ++u) rt.blob[u] = u == kSlots - 1 ? nullptr : blob[c][u % 2];
          q.memcpy(d.sc.route, &rt, sizeof rt).wait();
          q.fill(d.sc.partial, 7.f, d.p_elems).wait();  // the pool slot must keep this
          q.fill(d.sc.h, bf16(7.f), d.h_elems).wait();  // a pad column not zeroed by gate_up would change y
          k::moe_iq_gate_up(q, s, kM, rows, d.x, w, d.sc, kSlots, gc);
          k::moe_iq_down(q, s, kM, rows, w, d.sc, kSlots, dc);
          q.wait();
          q.memcpy(one.data(), d.sc.partial, d.p_elems * 4).wait();
          for (size_t i = 0; i < d.p_elems; ++i) part[i] += one[i];
          q.memcpy(hb.data(), d.sc.h, hb.size() * sizeof(bf16)).wait();
          const int pad_at = c == 0 ? Ic : 0;
          for (int u = 0; u < kSlots - 1; ++u)
            for (int r = 0; r < rows; ++r)
              if (mask[u] >> r & 1u)
                for (int j = 0; j < w.iq.h_pad; ++j) pad_bad += static_cast<float>(hb[(static_cast<size_t>(u) * kM + r) * d.HW + pad_at + j]) != 0.f;
        }
        s.card = 0;
      };
      auto score = [&](const std::vector<float> &part, const char *what) {
        double num = 0, den = 0, num8 = 0, den8 = 0;
        bool pool_ok = true;
        for (int u = 0; u < kSlots; ++u)
          for (int r = 0; r < rows; ++r) {
            if (!(mask[u] >> r & 1u)) continue;
            const float *p = part.data() + (static_cast<size_t>(u) * kM + r) * H;
            if (u == kSlots - 1) {
              for (int n = 0; n < H; ++n) pool_ok &= p[n] == 14.f;
              continue;
            }
            const float *y = yref[u % 2].data() + static_cast<size_t>(r) * H, *y8 = yq8[u % 2].data() + static_cast<size_t>(r) * H;
            for (int n = 0; n < H; ++n) {
              const double df = static_cast<double>(p[n]) - y[n], d8 = static_cast<double>(p[n]) - y8[n];
              num += df * df, den += static_cast<double>(y[n]) * y[n];
              num8 += d8 * d8, den8 += static_cast<double>(y8[n]) * y8[n];
            }
          }
        const double nmse = den > 0 ? num / den : num, nmse8 = den8 > 0 ? num8 / den8 : num8;
        CHECK(nmse8 <= kBoundQ8 && std::isfinite(nmse8), "layer %d rows %d %s: NMSE vs the int8-activation reference %.3g > %.0e", layer, rows, what, nmse8,
              kBoundQ8);
        CHECK(nmse <= kBound && std::isfinite(nmse), "layer %d rows %d %s: NMSE %.3g > %.0e", layer, rows, what, nmse, kBound);
        CHECK(pool_ok, "layer %d rows %d %s: the pool slot's partial changed", layer, rows, what);
        CHECK(pad_bad == 0, "layer %d rows %d %s: %d h pad values are not 0", layer, rows, what, pad_bad);
        pad_bad = 0;
        return std::pair<double, double>{nmse, nmse8};
      };
      auto check_var = [&](const std::vector<float> &part, const std::vector<float> &def, const char *what) {
        double num = 0, den = 0;
        for (int u = 0; u < kSlots - 1; ++u)
          for (int r = 0; r < rows; ++r) {
            if (!(mask[u] >> r & 1u)) continue;
            const size_t o = (static_cast<size_t>(u) * kM + r) * H;
            for (int n = 0; n < H; ++n) {
              const double df = static_cast<double>(part[o + n]) - def[o + n];
              num += df * df, den += static_cast<double>(def[o + n]) * def[o + n];
            }
          }
        const double nm = den > 0 ? num / den : num;
        CHECK(nm <= kBoundVar && std::isfinite(nm), "layer %d rows %d %s: y vs the default variant's y NMSE %.3g > %.0e", layer, rows, what, nm, kBoundVar);
        return nm;
      };
      std::vector<float> part, def;
      for (const auto &gc : gu_cfgs(w.iq.gu)) {
        run(gc, {}, part);
        const std::string what = "gate_up " + cfg_name(gc);
        const auto e = score(part, what.c_str());
        double nv = 0;
        if (def.empty()) def = part;
        else nv = check_var(part, def, what.c_str());
        std::printf("  rows %d  gate_up %-11s down default    NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, cfg_name(gc).c_str(), e.first,
                    e.second, nv);
      }
      const auto dcs = dn_cfgs(w.iq.dn);
      for (size_t i = 1; i < dcs.size(); ++i) {
        run({}, dcs[i], part);
        const std::string what = "down " + cfg_name(dcs[i]);
        const auto e = score(part, what.c_str());
        const double nv = check_var(part, def, what.c_str());
        std::printf("  rows %d  gate_up default    down %-11s NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, cfg_name(dcs[i]).c_str(), e.first,
                    e.second, nv);
      }
      {  // XEN_IQ_PREQ=0: the work-items quantise x and h themselves (the same rule, so the same bits)
        setenv("XEN_IQ_PREQ", "0", 1);
        run({}, {}, part);
        unsetenv("XEN_IQ_PREQ");
        const auto e = score(part, "XEN_IQ_PREQ=0");
        const double nv = check_var(part, def, "XEN_IQ_PREQ=0");
        std::printf("  rows %d  XEN_IQ_PREQ=0 (work-items quantise)  NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, e.first, e.second, nv);
      }
    }
    for (auto &bc : blob)
      for (auto *b : bc) sycl::free(b, q);
  }
  if (!any) {
    std::printf("[SKIP] moe-iq-ds: no test data\n");
    return 0;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// ---- the benches ---------------------------------------------------------------------------------------------------
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}
double ev_t0(const sycl::event &e) { return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_start>()); }
double ev_t1(const sycl::event &e) { return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_end>()); }
int bench_iters() { return std::getenv("XEN_IQ_BENCH_ITERS") ? std::atoi(std::getenv("XEN_IQ_BENCH_ITERS")) : 100; }

int run_bench(sycl::queue &q, const std::string &dir, int layer) {
  Expert ex[2];
  const std::vector<float> x = read_x(dir, layer);
  if (!load_expert(dir, layer, 0, ex[0]) || !load_expert(dir, layer, 200, ex[1]) || x.empty()) {
    std::printf("[SKIP] bench: no test data for layer %d\n", layer);
    return 0;
  }
  const k::MoeShape s = ds_shape();
  k::MoeWeights w;
  w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
  std::printf("bench layer %d: gate/up %s, down %s, card blob %zu bytes, card 0, 1 row x 6 experts\n", layer, type_name(w.iq.gu), type_name(w.iq.dn), w.iq.bytes);
  constexpr int kSets = 2, kN = kTopk;
  std::vector<uint8_t *> blobs;
  for (int i = 0; i < kSets * kN; ++i) {
    const auto b = card_blob(ex[i % 2], w.iq, 0);
    blobs.push_back(sycl::malloc_device<uint8_t>(b.size(), q));
    q.memcpy(blobs.back(), b.data(), b.size()).wait();
  }
  const int kM = 4, rows = 1, iters = bench_iters();
  Dev d(q, s, kM);
  set_x(d, x, rows);
  k::MoeRoute rt[kSets];
  for (int set = 0; set < kSets; ++set) {
    rt[set] = k::MoeRoute{};
    rt[set].count = kN;
    for (int u = 0; u < kN; ++u) rt[set].blob[u] = blobs[set * kN + u], rt[set].mask[u] = 1u;
  }
  k::MoeRoute *drt = sycl::malloc_device<k::MoeRoute>(kSets, q);
  q.memcpy(drt, rt, sizeof rt).wait();
  auto time = [&](const k::IqConfig &gc, const k::IqConfig &dc, double &tg, double &td) {
    std::vector<double> g, dn;
    for (int it = -10; it < iters; ++it) {
      k::MoeScratch sc = d.sc;
      sc.route = drt + (it & 1);
      sycl::event pg, pd;
      const sycl::event eg = k::moe_iq_gate_up(q, s, kM, rows, d.x, w, sc, kN, gc, &pg);
      sycl::event ed = k::moe_iq_down(q, s, kM, rows, w, sc, kN, dc, &pd);
      ed.wait();
      if (it >= 0) g.push_back(ev_t1(eg) - ev_t0(pg)), dn.push_back(ev_t1(ed) - ev_t0(pd));
    }
    tg = median(g) / 1e3, td = median(dn) / 1e3;
  };
  double tg0 = 0, td0 = 0, best_g = 1e30, best_d = 1e30;
  std::string bg, bd;
  for (const auto &gc : gu_cfgs(w.iq.gu)) {
    double tg, td;
    time(gc, {}, tg, td);
    if (gc.lookup == 0 && gc.rows == 0) tg0 = tg, td0 = td;
    if (tg < best_g) best_g = tg, bg = cfg_name(gc);
    std::printf("  gate_up %-11s %8.1f us   (down default %8.1f us)\n", cfg_name(gc).c_str(), tg, td);
  }
  const auto dcs = dn_cfgs(w.iq.dn);
  for (size_t i = 0; i < dcs.size(); ++i) {
    double tg, td;
    time({}, dcs[i], tg, td);
    if (td < best_d) best_d = td, bd = cfg_name(dcs[i]);
    if (i) std::printf("  down    %-11s %8.1f us\n", cfg_name(dcs[i]).c_str(), td);
  }
  std::printf("  default gate_up + down: %.1f us. Fastest: gate_up %s %.1f + down %s %.1f = %.1f us (each with its pre-quant launch)\n", tg0 + td0,
              bg.c_str(), best_g, bd.c_str(), best_d, best_g + best_d);
  {
    setenv("XEN_IQ_PREQ", "0", 1);
    double tg, td;
    time({}, {}, tg, td);
    unsetenv("XEN_IQ_PREQ");
    std::printf("  XEN_IQ_PREQ=0 (work-items quantise): gate_up %.1f + down %.1f = %.1f us\n", tg, td, tg + td);
  }
  sycl::free(drt, q);
  for (auto *b : blobs) sycl::free(b, q);
  return 0;
}

// The whole moe_decode of card 0's TP2 half on one device (see the header).
int run_bench_decode(sycl::queue &q, const std::string &dir, int layer) {
  Expert ex[2];
  const std::vector<float> x = read_x(dir, layer);
  if (!load_expert(dir, layer, 0, ex[0]) || !load_expert(dir, layer, 200, ex[1]) || x.empty()) {
    std::printf("[SKIP] bench-decode: no test data for layer %d\n", layer);
    return 0;
  }
  std::vector<void *> mem;
  auto dev = [&](size_t bytes) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    mem.push_back(p);
    return p;
  };
  auto up = [&](const void *src, size_t bytes) {
    void *p = dev(bytes);
    q.memcpy(p, src, bytes).wait();
    return p;
  };
  constexpr int SI = I;
  k::MoeShape s;
  s.hidden = H, s.inter = Ic, s.experts = kE, s.topk = kTopk, s.shared_inter = SI;
  s.cards = 1, s.card = 0, s.tp = true, s.iq = true, s.act_clamp = kClamp;
  s.route = k::MoeRouteMode::sqrt_softplus_norm, s.route_scale = 1.5f, s.route_floor = 1e-20f, s.route_bias = true, s.shared_gate = false;
  k::MoeWeights w;
  w.iq = k::iq_tp_layout(H, Ic, 1, ex[0].gu, ex[0].dn);
  const k::IqBlobLayout l2 = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
  if (l2.gate != w.iq.gate || l2.up != w.iq.up || l2.down != w.iq.down || l2.bytes != w.iq.bytes || l2.dn_nb() != w.iq.dn_nb() || l2.h_pad != w.iq.h_pad)
    throw std::runtime_error("card 0's TP2 layout differs from the 1-card layout of inter 1152");
  std::vector<const uint8_t *> table(kE);
  for (int e = 0; e < kE; ++e) {
    const auto b = card_blob(ex[e % 2], l2, 0);
    table[e] = static_cast<const uint8_t *>(up(b.data(), b.size()));
  }
  w.blobs = static_cast<const uint8_t *const *>(up(table.data(), kE * sizeof(void *)));
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> rbits(static_cast<size_t>(kE) * H);
  for (auto &v : rbits) {
    const bf16 b(nd(rng));
    std::memcpy(&v, &b, 2);
  }
  std::vector<uint16_t> rp(k::dense_packed_elems(kE, H));
  k::pack_dense_bf16(rbits.data(), kE, H, rp.data());
  w.router = k::DenseWeights{up(rp.data(), rp.size() * 2), nullptr, k::DenseKind::bf16, kE, H};
  std::uniform_real_distribution<float> ub(0.f, 0.05f);
  std::vector<float> bias(kE);
  for (auto &v : bias) v = ub(rng);
  w.route_bias = static_cast<const float *>(up(bias.data(), kE * 4));
  auto i8 = [&](int n, int kk) {
    std::uniform_int_distribution<int> uc(-127, 127);
    std::vector<int8_t> codes(static_cast<size_t>(n) * kk), packed(k::dense_packed_elems(n, kk));
    for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
    std::vector<float> sc(n, 0.0006f);
    return k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(sc.data(), sc.size() * 4)), k::DenseKind::i8, n, kk};
  };
  w.shared_gu = i8(2 * SI, H);
  w.shared_down = i8(H, SI);
  k::MoeScratch sc;
  sc.logits = static_cast<float *>(dev(static_cast<size_t>(kXRows) * kE * 4));
  sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
  sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(s) * 2));
  sc.partial = static_cast<float *>(dev(k::moe_partial_elems(s) * 4));
  std::vector<bf16> xb(static_cast<size_t>(kXRows) * H);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16(x[i]);
  const bf16 *dx = static_cast<const bf16 *>(up(xb.data(), xb.size() * 2));
  bf16 *out = static_cast<bf16 *>(dev(static_cast<size_t>(kXRows) * H * 2));
  const int iters = bench_iters();
  std::printf("bench-decode layer %d (%s / %s): card 0's TP2 half (cards 1, inter %d), %d blobs, shared %d (whole), local combine\n", layer,
              type_name(w.iq.gu), type_name(w.iq.dn), Ic, kE, SI);
  for (int rows : {1, 4}) {
    std::vector<double> span, router, route, comb, rgu, sgu, rdn, sdn;
    for (int it = -10; it < iters; ++it) {
      const bf16 *xi = dx + static_cast<size_t>((it + 10) % (kXRows - rows + 1)) * H;  // a different x row each step: the route changes
      const k::MoeEvents e = k::moe_decode(q, s, rows, xi, w, sc, nullptr, 0, out, 0, 0, nullptr);
      q.wait();
      if (it < 0) continue;
      span.push_back(ev_t1(e.combine) - ev_t0(e.router));
      router.push_back(ev_t1(e.router) - ev_t0(e.router));
      route.push_back(ev_t1(e.route) - ev_t0(e.route));
      comb.push_back(ev_t1(e.combine) - ev_t0(e.combine));
      // iq: e.gate_up / e.down are the shared slot's launches. The routed IQ launches (with their pre-quant) run before each.
      rgu.push_back(ev_t0(e.gate_up) - ev_t1(e.route));
      sgu.push_back(ev_t1(e.gate_up) - ev_t0(e.gate_up));
      rdn.push_back(ev_t0(e.down) - ev_t1(e.gate_up));
      sdn.push_back(ev_t1(e.down) - ev_t0(e.down));
    }
    std::printf("  rows %d: span %.1f us (router %.1f, route %.1f, combine %.1f; medians)\n", rows, median(span) / 1e3, median(router) / 1e3,
                median(route) / 1e3, median(comb) / 1e3);
    std::printf("          routed gate_up %.1f, shared gate_up %.1f, routed down %.1f, shared down %.1f (routed: with pre-quant and gaps)\n",
                median(rgu) / 1e3, median(sgu) / 1e3, median(rdn) / 1e3, median(sdn) / 1e3);
  }
  for (void *p : mem) sycl::free(p, q);
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  const char *env = std::getenv("XEN_DS_IQ_DATA");
  const std::string dir = env && *env ? env : "/srv/storage4b/coordinator-data/xen-ds-82b6443d/testdata/iq";
  if (argc > 1 && std::string(argv[1]) == "--q8-host") return run_q8_host(dir);  // before the queue: no GPU
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  try {
    if (argc > 1 && std::string(argv[1]) == "--bench-decode") return run_bench_decode(q, dir, argc > 2 ? std::atoi(argv[2]) : 0);
    if (argc > 1 && std::string(argv[1]) == "--bench") return run_bench(q, dir, argc > 2 ? std::atoi(argv[2]) : 39);
    return run_test(q, dir);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
}
