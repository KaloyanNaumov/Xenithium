// Xenithium · gate moe-iq-host: the IQ expert host reference of the GLM-5.3-Flash port (kernels/moe/moe_iq.hpp, spec 6.2).
// Written for this engine. Host only, on real GLM experts (raw GGUF bytes and gguf-py values made by the extractor
// tools/extract_iq.py of session e7f654ad; folder $XEN_GLM_IQ_DATA). Checks:
//   1. iq_dequant_row == gguf-py's dequantize, bit for bit in fp32, on all extracted rows (iq2_xxs, iq2_s, iq3_xxs,
//      iq4_xs from UD-IQ2_XXS, or iq3_s, iq4_xs, q6_k from UD-IQ4_XS; 2 experts of layers 3, 11, 12 and 44).
//   2. moe_iq_ref gives the same y bits for the card blobs (iq_tp_layout, gathered at the spec 5.2 addresses) and for
//      the GGUF bytes in place (dn_stride = 8 blocks), rows 1, 4 and 32, act_clamp 10.
//   3. moe_iq_ref against a plain computation (full fp32 matrices from whole GGUF rows, double sums, the same bf16
//      rounding points): rel L2 and max-norm relative difference <= 1e-6. Also with x scaled so that some |g| or |u|
//      exceed 10: the clamp changes y, and the clamped y still meets the bound.
//   0. The launch shapes of moe_iq.cpp's decode kernels (moe_iq.hpp's inline rules; no data needed): passes by live row
//      count, the 6R grid over the hot list, the down row groups, the h row's pre-quantised record.
// No data: prints [SKIP] for checks 1-3 and passes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace k = xenithium::kernels;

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

constexpr int H = 4096, I = 2048, Ic = I / 2, kXRows = 32;
constexpr uint32_t kMagic = 0x45514958;  // "XIQE"
constexpr int kHdrBytes = 128;
// Rows of the .ref file (extract_iq.py): gate 0-63, gate 1024-1087, up 0-63 (k = 4096); down 0-63, 4000-4095 (k = 2048).
const int kGateRef[2][2] = {{0, 64}, {1024, 1088}}, kUpRef[1][2] = {{0, 64}}, kDownRef[2][2] = {{0, 64}, {4000, 4096}};
// Bound of check 3. Both sides use the same rounding points and double sums in the same k order; an fp32 x fp32 product
// is exact in double, so a contraction cannot change a sum. The expected difference is 0. A wrong row, block, card or
// k range gives an O(1) difference. 1e-6 leaves room for a 1-ulp fp32 flip of y only.
constexpr double kPlainBound = 1e-6;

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

float bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

const char *type_name(k::IqType t) {
  switch (t) {
    case k::IqType::iq2_xxs: return "iq2_xxs";
    case k::IqType::iq2_s: return "iq2_s";
    case k::IqType::iq3_xxs: return "iq3_xxs";
    case k::IqType::iq3_s: return "iq3_s";
    case k::IqType::iq4_xs: return "iq4_xs";
    case k::IqType::q6_k: return "q6_k";
    default: return "?";
  }
}

struct Expert {
  int layer = 0, expert = 0;
  k::IqType gu = k::IqType::none, dn = k::IqType::none;
  std::vector<uint8_t> raw;  // header + gate | up | down (the GGUF bytes of this expert)
  std::vector<float> ref;    // gguf-py values
  uint64_t gate_bytes = 0, down_bytes = 0, off[3] = {0, 0, 0};
  const uint8_t *G() const { return raw.data() + off[0]; }
  const uint8_t *U() const { return raw.data() + off[1]; }
  const uint8_t *D() const { return raw.data() + off[2]; }
  int gbs() const { return k::iq_block_bytes(gu); }
  int dbs() const { return k::iq_block_bytes(dn); }
};

bool load_expert(const std::string &dir, int layer, int e, Expert &x) {
  char stem[64];
  std::snprintf(stem, sizeof stem, "/L%02d_e%03d", layer, e);
  if (!read_file(dir + stem + ".xiq", x.raw)) return false;
  std::vector<uint8_t> rb;
  if (!read_file(dir + stem + ".ref", rb)) return false;
  uint32_t h32[14];
  uint64_t h64[9];
  if (x.raw.size() < kHdrBytes) return false;
  std::memcpy(h32, x.raw.data(), sizeof h32);
  std::memcpy(h64, x.raw.data() + 56, sizeof h64);
  CHECK(h32[0] == kMagic && h32[1] == 1 && static_cast<int>(h32[2]) == layer && static_cast<int>(h32[3]) == e && h32[10] == H && h32[11] == I &&
            h32[12] == kHdrBytes,
        "%s.xiq: header", stem + 1);
  x.layer = layer, x.expert = e;
  x.gu = static_cast<k::IqType>(h32[6]);
  x.dn = static_cast<k::IqType>(h32[7]);
  x.gate_bytes = h64[0], x.down_bytes = h64[2];
  for (int i = 0; i < 3; ++i) x.off[i] = h64[3 + i];
  CHECK(static_cast<int>(h32[8]) == x.gbs() && static_cast<int>(h32[9]) == x.dbs(), "%s.xiq: block bytes", stem + 1);
  CHECK(x.gate_bytes == static_cast<uint64_t>(I) * (H / 256) * x.gbs() && h64[1] == x.gate_bytes && x.down_bytes == static_cast<uint64_t>(H) * (I / 256) * x.dbs() &&
            x.off[2] + x.down_bytes == x.raw.size(),
        "%s.xiq: sizes", stem + 1);
  const size_t nref = (128 + 64) * static_cast<size_t>(H) + 160 * static_cast<size_t>(I);
  CHECK(rb.size() == nref * 4, "%s.ref: %zu bytes, want %zu", stem + 1, rb.size(), nref * 4);
  if (rb.size() != nref * 4 || x.off[2] + x.down_bytes != x.raw.size()) return false;
  x.ref.resize(nref);
  std::memcpy(x.ref.data(), rb.data(), rb.size());
  return true;
}

// 1. iq_dequant_row against gguf-py: returns the count of rows that differ.
int check_dequant(const Expert &e, int &rows_checked) {
  const size_t gr = static_cast<size_t>(H / 256) * e.gbs(), dr = static_cast<size_t>(I / 256) * e.dbs();
  std::vector<float> buf(H);
  const float *ref = e.ref.data();
  int bad = 0;
  auto one = [&](k::IqType t, const uint8_t *src, int n, const char *what, int row) {
    k::iq_dequant_row(t, src, buf.data(), n);
    ++rows_checked;
    if (std::memcmp(buf.data(), ref, static_cast<size_t>(n) * 4) != 0) {
      if (bad++ < 3) {
        int j = 0;
        while (j < n && std::memcmp(&buf[j], &ref[j], 4) == 0) ++j;
        std::printf("  L%d e%d %s row %d (%s): first difference at k %d: %.9g vs gguf-py %.9g\n", e.layer, e.expert, what, row, type_name(t), j, buf[j],
                    ref[j]);
      }
    }
    ref += n;
  };
  for (auto &rg : kGateRef)
    for (int r = rg[0]; r < rg[1]; ++r) one(e.gu, e.G() + r * gr, H, "gate", r);
  for (auto &rg : kUpRef)
    for (int r = rg[0]; r < rg[1]; ++r) one(e.gu, e.U() + r * gr, H, "up", r);
  for (auto &rg : kDownRef)
    for (int r = rg[0]; r < rg[1]; ++r) one(e.dn, e.D() + r * dr, I, "down", r);
  return bad;
}

// The card blob of card c, gathered at the spec 5.2 addresses (relative to the expert's start).
std::vector<uint8_t> card_blob(const Expert &e, const k::IqBlobLayout &l, int c) {
  std::vector<uint8_t> b(l.stride, 0);
  const size_t gub = static_cast<size_t>(Ic) * l.gu_row_bytes();
  std::memcpy(b.data() + l.gate, e.G() + static_cast<size_t>(c) * Ic * 16 * e.gbs(), gub);
  std::memcpy(b.data() + l.up, e.U() + static_cast<size_t>(c) * Ic * 16 * e.gbs(), gub);
  for (int n = 0; n < H; ++n)
    std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), e.D() + (static_cast<size_t>(n) * 8 + 4 * c) * e.dbs(), 4 * e.dbs());
  return b;
}

// The GGUF bytes in place.
k::IqExpertView gguf_view(const Expert &e, int c) {
  k::IqExpertView v;
  v.gate = e.G() + static_cast<size_t>(c) * Ic * 16 * e.gbs();
  v.up = e.U() + static_cast<size_t>(c) * Ic * 16 * e.gbs();
  v.down = e.D() + 4 * c * e.dbs();
  v.dn_stride = static_cast<uint32_t>(8 * e.dbs());
  return v;
}

// 3. the plain computation: full matrices from whole GGUF rows (gate / up 16 blocks, down 8 blocks).
struct Plain {
  std::vector<float> wg, wu, wd;  // [I][H], [I][H], [H][I]
  explicit Plain(const Expert &e) : wg(static_cast<size_t>(I) * H), wu(wg.size()), wd(static_cast<size_t>(H) * I) {
    for (int r = 0; r < I; ++r) {
      k::iq_dequant_row(e.gu, e.G() + static_cast<size_t>(r) * 16 * e.gbs(), wg.data() + static_cast<size_t>(r) * H, H);
      k::iq_dequant_row(e.gu, e.U() + static_cast<size_t>(r) * 16 * e.gbs(), wu.data() + static_cast<size_t>(r) * H, H);
    }
    for (int n = 0; n < H; ++n) k::iq_dequant_row(e.dn, e.D() + static_cast<size_t>(n) * 8 * e.dbs(), wd.data() + static_cast<size_t>(n) * I, I);
  }
  // y; gmax = the largest |g| or |u| before the clamp; nclamp = the count of g > c or |u| > c
  std::vector<float> run(float c, int rows, const float *x, double &gmax, long &nclamp) const {
    std::vector<float> y(static_cast<size_t>(rows) * H), xb(H), h(I);
    gmax = 0, nclamp = 0;
    for (int r = 0; r < rows; ++r) {
      for (int kk = 0; kk < H; ++kk) xb[kk] = bf16_round(x[static_cast<size_t>(r) * H + kk]);
      for (int i = 0; i < I; ++i) {
        double ag = 0, au = 0;
        for (int kk = 0; kk < H; ++kk) ag += static_cast<double>(xb[kk]) * wg[static_cast<size_t>(i) * H + kk];
        for (int kk = 0; kk < H; ++kk) au += static_cast<double>(xb[kk]) * wu[static_cast<size_t>(i) * H + kk];
        double g = bf16_round(static_cast<float>(ag)), u = bf16_round(static_cast<float>(au));
        gmax = std::max(gmax, std::max(std::fabs(g), std::fabs(u)));
        if (c > 0) {
          nclamp += (g > c) + (std::fabs(u) > c);
          g = std::min<double>(g, c);
          u = std::max<double>(-c, std::min<double>(u, c));
        }
        h[i] = bf16_round(static_cast<float>(g * (1.0 / (1.0 + std::exp(-g))) * u));
      }
      for (int n = 0; n < H; ++n) {
        double a = 0;
        for (int i = 0; i < I; ++i) a += static_cast<double>(h[i]) * wd[static_cast<size_t>(n) * I + i];
        y[static_cast<size_t>(r) * H + n] = static_cast<float>(a);
      }
    }
    return y;
  }
};

void rel_diff(const std::vector<float> &a, const std::vector<float> &ref, double &l2, double &mx) {
  double num = 0, den = 0, dmax = 0, rmax = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d, den += static_cast<double>(ref[i]) * ref[i];
    dmax = std::max(dmax, std::fabs(d)), rmax = std::max(rmax, std::fabs(static_cast<double>(ref[i])));
  }
  l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  mx = rmax > 0 ? dmax / rmax : dmax;
}

// 0. The rules moe_iq.cpp's decode kernels take their launch shapes from.
void launch_shapes() {
  // Passes of a slot with n live rows in the 4-row kernel: (n + 3) / 4 passes; a last pass of 1 row, and of 2 rows with
  // XEN_IQ_ROW2, has that size (no copied rows); every other pass has 4 rows.
  for (int row2 = 0; row2 < 2; ++row2)
    for (int n = 1; n <= 32; ++n) {
      int done = 0, last = 0, passes = 0;
      bool full = true;  // the passes before the last have 4 rows
      while (done < n) {
        full &= done == 0 || last == 4;
        last = k::iq_pass_rows_n(n - done, 4, row2 != 0), done += last, ++passes;
      }
      const int tail = n % 4, want = tail == 1 ? 1 : tail == 2 && row2 ? 2 : 4;
      CHECK(full && last == want && passes == (n + 3) / 4 && done - n == (want == 4 ? (4 - tail) % 4 : 0),
            "passes of %d rows, row2 %d: %d passes, the last of %d rows (want %d), %d copied rows", n, row2, passes, last, want, done - n);
      CHECK(k::iq_pass_rows_n(n, 1, row2 != 0) == 1, "the 1-row kernel's pass at %d rows left", n);
    }
  // The 6R grid: work-group row g takes the hot list's entries g, g + cap, ...: every entry once, for a list shorter
  // than, equal to and longer than the grid.
  for (int rows : {1, 2, 4, 12, 16, 32})
    for (int topk : {6, 8}) {
      const int live = rows * topk, cap = k::iq_grid_rows(live, rows);
      CHECK(cap == std::min(live, 6 * rows), "grid rows of %d slots at %d rows: %d", live, rows, cap);
      for (int hot_n : {0, 1, cap - 1, cap, cap + 1, live}) {
        std::vector<int> seen(static_cast<size_t>(live), 0);
        for (int g = 0; g < cap; ++g)
          for (int hi = g; hi < hot_n; hi += cap) ++seen[hi];
        bool once = true;
        for (int i = 0; i < live; ++i) once &= seen[i] == (i < hot_n ? 1 : 0);
        CHECK(once, "6R grid, %d rows, top-%d, %d hot slots on %d work-group rows: every hot slot once", rows, topk, hot_n, cap);
      }
    }
  CHECK(k::iq_grid_rows(12 * 8, 12) == 72 && k::iq_grid_rows(8, 1) == 6 && k::iq_grid_rows(7, 4) == 7, "6R grid: 72 of 96 rows at 12 rows, 6 of 8 at 1");
  // down's row groups: 16 on GLM's 512-column shard (4 cards), 4 elsewhere and by XEN_IQ_DN; the items of a
  // work-group cover every output row once (n0 = (tile x groups + group) x R).
  CHECK(k::iq_dn_groups(512, 0, 0) == 16 && k::iq_dn_groups(512, 0, 4) == 4 && k::iq_dn_groups(1024, 0, 0) == 4 && k::iq_dn_groups(576, 192, 0) == 4 &&
            k::iq_dn_groups(1024, 0, 8) == 8,
        "down row groups");
  for (int R : {8, 4})
    for (int G : {4, 16}) {
      const int tiles = H / (R * G);
      std::vector<int> seen(H, 0);
      for (int j = 0; j < tiles; ++j)
        for (int g = 0; g < G; ++g)
          for (int r = 0; r < R; ++r) ++seen[(j * G + g) * R + r];
      CHECK(std::count(seen.begin(), seen.end(), 1) == H && H % (R * G) == 0, "down, %d rows x %d groups: every output row once", R, G);
      CHECK(R != 8 || tiles == (G == 16 ? 32 : 128), "down, 8 rows x %d groups: %d work-groups per slot", G, tiles);
    }
  // The h row's pre-quantised record (codes at byte 2 K, scales at 3 K, in a row of 2 HW bytes): GLM on 4 and on 2 cards
  // has room and no padding, so gate_up's epilogue writes it; DeepSeek's padded rows keep the launch.
  const k::IqBlobLayout g4 = k::iq_tp_layout(H, I, 4, k::IqType::iq4_xs, k::IqType::iq4_xs), g2 = k::iq_tp_layout(H, I, 2, k::IqType::iq4_xs, k::IqType::q6_k);
  const k::IqBlobLayout ds = k::iq_tp_layout(H, 2304, 4, k::IqType::iq2_xs, k::IqType::iq2_xs);
  CHECK(g4.dn_k() == 512 && k::iq_h_pq_fused(g4, I) && k::iq_h_pq_fused(g2, I) && !k::iq_h_pq_fused(g2, 1536) && k::iq_h_pq_fits(1024, 1600) && ds.h_pad == 192 &&
            !k::iq_h_pq_fused(ds, 4096),
        "the fused h record: GLM rows only, HW >= 1.5625 K");
}

}  // namespace

int main() {
  launch_shapes();
  const char *env = std::getenv("XEN_GLM_IQ_DATA");
  const std::string dir = env && *env ? env : "/srv/storage4b/coordinator-data/xen-glm-e7f654ad/testdata/iq";
  const int layers[4] = {3, 11, 12, 44}, experts[2] = {0, 200};
  std::map<int, std::vector<float>> xs;  // layer -> x [32][4096]
  std::vector<Expert> ex;
  for (int L : layers) {
    char nm[32];
    std::snprintf(nm, sizeof nm, "/L%02d.x", L);
    std::vector<uint8_t> xb;
    if (!read_file(dir + nm, xb)) continue;
    CHECK(xb.size() == static_cast<size_t>(kXRows) * H * 4, "%s: %zu bytes", nm + 1, xb.size());
    if (xb.size() != static_cast<size_t>(kXRows) * H * 4) continue;
    xs[L].resize(static_cast<size_t>(kXRows) * H);
    std::memcpy(xs[L].data(), xb.data(), xb.size());
    for (int e : experts) {
      Expert x;
      if (load_expert(dir, L, e, x)) ex.push_back(std::move(x));
    }
  }
  if (ex.empty()) {
    std::printf("[SKIP] moe-iq-host: no GLM IQ test data in %s (make it with tools/testdata/extract_iq.py; set XEN_GLM_IQ_DATA)\n", dir.c_str());
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
  }
  std::printf("data: %s, %zu experts\n", dir.c_str(), ex.size());

  // the layouts of spec 5.2's table
  {
    const auto a = k::iq_tp_layout(H, I, 2, k::IqType::iq2_xxs, k::IqType::iq3_xxs);
    const auto b = k::iq_tp_layout(H, I, 2, k::IqType::iq2_xxs, k::IqType::iq4_xs);
    const auto c = k::iq_tp_layout(H, I, 2, k::IqType::iq2_s, k::IqType::iq4_xs);
    CHECK(a.up == 1081344 && a.down == 2162688 && a.bytes == 3768320 && a.stride == 3768320, "layout iq2_xxs + iq3_xxs");
    CHECK(b.up == 1081344 && b.down == 2162688 && b.bytes == 4390912 && b.stride == 4390912, "layout iq2_xxs + iq4_xs");
    CHECK(c.up == 1343488 && c.down == 2686976 && c.bytes == 4915200 && c.stride == 4915200, "layout iq2_s + iq4_xs");
  }

  // 1. dequantisers vs gguf-py
  {
    std::map<int, int> per_layer;
    std::map<std::string, int> per_type;
    for (const Expert &e : ex) {
      int rows = 0;
      const int bad = check_dequant(e, rows);
      CHECK(bad == 0, "L%d e%d: %d of %d rows differ from gguf-py", e.layer, e.expert, bad, rows);
      std::printf("dequant L%02d e%03d (%s, %s): %d rows, %d differ from gguf-py\n", e.layer, e.expert, type_name(e.gu), type_name(e.dn), rows, bad);
      ++per_layer[e.layer];
      ++per_type[type_name(e.gu)];
      ++per_type[type_name(e.dn)];
    }
    CHECK(per_layer[3] >= 2 && per_layer[11] >= 2 && per_layer[12] >= 2, "spec 6.2: 2 experts of layers 3, 11 and 12 (have %d, %d, %d)", per_layer[3],
          per_layer[11], per_layer[12]);
    // UD-IQ2_XXS data has iq2_xxs, iq2_s, iq3_xxs and iq4_xs. UD-IQ4_XS data has iq3_s, iq4_xs and q6_k.
    CHECK((per_type["iq2_xxs"] && per_type["iq2_s"] && per_type["iq3_xxs"] && per_type["iq4_xs"]) || (per_type["iq3_s"] && per_type["iq4_xs"] && per_type["q6_k"]),
          "all types of the file are covered (UD-IQ2_XXS: 4 types, UD-IQ4_XS: 3 types)");
  }

  // 2. card blob == GGUF in place, bit for bit
  for (const Expert &e : ex) {
    const auto l = k::iq_tp_layout(H, I, 2, e.gu, e.dn);
    const auto b0 = card_blob(e, l, 0), b1 = card_blob(e, l, 1);
    const k::IqExpertView vb0 = k::iq_view(l, b0.data()), vb1 = k::iq_view(l, b1.data());
    const k::IqExpertView vg0 = gguf_view(e, 0), vg1 = gguf_view(e, 1);
    const std::vector<float> &x = xs[e.layer];
    for (int rows : {1, 4, 32}) {
      if (rows == 32 && e.expert != experts[0]) continue;  // 32 rows on one expert of each layer (run time)
      std::vector<float> yb(static_cast<size_t>(rows) * H, -1.f), yg(yb.size(), -2.f);
      k::moe_iq_ref(l, vb0, vb1, 10.f, rows, x.data(), yb.data());
      k::moe_iq_ref(l, vg0, vg1, 10.f, rows, x.data(), yg.data());
      const bool same = std::memcmp(yb.data(), yg.data(), yb.size() * 4) == 0;
      double ss = 0;
      for (float v : yb) ss += static_cast<double>(v) * v;
      CHECK(same && ss > 0, "L%d e%d rows %d: card blob y == GGUF in place y (bits), y != 0", e.layer, e.expert, rows);
      std::printf("blob vs gguf L%02d e%03d rows %2d: %s (rms y %.4g)\n", e.layer, e.expert, rows, same ? "bit-equal" : "DIFFERENT",
                  std::sqrt(ss / yb.size()));
    }
  }

  // 3. against the plain computation; the clamp
  for (const Expert &e : ex) {
    if (e.expert != experts[0]) continue;
    const auto l = k::iq_tp_layout(H, I, 2, e.gu, e.dn);
    const k::IqExpertView v0 = gguf_view(e, 0), v1 = gguf_view(e, 1);
    const Plain p(e);
    constexpr int R = 4;
    const std::vector<float> &x = xs[e.layer];
    double gmax = 0, l2 = 0, mx = 0;
    long ncl = 0;
    std::vector<float> y(static_cast<size_t>(R) * H), y0(y.size());
    const auto yp = p.run(10.f, R, x.data(), gmax, ncl);
    k::moe_iq_ref(l, v0, v1, 10.f, R, x.data(), y.data());
    rel_diff(y, yp, l2, mx);
    CHECK(l2 <= kPlainBound && mx <= kPlainBound, "L%d e%d: ref vs plain rel L2 %.3g, max %.3g > %.0e", e.layer, e.expert, l2, mx, kPlainBound);
    std::printf("ref vs plain L%02d e%03d rows %d, c 10: rel L2 %.3g, max-norm rel %.3g; max |g|,|u| %.4g, clamped %ld\n", e.layer, e.expert, R, l2, mx,
                gmax, ncl);
    if (gmax <= 10) {  // no value reaches the clamp: c = 10 and c = 0 give the same bits
      k::moe_iq_ref(l, v0, v1, 0.f, R, x.data(), y0.data());
      CHECK(std::memcmp(y.data(), y0.data(), y.size() * 4) == 0, "L%d e%d: no |g|,|u| > 10, so c = 10 gives the c = 0 bits", e.layer, e.expert);
    }
    // x scaled so that the largest |g| or |u| is about 25: the clamp acts
    const float s = static_cast<float>(25.0 / gmax);
    std::vector<float> xsc(x.begin(), x.begin() + static_cast<size_t>(R) * H);
    for (float &v : xsc) v *= s;
    const auto ypc = p.run(10.f, R, xsc.data(), gmax, ncl);
    k::moe_iq_ref(l, v0, v1, 10.f, R, xsc.data(), y.data());
    k::moe_iq_ref(l, v0, v1, 0.f, R, xsc.data(), y0.data());
    rel_diff(y, ypc, l2, mx);
    double l2c = 0, mxc = 0;
    rel_diff(y0, y, l2c, mxc);
    CHECK(ncl > 0, "L%d e%d: x * %.3g gives values above the clamp", e.layer, e.expert, s);
    CHECK(l2 <= kPlainBound && mx <= kPlainBound, "L%d e%d x * %.3g: ref vs plain rel L2 %.3g, max %.3g > %.0e", e.layer, e.expert, s, l2, mx, kPlainBound);
    CHECK(l2c > 1e-3, "L%d e%d x * %.3g: c = 10 changes y (rel L2 of c = 0 vs c = 10: %.3g)", e.layer, e.expert, s, l2c);
    std::printf("clamp L%02d e%03d x * %.3g: max |g|,|u| %.4g, clamped %ld of %d; ref vs plain rel L2 %.3g, max %.3g; c 0 vs c 10 rel L2 %.3g\n", e.layer,
                e.expert, s, gmax, ncl, 2 * R * I, l2, mx, l2c);
  }

  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
