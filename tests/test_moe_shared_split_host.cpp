// Xenithium · gate moe-shared-split-host: MoeShape::shared_split (glm53: each card holds 1/cards of the shared expert's
// inner columns). Host only. The decode kernels read the shared expert in 16-k calls of the int8 dense pack (i8_dot):
// with the split, the calls and row scales a card reads must be the bytes it read from the replicated matrices, so the
// shared term keeps its bits. The split matrices are built as the dense store builds them: gate | up a rows split with
// up appended (the card's gate rows, then its up rows), down a columns split whose rows keep the whole row's scale
// (DenseSpec::row_scale_all). The kernels' rule (MoeShape::shared_w, shared_w0): the weights hold SI / cards columns
// from the card's first shared tile, MoeRoute::shared_lo. The last check shows that a plain columns split (each card's
// own row scale) differs. The kernels themselves: gate moe-iq-route, the two-card cases with the split.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace {

namespace k = xenithium::kernels;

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

struct I8 {
  int n = 0, kk = 0;
  std::vector<int8_t> codes, packed;
  std::vector<float> scale;
  // 16-k call ci of 16-row tile t, as i8_dot addresses it (pack.hpp: full 128-k groups [g][t], 8 calls each)
  const int8_t *call(int t, int ci) const {
    return packed.data() + (static_cast<size_t>(ci / k::kDenseCalls) * (n / 16) + t) * (k::kDenseCalls * k::kDenseCallElems) +
           static_cast<size_t>(ci % k::kDenseCalls) * k::kDenseCallElems;
  }
  void pack() {
    packed.assign(k::dense_packed_elems(n, kk), 0);
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
  }
};

I8 quantize(const std::vector<uint16_t> &w, int n, int kk) {
  I8 q;
  q.n = n, q.kk = kk;
  q.codes.resize(static_cast<size_t>(n) * kk), q.scale.resize(static_cast<size_t>(n));
  k::quantize_i8_rows(w.data(), n, kk, q.codes.data(), q.scale.data());
  q.pack();
  return q;
}

void run(int H, int SI, int C) {
  std::mt19937 rng(20261210u + static_cast<unsigned>(C));
  std::normal_distribution<float> nd(0.f, 0.05f);
  std::vector<uint16_t> gu(static_cast<size_t>(2) * SI * H), dn(static_cast<size_t>(H) * SI);  // gate rows, then up rows; down [H][SI]
  for (auto &v : gu) v = k::bf16_bits(nd(rng));
  for (auto &v : dn) v = k::bf16_bits(nd(rng));
  const I8 rgu = quantize(gu, 2 * SI, H), rdn = quantize(dn, H, SI);  // what every card held before the split
  int bad_gu = 0, bad_gs = 0, bad_dn = 0, own_scale_rows = 0;
  for (int c = 0; c < C; ++c) {
    const int s_lo = c * (SI / 16) / C, s_hi = (c + 1) * (SI / 16) / C;  // MoeRoute::shared_lo / shared_hi (the route launch)
    const int SW = SI / C, w0 = s_lo;
    std::vector<uint16_t> cgu(static_cast<size_t>(2) * SW * H);
    for (int p = 0; p < 2; ++p)
      std::memcpy(&cgu[static_cast<size_t>(p) * SW * H], &gu[(static_cast<size_t>(p) * SI + static_cast<size_t>(c) * SW) * H], static_cast<size_t>(SW) * H * 2);
    const I8 sgu = quantize(cgu, 2 * SW, H);
    I8 sdn;  // row_scale_all: the whole row's codes and scale, this card's columns
    sdn.n = H, sdn.kk = SW, sdn.scale = rdn.scale;
    sdn.codes.resize(static_cast<size_t>(H) * SW);
    for (int r = 0; r < H; ++r) std::memcpy(&sdn.codes[static_cast<size_t>(r) * SW], &rdn.codes[static_cast<size_t>(r) * SI + static_cast<size_t>(c) * SW], static_cast<size_t>(SW));
    sdn.pack();
    // gate_up: shared tile jt = s_lo + j of projection proj is the weights' tile proj x (SW / 16) + jt - w0
    for (int proj = 0; proj < 2; ++proj)
      for (int jt = s_lo; jt < s_hi; ++jt) {
        const int all = proj * (SI / 16) + jt, mine = proj * (SW / 16) + jt - w0;
        for (int ci = 0; ci < H / 16; ++ci) bad_gu += std::memcmp(rgu.call(all, ci), sgu.call(mine, ci), k::kDenseCallElems) != 0;
        bad_gs += std::memcmp(&rgu.scale[static_cast<size_t>(all) * 16], &sgu.scale[static_cast<size_t>(mine) * 16], 16 * 4) != 0;
      }
    // down: the weights' call ci - w0 reads h columns ci x 16
    for (int t = 0; t < H / 16; ++t)
      for (int ci = s_lo; ci < s_hi; ++ci) bad_dn += std::memcmp(rdn.call(t, ci), sdn.call(t, ci - w0), k::kDenseCallElems) != 0;
    std::vector<uint16_t> cdn(static_cast<size_t>(H) * SW);
    for (int r = 0; r < H; ++r) std::memcpy(&cdn[static_cast<size_t>(r) * SW], &dn[static_cast<size_t>(r) * SI + static_cast<size_t>(c) * SW], static_cast<size_t>(SW) * 2);
    const I8 own = quantize(cdn, H, SW);
    for (int r = 0; r < H; ++r) own_scale_rows += own.scale[static_cast<size_t>(r)] != rdn.scale[static_cast<size_t>(r)];
  }
  CHECK(bad_gu == 0 && bad_gs == 0, "cards %d: gate | up, %d calls and %d tile scales differ from the replicated matrix", C, bad_gu, bad_gs);
  CHECK(bad_dn == 0, "cards %d: down, %d calls differ from the replicated matrix (the row scales are the whole rows')", C, bad_dn);
  CHECK(own_scale_rows > 0, "cards %d: a plain columns split gives the replicated row scales too (row_scale_all would do nothing)", C);
}

}  // namespace

int main() {
  run(256, 512, 4);  // 128 shared columns per card: one 128-k group of down
  run(256, 512, 2);
  run(128, 2048, 4);  // GLM's shared inner width on four cards
  std::printf("%s: %d checks, %d failed\n", g_failures ? "FAILED" : "OK", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
