// Xenithium · gate moe-a8-split-host: the W4A8 decode gate_up epilogue's split of its 8-row blocks over shared local
// memory (kernels/moe/a8_gate_up_split.hpp; the kernel is moe.cpp gate_up8g). Host only:
//   the plan      the 4- / 8- / 16-row shapes keep one pass and the layout they had (sums at (item x blocks + block) x acc,
//                 h behind them), the 32-row shape runs two passes of two blocks at k split 8 (it needed 136 KiB in one),
//                 every plan fits a work-group's 128 KiB;
//   the model     a work-group's phases on the host (store, barrier, one item per tile adds the k parts in part order,
//                 barrier, next pass): every block's h is bit for bit what the one-pass sum gives, blocks without rows
//                 are not touched, nothing reads a word no item wrote, and a pass's sums reuse the previous pass's
//                 words (so the barrier between passes is load-bearing).
// The device kernel is held to the separate quantiser launch by xenithium-test-moe (GPU: `a8 rows 32` forms).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/a8_gate_up_split.hpp"

namespace s = xenithium::kernels::a8split;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr uint32_t kPoison = 0x7fc0dead;  // a quiet NaN with a payload: reading a word nobody wrote shows

float poison() { return std::bit_cast<float>(kPoison); }
bool is_poison(float v) { return std::bit_cast<uint32_t>(v) == kPoison; }

// One work-group of gate_up8g: items = 4 tiles x 2 x ks. parts[item][block][acc] are the items' fp32 sums, hm the packed
// blocks. Returns h[tile][block][acc] after the passes, and the SLM words touched, by the kernel's own sequence.
struct Run {
  std::vector<float> h;                // [tile][block][acc]; poison where not computed
  std::vector<uint8_t> h_written;      // per [tile][block]
  bool read_unwritten = false;         // a load saw a poison word
  int barriers = 0;
};

Run run_model(const s::Plan &p, const std::vector<float> &parts, uint32_t hm) {
  const int items = p.items(), blocks = p.blocks, ks = p.ks, acc = static_cast<int>(p.acc);
  std::vector<float> slm(p.total_bytes() / 4, poison());
  Run r;
  r.h.assign(static_cast<size_t>(p.tiles) * blocks * acc, poison());
  r.h_written.assign(static_cast<size_t>(p.tiles) * blocks, 0);
  auto slm_at = [&](uint32_t byte) -> float * { return &slm[byte / 4]; };
  bool sums_used = false;
  for (int p0 = 0; p0 < blocks; p0 += p.per_pass) {
    if (((hm >> p0) & p.pass_mask()) == 0u) continue;
    if (sums_used) ++r.barriers;  // the kernel's barrier before the next pass's stores
    sums_used = true;
    for (int lid = 0; lid < items; ++lid)  // every item stores its blocks of this pass
      for (int b = 0; b < p.per_pass; ++b) {
        if (!((hm >> (p0 + b)) & 1u)) continue;
        std::memcpy(slm_at(p.sum_at(lid, b)), &parts[(static_cast<size_t>(lid) * blocks + p0 + b) * acc], acc * sizeof(float));
      }
    ++r.barriers;
    for (int tt = 0; tt < p.tiles; ++tt)  // item 0 of each tile: gate and up parts added in part order
      for (int b = 0; b < p.per_pass; ++b) {
        const int hh = p0 + b;
        if (!((hm >> hh) & 1u)) continue;
        std::vector<float> gs(acc, 0.f), us(acc, 0.f);
        for (int q = 0; q < ks; ++q) {
          const float *g = slm_at(p.sum_at(tt * 2 * ks + q, b)), *u = slm_at(p.sum_at(tt * 2 * ks + ks + q, b));
          for (int i = 0; i < acc; ++i) {
            r.read_unwritten |= is_poison(g[i]) || is_poison(u[i]);
            gs[i] += g[i];
            us[i] += u[i];
          }
        }
        // h = gate * up (the activation is elementwise and the same in either form: a product stands for it)
        float *hs = slm_at(p.h_at(tt, hh));
        for (int i = 0; i < acc; ++i) hs[i] = gs[i] * us[i];
        r.h_written[static_cast<size_t>(tt) * blocks + hh] = 1;
      }
  }
  ++r.barriers;  // before the quantiser reads h
  for (int tt = 0; tt < p.tiles; ++tt)
    for (int hh = 0; hh < blocks; ++hh)
      if (r.h_written[static_cast<size_t>(tt) * blocks + hh]) {
        const float *hs = slm_at(p.h_at(tt, hh));
        for (int i = 0; i < acc; ++i) {
          r.read_unwritten |= is_poison(hs[i]);
          r.h[(static_cast<size_t>(tt) * blocks + hh) * acc + i] = hs[i];
        }
      }
  return r;
}

// The one-pass sum (the form up to the 16-row shape): the same adds in the same order.
std::vector<float> reference_h(int tiles, int blocks, int ks, int acc, const std::vector<float> &parts, uint32_t hm) {
  std::vector<float> h(static_cast<size_t>(tiles) * blocks * acc, poison());
  for (int tt = 0; tt < tiles; ++tt)
    for (int hh = 0; hh < blocks; ++hh) {
      if (!((hm >> hh) & 1u)) continue;
      for (int i = 0; i < acc; ++i) {
        float g = 0.f, u = 0.f;
        for (int q = 0; q < ks; ++q) {
          g += parts[(static_cast<size_t>(tt * 2 * ks + q) * blocks + hh) * acc + i];
          u += parts[(static_cast<size_t>(tt * 2 * ks + ks + q) * blocks + hh) * acc + i];
        }
        h[(static_cast<size_t>(tt) * blocks + hh) * acc + i] = g * u;
      }
    }
  return h;
}

}  // namespace

int main() {
  // ---- the plan ------------------------------------------------------------------------------------------------------
  {
    bool fit = true, same_layout = true;
    for (int blocks : {1, 2, 4})
      for (int ks : {1, 2, 4, 8}) {
        const s::Plan p = s::plan(blocks, ks);
        fit &= p.total_bytes() <= s::kSlmMax && p.passes * p.per_pass == blocks;
        if (p.passes == 1) {  // the layout before the split: (item x blocks + block) x acc, h behind the sums
          const uint32_t old_hv_at = static_cast<uint32_t>(s::kTiles * 2 * ks * blocks * 8 * 16 * 4);
          for (int lid : {0, 1, 2 * ks, 4 * 2 * ks - 1})
            for (int hh = 0; hh < blocks; ++hh) same_layout &= p.sum_at(lid, hh) == static_cast<uint32_t>((lid * blocks + hh) * 8 * 16 * 4);
          for (int tt = 0; tt < s::kTiles; ++tt)
            for (int hh = 0; hh < blocks; ++hh) same_layout &= p.h_at(tt, hh) == old_hv_at + static_cast<uint32_t>((tt * blocks + hh) * 8 * 16 * 4);
        }
      }
    expect(fit, "every (blocks 1/2/4, k split 1-8) plan fits 128 KiB in whole passes");
    expect(same_layout, "a one-pass plan keeps the layout the kernel had (sum and h offsets)");
    for (int blocks : {1, 2})
      for (int ks : {1, 2, 4, 8}) expect(s::plan(blocks, ks).passes == 1, "up to the 16-row shape (" + std::to_string(blocks) + " blocks, ks " + std::to_string(ks) + "): one pass, as before");
    const s::Plan one_pass = s::plan(4, 8, 8, 1u << 30);
    expect(one_pass.total_bytes() == 139264u, "the 32-row shape in one pass at ks 8 would need 136 KiB (128 KiB of sums + 8 KiB of h)");
    const s::Plan p32 = s::plan(4, 8);
    expect(p32.per_pass == 2 && p32.passes == 2 && p32.total_bytes() == 73728u, "the 32-row shape at ks 8: two passes of two blocks, 72 KiB");
    expect(s::plan(4, 4).passes == 1, "the 32-row shape at ks 4 fits in one pass");
    {  // the 40 KiB limit (XEN_UNFUSED bit 256): one block through SLM at a time on the 16- and 32-row shapes, 4 / 2 / 1 passes
      const s::Plan q1 = s::plan(1, 8, 8, 40u * 1024u), q2 = s::plan(2, 8, 8, 40u * 1024u), q4 = s::plan(4, 8, 8, 40u * 1024u);
      expect(q1.passes == 1 && q2.per_pass == 1 && q2.passes == 2 && q4.per_pass == 1 && q4.passes == 4, "the 40 KiB limit at ks 8: 8 rows one pass, 16 rows two passes of one block, 32 rows four");
      expect(q1.total_bytes() <= 40u * 1024u && q2.total_bytes() == 36864u && q4.total_bytes() == 40960u, "the 40 KiB plans take 34 / 36 / 40 KiB (3 work-groups per 128 KiB at 8 and 16 rows)");
    }
    expect(p32.sum_at(5, 1) == s::plan(4, 8).sum_at(5, 1) && p32.sum_at(63, 1) + 128u * 4u == p32.sums_bytes() && p32.h_at(0, 0) == p32.sums_bytes(),
           "a pass's sums reuse the same words in every pass; h starts behind them");
  }
  // ---- the model --------------------------------------------------------------------------------------------------
  {
    std::mt19937 rng(8484u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-12, 12);
    bool bits = true, untouched = true, clean = true, overlap = true;
    int cases = 0;
    for (const int tiles : {s::kTiles, s::kTilesQuarter})  // 64- and 32-column groups
    for (const uint32_t limit : {s::kSlmMax, 40u * 1024u})
    for (int blocks : {1, 2, 4})
      for (int ks : {1, 2, 4, 8}) {
        const s::Plan p = s::plan(blocks, ks, 8, limit, tiles);
        const int acc = static_cast<int>(p.acc);
        for (uint32_t hm = 1; hm < (1u << blocks); ++hm)
          for (int rep = 0; rep < 6; ++rep) {
            // sums of wildly different magnitudes: float addition order shows in the bits
            std::vector<float> parts(static_cast<size_t>(p.items()) * blocks * acc);
            for (auto &v : parts) v = std::ldexp(nd(rng), ex(rng));
            const Run r = run_model(p, parts, hm);
            const std::vector<float> ref = reference_h(tiles, blocks, ks, acc, parts, hm);
            for (size_t i = 0; i < ref.size(); ++i) bits &= std::bit_cast<uint32_t>(ref[i]) == std::bit_cast<uint32_t>(r.h[i]);
            for (int tt = 0; tt < p.tiles; ++tt)
              for (int hh = 0; hh < blocks; ++hh) untouched &= (r.h_written[static_cast<size_t>(tt) * blocks + hh] != 0) == (((hm >> hh) & 1u) != 0);
            clean &= !r.read_unwritten;
            ++cases;
          }
        // pass 1's stores land on pass 0's words (sum_at has no pass argument): only the barrier between them keeps the sums apart
        for (int lid = 0; lid < p.items(); ++lid)
          for (int b = 0; b < p.per_pass; ++b) overlap &= p.sum_at(lid, b) + p.acc * 4u <= p.sums_bytes();
      }
    expect(bits, "split passes == the one-pass sum, every h word bit for bit (" + std::to_string(cases) + " cases: 64- and 32-column groups x SLM limit 128 / 40 KiB x blocks 1/2/4 x k split 1-8 x every packed-block mask)");
    expect(untouched, "a block without packed rows is never computed or stored");
    expect(clean, "no item reads a word that no item wrote");
    expect(overlap, "every sum offset lies in the sums' region");
    const s::Plan p32 = s::plan(4, 8);
    const std::vector<float> parts(static_cast<size_t>(p32.items()) * 4 * 128, 1.f);
    expect(run_model(p32, parts, 0xFu).barriers == 4, "the 32-row shape's four blocks: after pass 1's stores, before and after pass 2's, and before the quantiser (4 barriers)");
    expect(run_model(p32, parts, 0x3u).barriers == 2, "a slot whose rows are all in blocks 0-1 runs one pass (2 barriers, the quantiser's included)");
    expect(run_model(p32, parts, 0xCu).barriers == 2, "a slot whose rows are all in blocks 2-3 runs one pass too");
  }
  std::printf("%s (%d failures)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
