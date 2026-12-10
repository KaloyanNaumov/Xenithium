// Xenithium · gate dec-profile-host: the host rules of qwen38's decode profile (arch/qwen38/dec_profile.hpp), the
// same code Model runs. Written for this engine. Host only.
// The marks: each stamp a module writes inside itself (a MoE part, a QSA stage) has one mark, and no such mark is a
// module's, the step start's or the other module's, for any count of parts and stages (a kernel that gains a part
// moves the QSA marks, it does not collide with them). The selection: XEN_DEC_PROFILE_LAYER keeps one layer's modules
// and none outside the layers, XEN_DEC_PROFILE_ROWS keeps the steps of one kernel row shape.
#include <cstdio>
#include <set>

#include "xenithium/arch/qwen38/dec_profile.hpp"
#include "xenithium/kernels/rows.hpp"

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

namespace k = xenithium::kernels;
using xenithium::arch::qwen38::DecMarks;
using xenithium::arch::qwen38::DecSelect;

void check_marks() {
  for (int parts = 1; parts <= 8; ++parts)
    for (int stages = 1; stages <= 8; ++stages) {
      const DecMarks m{parts, stages};
      std::set<int> seen = {DecMarks::kStart};
      bool one_kind = true;
      for (int j = 0; j < parts; ++j) {
        const int mark = m.moe() - j;
        one_kind &= m.is_moe(mark) && !m.is_qsa(mark) && mark < DecMarks::kStart && seen.insert(mark).second;
      }
      for (int s = 0; s < stages; ++s) {
        const int mark = m.qsa() - s;
        one_kind &= m.is_qsa(mark) && !m.is_moe(mark) && mark < DecMarks::kStart && seen.insert(mark).second;
      }
      CHECK(one_kind, "%d MoE parts, %d QSA stages: every inner stamp has its own mark below the step start's", parts, stages);
      bool outside = !m.is_moe(DecMarks::kStart) && !m.is_qsa(DecMarks::kStart) && !m.is_moe(m.qsa_last() - 1) && !m.is_qsa(m.qsa_last() - 1);
      for (int module = 0; module < 16; ++module) outside &= !m.is_moe(module) && !m.is_qsa(module);
      CHECK(outside, "%d MoE parts, %d QSA stages: a module's mark, the step start's and the mark past the last are no inner stamp's", parts, stages);
    }
}

void check_selection() {
  const DecSelect all;
  bool every = all.module(-1);
  for (int l = 0; l < 64; ++l) every &= all.module(l);
  for (int rows = 1; rows <= k::kMaxRows; ++rows) every &= all.step(rows);
  CHECK(every, "no selection: every layer, the modules outside the layers and every step");

  const DecSelect layer{.layer = 7};
  bool only = layer.module(7) && !layer.module(-1);
  for (int l = 0; l < 64; ++l) only &= layer.module(l) == (l == 7);
  CHECK(only, "layer 7: its modules alone, none outside the layers");
  CHECK(layer.step(1) && layer.step(k::kMaxRows), "a layer selection keeps every step");

  for (int want = 1; want <= k::kMaxRows; ++want) {
    const DecSelect sel{.rows = want};
    bool by_shape = sel.module(-1) && sel.module(0);
    for (int rows = 1; rows <= k::kMaxRows; ++rows) by_shape &= sel.step(rows) == (k::row_shape(rows) == k::row_shape(want));
    CHECK(by_shape, "rows %d: the steps of its kernel shape alone, in every layer", want);
  }
  const DecSelect five{.rows = 5};
  CHECK(!five.step(4) && five.step(5) && five.step(8) && !five.step(9), "rows 5: the 8-row shape's steps (5..8 rows)");
}

}  // namespace

int main() {
  check_marks();
  check_selection();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
