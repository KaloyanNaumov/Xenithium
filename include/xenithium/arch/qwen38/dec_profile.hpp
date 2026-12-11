// Xenithium · qwen38's decode profile (XEN_DEC_PROFILE): the host rules of Model's stamps, without device code (the
// gate dec-profile-host holds them). The marks a recorded step's stamp words carry, and the steps and layers a
// selection stamps.
#pragma once

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen38 {

// A stamp's mark names the interval that ends at it. A mark >= 0 is a module (StepProfile::Part). kStart is the step's
// first stamp and any later stamp whose interval no module owns. Below it are the stamps a module writes inside itself:
// the MoE layer's parts (moe() - the kernels::MoeStamp id), then the QSA layer's stages before o_proj (qsa() - stage).
struct DecMarks {
  static constexpr int kStart = -1;
  int moe_parts = 0, qsa_stages = 0;
  constexpr int moe() const { return kStart - 1; }
  constexpr int moe_last() const { return moe() - (moe_parts - 1); }
  constexpr int qsa() const { return moe_last() - 1; }
  constexpr int qsa_last() const { return qsa() - (qsa_stages - 1); }
  constexpr bool is_moe(int mark) const { return mark <= moe() && mark >= moe_last(); }
  constexpr bool is_qsa(int mark) const { return mark <= qsa() && mark >= qsa_last(); }
};

// XEN_DEC_PROFILE_LAYER and XEN_DEC_PROFILE_ROWS: the part of the decode that a profile stamps.
struct DecSelect {
  int layer = -1;  // the one layer whose modules carry stamps; -1 = every layer and the modules outside the layers
  int rows = 0;    // a row count: only the steps of its kernel shape (kernels::row_shape) carry stamps; 0 = every step
  constexpr bool step(int step_rows) const { return rows <= 0 || kernels::row_shape(step_rows) == kernels::row_shape(rows); }
  // A module of layer l (-1 = outside the layers: the embedding, the last mixer, the head).
  constexpr bool module(int l) const { return layer < 0 || l == layer; }
};

}  // namespace xenithium::arch::qwen38
