#pragma once
// XEN_UNFUSED (diagnostic): the decode and prompt launches that carry two stages in one kernel, a bit each. A set bit
// runs the launches that kernel replaced: to time one against the other, and to find the fused kernel a GPU gate fails
// on. The two forms give the same bits, but for w8_shared: its replaced launches run the shared expert with fast
// floating point, so the shared expert's h can differ in its last bf16 bit. Read once per process by the arch layer; the
// kernels take the choice as an argument. draft_wait is a host wait, not a launch: its bit brings back the drains.
#include "xenithium/util/env.hpp"

namespace xenithium::util {

enum class Fused : int {
  w8_shared = 1,   // the 8-bit routed experts' gate_up / down with the shared expert's work-groups (kernels/moe)
  w8a8_quant = 2,  // the int8 experts' W8A8 gate_up with the h quantiser (moe_rows)
  attn_hc = 4,     // the attention's card sum inside the MLP mixer's combine + norm (decode)
  moe_hc = 8,      // the MoE's combine and card sum inside the next layer's mixer's combine + norm (decode)
  gdn_norm = 16,   // the GDN prompt rows' gated norm inside the row core (gdn_rows)
  draft_wait = 32, // the drafter pass waits for its graphs' events, not for every queue to drain (arch/common/dflash.cpp)
  a8_h_gate_up = 64,   // the W4A8 decode experts' h quantiser in gate_up's epilogue (kernels/moe; set: in down, or its own launch above 16 rows)
  a8_slm_small = 256,  // the W4A8 decode gate_up work-group takes up to 40 KiB of shared local memory, not up to 128 (kernels/moe; set: 40)
  a8_tiers = 512,      // the W4A8 decode gate_up and down row tiers: a slot of 1-4 rows on the 2- / 4-row s8 x s4 chain (kernels/moe; set: always the 8-row chain)
  a8_xs_gather = 1024, // the W4A8 decode gate_up reads a block's x scales with one gather (kernels/moe; set: one scalar load per row)
  a8_x_router = 128,   // the W4A8 decode experts' x quantiser in the router's launch (kernels/moe; set: its own launch)
};

[[nodiscard]] inline bool fused(Fused f) {
  static const int off = env_int_or("XEN_UNFUSED", 0);
  return (off & static_cast<int>(f)) == 0;
}

}  // namespace xenithium::util
