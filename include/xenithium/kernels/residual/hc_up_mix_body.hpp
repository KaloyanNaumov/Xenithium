// Xenithium · which body the fused HC up-mix (hc_up_mix) runs: one column tile a work-group, or two (up_mix_pair), as
// a pure function of the launch profile and the call. hc_up_mix launches by it, and the sweep tool (xenithium-probe
// tune) and the host tests read the same rule. Host-only (no SYCL).
#pragma once

#include <cstdint>

#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::kernels {

enum class HcUpMixBody {
  one_tile,  // one 16-column tile a work-group: streams x k parts items
  packed,  // two adjacent tiles a work-group (rt::pairs_into_one_wave), every output's arithmetic the one-tile form's
};

struct HcUpMixCall {
  int rows = 0;  // live rows, 1..32
  int hidden = 0;  // columns of one stream
  int ksplit = 0;  // items per stream sharing the k calls (> 0: after the default)
};

inline constexpr int kHcUpMixTileCols = 16;  // columns per tile
inline constexpr int kHcUpMixStreams = 4;  // the fused up-mix is built for 4 streams
// Default k split of the fused up-mix: one k split for every row count, so batch invariance holds.
inline constexpr int kHcUpMixKSplit = 2;
// The packed up-mix up to this row shape, where it measured faster than the one-tile form's two waves (probe hc,
// Flash-Next's mixers on real weights, a B70 held to 1,024 thread slots: the up-mix kernel 0.69x at 1 row, 0.68x at 8
// rows; at the 16-row shape, two 8-row halves a tile, 1.07x).
inline constexpr int kHcUpMixPackMaxRows = 8;

// The threads of a one-tile launch: one per (tile, stream, k part).
[[nodiscard]] constexpr int64_t hc_up_mix_threads(const HcUpMixCall &c) { return int64_t{c.hidden / kHcUpMixTileCols} * kHcUpMixStreams * c.ksplit; }

[[nodiscard]] constexpr HcUpMixBody hc_up_mix_body(const rt::LaunchProfile &p, const HcUpMixCall &c) {
  const bool packable = c.rows <= kHcUpMixPackMaxRows && c.ksplit == kHcUpMixKSplit;
  return packable && rt::pairs_into_one_wave(p, hc_up_mix_threads(c)) ? HcUpMixBody::packed : HcUpMixBody::one_tile;
}

}  // namespace xenithium::kernels
