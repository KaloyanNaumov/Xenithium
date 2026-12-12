// Xenithium · the GDN scan's staging form, as a pure function of the launch profile and the call. The scan stages its
// blocks in SLM at 80 KB (Kt lo staged: one work-group an Xe core) or at 64 KB (Kt lo read through L1: two work-groups
// a core). The forms compute every value the same way (same bits); they differ in waves: one work-group per value
// head, so 32 value heads run in two waves over 20 cores at 80 KB and in one at 64 KB, while on 32 cores both are one
// wave. The 64 KB form is taken only where it saves a wave (a tie keeps the 80 KB form the kernel was tuned with).
// Host-only (no SYCL). Ported from the one-card rule of Niluthon/Xenithium 6185afc6 (gdn_scan_stage), reduced to what
// this tree's launch profile carries.
#pragma once

#include <cstdint>

#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::kernels {

enum class GdnScanStage {
  slm80,  // 144 staged blocks, Kt lo in SLM: 80 KB, one work-group a core
  slm64,  // 112 staged blocks, Kt lo from L1: 64 KB, two work-groups a core
};

inline constexpr int64_t kGdnScanSlmBytesPerCore = 128 * 1024;  // an Xe2 core's SLM, the same on every Battlemage card
inline constexpr int kGdnScanBlockBytes = 512;
inline constexpr int kGdnScanOutBytes = 2 * 16 * 128 * 2;  // two [16 rows][128] bf16 output tiles

constexpr int gdn_scan_staged_blocks(GdnScanStage s) { return s == GdnScanStage::slm80 ? 144 : 112; }
constexpr int64_t gdn_scan_slm_bytes(GdnScanStage s) { return int64_t{gdn_scan_staged_blocks(s)} * kGdnScanBlockBytes + kGdnScanOutBytes; }

// Work-groups of form `s` that share one core's SLM.
constexpr int gdn_scan_groups_per_core(GdnScanStage s) { return static_cast<int>(kGdnScanSlmBytesPerCore / gdn_scan_slm_bytes(s)); }

// Waves of a scan of `v_heads` work-groups on `xe_cores` cores in form `s`.
constexpr int gdn_scan_waves(GdnScanStage s, int xe_cores, int v_heads) {
  const int64_t slots = int64_t{xe_cores} * gdn_scan_groups_per_core(s);
  return static_cast<int>((v_heads + slots - 1) / slots);
}

[[nodiscard]] constexpr GdnScanStage gdn_scan_stage(const rt::LaunchProfile &p, int v_heads) {
  return gdn_scan_waves(GdnScanStage::slm64, p.xe_cores, v_heads) < gdn_scan_waves(GdnScanStage::slm80, p.xe_cores, v_heads) ? GdnScanStage::slm64
                                                                                                                               : GdnScanStage::slm80;
}

static_assert(gdn_scan_slm_bytes(GdnScanStage::slm80) == 80 * 1024 && gdn_scan_slm_bytes(GdnScanStage::slm64) == 64 * 1024);

}  // namespace xenithium::kernels
