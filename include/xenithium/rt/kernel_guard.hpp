// Kernel check for XEN_UNCOMPRESSED=all (host only, no Level Zero needed).
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// The guard and its measurement come from bodogfoo's commit ced688b (github.com/bodogfoo/b-line, issue #15): on Linux
// older than 7.2 (hit on 7.0.0-34-generic) asking the driver for uncompressed memory on every device allocation
// (XEN_UNCOMPRESSED=all) ends in UR_RESULT_ERROR_DEVICE_LOST. The engine then ignores the knob (the driver decides) and says so;
// XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1 keeps `all` anyway (for someone testing a patched kernel).
#pragma once

#include <cstdio>
#include <cstring>

namespace xenithium::l0 {

// "7.2.15-1-omarchy" -> major 7, minor 2. False when the text has no "major.minor" start.
inline bool parse_kernel_release(const char *release, int &major, int &minor) {
  if (!release) return false;
  return std::sscanf(release, "%d.%d", &major, &minor) == 2;
}

// True when `release` is Linux 7.2 or newer. An unparsable release counts as new enough (no guess: the guard only
// acts on a kernel it positively knows to be older).
inline bool kernel_release_has_uncompressed_all(const char *release) {
  int maj = 0, min = 0;
  if (!parse_kernel_release(release, maj, min)) return true;
  return maj > 7 || (maj == 7 && min >= 2);
}

// Whether XEN_UNCOMPRESSED=all may be honoured on this kernel: new enough, or the override is "1".
inline bool uncompressed_all_allowed(const char *release, const char *override_env) {
  if (override_env && std::strcmp(override_env, "1") == 0) return true;
  return kernel_release_has_uncompressed_all(release);
}

}  // namespace xenithium::l0
