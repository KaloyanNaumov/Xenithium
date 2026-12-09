// Xenithium · deepseek41: XEN_DS_WARM_STOP_DECODE, default off. With it on, each decode step (a 1-row step outside
// Model::prompt) pauses the store's background warm read (IqExpertStore::hold_warm) for XEN_DS_WARM_HOLD_MS (default
// 500) from then. So the read stops in decode and goes on by itself when decode stops for that long (idle, or a prompt).
// Why: in decode the CPU pool reads cold experts through the GGUF map; a page-cache miss is a drive read inside the
// pool request, and the warm read competes with it on the drive (R, logs/slot-ds/ab-0925-0: a 600 ms pool wait).
#pragma once

#include <cstdlib>

namespace xenithium::arch::deepseek41 {

// The pause per decode step in ms; 0 = off (the switch unset or 0).
inline double warm_hold_ms_env() {
  const char *on = std::getenv("XEN_DS_WARM_STOP_DECODE");
  if (on == nullptr || *on == '\0' || std::atof(on) == 0) return 0;
  const char *h = std::getenv("XEN_DS_WARM_HOLD_MS");
  const double ms = h != nullptr && *h != '\0' ? std::atof(h) : 500.0;
  return ms < 10 ? 10 : ms;
}

}  // namespace xenithium::arch::deepseek41
