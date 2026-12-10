// Xenithium · deepseek41: XEN_DS_WARM_STOP_DECODE, default off. With it on, each decode step (a 1-row step outside
// Model::prompt) pauses the store's background warm read (IqExpertStore::hold_warm) for XEN_DS_WARM_HOLD_MS (default
// 500) from then. So the read stops in decode and goes on by itself when decode stops for that long (idle, or a prompt).
// Why: in decode the CPU pool reads cold experts through the GGUF map; a page-cache miss is a drive read inside the
// pool request, and the warm read competes with it on the drive (R, logs/slot-ds/ab-0925-0: a 600 ms pool wait).
#pragma once

#include <cstdlib>

#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

// The pause per decode step in ms; 0 = off (the switch unset or 0).
inline double warm_hold_ms_env() {
  const std::optional<std::string_view> on = util::env_text("XEN_DS_WARM_STOP_DECODE");
  if (!on || on->empty() || std::atof(on->data()) == 0) return 0;  // the environment's text ends in NUL
  const double ms = util::env_real_or("XEN_DS_WARM_HOLD_MS", 500.0);
  return ms < 10 ? 10 : ms;
}

}  // namespace xenithium::arch::deepseek41
