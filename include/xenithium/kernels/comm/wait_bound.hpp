// Xenithium · bounds of the GPU-side waits (mailbox polls, flag waits, host links)
//
// The waits count esimd::rdtsc ticks, and the tick rate follows the GT clock. The bounds assume 2.8 GHz, the top GT
// clock of the Arc Pro B-series. A card that runs at a lower clock (an idle or power-capped card can run at 1.2 GHz)
// waits longer than the stated time, up to past the driver's preemption timeout, and then a hung wait ends in an
// engine reset instead of the wait's error word. XEN_WAIT_TICK_MHZ sets the rate that the bounds assume;
// XEN_STEP_WAIT_MS and XEN_PROMPT_WAIT_MS set the bounds. The defaults keep the values the structs had before.
//
// Host-side only: the structs' default member initialisers call these, and kernels get the value by copy.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace xenithium::kernels {

// The env value clamped to [lo, hi]; `def` when it is unset, empty or not a number.
inline long wait_env_ms(const char *name, long def, long lo, long hi) {
  const char *v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return def;
  char *end = nullptr;
  const long x = std::strtol(v, &end, 10);
  return end == v || *end != '\0' ? def : std::clamp(x, lo, hi);
}
// GPU timestamp ticks in `ms` milliseconds at the assumed tick rate (XEN_WAIT_TICK_MHZ, default 2800).
inline uint64_t wait_ticks_ms(uint64_t ms) {
  static const uint64_t per_ms = static_cast<uint64_t>(wait_env_ms("XEN_WAIT_TICK_MHZ", 2800, 100, 10000)) * 1000;
  return ms * per_ms;
}
// One step's waits (decode, verify, draft: pair wire, owner share, head pick, PLE, MoE wire). XEN_STEP_WAIT_MS,
// default 1000.
inline long step_wait_ms() {
  static const long ms = wait_env_ms("XEN_STEP_WAIT_MS", 1000, 1, 60000);
  return ms;
}
inline uint64_t step_wait_ticks() {
  static const uint64_t t = wait_ticks_ms(static_cast<uint64_t>(step_wait_ms()));
  return t;
}
// A prompt call's waits (rows wire, split send, QSA pair mail, MoE rows wire): the partner can lag by a layer of a long
// call. XEN_PROMPT_WAIT_MS, default 4000.
inline uint64_t prompt_wait_ticks() {
  static const uint64_t t = wait_ticks_ms(static_cast<uint64_t>(wait_env_ms("XEN_PROMPT_WAIT_MS", 4000, 1, 60000)));
  return t;
}

}  // namespace xenithium::kernels
