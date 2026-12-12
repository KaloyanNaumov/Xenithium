// Xenithium · what the live expert exchange reports to the engine's stats (the server turns it into xenithium:expert_*).
// vLLM has no such series (no swapping of experts between VRAM and host), so the names keep the xenithium: prefix.
#pragma once

#include <cstdint>

namespace xenithium::core {

struct ExpertExchangeInfo {
  bool on = false;                                // the exchange is running (ModelOptions::exchange and its plan held)
  uint64_t rounds = 0;                            // rounds that moved experts, cumulative
  uint64_t swaps = 0;                             // experts moved: one cold in and one hot out per swap, cumulative
  uint64_t deferred = 0;                          // rounds put off (a split prompt call in flight, or the copies not done)
  uint64_t bytes_in = 0, bytes_out = 0;           // blob bytes copied host -> cards and cards -> host, all cards, cumulative
  uint64_t hot_experts = 0, experts = 0;          // experts in VRAM now / all routed experts (layers x experts per layer)
  double host_s = 0;                              // host time the rounds took in the step tail, cumulative: what a running request waits through
};

}  // namespace xenithium::core
