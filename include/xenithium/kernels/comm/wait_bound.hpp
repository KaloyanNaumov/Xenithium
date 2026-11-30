// Xenithium · bounds of the GPU-side waits (mailbox polls, flag waits, host links).
//
// The waits count esimd::rdtsc ticks. The tick rate follows the GT clock: on our B70 pair it was measured at
// 1.2-1.35 GHz (card B, near idle, 2026-11-30); the upstream bounds assumed 2.8 GHz (the top GT clock). So a bound
// is set here in ticks at the lowest measured rate: its real time is at most the stated ms (about 0.43x of it at
// 2.8 GHz). The desktop's xe limits: preempt timeout 640 ms, job timeout 5 s.
#pragma once

#include <cstdint>

namespace xenithium::kernels {

inline constexpr uint64_t kGtTicksPerMsMin = 1200000ull;  // 1.2 GHz
constexpr uint64_t wait_ticks_ms(uint64_t ms) { return ms * kGtTicksPerMsMin; }

// One step's waits (decode, verify, draft): the partner lags by one step's work or a host stall at most. Below the
// 640 ms preempt timeout, so a hung wait ends before xe resets the engine at teardown.
inline constexpr uint64_t kStepWaitTicks = wait_ticks_ms(500);
// A prompt call's waits: a card can wait for its partner's whole layer of a long call, and in the cold-map mode for the
// partner's host stage (up to about 2 s with drive reads). Below the 5 s job timeout.
inline constexpr uint64_t kPromptWaitTicks = wait_ticks_ms(4500);

}  // namespace xenithium::kernels
