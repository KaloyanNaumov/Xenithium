// Xenithium · what the engine knows of one request that the engine-wide totals do not say: the KV tier reloads it waited for,
// the waits for slot saves, the expert-exchange host time it ran through, the prefill calls and decode steps it took part in,
// its preemptions. The engine keeps these as plain counters on the request (written by the engine thread only, no lock, no
// atomic) and hands them to the server once, on the request's last event (Event::facts); the server puts them on the
// request's OpenTelemetry span as `xenithium.*` attributes (server/otel.hpp).
#pragma once

#include <cstdint>

namespace xenithium::core {

struct RequestFacts {
  // KV records reloaded onto the request's slot (BatchEngine::pc_tier2_in), by where the bytes came from: the CPU (RAM) tier, or
  // the file-system (NVMe) tier (the tier's read counter moved during the reload; a record the read-ahead had already staged
  // in memory counts as RAM). The seconds are the scheduler's wall time in the reload, which is the time the request waited.
  uint32_t kv_reloads_ram = 0, kv_reloads_nvme = 0;
  uint64_t kv_reload_ram_bytes = 0, kv_reload_nvme_bytes = 0;  // bytes copied onto the cards
  double kv_reload_ram_s = 0, kv_reload_nvme_s = 0;

  // Waits for pages a slot save still held: the scheduler waited for a save's next block while reserving this request's pages
  // (`save_waits`, `save_wait_s`), and the loops its admission was put off because pages were on their way back (`save_defers`).
  uint32_t save_waits = 0, save_defers = 0;
  double save_wait_s = 0;

  // The live expert exchange while the request ran: rounds that moved experts and experts swapped (engine-wide, over the loops the
  // request was running), and the host time the rounds took in the step tail: the stall a running request saw.
  uint32_t exchange_rounds = 0, exchange_swaps = 0;
  double exchange_stall_s = 0;

  // Prefill calls the request's rows were computed in (a recompute after a preemption counts again; rows the prefix cache served
  // do not), the model's time in them, and the decode steps it took part in with the rows of those steps: its own rows (1 + its
  // drafts) and the rows of the whole batch.
  uint32_t prefill_calls = 0;
  uint64_t prefill_rows = 0;
  double prefill_s = 0;
  uint32_t decode_steps = 0;
  uint64_t decode_rows_own = 0, decode_rows_batch = 0;

  // Times the request was preempted (its KV pages taken for another).
  uint32_t preemptions = 0;

  void merge(const RequestFacts &o) {  // the choices of one request (`n` > 1) add up
    kv_reloads_ram += o.kv_reloads_ram, kv_reloads_nvme += o.kv_reloads_nvme;
    kv_reload_ram_bytes += o.kv_reload_ram_bytes, kv_reload_nvme_bytes += o.kv_reload_nvme_bytes;
    kv_reload_ram_s += o.kv_reload_ram_s, kv_reload_nvme_s += o.kv_reload_nvme_s;
    save_waits += o.save_waits, save_defers += o.save_defers, save_wait_s += o.save_wait_s;
    exchange_rounds += o.exchange_rounds, exchange_swaps += o.exchange_swaps, exchange_stall_s += o.exchange_stall_s;
    prefill_calls += o.prefill_calls, prefill_rows += o.prefill_rows, prefill_s += o.prefill_s;
    decode_steps += o.decode_steps, decode_rows_own += o.decode_rows_own, decode_rows_batch += o.decode_rows_batch;
    preemptions += o.preemptions;
  }
};

}  // namespace xenithium::core
