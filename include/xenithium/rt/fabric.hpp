// Xenithium · one Level Zero context over several cards.
// The all-reduce needs this and nothing else does: Level Zero only permits a
// peer copy between devices that share a context, and the design's wire is a peer
// write into the other card's mailbox plus a reduce fused into the local kernel.
#pragma once

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "xenithium/rt/l0.hpp"
#include "xenithium/rt/stream.hpp"
#include "xenithium/rt/pair_rows.hpp"

namespace xenithium {

class Fabric {
 public:
  // profiling: the compute queues record event timestamps (probes and tests read them). Servers pass false unless a
  // profile is requested: every submit to a profiling queue costs extra host time.
  // decode_queue: every card also gets a second in-order queue on the same compute queue group (the decode stream, rt/stream.hpp).
  // A B70 exposes ONE compute queue (numQueues 1): the second queue is a second command list on it, not a second engine.
  Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling = true, bool decode_queue = false);
  bool profiling() const { return profiling_; }
  // the property list of a compute queue (in order, plus profiling when on); side queues of a model take the same
  static sycl::property_list queue_props(bool profiling);

  size_t size() const { return ranks_.size(); }
  // Two cards: how a call's rows divide between them (rt/pair_rows.hpp: the halves for cards that are alike, by
  // compute weight for unlike ones, or the form XEN_LAUNCH_FORMS forces); the halves for any other card count. A model
  // whose row split moves no bit copies it into its split sums (kernels::PairSplit::rows).
  const rt::PairRows &pair_rows() const { return pair_rows_; }
  size_t rank_index(size_t r) const { return ranks_.at(r); }
  ze_device_handle_t ze_device(size_t r) const { return devs_.at(r); }
  ze_context_handle_t ze_context() const { return ctx_.handle(); }
  // The SYCL context over every card: Level Zero borrows its native handle (allocations, peer residency). Queues do not
  // use it: they take card_context(r).
  sycl::context &sycl_context() { return *sctx_; }
  // The SYCL context of card r's queues: made from the same native Level Zero context (so USM and peer-resident mailboxes
  // are shared), holding only card r. With one SYCL context over both cards the oneAPI 2026.1 / 2026.2 runtime's fast
  // kernel cache misses on every launch of a kernel that runs on both cards, and every miss appends an entry it never
  // frees (KernelProgramCache:saveKernel), so the host RAM grows without bound. Every queue of card r (compute, side,
  // snapshot, graphs) must use this context: a queue on sycl_context brings the leak back and its events would cross
  // contexts.
  sycl::context &card_context(size_t r) { return cctx_.at(r); }
  sycl::device &device(size_t r) { return sdevs_.at(r); }
  // The queue the calling thread submits to: the card's main compute queue, or its decode queue inside a
  // StreamScope(Stream::decode) (only a fabric made with decode_queue has one).
  sycl::queue &compute(size_t r) { return rt::pick_queue(compute_.at(r), decode_.empty() ? nullptr : &decode_.at(r)); }
  // The main queue whatever the scope (the prefill's, the loads').
  sycl::queue &compute_main(size_t r) { return compute_.at(r); }
  bool has_decode_queue() const { return !decode_.empty(); }
  // Waits card r's compute queues: the main one and, when there is one, the decode one. A drain that must cover every
  // kernel of the card (a KV resize, a lend, a save, a slot handover) takes this, never compute(r).wait(): inside a decode
  // scope compute(r) is the decode queue and would leave an in-flight prefill part running.
  void wait_compute(size_t r) { rt::wait_both(compute_.at(r), decode_.empty() ? nullptr : &decode_.at(r)); }
  l0::Queue &copy(size_t r) { return copy_.at(r); }
  // A further Level Zero copy queue of card r (its own command list, the copy family's ordinal as copy(r)), for ONE other thread's
  // device-to-host or host-to-device copies: copy(r) belongs to the engine thread (the expert exchange, the stores), and a SYCL
  // compute queue cannot take another thread's copies while the engine thread records a command graph on it (the copy is recorded
  // into the graph, a wait on it throws). The caller owns the queue and uses it from one thread at a time. Throws when the card
  // has no copy family.
  l0::Queue make_copy_queue(size_t r, const char *label);

  // Device memory on rank r, resident at once: the free-VRAM query (l0::vram_state) counts a buffer only once it is
  // resident, and the driver may leave that to the first kernel or copy that reads it. A load that sized the hot
  // experts or a KV pool by the free VRAM would hand out the memory of the buffers no kernel had touched yet.
  void *alloc(size_t r, size_t bytes);
  void *alloc_host(size_t bytes, l0::MemKind kind = l0::MemKind::Host) { return ctx_.alloc(bytes, kind, nullptr); }
  // Device memory on rank r that kernels on the other ranks may also store to / load
  // from: made resident on every rank, then exported (an IPC handle, kept until release). Without the residency a
  // peer kernel access faults and the device is lost; without the export some of a peer's stores land wrong (whole
  // 64-byte pieces read back as zeros or stale words, no timeout: a two-card exchange of 20,000 rounds x 64 slots
  // got 68-4,000 wrong slots per run, 0 once exported). Mailboxes only: peer residency may mirror the buffer
  // into host RAM (compute-runtime #968), so keep these small.
  // With host_mailbox, use pinned host USM inside the same native context.
  void *alloc_mailbox(size_t r, size_t bytes, bool host_mailbox = false);
  // With all users idle, save the initial contents of host mailboxes or restore a saved image.
  void mail_seal();
  void mail_restore();
  // Readies device memory of rank r (from alloc, at least kPeerCopyReadyBytes) for copies that the other ranks' queues
  // make into it (the four-card copy path, kernels/comm/wire.hpp). The first copy a card makes into another card's
  // plain allocation has the runtime export it, import and bind it on the copying card, and the host blocks until the
  // owner card's queue is idle; in a step the owner is then spinning on that copy's own flag, so the exchange waits out
  // its spin limit and reports a timeout (measured: a 1,000 ms submit, the owner's wait limit, on the first copy of
  // each buffer). Here every other card copies kPeerCopyReadyBytes out of p and back while the queues are idle, so the
  // step's copies find p mapped (one 64-byte copy each way took 0.2-1.2 ms). p keeps its contents; it must have no
  // write pending on another queue than rank r's compute queue (that one is waited).
  void ready_for_peer_copies(size_t r, void *p) { ready_for_peer_copies(r, std::span<void *const>(&p, 1)); }
  // The same for several buffers of rank r: one wait for its queue, one line and one wait per other rank.
  void ready_for_peer_copies(size_t r, std::span<void *const> ps);
  static constexpr size_t kPeerCopyReadyBytes = 64;  // one cache line
  void release(void *ptr);
  // Waits until each card's compute queue and copy queue are idle. A model's own queues (side, snapshot) are the
  // model's to wait (Model::drain).
  void drain();

  // Driver's answer, not a promise: a peer copy across VMM blocks can still hang
  // (compute-runtime #995), which is exactly what the probe is for.
  bool can_access(size_t from, size_t to) const;
  uint32_t p2p_flags(size_t from, size_t to) const;

 private:
  std::vector<size_t> ranks_;
  bool profiling_ = true;
  rt::PairRows pair_rows_;
  std::vector<ze_device_handle_t> devs_;
  std::vector<sycl::device> sdevs_;
  std::unique_ptr<sycl::context> sctx_;
  std::vector<sycl::context> cctx_;  // [rank]: card_context
  l0::Context ctx_;
  std::vector<sycl::queue> compute_;
  std::vector<sycl::queue> decode_;  // [rank]: the decode stream's queue (empty: no decode queue)
  std::vector<l0::Queue> copy_;
  std::unordered_map<void *, ze_ipc_mem_handle_t> exported_;  // alloc_mailbox's exports, put back on release
  struct HostMail {
    void *ptr;
    size_t bytes;
    bool sealed = false;
    uint32_t fill = 0;
    std::vector<std::byte> image{};
  };
  std::vector<HostMail> mail_;
};

}  // namespace xenithium
