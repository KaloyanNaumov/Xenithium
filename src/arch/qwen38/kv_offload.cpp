// Xenithium · qwen38 KV offload: a slot's KV pages and snapshots to host RAM and back (core/kv_offload.hpp keeps them).
//
// An image (model/kv_image.hpp) holds the slot's states - a snapshot's host fields and pinned bytes each (prefix.cpp) -
// and every paged KV buffer of every card. The copies off the cards run on another thread while the scheduler decodes:
// they go through queues of their own on the cards' copy engines, never the compute queues (which record graphs on the
// scheduler's thread), and read pages that are held until then (KvPages::hold). The way back is the scheduler's own.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "model_internal.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::arch::qwen38 {

namespace {

// One allocation of the pinned region: whole blocks, under the driver's limit for a single allocation.
constexpr size_t kRegionBytes = size_t{1} << 30;

}  // namespace

// The copy of one sequence to host RAM (model::KvExport).
class Model::SequenceExport final : public model::KvExport {
 public:
  SequenceExport(Model &m, int slot, std::span<const int> snaps, const model::KvImage &to)
      : m_(m), to_(to), snaps_(snaps.begin(), snaps.end()), pages_(m.kvp_.hold(slot, model::KvPages::pages_for(to.tokens))) {
    for (const int id : snaps_) {
      SnapRec &r = m_.snaps_.at(static_cast<size_t>(id));
      ++r.readers;
      states_.push_back(r);  // (the record may be reused for its fields; its host buffers are not while it is read)
    }
  }
  ~SequenceExport() override {
    release(pages_.size());
    release_snaps();
  }

  void run(const std::function<void()> &on_progress) override {
    Offload &o = *m_.off_;
    for (size_t i = 0; i < states_.size(); ++i) {
      const SnapRec &r = states_[i];
      const Offload::StateHead head{.pos = r.pos, .rope_delta = r.rope_delta, .mrope = r.mrope, .gdn_par = r.gdn_par, .ple = r.ple};
      put(i * o.layout.state_bytes(), &head, sizeof head);
      o.each_part(static_cast<int>(i), [&](int c, uint64_t at, size_t n) { put(at, r.host[c], n); });
    }
    snaps_read_ = true;
    const int pages = static_cast<int>(pages_.size()), step = o.batch_pages();
    for (int lo = 0; lo < pages; lo += step) {
      const int hi = std::min(pages, lo + step);
      for (int c = 0; c < o.layout.cards(); ++c) {
        std::vector<l0::Queue::CopyOp> ops;
        for (const auto &p : o.layout.copies(to_, pages, c, pages_, lo, hi)) ops.push_back({p.host, p.dev, p.bytes});
        o.out[static_cast<size_t>(c)].copy_batch(ops, false);
      }
      for (l0::Queue &q : o.out) q.wait();
      read_ = static_cast<size_t>(hi);
      on_progress();
    }
  }

  void reclaim() override {
    release(read_);
    if (snaps_read_) release_snaps();
  }
  int64_t held_tokens() const override { return static_cast<int64_t>(pages_.size() - released_) * model::KvPages::kPageTokens; }

 private:
  void put(uint64_t at, const void *from, size_t n) const {
    model::KvImageLayout::walk(to_, at, n, [&](uint8_t *host, size_t off, size_t k) { std::memcpy(host, static_cast<const uint8_t *>(from) + off, k); });
  }
  void release(size_t upto) {
    m_.kvp_.unhold(std::span(pages_).subspan(released_, upto - released_));
    released_ = upto;
  }
  void release_snaps() {
    for (const int id : snaps_) --m_.snaps_[static_cast<size_t>(id)].readers;
    snaps_.clear();
  }

  Model &m_;
  const model::KvImage &to_;
  std::vector<int> snaps_;       // ids still read
  std::vector<SnapRec> states_;  // their records as they were
  std::vector<int32_t> pages_;   // physical, in logical order
  size_t released_ = 0;
  std::atomic<size_t> read_{0};
  std::atomic<bool> snaps_read_{false};
};

void Model::offload_setup(double gib) {
  if (snap_cap_ <= 0) throw std::runtime_error("qwen38 model: KV offload needs the prefix cache's snapshots (--prefix-cache-gib)");
  const double room = static_cast<double>(util::host_mem().available) / kGiB - util::kHostKeepGib - util::kLoadHostOverheadGib;
  if (util::host_mem().ok && gib > room) {
    char m[240];
    std::snprintf(m, sizeof m, "qwen38 model: --kv-offload-gib %.1f: %.1f GiB of host RAM can be pinned (%.1f GiB stay for the process and the system): lower it, or free host RAM",
                  gib, std::max(0.0, room), util::kHostKeepGib + util::kLoadHostOverheadGib);
    throw std::runtime_error(m);
  }
  off_ = std::make_unique<Offload>(fab_);
  for (size_t left = static_cast<size_t>(gib * kGiB) / model::kKvBlockBytes * model::kKvBlockBytes; left > 0;) {
    const size_t n = std::min(left, kRegionBytes);
    off_->regions.emplace_back(static_cast<uint8_t *>(fab_.alloc_host(n)), n);
    left -= n;
  }
  for (int c = 0; c < nc_; ++c) {
    const auto card = static_cast<size_t>(c);
    off_->part_bytes.push_back(snap_bytes(c));
    off_->state[c] = fab_.alloc_host(std::max<size_t>(snap_bytes(c), 4096));
    for (std::vector<l0::Queue> *qs : {&off_->out, &off_->in}) qs->emplace_back(fab_.ze_context(), fab_.ze_device(card), fab_.copy(card).ordinal(), "kv-offload");
  }
}

// Where an image's bytes come from: the pool's buffers, final once it is allocated (kv_pool_alloc).
void Model::offload_layout() {
  std::vector<std::vector<model::PagedBuffer>> cards;
  size_t state = sizeof(Offload::StateHead);
  for (int c = 0; c < nc_; ++c) {
    cards.push_back(kv_page_bufs(c));
    state += snap_bytes(c);
  }
  constexpr size_t kLine = 64;  // a state starts at a cache line
  off_->layout = model::KvImageLayout(std::move(cards), (state + kLine - 1) / kLine * kLine);
}

std::span<const std::span<uint8_t>> Model::kv_offload_memory() const { return off_ ? std::span<const std::span<uint8_t>>(off_->regions) : std::span<const std::span<uint8_t>>(); }

uint64_t Model::kv_image_bytes(int64_t tokens, int states) const { return off_->layout.bytes(model::KvPages::pages_for(tokens), states); }

std::unique_ptr<model::KvExport> Model::kv_export(int slot, std::span<const int> snaps, const model::KvImage &to) {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();  // the last writes to the pages and the snapshots' own copies are done
  return std::make_unique<SequenceExport>(*this, slot, snaps, to);
}

void Model::kv_import(int slot, const model::KvImage &from, int state) {
  Offload &o = *off_;
  const int64_t pos = from.states.at(static_cast<size_t>(state));
  const int pages = model::KvPages::pages_for(from.tokens), n = model::KvPages::pages_for(pos), step = o.batch_pages();
  if (kvp_.held_pages(slot) < n) throw std::logic_error("qwen38 model: the slot holds no pages for the image's positions");
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  std::vector<int32_t> phys(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) phys[static_cast<size_t>(i)] = kvp_.page(slot, i);
  for (int lo = 0; lo < n; lo += step) {
    for (int c = 0; c < nc_; ++c) {
      std::vector<l0::Queue::CopyOp> ops;
      for (const auto &p : o.layout.copies(from, pages, c, phys, lo, std::min(n, lo + step))) ops.push_back({p.dev, p.host, p.bytes});
      o.in[static_cast<size_t>(c)].copy_batch(ops, false);
    }
    for (l0::Queue &q : o.in) q.wait();
  }
  const auto get = [&](uint64_t at, void *to, size_t bytes) {
    model::KvImageLayout::walk(from, at, bytes, [&](const uint8_t *host, size_t off, size_t k) { std::memcpy(static_cast<uint8_t *>(to) + off, host, k); });
  };
  Offload::StateHead head;
  get(static_cast<uint64_t>(state) * o.layout.state_bytes(), &head, sizeof head);
  SnapRec r{.pos = head.pos, .rope_delta = head.rope_delta, .mrope = head.mrope, .gdn_par = static_cast<int>(head.gdn_par), .ple = head.ple};
  o.each_part(state, [&](int c, uint64_t at, size_t bytes) { get(at, r.host[c] = o.state[c], bytes); });
  snap_apply(slot, r);
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();  // o.state is free for the next one
}

}  // namespace xenithium::arch::qwen38
