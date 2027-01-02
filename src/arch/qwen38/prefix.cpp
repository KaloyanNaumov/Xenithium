// Xenithium · qwen38 prefix cache: snapshots of a slot's sequence state, restore, fork, trim.
//
// The state of a slot outside its KV pages (model.hpp, "the prefix cache"): per GDN layer S and both conv windows, per
// QSA layer the raw indexer-key ring (position % 16), the PLE position ring, the drafter's indexer ring; on the host the
// position, the GDN parity and the PLE n-gram context. Every copy runs on the compute queue of its card, in order with
// the calls around it: a save gathers the pieces into a device staging buffer and copies it to pinned host memory in one
// transfer (nothing waits); a restore copies host -> staging -> the pieces. A fork copies the source's KV pages below the
// snapshot (every QSA layer's K / V / scales / compressed keys and the drafter's) into the destination's pages with
// kernels:kv_copy_pages, then restores.
#include <cstdio>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "kv_tier.hpp"
#include "model_internal.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

std::vector<std::pair<void *, size_t>> Model::snap_pieces(int c, int slot) const {
  const Card &K = *cards_.at(static_cast<size_t>(c));
  const size_t s = static_cast<size_t>(slot);
  std::vector<std::pair<void *, size_t>> v;
  for (int l : gs_.layers) {
    const k::GdnState &st = K.gst[static_cast<size_t>(l)];
    v.push_back({st.S + s * st.slot_S, st.slot_S * sizeof(float)});
    for (int pr = 0; pr < 2; ++pr) v.push_back({st.win[pr] + s * st.slot_win, st.slot_win * 2});
  }
  const size_t ring = static_cast<size_t>(k::kQsaRing) * k::kQsaIdxDim;
  for (int l : qs_.layers) v.push_back({K.qc[static_cast<size_t>(l)].ring + s * ring, ring * 2});
  v.push_back({K.ple_st.ring + s * K.ple_st.slot_elems, K.ple_st.slot_elems * 2});
  if (mtp_) v.push_back({mtp_->cards[static_cast<size_t>(c)].qc.ring + s * ring, ring * 2});
  if (dflash_)  // the DFlash drafter's context rings (per slot, not paged: a fork restores them)
    for (const auto &pc : dflash_->ring_pieces(c, slot)) v.push_back(pc);
  return v;
}

std::vector<size_t> Model::snap_piece_bytes(int c) const {
  std::vector<size_t> v;
  for (const auto &p : snap_pieces(c, 0)) v.push_back(p.second);
  return v;
}

size_t Model::snap_bytes(int c) const {
  size_t b = 0;
  for (const auto &p : snap_pieces(c, 0)) b += p.second;
  return b;
}

void Model::snap_copy(int slot, SnapRec &r, bool save) {
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    char *stage = static_cast<char *>(snap_stage_[c]);
    const auto pieces = snap_pieces(c, slot);
    size_t total = 0;
    for (const auto &p : pieces) total += p.second;
    // Kernels, not d2d memcpys the next step's kernels may overtake; the host copy and the kernels on each other's
    // events explicitly (the in-order queue alone did not order a copy and a kernel on the B60, L0 v2)
    std::vector<sycl::event> deps;
    if (!save) deps.push_back(q.memcpy(stage, r.host[c], total));
    std::vector<sycl::event> done;
    size_t off = 0;
    for (const auto &[dev, n] : pieces) {
      done.push_back(save ? k::copy_by_kernel(q, stage + off, dev, n) : k::copy_by_kernel(q, dev, stage + off, n, deps));
      off += n;
    }
    if (save) q.memcpy(r.host[c], stage, total, done);
  }
}

bool Model::snap_savable(int slot) const {
  const Seq &sq = seqs_.at(static_cast<size_t>(slot));
  return sq.pf_committed && !sq.pending && !sq.tainted && pf_run_slot() != slot;
}

int Model::snap_save(int slot) {
  if (snap_cap_ <= 0) return -1;
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  if (pf_run_slot() == slot) throw std::logic_error("qwen38 model: a snapshot with the slot's prefill call pending");
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  if (sq.tainted) return -2;  // not a state to continue from
  if (!sq.pf_committed || sq.pending) throw std::logic_error("qwen38 model: a snapshot is taken right after a prefill call");
  int id = -1;
  for (size_t i = 0; i < snaps_.size() && id < 0; ++i)
    if (!snaps_[i].used) id = static_cast<int>(i);
  if (id < 0) {
    if (static_cast<int>(snaps_.size()) >= snap_cap_) return -1;
    snaps_.emplace_back();
    id = static_cast<int>(snaps_.size()) - 1;
  }
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  for (int c = 0; c < nc_; ++c)
    if (!r.host[c]) r.host[c] = fab_.alloc_host(std::max<size_t>(snap_bytes(c), 4096));
  r.pos = sq.pos;
  r.rope_delta = sq.rope_delta;
  r.mrope = sq.mrope;
  r.gdn_par = sq.gdn_par;
  r.ple = sq.ple_ctx;
  r.used = true;
  if (dflash_) dflash_->settle(slot, std::numeric_limits<int64_t>::max());  // its deferred rows into the rings first
  snap_copy(slot, r, true);
  return id;
}

int Model::snap_prepin(int n) {
  int done = 0;
  while (done < n && static_cast<int>(snaps_.size()) < snap_cap_) {
    snaps_.emplace_back();  // unused: snap_save picks it before growing the store
    for (int c = 0; c < nc_; ++c) snaps_.back().host[c] = fab_.alloc_host(std::max<size_t>(snap_bytes(c), 4096));
    ++done;
  }
  if (done > 0 && static_cast<int>(snaps_.size()) == snap_cap_)
    std::fprintf(stderr, "qwen38 model: prefix cache: all %d snapshot ids' host buffers pinned ahead of use\n", snap_cap_);
  return done;
}

void Model::snap_sync() {
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
}

void Model::snap_free(int id) {
  if (id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) throw std::invalid_argument("qwen38 model: no such snapshot");
  snaps_[static_cast<size_t>(id)].used = false;  // the host buffers stay; a later copy queues behind the last (in order)
}

void Model::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  if (id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) throw std::invalid_argument("qwen38 model: no such snapshot");
  if (pf_run_slot() == slot) throw std::logic_error("qwen38 model: a restore with the slot's prefill call pending");
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  if (kv_held_tokens(slot) < r.pos) throw std::logic_error("qwen38 model: the slot holds no pages for the snapshot's positions");
  if (dflash_) dflash_->settle(slot, 0);  // the slot's deferred rows are replaced with the snapshot's rings
  snap_copy(slot, r, false);
  Seq &sq = seqs_[static_cast<size_t>(slot)];
  sq = Seq{};
  sq.pos = r.pos;
  sq.rope_delta = r.rope_delta;  // the snapshot's YaRN tier (the engine restores a tier's snapshots in that tier only)
  sq.mrope = r.mrope;
  sq.gdn_par = r.gdn_par;
  sq.last_rows = 0;  // as after a prefill call: committed, nothing to replay
  sq.ple_ctx = r.ple;
  sq.pf_committed = true;
  batch_slots_.erase(std::remove(batch_slots_.begin(), batch_slots_.end(), slot), batch_slots_.end());
}

void Model::snap_fork(int dst, int src, int id) {
  if (dst == src || dst < 0 || src < 0 || dst >= slots() || (src >= slots() && kv_host_held_tokens(src) == 0))
    throw std::invalid_argument("qwen38 model: a fork takes two slots, or a sequence in host memory and a slot");
  kv_copy_finish(src);
  if (id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) throw std::invalid_argument("qwen38 model: no such snapshot");
  const int n = model::KvPages::pages_for(snaps_[static_cast<size_t>(id)].pos);
  const bool from_host = kv_host_held_tokens(src) > 0;
  if ((from_host ? kv_host_.held_pages(src) : kvp_.held_pages(src)) < n || kvp_.held_pages(dst) < n)
    throw std::logic_error("qwen38 model: a fork needs the snapshot's pages on both slots");
  // the source's first pages may be in host memory (a parked sequence: all of them), the rest in the pool
  const int host_n = std::min(n, kv_host_.held_pages(src));
  const std::vector<int32_t> from = pool_pages_of(src, from_host ? 0 : n), to = pool_pages_of(dst, n);
  if (host_n > 0) kv_copy(KvPlace::host, kv_host_.pages_of(src).first(static_cast<size_t>(host_n)), KvPlace::pool, std::span(to).first(static_cast<size_t>(host_n)));
  if (host_n < n) kv_copy(KvPlace::pool, std::span(from).subspan(static_cast<size_t>(host_n)), KvPlace::pool, std::span(to).subspan(static_cast<size_t>(host_n)));
  snap_restore(dst, id);
}

// ---- parked sequences in host memory (ModelOptions::kv_host_gib) ----

std::vector<k::KvPageBuf> Model::kv_page_bufs(int c) const {
  std::vector<k::KvPageBuf> bufs;
  auto add = [&](const k::QsaCache &cc, const k::QsaShape &sh) {
    bufs.push_back({cc.k, k::qsa_page_kv_bytes(sh)});
    bufs.push_back({cc.v, k::qsa_page_v_bytes(sh)});
    if (cc.ks && cc.vs) {
      bufs.push_back({cc.ks, k::qsa_page_scale_floats(sh) * 4});
      bufs.push_back({cc.vs, k::qsa_page_vscale_floats(sh) * 4});
    }
    bufs.push_back({cc.kc, k::qsa_page_kc_elems(sh) * 2});
  };
  const Card &K = *cards_[static_cast<size_t>(c)];
  for (int l : qs_.layers) add(K.qc[static_cast<size_t>(l)], qs_.shape_of(c));
  if (mtp_) {  // the drafter's layer: the target's shape with its own KV dtype (drafter.cpp)
    auto sh = qs_.shape_of(c);
    sh.kv = opt_.mtp_kv;
    add(mtp_->cards[static_cast<size_t>(c)].qc, sh);
  }
  return bufs;
}

void Model::kv_host_alloc() {
  if (opt_.kv_host_gib <= 0 || snap_cap_ <= 0 || !kvp_.shared()) return;
  const double page_bytes = kv_page_bytes_all();
  double snapshots_bytes = 0;  // over every card
  for (int c = 0; c < nc_; ++c)
    snapshots_bytes += static_cast<double>(snap_cap_) * static_cast<double>(snap_bytes(c));  // pinned later, on first use
  double bytes = opt_.kv_host_gib * kGiB;
  if (const util::HostMem hm = util::host_mem(); hm.ok)  // the plan's cut (memory/fit.cpp): the process's own RAM still grows after the load
    bytes = std::min(bytes, static_cast<double>(hm.available) - (util::kHostKeepGib + util::kLoadHostOverheadGib) * kGiB - snapshots_bytes);
  const double most = opt_.kv_tier.on() ? kv_index_pages_ : std::numeric_limits<int>::max();  // an index-only id for every host page
  const int pages = static_cast<int>(std::clamp(bytes / page_bytes, 0.0, most));
  if (pages > 0) {
    for (int c = 0; c < nc_; ++c)
      for (const k::KvPageBuf &b : kv_page_bufs(c))
        kv_host_bufs_[c].push_back({fab_.alloc_host(std::max<size_t>(b.page_bytes * static_cast<size_t>(pages), 4096)), b.page_bytes});
    kv_host_ = model::KvHostPages(opt_.slots, pages);
    for (int c = 0; c < nc_; ++c) {
      const auto card = static_cast<size_t>(c);
      kv_out_.emplace_back(fab_.ze_context(), fab_.ze_device(card), fab_.copy(card).ordinal(), "kv to host");
    }
  }
  std::fprintf(stderr, "qwen38 model: parked conversations in host memory: %lld tokens, %.2f of the %.2f GiB asked for\n",
               static_cast<long long>(kv_host_tokens()), pages * page_bytes / kGiB, opt_.kv_host_gib);
}

std::vector<int32_t> Model::pool_pages_of(int slot, int n) const {
  std::vector<int32_t> pages(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) pages[static_cast<size_t>(i)] = kvp_.page(slot, i);
  return pages;
}

void Model::kv_copy(KvPlace from, std::span<const int32_t> src, KvPlace to, std::span<const int32_t> dst) {
  const int n = static_cast<int>(src.size());
  std::vector<int32_t> pairs(src.begin(), src.end());
  pairs.insert(pairs.end(), dst.begin(), dst.end());
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    // waited: the copy kernels read the pairs right behind, and the in-order queue alone did not order a copy and the
    // next kernel on the B60 (L0 v2)
    q.memcpy(fork_pages_[c], pairs.data(), pairs.size() * 4).wait();
    const std::vector<k::KvPageBuf> pool = kv_page_bufs(c);
    const std::vector<k::KvPageBuf> &source = from == KvPlace::host ? kv_host_bufs_[c] : pool, &target = to == KvPlace::host ? kv_host_bufs_[c] : pool;
    std::vector<k::KvPageMove> moves;
    for (size_t i = 0; i < pool.size(); ++i) moves.push_back({.from = source[i].base, .to = target[i].base, .page_bytes = pool[i].page_bytes});
    k::kv_move_pages(q, moves, fork_pages_[c], fork_pages_[c] + n, n);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();  // the next copy's pairs overwrite these
}

bool Model::kv_move_out(int slot, int64_t tokens) {
  const int n = model::KvPages::pages_for(tokens);
  if (kvp_.held_pages(slot) < n) throw std::logic_error("qwen38 model: slot " + std::to_string(slot) + " holds no pages for the " + std::to_string(tokens) + " tokens to move out");
  if (pf_run_slot() == slot) throw std::logic_error("qwen38 model: a move to host memory with the slot's prefill call pending");
  const int old = kv_old_pages_[static_cast<size_t>(slot)];  // there already
  if (n - old > kv_host_.free_pages()) return false;
  if (old > 0) kv_tier_->forget(kv_host_.pages_of(slot));  // a parked sequence takes no part in the block cache
  kv_old_pages_[static_cast<size_t>(slot)] = 0;
  const std::vector<int32_t> pages = pool_pages_of(slot, n);
  if (n > old) {
    const std::span<const int32_t> to = kv_host_.grow(slot, n - old);
    KvCopyOut copy{.owner = slot, .from = {pages.begin() + old, pages.end()}, .to = {to.begin(), to.end()}};
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();  // what the steps wrote to these pages is there
    kvp_.hold(copy.from);
    kv_copies_.push_back(std::move(copy));
    if (kv_copies_.size() == 1) kv_copy_send();
  }
  kvp_.release(slot);
  return true;
}

void Model::kv_copy_send() {
  constexpr size_t kBatchBytes = size_t{256} << 20;  // per card: what a step that needs pages at once waits for
  if (kv_copies_.empty()) return;
  KvCopyOut &o = kv_copies_.front();
  size_t page_bytes = 1;
  for (int c = 0; c < nc_; ++c) page_bytes = std::max(page_bytes, kv_page_bytes(c));
  o.sent = std::min(o.from.size(), o.read + std::max<size_t>(1, kBatchBytes / page_bytes));
  try {
    for (int c = 0; c < nc_; ++c) {
      const std::vector<k::KvPageBuf> pool = kv_page_bufs(c);
      std::vector<l0::Queue::CopyOp> ops;
      for (size_t b = 0; b < pool.size(); ++b) {
        const size_t bytes = pool[b].page_bytes;
        for (size_t i = o.read, end = i; i < o.sent; i = end) {  // neighbours on both sides in one copy
          for (end = i + 1; end < o.sent && o.from[end] == o.from[end - 1] + 1 && o.to[end] == o.to[end - 1] + 1;) ++end;
          ops.push_back({.dst = static_cast<uint8_t *>(kv_host_bufs_[c][b].base) + static_cast<size_t>(o.to[i]) * bytes,
                         .src = static_cast<const uint8_t *>(pool[b].base) + static_cast<size_t>(o.from[i]) * bytes,
                         .bytes = (end - i) * bytes});
        }
      }
      kv_out_[static_cast<size_t>(c)].copy_batch(ops, false);
    }
  } catch (const std::exception &e) {
    kv_copy_failed(e.what());
  }
}

// The first copy ends half done: its sequence is not in host memory. The other cards' parts end before the pages go back.
void Model::kv_copy_failed(const char *why) {
  for (l0::Queue &q : kv_out_) {
    try {
      q.wait();
    } catch (const std::exception &) {  // (the queue that failed)
    }
  }
  const KvCopyOut o = std::move(kv_copies_.front());
  kv_copies_.pop_front();
  std::fprintf(stderr, "qwen38 model: a copy of %zu KV pages to host memory failed: %s\n", o.from.size(), why);
  kvp_.unhold(std::span(o.from).subspan(o.read));
  kv_host_.drop(o.owner);
  kv_lost_.push_back(o.owner);
}

bool Model::kv_host_progress(bool wait) {
  if (kv_copies_.empty()) return false;
  try {
    for (l0::Queue &q : kv_out_) {
      if (wait) q.wait();
      else if (!q.done()) return false;
    }
    KvCopyOut &o = kv_copies_.front();
    kvp_.unhold(std::span(o.from).subspan(o.read, o.sent - o.read));
    o.read = o.sent;
    if (o.read == o.from.size()) kv_copies_.pop_front();
  } catch (const std::exception &e) {
    kv_copy_failed(e.what());
  }
  kv_copy_send();
  return true;
}

int64_t Model::kv_leaving_tokens() const {
  size_t pages = 0;
  for (const KvCopyOut &o : kv_copies_) pages += o.from.size() - o.read;
  return static_cast<int64_t>(pages) * model::KvPages::kPageTokens;
}

bool Model::kv_host_copying(int owner) const {
  return std::ranges::any_of(kv_copies_, [&](const KvCopyOut &o) { return o.owner == owner; });
}

void Model::kv_copy_finish(int owner) {
  while (kv_host_copying(owner)) kv_host_progress(true);
}

int Model::kv_host_take_lost() {
  if (kv_lost_.empty()) return -1;
  const int owner = kv_lost_.back();
  kv_lost_.pop_back();
  return owner;
}

bool Model::kv_host_hand_over(int from, int to, int64_t tokens) {
  if (!kv_host_copying(from)) kv_host_.keep(from, model::KvPages::pages_for(tokens));  // (a copy still writes the rest)
  kv_host_.hand_over(from, to);
  for (KvCopyOut &o : kv_copies_)
    if (o.owner == from) o.owner = to;
  std::ranges::replace(kv_lost_, from, to);
  return true;
}

void Model::kv_move_in(int slot, int64_t tokens) {
  const int n = model::KvPages::pages_for(tokens);
  kv_copy_finish(slot);
  if (kv_host_.held_pages(slot) < n || kvp_.held_pages(slot) < n)
    throw std::logic_error("qwen38 model: slot " + std::to_string(slot) + " cannot take " + std::to_string(tokens) + " tokens back from host memory");
  kv_copy(KvPlace::host, kv_host_.pages_of(slot).first(static_cast<size_t>(n)), KvPlace::pool, pool_pages_of(slot, n));
  kv_host_.drop(slot);
}

bool Model::live_ok(int slot) const {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  if (sq.broken || sq.tainted || sq.pending || pf_run_slot() == slot) return false;
  // a prefill call replays up to 4 pending GDN rows (kSegAccept), as a chain (not a tree's branch)
  return sq.pf_committed || (sq.last_rows <= k::kGdnRows && (sq.last_rows == 0 || sq.path == 0));
}

void Model::kv_trim(int slot, int64_t tokens) {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  kv_return_old_pages(slot);
  kvp_.trim(slot, tokens);
  kv_upload();
}

// ---- running sequences with old pages in host memory (ModelOptions::kv_tier; kv_tier.hpp) ----

double Model::kv_page_bytes_all() const {
  double bytes = 0;
  for (int c = 0; c < nc_; ++c) bytes += static_cast<double>(kv_page_bytes(c));
  return bytes;
}

void Model::kv_tier_setup() {
  if (!opt_.kv_tier.on()) return;
  if (kv_host_.pages() == 0)
    throw std::invalid_argument("qwen38 model: decoding from host memory (" + std::to_string(opt_.kv_tier.cache_tokens) +
                                " tokens of block copies) needs a host pool: set kv_host_gib, a prefix cache and a shared KV pool");
  if (mtp_) throw std::invalid_argument("qwen38 model: decoding from host memory needs a drafter without KV pages (DFlash), not the MTP layer");
  std::vector<int32_t> cache_pages = kvp_.set_aside(model::KvPages::pages_for(opt_.kv_tier.cache_tokens));
  if (cache_pages.empty())
    throw std::runtime_error("qwen38 model: the KV pool (" + std::to_string(kvp_.pool_tokens()) + " tokens) has no room for " +
                             std::to_string(opt_.kv_tier.cache_tokens) + " tokens of block copies");
  std::vector<KvTier::CardLayers> cards;
  for (int c = 0; c < nc_; ++c) {
    KvTier::CardLayers card{.shape = qs_.shape_of(c), .caches = {}, .host = {}};
    size_t buf = 0;  // of kv_host_bufs_, in kv_page_bufs' order
    for (int l : qs_.layers) {
      k::QsaCache &cc = cards_[static_cast<size_t>(c)]->qc[static_cast<size_t>(l)];
      card.caches.push_back(&cc);
      k::KvBlockBufs host;
      const size_t kv_bufs = cc.ks && cc.vs ? 4 : 2;
      for (size_t b = 0; b < kv_bufs; ++b) host.base[b] = static_cast<uint8_t *>(kv_host_bufs_[c][buf++].base);
      ++buf;  // the compressed keys
      card.host.push_back(host);
    }
    cards.push_back(std::move(card));
  }
  kv_tier_ = std::make_unique<KvTier>(fab_, std::move(cards), KvTier::Sizes{.pool_pages = kvp_.pool_pages(), .host_pages = kv_host_.pages(), .step_rows = Head::kRows},
                                      std::move(cache_pages));
}

void Model::kv_host_drop(int slot) {
  kv_copy_finish(slot);
  std::erase(kv_lost_, slot);
  if (slot < slots()) {
    int &old = kv_old_pages_[static_cast<size_t>(slot)];
    if (old > 0) kv_tier_->forget(kv_host_.pages_of(slot));
    old = 0;
  }
  kv_host_.drop(slot);
}

void Model::kv_move_old_pages(int slot) {
  constexpr int kLeastPages = 16;  // 1,024 tokens at a time
  if (!kv_tier_) return;
  int &old = kv_old_pages_[static_cast<size_t>(slot)];
  const int64_t behind = seqs_[static_cast<size_t>(slot)].pos - opt_.kv_tier.window_tokens;
  const int n = std::min(static_cast<int>(std::max<int64_t>(behind, 0) / model::KvPages::kPageTokens) - old, kv_host_.free_pages());
  if (n < kLeastPages) return;
  kv_tier_->settle();  // the round under way reads the slot's list of host pages
  const std::span<const int32_t> host = kv_host_.grow(slot, n);
  const std::vector<int32_t> pages = pool_pages_of(slot, old + n), from(pages.begin() + old, pages.end());
  kv_copy(KvPlace::pool, from, KvPlace::host, host);
  std::vector<int32_t> ids;
  for (const int32_t h : host) ids.push_back(kv_tier_->index_page(h));
  std::vector<int32_t> pairs = from;
  pairs.insert(pairs.end(), ids.begin(), ids.end());
  for (int c = 0; c < nc_; ++c) {  // the compressed keys stay in VRAM, under the new ids
    auto &q = fab_.compute(c);
    q.memcpy(fork_pages_[c], pairs.data(), pairs.size() * 4).wait();
    std::vector<k::KvPageBuf> keys;
    for (int l : qs_.layers) keys.push_back({cards_[static_cast<size_t>(c)]->qc[static_cast<size_t>(l)].kc, k::qsa_page_kc_elems(qs_.shape_of(c)) * 2});
    k::kv_copy_pages(q, keys, fork_pages_[c], fork_pages_[c] + n, n);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  kv_tier_->pages_leave(host, from);
  kvp_.leave_pool(slot, old, ids);
  kv_upload();
  old += n;
}

void Model::kv_return_old_pages(int slot) {
  int &old = kv_old_pages_[static_cast<size_t>(slot)];
  if (old == 0) return;
  if (!kvp_.return_to_pool(slot, old))
    throw std::runtime_error("qwen38 model: the KV pool has no room for the " + std::to_string(old * model::KvPages::kPageTokens) + " old tokens of slot " +
                             std::to_string(slot) + " (" + std::to_string(kvp_.free_tokens()) + " free)");
  kv_copy(KvPlace::host, kv_host_.pages_of(slot), KvPlace::pool, pool_pages_of(slot, old));
  kv_upload();
  kv_host_drop(slot);
}

void Model::kv_tier_step_done(std::span<const SeqRows> segs, int rows) {
  if (!kv_tier_) return;
  std::vector<std::span<const int32_t>> row_pages;
  row_pages.reserve(static_cast<size_t>(rows));
  for (const SeqRows &g : segs) {
    const int old = kv_old_pages_[static_cast<size_t>(g.slot)];
    row_pages.insert(row_pages.end(), static_cast<size_t>(g.rows), old > 0 ? kv_host_.pages_of(g.slot).first(static_cast<size_t>(old)) : std::span<const int32_t>{});
  }
  kv_tier_->step_done(step_parity_ ^ 1, row_pages);  // (the step flipped the parity it was recorded with)
}

}  // namespace xenithium::arch::qwen38
