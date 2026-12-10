// Xenithium · the live expert exchange beside the MoE CPU path: see arch/common/exchange.hpp.
#include "xenithium/arch/common/exchange.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <sycl/sycl.hpp>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/model/placement.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::common {

namespace {

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

constexpr double kGiB = 1073741824.0;
constexpr uint8_t kColdFlag = 2;  // MoeWeights::cold: the CPU pool computes it

struct Span {
  uintptr_t lo, hi;  // page-aligned start, end
};

// The GGUF bytes of an expert, all cards: its gate rows, up rows and down rows (three ranges in the map).
std::array<Span, 3> gguf_spans(const IqExpertStore &s, int m, int e) {
  static const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const auto &l = s.layout(m);
  const auto v = s.cold_view(m, e, 0);
  const size_t gu = static_cast<size_t>(l.inter) * static_cast<size_t>(l.gu_row_bytes());
  const size_t dn = static_cast<size_t>(l.hidden) * v.dn_stride;
  const auto span = [](const uint8_t *p, size_t n) {
    const auto a = reinterpret_cast<uintptr_t>(p);
    return Span{a & ~(page - 1), a + n};
  };
  return {span(v.gate, gu), span(v.up, gu), span(v.down, dn)};
}

}  // namespace

ExpertExchange::ExpertExchange(Fabric &fab, IqExpertStore &store, const ExchangeTables &t, const ExchangeOptions &o)
    : fab_(fab), store_(store), t_(t), o_(o), M_(t.slots), E_(t.experts), C_(store.cards()), rng_(o.seed) {
  if (o.limit < 0 || o.limit > kMaxLimit) throw std::invalid_argument("expert exchange: limit 0.." + std::to_string(kMaxLimit));
  if (M_ < 1 || E_ < 1 || t.topk < 1) throw std::invalid_argument("expert exchange: slots, experts and topk must be > 0");
  if (static_cast<int>(t.tab.size()) != C_ || static_cast<int>(t.cold.size()) != C_ || !t.hits)
    throw std::invalid_argument("expert exchange: a table and a cold-flag array for each card, and the read counters");
  if (store.host_mode()) throw std::invalid_argument("expert exchange: the store is in host mode");
  if (o.read_ms < 0) throw std::invalid_argument("expert exchange: read_ms >= 0");
  if (o.test_random < 0 || o.test_random > o.limit) throw std::invalid_argument("expert exchange: test_random 0..limit");
  const size_t n = static_cast<size_t>(M_) * static_cast<size_t>(E_);
  target_.assign(n, 0);
  for (int m = 0; m < M_; ++m) {
    max_stride_ = std::max(max_stride_, store.layout(m).stride);
    for (int e = 0; e < E_; ++e) target_[idx(m, e)] = store.hot(m, e) ? 1 : 0;
  }
  no_enter_.assign(n, 0);
  no_leave_.assign(n, 0);
  seen_.assign(n, 0u);
  last_.assign(n, 0u);
  fab.compute(0).memcpy(seen_.data(), t.hits, n * 4).wait();
  if (o.limit > 0) {
    if (store.spares_free() < spares_for(o.limit)) throw std::invalid_argument("expert exchange: the store has fewer spare blobs than spares_for(limit)");
    if (o.test_random == 0) {
      const auto po = model::PlacementOptions::per_step(o.limit, o.half_life);
      const bool prior = t.rank && t.rank->size() == n;
      pl_ = std::make_unique<model::Placement>(M_, E_, target_, prior ? t.rank : nullptr, po, o.prior_tokens * t.topk);
    }
    for (Batch &b : batch_)
      for (int i = 0; i < o.limit * C_; ++i) {
        void *p = fab.alloc_host(max_stride_);
        staging_mem_.push_back(p);
        b.staging.push_back(static_cast<uint8_t *>(p));
      }
    if (!o.sync) worker_ = std::thread([this] { worker_main(); });
  }
  on_ = true;
}

ExpertExchange::~ExpertExchange() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    worker_.join();
  }
  // a copy may still write from the staging: free it only when every copy queue is done
  const auto t0 = clk::now();
  while (!copies_done() && ms_since(t0) < o_.sync_wait_ms) std::this_thread::sleep_for(std::chrono::microseconds(200));
  if (!copies_done()) {
    std::fprintf(stderr, "expert exchange: copies not done after %d ms at exit; the pinned staging is not freed\n", o_.sync_wait_ms);
    return;
  }
  for (void *p : staging_mem_) fab_.release(p);
}

// ---- the stages ------------------------------------------------------------------------------------------------------

void ExpertExchange::tick(int rows) {
  if (!on_) return;
  const auto t0 = clk::now();
  if (rows == 1) count();
  if (o_.limit > 0) {
    if (o_.sync) {
      if (rows == 1) choose();
      if (work_) {
        run_worker_job(*work_);
        Batch *b = work_;
        work_ = nullptr;
        st_.worker_ms += b->worker_ms, st_.prefetch_ms += b->prefetch_ms;
        if (start_copies(*b)) {
          const auto tc = clk::now();
          while (!copies_done()) {
            if (ms_since(tc) > o_.sync_wait_ms) {
              copy_ = b;
              turn_off("copies not done after " + std::to_string(o_.sync_wait_ms) + " ms (sync mode)");
              st_.tick_ms += ms_since(t0);
              return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
          }
          finish(*b);
        }
      }
    } else {
      // 1. finish: the copy stage's batch, when its copies are done on all cards
      if (copy_) {
        if (copies_done()) {
          finish(*copy_);
          copy_ = nullptr;
        } else {
          ++st_.late_copy;
          if (++copy_->age > o_.late_limit) {
            turn_off("copies not done after " + std::to_string(o_.late_limit) + " boundaries");
            st_.tick_ms += ms_since(t0);
            return;
          }
        }
      }
      // 2. copy: the worker's batch, when the worker is done and the copy stage is free
      if (work_ && job_done_.load(std::memory_order_acquire)) {
        if (!copy_) {
          Batch *b = work_;
          work_ = nullptr;
          st_.worker_ms += b->worker_ms, st_.prefetch_ms += b->prefetch_ms;
          if (start_copies(*b)) copy_ = b;
        }
      } else if (work_) {
        ++st_.late_worker;
      }
      // 3. choose (a 1-row step): a new batch for the worker
      if (rows == 1) choose();
    }
  }
  st_.tick_ms += ms_since(t0);
}

// The reads of the step that just ran (card 0's counters; 1-row steps only), counted against the placement of that
// step: the finish stage of this boundary runs after.
void ExpertExchange::count() {
  const size_t n = seen_.size();
  std::vector<uint32_t> now(n);
  fab_.compute(0).memcpy(now.data(), t_.hits, n * 4).wait();
  std::vector<double> delta(pl_ ? n : 0);
  for (int m = 0; m < M_; ++m)
    for (int e = 0; e < E_; ++e) {
      const size_t i = idx(m, e);
      const uint32_t d = now[i] - seen_[i];  // uint32 wrap-safe
      last_[i] = d;
      if (d == 0) continue;
      st_.picks += d;
      if (store_.hot(m, e)) st_.hot_picks += d;
      if (pl_) delta[i] = d;
    }
  seen_ = std::move(now);
  ++st_.steps;
  if (pl_) pl_->add_counts(delta);
}

void ExpertExchange::choose() {
  std::vector<Move> mv;
  if (pl_) {
    auto sw = pl_->round(&no_enter_, &no_leave_);  // the round also decays the scores, so it runs at every 1-row step
    if (work_) {  // the worker is still busy: no new batch this step
      for (const auto &w : sw) pl_->undo(w);
      return;
    }
    for (const auto &w : sw) {
      Move x;
      x.m = w.layer, x.in = w.cold, x.out = w.hot, x.gain = w.gain;
      mv.push_back(std::move(x));
    }
  } else if (o_.test_random > 0) {
    if (work_) return;
    choose_random(mv);
  }
  if (mv.empty()) return;
  Batch *b = &batch_[0] == copy_ ? &batch_[1] : &batch_[0];
  b->moves.clear();
  b->drops.clear();
  b->age = 0;
  b->worker_ms = b->prefetch_ms = 0;
  for (Move &x : mv) {
    x.to.assign(static_cast<size_t>(C_), nullptr);
    if (!store_.spare_take(x.m, x.to.data())) {
      if (pl_) pl_->undo({x.m, x.out, x.in, x.gain});
      ++st_.dropped;
      continue;
    }
    x.stage.assign(static_cast<size_t>(C_), nullptr);
    for (int c = 0; c < C_; ++c) x.stage[static_cast<size_t>(c)] = b->staging[b->moves.size() * static_cast<size_t>(C_) + static_cast<size_t>(c)];
    target_[idx(x.m, x.in)] = 1, target_[idx(x.m, x.out)] = 0;
    no_leave_[idx(x.m, x.in)] = 1, no_enter_[idx(x.m, x.out)] = 1;
    forget_pages(x.m, x.out);  // its pages are needed again: never drop them
    b->moves.push_back(std::move(x));
  }
  if (b->moves.empty()) return;
  b->drops.swap(pending_drops_);
  work_ = b;
  if (o_.sync) return;  // tick runs the job inline
  job_done_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(mu_);
    job_ = b;
  }
  cv_.notify_one();
}

// Test (a): exchanges among the experts the last step read, so that the moved experts are read again soon. At most one
// in a slot; the slots in random order.
void ExpertExchange::choose_random(std::vector<Move> &mv) {
  std::vector<int> slots(static_cast<size_t>(M_));
  for (int m = 0; m < M_; ++m) slots[static_cast<size_t>(m)] = m;
  std::shuffle(slots.begin(), slots.end(), rng_);
  std::vector<int> ins, outs;
  for (int m : slots) {
    if (static_cast<int>(mv.size()) >= o_.test_random) break;
    ins.clear(), outs.clear();
    for (int e = 0; e < E_; ++e) {
      const size_t i = idx(m, e);
      if (!last_[i]) continue;
      if (!target_[i] && !no_enter_[i]) ins.push_back(e);
      else if (target_[i] && !no_leave_[i]) outs.push_back(e);
    }
    if (ins.empty() || outs.empty()) continue;
    Move x;
    x.m = m;
    x.in = ins[std::uniform_int_distribution<size_t>(0, ins.size() - 1)(rng_)];
    x.out = outs[std::uniform_int_distribution<size_t>(0, outs.size() - 1)(rng_)];
    mv.push_back(std::move(x));
  }
}

// The GGUF pages of the expert not in the page cache (mincore), and MADV_WILLNEED for each 128 KiB piece that has
// one. One MADV_WILLNEED call reads at most max(read_ahead_kb, max_sectors_kb) of its range (the kernel caps it: 128 KiB
// on desktop's nvme1n1, so one 3 MiB call read 32 of 768 pages), so the pieces are of that size, and their reads all run
// at once. A piece's read can be lost (the drive's queue is full): the next call gives it again. Desktop check
// (scripts/willneed_check.py, 30 MiB in 12 ranges): all in the cache 6-8 ms after the first call.
int64_t ExpertExchange::read_pages(int m, int e) {
  static const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  constexpr uintptr_t kPiece = 128 * 1024;
  int64_t out = 0;
  for (const Span &r : gguf_spans(store_, m, e)) {
    const size_t n = (r.hi - r.lo + page - 1) / page;
    resident_.resize(std::max(resident_.size(), n));
    if (::mincore(reinterpret_cast<void *>(r.lo), r.hi - r.lo, resident_.data()) != 0) return static_cast<int64_t>(n);
    for (uintptr_t a = r.lo; a < r.hi; a += kPiece) {
      const size_t i0 = (a - r.lo) / page, i1 = std::min(n, i0 + kPiece / page);
      int64_t miss = 0;
      for (size_t i = i0; i < i1; ++i) miss += (resident_[i] & 1) ? 0 : 1;
      if (miss > 0) ::madvise(reinterpret_cast<void *>(a), std::min(kPiece, r.hi - a), MADV_WILLNEED);
      out += miss;
    }
  }
  return out;
}

// Worker thread (inline in sync mode): drop the pages over the cache limit; get the pages of both experts of each
// exchange into the page cache (the reads of all exchanges at once, so the drive gets large requests), or skip the
// exchange at the time bound; map the leaving experts' pages; cut the entering experts' card blobs into the staging.
// Only store calls that read the manifest and the map.
void ExpertExchange::run_worker_job(Batch &b) {
  const auto t0 = clk::now();
  if (store_.direct()) {
    // The store's direct cache holds the cold experts, and the page cache holds none: no page drop, no read through the
    // map. The entering expert comes from the cache or from an O_DIRECT read; the leaving one is read into the cache.
    for (Move &x : b.moves) {
      x.cold = false;
      x.ok = store_.gather_cards(x.m, x.in, x.stage.data());
      if (x.ok) store_.prefetch(x.m, x.out);
    }
    b.prefetch_ms = 0;
    b.worker_ms = ms_since(t0);
    return;
  }
  for (const auto &[m, e] : b.drops) store_.drop(m, e);
  const auto tp = clk::now();
  bool waiting = false;
  for (Move &x : b.moves) {
    x.cold = read_pages(x.m, x.out) + read_pages(x.m, x.in) > 0;
    waiting = waiting || x.cold;
  }
  const double bound = o_.sync ? o_.sync_wait_ms : o_.read_ms;
  while (waiting && ms_since(tp) < bound) {
    std::this_thread::sleep_for(std::chrono::microseconds(500));
    waiting = false;
    for (Move &x : b.moves) {
      if (x.cold) x.cold = read_pages(x.m, x.out) + read_pages(x.m, x.in) > 0;
      waiting = waiting || x.cold;
    }
  }
  b.prefetch_ms = ms_since(tp);
  for (Move &x : b.moves) {
    x.ok = !x.cold && store_.prefetch(x.m, x.out);
    if (!x.ok) continue;
    for (int c = 0; c < C_; ++c) store_.gather(x.m, x.in, c, x.stage[static_cast<size_t>(c)]);
  }
  b.worker_ms = ms_since(t0);
}

void ExpertExchange::worker_main() {
  if (o_.worker_cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(o_.worker_cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }
  for (;;) {
    Batch *b = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [this] { return stop_ || job_ != nullptr; });
      if (stop_) return;
      b = job_;
      job_ = nullptr;
    }
    run_worker_job(*b);
    job_done_.store(true, std::memory_order_release);
  }
}

bool ExpertExchange::start_copies(Batch &b) {
  std::vector<Move> keep;
  for (Move &x : b.moves) {
    if (x.ok) {
      keep.push_back(std::move(x));
      continue;
    }
    st_.skipped_cold += x.cold ? 1 : 0;
    drop_move(x);
  }
  b.moves.swap(keep);
  if (b.moves.empty()) return false;
  for (int c = 0; c < C_; ++c) {
    std::vector<l0::Queue::CopyOp> ops;
    for (const Move &x : b.moves)
      ops.push_back({x.to[static_cast<size_t>(c)], x.stage[static_cast<size_t>(c)], store_.layout(x.m).stride});
    fab_.copy(static_cast<size_t>(c)).copy_batch(ops, false);
  }
  b.age = 0;
  return true;
}

bool ExpertExchange::copies_done() {
  for (int c = 0; c < C_; ++c)
    if (!fab_.copy(static_cast<size_t>(c)).done()) return false;
  return true;
}

// The copies are done on all cards: the tables change on every card's compute queue (before the next step), the store
// follows, the leaving experts' blobs become spares. No step runs now, and the last step that read those blobs is done.
void ExpertExchange::finish(Batch &b) {
  std::vector<std::array<Entry, 2 * kMaxLimit>> ent(static_cast<size_t>(C_));
  int n = 0;
  std::vector<uint8_t *> old(static_cast<size_t>(C_));
  for (const Move &x : b.moves) {
    store_.relocate(x.m, x.in, x.to.data(), true);
    for (int c = 0; c < C_; ++c) old[static_cast<size_t>(c)] = const_cast<uint8_t *>(store_.card_blob(x.m, x.out, c));
    store_.relocate(x.m, x.out, nullptr, false);
    store_.spare_put(x.m, old.data());
    const auto hin = static_cast<uint32_t>(idx(x.m, x.in)), hout = static_cast<uint32_t>(idx(x.m, x.out));
    for (int c = 0; c < C_; ++c) {
      auto &ec = ent[static_cast<size_t>(c)];
      ec[static_cast<size_t>(n)] = {hin, 0u, x.to[static_cast<size_t>(c)]};
      ec[static_cast<size_t>(n) + 1] = {hout, kColdFlag, reinterpret_cast<const uint8_t *>(IqExpertStore::handle(x.m, x.out))};
    }
    n += 2;
    no_leave_[hin] = 0, no_enter_[hout] = 0;
    // the entering expert's pages (read by the gather) are not needed now; the leaving expert's are
    cache_.emplace_back(x.m, x.in);
    cache_bytes_ += static_cast<int64_t>(store_.layout(x.m).bytes) * C_;
  }
  for (int c = 0; c < C_; ++c) {
    const uint8_t **tab = t_.tab[static_cast<size_t>(c)];
    uint8_t *cold = t_.cold[static_cast<size_t>(c)];
    const std::array<Entry, 2 * kMaxLimit> e = ent[static_cast<size_t>(c)];
    fab_.compute(static_cast<size_t>(c)).parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
      tab[e[i].idx] = e[i].ptr;
      cold[e[i].idx] = static_cast<uint8_t>(e[i].flag);
    });
  }
  st_.exchanges += static_cast<int64_t>(b.moves.size());
  ++st_.batches;
  const int64_t limit = static_cast<int64_t>(o_.cache_gib * kGiB);
  while (limit > 0 && cache_bytes_ > limit && !cache_.empty()) {
    const auto [m, e] = cache_.front();
    cache_.pop_front();
    cache_bytes_ -= static_cast<int64_t>(store_.layout(m).bytes) * C_;
    pending_drops_.emplace_back(m, e);
    ++st_.page_drops;
  }
  b.moves.clear();
}

// A chosen exchange that cannot be made: the policy, the target and the masks as before; the spare back.
void ExpertExchange::drop_move(const Move &x) {
  if (pl_) pl_->undo({x.m, x.out, x.in, x.gain});
  target_[idx(x.m, x.in)] = 0, target_[idx(x.m, x.out)] = 1;
  no_leave_[idx(x.m, x.in)] = 0, no_enter_[idx(x.m, x.out)] = 0;
  store_.spare_put(x.m, x.to.data());
  ++st_.dropped;
}

// An expert that leaves VRAM: its pages must stay in the cache, so it leaves the drop lists.
void ExpertExchange::forget_pages(int m, int e) {
  const auto me = std::make_pair(m, e);
  const auto it = std::find(cache_.begin(), cache_.end(), me);
  if (it != cache_.end()) {
    cache_.erase(it);
    cache_bytes_ -= static_cast<int64_t>(store_.layout(m).bytes) * C_;
  }
  pending_drops_.erase(std::remove(pending_drops_.begin(), pending_drops_.end(), me), pending_drops_.end());
}

// The tables did not change for a batch that is not finished, so they stay valid. The batches in flight are left as
// they are (their spares are not given back).
void ExpertExchange::turn_off(const std::string &why) {
  on_ = false;
  off_reason_ = why;
  std::fprintf(stderr, "expert exchange: off: %s\n", why.c_str());
}

// ---- reports ---------------------------------------------------------------------------------------------------------

std::string ExpertExchange::setup_line() const {
  char b[512];
  if (o_.limit == 0) {
    std::snprintf(b, sizeof b, "on, count only (limit 0): the hit rate of the 1-row steps, no exchange");
    return b;
  }
  std::snprintf(b, sizeof b,
                "on: limit %d per step, %s, %d spare blobs for each blob size per card (store), staging %.0f MB pinned, half-life %.0f steps, "
                "prior %.0f reads per slot, page cache for experts in VRAM %s, page reads bound %d ms per batch, worker %s",
                o_.limit, o_.test_random ? ("TEST: " + std::to_string(o_.test_random) + " random exchanges per step").c_str() : "policy model::Placement",
                spares_for(o_.limit), static_cast<double>(staging_mem_.size() * max_stride_) / 1e6, o_.half_life, o_.prior_tokens * t_.topk,
                o_.cache_gib > 0 ? (std::to_string(o_.cache_gib).substr(0, 4) + " GiB").c_str() : "no limit", o_.sync ? o_.sync_wait_ms : o_.read_ms,
                o_.sync ? "inline (SYNC mode: an exchange is in the tables at the next step)" : (o_.worker_cpu >= 0 ? ("on CPU " + std::to_string(o_.worker_cpu)).c_str() : "not pinned"));
  return b;
}

std::string ExpertExchange::stats_line() const {
  char b[640];
  const auto &s = st_;
  std::snprintf(b, sizeof b,
                "hit rate %.4f (%llu of %llu picks hot, %lld 1-row steps); %lld exchanges in %lld batches, %lld dropped (%lld: pages not in the cache "
                "in %d ms); late: worker %lld, copies %lld boundaries; page drops %lld; host %.3f ms per step, worker %.2f ms per batch (wait for "
                "the page cache %.2f)%s%s",
                s.hit_rate(), static_cast<unsigned long long>(s.hot_picks), static_cast<unsigned long long>(s.picks), static_cast<long long>(s.steps),
                static_cast<long long>(s.exchanges), static_cast<long long>(s.batches), static_cast<long long>(s.dropped),
                static_cast<long long>(s.skipped_cold), o_.sync ? o_.sync_wait_ms : o_.read_ms, static_cast<long long>(s.late_worker),
                static_cast<long long>(s.late_copy), static_cast<long long>(s.page_drops), s.steps ? s.tick_ms / static_cast<double>(s.steps) : 0.0,
                s.batches ? s.worker_ms / static_cast<double>(s.batches) : 0.0, s.batches ? s.prefetch_ms / static_cast<double>(s.batches) : 0.0,
                on_ ? "" : "; OFF: ", on_ ? "" : off_reason_.c_str());
  return b;
}

int64_t ExpertExchange::check_tables() {
  const size_t n = static_cast<size_t>(M_) * static_cast<size_t>(E_);
  int64_t bad = 0;
  std::vector<const uint8_t *> tab(n);
  std::vector<uint8_t> cold(n);
  for (int c = 0; c < C_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(tab.data(), t_.tab[static_cast<size_t>(c)], n * sizeof(void *));
    q.memcpy(cold.data(), t_.cold[static_cast<size_t>(c)], n).wait();
    for (int m = 0; m < M_; ++m)
      for (int e = 0; e < E_; ++e) {
        const size_t i = idx(m, e);
        const bool ok = store_.hot(m, e) ? tab[i] == store_.card_blob(m, e, c) && cold[i] == 0
                                         : tab[i] == reinterpret_cast<const uint8_t *>(IqExpertStore::handle(m, e)) && cold[i] == kColdFlag;
        bad += ok ? 0 : 1;
      }
  }
  return bad;
}

}  // namespace xenithium::arch::common
