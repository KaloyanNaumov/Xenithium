// Xenithium · the expert exchange's scoring, off the step path: see arch/common/exchange_score.hpp.
#include "xenithium/arch/common/exchange_score.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "xenithium/model/placement.hpp"

namespace xenithium::arch::common {

namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }
}  // namespace

ExchangeScorer::ExchangeScorer(int slots, int experts, std::vector<uint8_t> hot, const std::vector<double> *prior, const ExchangeScoreOptions &o,
                               const uint32_t *counters)
    : o_(o), M_(slots), E_(experts), target_(std::move(hot)), rng_(o.seed) {
  const size_t n = static_cast<size_t>(M_) * static_cast<size_t>(E_);
  if (M_ < 1 || E_ < 1 || target_.size() != n) throw std::invalid_argument("exchange scorer: slots x experts hot flags");
  if (o.limit < 0 || o.test_random < 0 || o.test_random > o.limit) throw std::invalid_argument("exchange scorer: limit >= 0, test_random 0..limit");
  placed_ = target_;
  no_enter_.assign(n, 0), no_leave_.assign(n, 0);
  for (int i = 0; i < 2; ++i) counts_[i].assign(n, 0u), hot_[i] = placed_;
  job_.no_enter.assign(n, 0), job_.no_leave.assign(n, 0);
  fix_.reserve(64), new_fix_.reserve(64), job_.fix.reserve(64);
  seen_.assign(n, 0u), last_.assign(n, 0u);
  if (counters) std::memcpy(seen_.data(), counters, n * 4);
  if (o.limit > 0 && o.test_random == 0) {
    pl_ = std::make_unique<model::Placement>(M_, E_, target_, prior && prior->size() == n ? prior : nullptr,
                                             model::PlacementOptions::per_step(o.limit, o.half_life), o.prior_reads);
    delta_.assign(n, 0.0);
  }
  if (o.async) thread_ = std::thread([this] { thread_main(); });
}

ExchangeScorer::~ExchangeScorer() {
  if (!thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
}

uint32_t *ExchangeScorer::begin_snapshot() {
  if (snap_steps_ > 0) fix_.insert(fix_.end(), new_fix_.begin(), new_fix_.end());
  new_fix_.clear();
  hot_[fill_] = placed_;
  ++snap_steps_;
  return counts_[fill_].data();
}

void ExchangeScorer::submit() {
  if (snap_steps_ == 0) return;
  if (busy_) {
    ++st_.late;
    return;
  }
  Job &j = job_;
  j.counts = counts_[fill_].data(), j.hot = &hot_[fill_];
  j.steps = snap_steps_, j.gen = gen_;
  j.no_enter = no_enter_, j.no_leave = no_leave_;
  if (o_.test_random > 0) j.target = target_;
  j.undo.swap(undo_);
  undo_.clear();
  j.fix.swap(fix_);
  fix_.clear();
  fill_ ^= 1, snap_steps_ = 0;
  busy_ = true;
  if (!o_.async) {
    score(j);
    done_.store(true, std::memory_order_release);
    return;
  }
  done_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(mu_);
    go_ = true;
  }
  cv_.notify_one();
}

bool ExchangeScorer::holds(const Swap &w) const {
  const size_t in = idx(w.m, w.in), out = idx(w.m, w.out);
  return !target_[in] && !no_enter_[in] && target_[out] && !no_leave_[out];
}

bool ExchangeScorer::take(std::vector<Swap> &out) {
  out.clear();
  if (!busy_ || !done_.load(std::memory_order_acquire)) return false;
  busy_ = false;
  const Job &j = job_;
  st_.steps += j.steps, st_.picks += j.picks, st_.hot_picks += j.hot_picks;
  st_.ms += j.ms, ++st_.jobs;
  scored_on_ = j.thread;
  const bool old = j.gen != gen_;
  st_.rebased += old ? 1 : 0;
  for (const Swap &w : j.swaps) {
    if (!old || holds(w)) {
      out.push_back(w);
    } else {
      undo_.push_back(w);
      ++st_.stale;
    }
  }
  return true;
}

void ExchangeScorer::accept(const Swap &w) {
  target_[idx(w.m, w.in)] = 1, target_[idx(w.m, w.out)] = 0;
  no_leave_[idx(w.m, w.in)] = 1, no_enter_[idx(w.m, w.out)] = 1;
  ++gen_;
}

void ExchangeScorer::reject(const Swap &w) { undo_.push_back(w); }

void ExchangeScorer::published(const Swap &w) {
  if (snap_steps_ > 0) {  // needed only if this snapshot has to wait and gets one more step
    const auto in = static_cast<uint32_t>(idx(w.m, w.in)), out = static_cast<uint32_t>(idx(w.m, w.out));
    new_fix_.push_back({in, counts_[fill_][in], false}), new_fix_.push_back({out, counts_[fill_][out], true});
  }
  placed_[idx(w.m, w.in)] = 1, placed_[idx(w.m, w.out)] = 0;
  no_leave_[idx(w.m, w.in)] = 0, no_enter_[idx(w.m, w.out)] = 0;
  ++gen_;
}

void ExchangeScorer::dropped(const Swap &w) {
  target_[idx(w.m, w.in)] = 0, target_[idx(w.m, w.out)] = 1;
  no_leave_[idx(w.m, w.in)] = 0, no_enter_[idx(w.m, w.out)] = 0;
  undo_.push_back(w);
  ++gen_;
}

void ExchangeScorer::settle(int wait_ms) {
  std::vector<Swap> sw;
  for (int pass = 0; pass < 2; ++pass) {
    const auto t0 = clk::now();
    while (busy_ && !done_.load(std::memory_order_acquire)) {
      if (ms_since(t0) > wait_ms) return;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (take(sw))
      for (const Swap &w : sw) reject(w);
    submit();
  }
}

// One job (the scorer's thread; the engine thread with async false). The undone exchanges first: the policy's flags
// are then the target that the job's masks belong to.
void ExchangeScorer::score(Job &j) {
  const auto t0 = clk::now();
  j.thread = std::this_thread::get_id();
  j.swaps.clear();
  j.picks = j.hot_picks = 0;
  if (pl_)
    for (const Swap &w : j.undo) pl_->undo({w.m, w.out, w.in, w.gain});
  const size_t n = seen_.size();
  const uint8_t *hot = j.hot->data();
  // j.hot is the placement of the snapshot's last step: the reads before a change count as the placement was then
  for (const Fix &f : j.fix) j.hot_picks += f.was_hot ? f.count - seen_[f.i] : uint64_t{0} - (f.count - seen_[f.i]);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t d = j.counts[i] - seen_[i];  // uint32 wrap-safe
    last_[i] = d;
    if (pl_) delta_[i] = d;
    j.picks += d;
    if (hot[i]) j.hot_picks += d;
  }
  std::memcpy(seen_.data(), j.counts, n * 4);
  if (pl_) {
    pl_->add_counts(delta_);
    for (const auto &w : pl_->round(&j.no_enter, &j.no_leave)) j.swaps.push_back({w.layer, w.cold, w.hot, w.gain});  // the round also decays the scores
  } else if (o_.test_random > 0) {
    choose_random(j);
  }
  j.ms = ms_since(t0);
}

// Test: exchanges among the experts the last step read, so that the moved experts are read again soon. At most one in
// a slot; the slots in random order.
void ExchangeScorer::choose_random(Job &j) {
  std::vector<int> slots(static_cast<size_t>(M_));
  for (int m = 0; m < M_; ++m) slots[static_cast<size_t>(m)] = m;
  std::shuffle(slots.begin(), slots.end(), rng_);
  std::vector<int> ins, outs;
  for (int m : slots) {
    if (static_cast<int>(j.swaps.size()) >= o_.test_random) break;
    ins.clear(), outs.clear();
    for (int e = 0; e < E_; ++e) {
      const size_t i = idx(m, e);
      if (!last_[i]) continue;
      if (!j.target[i] && !j.no_enter[i]) ins.push_back(e);
      else if (j.target[i] && !j.no_leave[i]) outs.push_back(e);
    }
    if (ins.empty() || outs.empty()) continue;
    Swap w;
    w.m = m;
    w.in = ins[std::uniform_int_distribution<size_t>(0, ins.size() - 1)(rng_)];
    w.out = outs[std::uniform_int_distribution<size_t>(0, outs.size() - 1)(rng_)];
    j.swaps.push_back(w);
  }
}

void ExchangeScorer::thread_main() {
  if (o_.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(o_.cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [this] { return stop_ || go_; });
      if (stop_) return;
      go_ = false;
    }
    score(job_);
    done_.store(true, std::memory_order_release);
  }
}

}  // namespace xenithium::arch::common
