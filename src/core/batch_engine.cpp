#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/prefill_plan.hpp"
#include "xenithium/util/debug_parts.hpp"
#include "xenithium/core/frame_caps.hpp"  // the frame model's capability table
#include "xenithium/util/env.hpp"
#include "xenithium/util/kv_capacity_error.hpp"
#include "xenithium/util/host_mem.hpp"

#include <unistd.h>

#include <algorithm>
#include <bit>
#include <functional>
#include <numeric>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <thread>

namespace xenithium::core {

namespace {
using dsec = std::chrono::duration<double>;
constexpr double kBytesPerGib = 1024.0 * 1024.0 * 1024.0;
double gib_of(uint64_t bytes) { return static_cast<double>(bytes) / kBytesPerGib; }

constexpr int kTreePathMax = 64;  // a tree row's path tokens (a segment holds <= max_rows rows)

// The leading rows of a draft tree that are a chain: row r's parent is row r - 1 (parents[0] = -1 is the fed token's
// row). At most `rows`, at least 1.
int first_path_rows(const std::vector<int> &parents, int rows) {
  int n = 1;
  while (n < rows && static_cast<size_t>(n) < parents.size() && parents[static_cast<size_t>(n)] == n - 1) ++n;
  return n;
}

void merge(Histogram &to, const Histogram &from) {
  for (int i = 0; i <= Histogram::kBounds; ++i) to.bucket[i] += from.bucket[i];
  to.sum += from.sum;
  to.count += from.count;
}

// Prefill cost per call before the engine has its own samples: a fixed part and a part per row (ms).
constexpr double kPfFixedMs = 29.0, kPfRowMs = 0.32;
constexpr int kPfSamples = 32;
constexpr int kPfQuantum = 64;  // budget rows are a multiple of this
}  // namespace

// Sampling workers: run fn(i) for i < n on the engine thread plus the workers; returns when all ran.
// An index is claimed together with the job's generation (one atomic word), so a worker that wakes
// late can never run a finished job's function on the next job's indices.
struct BatchEngine::Pool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, done_cv;
  const std::function<void(size_t)> *fn = nullptr;
  size_t n = 0;
  std::atomic<uint64_t> ticket{0};  // generation << 32 | next index
  size_t done = 0;
  uint64_t gen = 0;
  bool quit = false;

  explicit Pool(int workers) {
    for (int w = 0; w < workers; ++w)
      th.emplace_back([this] {
        uint64_t seen = 0;
        while (true) {
          const std::function<void(size_t)> *f;
          size_t cnt;
          uint64_t g;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = g = gen;
            f = fn;
            cnt = n;
          }
          if (f) run(f, cnt, g);
        }
      });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      quit = true;
    }
    cv.notify_all();
    for (auto &t : th) t.join();
  }
  void run(const std::function<void(size_t)> *f, size_t cnt, uint64_t g) {
    size_t mine = 0;
    while (true) {
      uint64_t cur = ticket.load();
      if ((cur >> 32) != (g & 0xffffffffu) || (cur & 0xffffffffu) >= cnt) break;
      if (!ticket.compare_exchange_weak(cur, cur + 1)) continue;
      (*f)(static_cast<size_t>(cur & 0xffffffffu));
      ++mine;
    }
    if (mine) {
      std::lock_guard<std::mutex> lk(mu);
      done += mine;
      if (done == n) done_cv.notify_all();
    }
  }
  void operator()(size_t cnt, const std::function<void(size_t)> &f) {
    uint64_t g;
    {
      std::lock_guard<std::mutex> lk(mu);
      fn = &f;
      n = cnt;
      done = 0;
      g = ++gen;
      ticket = (g & 0xffffffffu) << 32;
    }
    cv.notify_all();
    run(&f, cnt, g);
    std::unique_lock<std::mutex> lk(mu);
    done_cv.wait(lk, [&] { return done == n; });
    fn = nullptr;
  }
};

BatchEngine::BatchEngine(StepModel &m, BatchConfig cfg) : m_(m), cfg_(std::move(cfg)) {
  cfg0_thinking_budget_ = cfg_.thinking_budget;
  if (cfg_.store_policy != "fast" && cfg_.store_policy != "ahead" && cfg_.store_policy != "evict")
    throw std::invalid_argument("batch engine: store_policy `" + cfg_.store_policy + "` is not fast, ahead or evict");
  if (cfg_.store_after_requests < 1) throw std::invalid_argument("batch engine: store_after_requests must be at least 1");
  store_mode_.store(cfg_.store_policy == "fast" ? kStoreFast : cfg_.store_policy == "ahead" ? kStoreAhead : kStoreEvict, std::memory_order_relaxed);
  store_after_.store(cfg_.store_after_requests, std::memory_order_relaxed);
  cfg0_store_policy_ = cfg_.store_policy;
  cfg0_store_after_ = cfg_.store_after_requests;
  if (const auto p = util::env_text("XEN_GRAMMAR_DRAFT_LOG"); p && !p->empty()) {
    draft_log_ = std::fopen(std::string(*p).c_str(), "a");
    if (!draft_log_) std::fprintf(stderr, "engine: XEN_GRAMMAR_DRAFT_LOG %s cannot be opened: no draft log\n", std::string(*p).c_str());
  }
  if (cfg_.model.max_model_len <= 0 || cfg_.model.max_model_len > m_.capacity())
    cfg_.model.max_model_len = static_cast<int32_t>(m_.capacity());
  cfg_.model.prompt_logprobs = m_.prompt_logprobs();
  cfg_.model.steering = m_.steering_profiles();
  for (auto &row : step_n_)  // each shape's first steps record its graphs, untimed
    for (int &n : row) n = -kWarmSteps;
  for (auto &a : ver_n_)
    for (int &n : a) n = -kWarmSteps;
  for (auto &a : pass_n_)
    for (int &n : a) n = -kWarmSteps;
  for (auto &a : deep_n_)
    for (int &n : a) n = -kWarmSteps;
  for (int &k : cur_k_) k = -1;  // no held layout / depth yet at any sequence count
  for (auto &row : conf_p_)
    for (float &p : row) p = -1.f;
  for (int &d : cur_depth_) d = -1;
  const int slots = std::min(m_.slots(), m_.max_rows());
  stats_.slots = static_cast<uint32_t>(slots);
  for (int s = slots - 1; s >= 0; --s) free_slots_.push_back(s);
  kv_shared_ = m_.kv_pool_tokens() > 0;
  kv_stats();
  pc_.assign(static_cast<size_t>(m_.slots()), SlotCache{});
  pc_on_ = cfg_.prefix_cache && m_.snap_capacity() > 0;  // 
  if (pc_on_) snap_host_bytes_ = m_.snap_host_bytes();
  if (pc_on_ && !cfg_.prefix_disk_dir.empty() && cfg_.prefix_disk_gib.value_or(1.0) > 0.0) disk_open();
  pc_stats();
  // the snapshot policy switches (BatchConfig::prefix_mark_last ...)
  if (pc_on_ && (cfg_.prefix_mark_last || cfg_.prefix_slot_reserve || cfg_.prefix_fork_unshared) && util::env_flag("XEN_PF_LOG"))
    std::fprintf(stderr, "engine: prefix cache policy: mark at the last call start %d, slot reserve %d, forks reserve unshared pages %d\n",
                 int(cfg_.prefix_mark_last), int(cfg_.prefix_slot_reserve), int(cfg_.prefix_fork_unshared));
  ready_.store(!pc_on_ || m_.snap_prepin_done(), std::memory_order_relaxed);
  tiers_ = std::max(1, m_.rope_tiers());
  // KV offloading: the CPU primary tier (a pinned host pool) and/or the file-system tier, only with a model that has the
  // store open. Off, nothing below runs.
  spill_on_ = pc_on_ && (!cfg_.kv_spill_dir.empty() || cfg_.kv_cpu_tier) && m_.spill_on();
  spill_idx_.set_max(cfg_.kv_spill_records > 0 ? static_cast<size_t>(cfg_.kv_spill_records) : 0);
  if (spill_on_) {
    if (cfg_.kv_cpu_tier)
      std::fprintf(stderr, "engine: KV offloading to the CPU tier on: %.2f GiB pinned host memory%s, sequences of %lld tokens or more\n",
                   static_cast<double>(cfg_.kv_cpu_bytes) / 1073741824.0, cfg_.kv_spill_dir.empty() ? "" : " with the file-system tier behind it",
                   static_cast<long long>(cfg_.kv_spill_min_tokens));
    if (!cfg_.kv_spill_dir.empty())
      std::fprintf(stderr, "engine: KV offloading to the file-system tier on: %s (cap %.2f GiB, %d records, sequences of %lld tokens or more)\n",
                   cfg_.kv_spill_dir.c_str(), cfg_.kv_spill_gib, cfg_.kv_spill_records, static_cast<long long>(cfg_.kv_spill_min_tokens));
    if (cfg_.store_policy == "fast")  // nothing is ever written, so nothing can come back (unless the directory holds records of an earlier run)
      std::fprintf(stderr, "engine: warning: KV offloading is on and the store policy is fast: no conversation is ever copied into the tier. "
                           "--kv-store-policy ahead copies each from its second request on (kv.set store_policy while serving)\n");
    const std::string idx_path = spill_idx_path();  // "": the CPU tier alone keeps nothing across a restart
    if (!idx_path.empty()) idx_flush_.start(idx_path);  // index.bin is written on its own thread, never on the scheduler's
    const auto lres = spill_idx_.load_index_status(idx_path, m_.spill_model_tag());
    if (lres == model::KvSpillIndex::LoadResult::kTagMismatch) {
      std::fprintf(stderr, "engine: KV offload index %s belongs to another model or configuration; dropping the index and sweeping the old records\n",
                   idx_path.c_str());
      ::unlink(idx_path.c_str());
      m_.spill_clear();
      stats_.spill_bytes = m_.spill_disk_bytes();
    } else if (lres == model::KvSpillIndex::LoadResult::kOk) {
      spill_idx_.prune([&](const model::KvSpillIndex::Entry &e) {
        return m_.spill_has(e.snap_key) && (e.kv_key == 0 || m_.spill_has(e.kv_key));
      });
      spill_idx_.set_max(cfg_.kv_spill_records > 0 ? static_cast<size_t>(cfg_.kv_spill_records) : 0);
      for (const auto &[kv, sn] : spill_idx_.take_trimmed()) m_.spill_drop(kv, sn);
      if (spill_idx_.size() > 0) {
        std::fprintf(stderr, "engine: KV offload restored %zu persistent sequence(s) from %s\n", spill_idx_.size(), idx_path.c_str());
        stats_.spill_bytes = m_.spill_disk_bytes();
      }
    }
    kv_info_ = cfg_.kv_offload_info;
    kv_info_.on = true;
    if (cfg_.kv_cpu_tier && m_.kv_token_bytes() > 0)  // the pool's bytes over the cards' bytes per token (vllm cpu_kv_cache_size_tokens)
      kv_info_.cpu_kv_cache_size_tokens = static_cast<int64_t>(cfg_.kv_cpu_bytes / m_.kv_token_bytes());
  }
  check_frame_model();
  if (cfg_.sample_threads > 1) pool_ = std::make_unique<Pool>(std::min(cfg_.sample_threads, m_.max_rows()) - 1);
  if (m_.tower_facts().dynamic) {
    // The vision tower waits in host memory; an image prompt brings it up through the KV pool's room (core/tower_placement.hpp).
    struct Port final : TowerPort {
      explicit Port(BatchEngine &e) : e_(e) {}
      uint64_t bytes_per_card() override { return e_.m_.tower_facts().bytes_per_card; }
      uint64_t host_bytes() override { return e_.m_.tower_facts().host_bytes; }
      // An encode under way, or an admitted prompt whose images are not encoded yet (it was admitted with the tower up and must find it
      // there; asked only when the idle release is due or by hand, so the scan of the prompts is not paid every loop).
      bool busy() override {
        if (e_.in_pend_.has_value() || e_.m_.tower_busy()) return true;
        for (const auto &a : e_.active_)
          if (!a->inputs_ready && e_.m_.prefill_inputs_need_tower(a->prompt.data() + a->prefilled, static_cast<int>(a->prompt.size() - a->prefilled))) return true;
        return false;
      }
      std::string make_room(uint64_t need) override {
        StepModel &m = e_.m_;
        const bool single = m.vram_free_bytes() < 0;  // free memory not measurable: one shrink by the whole need, trusted
        for (int round = 0; round < 4; ++round) {
          const int64_t free = m.vram_free_bytes();
          if (free >= 0 && static_cast<uint64_t>(free) >= need) return {};
          const int64_t deficit = free >= 0 ? static_cast<int64_t>(need) - free : static_cast<int64_t>(need);
          if (!e_.kv_shared_ || !m.kv_resizable())
            return "the cards have " + std::to_string(std::max<int64_t>(free, 0) >> 20) + " MiB free, the tower needs " + std::to_string(need >> 20) +
                   " MiB, and the KV pool is fixed (a pool given as --kv-pool-tokens N, or not extensible)";
          const int64_t pb = m.kv_page_bytes(), page_tokens = std::max<int64_t>(m.kv_page_tokens(), 1);
          if (pb <= 0) return "the KV page size is not known: the pool cannot be shrunk by bytes";
          const memory::KvResizeState ks = m.kv_resize_state();
          const int64_t pool = m.kv_pool_tokens() / page_tokens;
          if (pool <= ks.least) return "the KV pool is at one context (" + std::to_string(ks.least) + " blocks): it has nothing more to give";
          // The bytes first; a physical object goes back whole, so a shrink returns a little less than the pages it drops: each further
          // round asks for 64 MiB more.
          const int64_t take = (deficit + pb - 1) / pb + round * std::max<int64_t>(1, (64ll << 20) / pb);
          memory::KvResizeAsk ask;
          ask.kind = memory::KvResizeAsk::Kind::blocks;
          ask.blocks = std::max<int64_t>(pool - take, ks.least);
          ask.partial = true;
          ask.evict_parked = true;
          const memory::KvResizeResult r = e_.kv_resize_now(ask);
          if (!r.ok && r.blocks_after >= r.blocks_before) return "the KV pool could not give the room: " + r.reason;
          if (single) return {};
        }
        const int64_t free = m.vram_free_bytes();
        if (free >= 0 && static_cast<uint64_t>(free) >= need) return {};
        return "the KV pool gave what its free blocks allowed and the cards still have " + std::to_string(std::max<int64_t>(free, 0) >> 20) + " MiB free of the " +
               std::to_string(need >> 20) + " MiB the tower needs (running requests hold the rest)";
      }
      std::string upload() override { return e_.m_.tower_upload(); }
      std::string set_host_encode(bool on, int threads) override { return e_.m_.tower_set_host_encode(on, threads); }
      uint64_t host_weight_bytes() override { return e_.m_.tower_facts().host_weight_bytes; }
      void release() override { e_.m_.tower_release(); }
      void take_back() override {
        if (!e_.kv_shared_ || !e_.m_.kv_resizable()) return;
        memory::KvResizeAsk ask;
        ask.kind = memory::KvResizeAsk::Kind::fit;
        ask.partial = true;
        (void)e_.kv_resize_now(ask);
      }
      BatchEngine &e_;
    };
    tower_port_ = std::make_unique<Port>(*this);
    tower_ = std::make_unique<TowerPlacement>(
        *tower_port_, TowerOptions{.policy = cfg_.tower_policy, .host_threads = cfg_.tower_host_threads, .demote_idle_s = cfg_.tower_demote_idle_s}, [] { return std::chrono::duration<double>(clock::now().time_since_epoch()).count(); }, m_.tower_facts().resident);
  }
}

void BatchEngine::check_frame_model() const {
  if (m_.frame_width() <= 0) return;
  // what the batch's configuration asks of the model; the model's own capabilities are the table in
  // core/frame_caps.cpp, which is what makes a capability's inherited default a stated answer rather than an accident
  auto refuse = [](const std::string &what) {
    throw std::invalid_argument("batch engine: a model of frames (speech) runs plain steps on its own per-slot state; " + what);
  };
  if (cfg_.lookup > 0) refuse("the lookup drafts are on (lookup " + std::to_string(cfg_.lookup) + ")");
  if (cfg_.media_token >= 0 || cfg_.media_token_of) refuse("a media token is set (its prompt ids past the vocabulary are its own rows)");
  frame_check(m_, cfg_);
}

BatchEngine::~BatchEngine() {
  stop();
  // Flush parked slots to the tier before freeing their snapshots so active sessions survive restarts. Runs before the
  // model's destructor closes the writer, bounded by a 20 s cap so a service shutdown stays within SIGKILL timeouts.
  if (spill_on_ && !cfg_.kv_cpu_tier) {  // (a pool of host memory outlives nothing: its flush would be written to be lost)
    constexpr double kFlushLimitS = 20.0;
    const auto t0 = clock::now();
    int flushed = 0;
    bool timed_out = false;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      if (dsec(clock::now() - t0).count() >= kFlushLimitS) {
        timed_out = true;
        break;
      }
      const SlotCache &sc = pc_[static_cast<size_t>(s)];
      if (!sc.hist.empty() && !sc.snaps.empty()) {
        m_.spill_drain();  // the writers' staging is bounded and a save that finds no room is dropped: here, at shutdown, the writes already queued finish first
        const size_t n0 = spill_idx_.size();
        pc_tier2_write(s, sc.hist, /*save_idx=*/false);
        if (spill_idx_.size() > n0) ++flushed;
      }
    }
    // the final index (with the slots just flushed): written here, on this thread, with no time cap; the scheduler has
    // stopped, so nobody waits for it. A write the flusher thread still has in flight is older and is never renamed over
    // this one (b-line d7b34aa1: abandoning it after a few seconds of a busy disk lost the flushed slots on restart).
    if (idx_flush_.started()) {
      const auto ti = clock::now();
      std::string idx_err;
      const bool idx_ok = idx_flush_.finish(spill_idx_.serialize_index(m_.spill_model_tag()), &idx_err);
      const double idx_s = dsec(clock::now() - ti).count();
      if (!idx_ok)
        std::fprintf(stderr, "engine: KV offload index at shutdown: write failed (%s); index.bin keeps the last index written\n", idx_err.c_str());
      else if (idx_s >= 1.0)
        std::fprintf(stderr, "engine: KV offload index written at shutdown in %.1f s\n", idx_s);
    }
    if (flushed > 0 || timed_out)
      std::fprintf(stderr, "engine: KV offload shutdown flush wrote %d slot(s) in %.1f s%s\n", flushed, dsec(clock::now() - t0).count(),
                   timed_out ? " (20 s cap reached)" : "");
  }
  while (disk_idle_work()) {}  // finish checkpoints already captured before the slots go away
  if (draft_log_) std::fclose(draft_log_);
  // the prefix cache's snapshots go back to the model (a later engine over the same model would
  // otherwise find its snapshot pool held by this one's)
  if (pc_on_)
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) pc_free_snaps(s);
}

void BatchEngine::start(EventSink *sink) {
  sink_ = sink;
  kv_shared_ = m_.kv_pool_tokens() > 0;  // the pool may have been re-sized since the constructor (kv_fit)
  kv_stats();
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = false;
    ctl_ = Controls{};
    ctl_.draft_tokens_limit = std::max(m_.draft_depth(1), m_.wide_depth());
    ctl_.exchange_missing = m_.expert_exchange_missing();
    ctl_.start = {.prefill_stall_ms = cfg_.prefill_stall_ms, .prefill_part_ms = cfg_.prefill_part_ms, .max_draft_tokens = ctl_.draft_tokens_limit,
                  .exchange_paused = m_.expert_exchange().paused};
    ctl_.asked = ctl_.start;
    if (const int cap = spec_cap_.load(std::memory_order_relaxed); cap >= 0) {  // spec_set before the start
      ctl_.asked.drafting = cap > 0;
      if (cap > 0) ctl_.asked.max_draft_tokens = cap;
    }
  }
  {  // what the model reports before its first step (the exchange's state and the planner's view), so an idle engine does not read as "off"
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.expert_exchange = m_.expert_exchange();
  }
  ctl_refresh();
  thread_ = std::thread([this] { loop(); });
}

void BatchEngine::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void BatchEngine::submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams &params) {
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.waiting++;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    submits_.push_back({id, std::move(prompt), params, clock::now()});
  }
  cv_.notify_one();
}

void BatchEngine::cancel(uint64_t id) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancels_.push_back(id);
  }
  cv_.notify_one();
}

memory::KvResizeResult BatchEngine::kv_resize(const memory::KvResizeAsk &ask) {
  if (!thread_.joinable()) return kv_resize_now(ask);  // before start() / after stop(): nothing runs, the caller is the engine thread
  auto job = std::make_shared<KvResizeJob>();
  job->ask = ask;
  std::future<memory::KvResizeResult> answer = job->done.get_future();
  {
    std::lock_guard<std::mutex> lk(mu_);
    resizes_.push_back(job);
  }
  cv_.notify_one();
  if (answer.wait_for(std::chrono::seconds(kResizeWaitS)) != std::future_status::ready) {
    memory::KvResizeResult r;
    r.blocks_asked = ask.blocks;
    r.reason = "the engine did not answer in " + std::to_string(kResizeWaitS) + " s; the resize is still queued";
    return r;
  }
  try {
    return answer.get();
  } catch (const std::future_error &) {  // the engine stopped with the resize still queued
    memory::KvResizeResult r;
    r.blocks_asked = ask.blocks;
    r.reason = "the engine stopped before the resize ran";
    return r;
  }
}

// Between steps, on the step thread: the planned resize of the shared KV pool (memory/kv_resize.hpp). With evict_parked a
// shrink first drops the parked prefix-cache sequences that hold pages above the target (their pages are a cache; with the
// CPU tier on the sequences go to it first, as under any pressure); running requests are never touched. Then the plan
// decides on the pool's numbers, and the model moves the memory.
memory::KvResizeResult BatchEngine::kv_resize_now(const memory::KvResizeAsk &ask) {
  using memory::KvResizeVerdict;
  memory::KvResizeResult r;
  r.block_tokens = m_.kv_page_tokens();
  r.blocks_asked = ask.blocks;
  const auto t0 = clock::now();
  auto done = [&](bool ok) {
    r.ok = ok;
    r.ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    {
      std::lock_guard<std::mutex> lk(stats_mu_);
      if (!ok) stats_.kv_resize_refusals++;
      else if (r.verdict == "grow") stats_.kv_resize_grows++;
      else if (r.verdict == "shrink") stats_.kv_resize_shrinks++;
    }
    kv_stats();
    return r;
  };
  if (!kv_shared_ || !m_.kv_resizable()) {
    r.reason = "the KV pool is not extensible on this model (a fixed pool, or --kv-pool-tokens N)";
    return done(false);
  }
  const int64_t page = std::max<int64_t>(m_.kv_page_tokens(), 1);
  r.blocks_before = m_.kv_pool_tokens() / page;
  r.blocks_after = r.blocks_before;
  try {
    if (ask.evict_parked && pc_on_ && ask.kind == memory::KvResizeAsk::Kind::blocks && ask.blocks > 0 && ask.blocks < r.blocks_before) {
      for (int s = 0, n = std::min(m_.slots(), m_.max_rows()); s < n; ++s)
        if (is_free(s) && m_.kv_slot_high_pages(s) > ask.blocks) {
          pc_evict(s);
          r.evicted_parked++;
        }
    }
    const memory::KvResizePlan plan = memory::plan_kv_resize(m_.kv_resize_state(), ask);
    r.verdict = memory::kv_resize_verdict_name(plan.verdict);
    r.reason = plan.reason;
    r.clamped = plan.clamped;
    r.partial = plan.partial;
    if (plan.verdict == KvResizeVerdict::refused) return done(false);
    if (plan.verdict == KvResizeVerdict::unchanged) return done(true);
    const StepModel::KvResizeDone d = m_.kv_resize_to(plan.pages);
    r.released_bytes = d.released_bytes;
    r.committed_bytes = d.committed_bytes;
    if (!d.ok) {
      r.verdict = "refused";
      r.reason = d.reason;
      return done(false);
    }
    r.blocks_after = m_.kv_pool_tokens() / page;
    std::fprintf(stderr, "engine: KV pool %s %lld -> %lld blocks (%lld tokens)%s%s, %d parked sequences dropped, %.1f ms\n", r.verdict.c_str(),
                 static_cast<long long>(r.blocks_before), static_cast<long long>(r.blocks_after), static_cast<long long>(r.blocks_after * page),
                 plan.partial ? ", partial: " : "", plan.partial ? plan.reason.c_str() : "", r.evicted_parked,
                 std::chrono::duration<double, std::milli>(clock::now() - t0).count());
    return done(true);
  } catch (const std::exception &e) {
    r.verdict = "refused";
    r.reason = std::string("the model refused: ") + e.what();
    return done(false);
  }
}

Engine::TowerResult BatchEngine::tower_op(const TowerAsk &ask) {
  if (!tower_) return Engine::tower_op(ask);
  if (!thread_.joinable()) return tower_run(ask);  // before start() / after stop(): nothing runs, the caller is the engine thread
  auto job = std::make_shared<TowerJob>();
  job->ask = ask;
  std::future<TowerResult> answer = job->done.get_future();
  {
    std::lock_guard<std::mutex> lk(mu_);
    towers_.push_back(job);
  }
  cv_.notify_one();
  if (answer.wait_for(std::chrono::seconds(kResizeWaitS)) != std::future_status::ready) {
    TowerResult r;
    r.reason = "the engine did not answer in " + std::to_string(kResizeWaitS) + " s; the request is still queued";
    return r;
  }
  try {
    return answer.get();
  } catch (const std::future_error &) {  // the engine stopped with the request still queued
    TowerResult r;
    r.reason = "the engine stopped before the request ran";
    return r;
  }
}

// Between steps, on the step thread: the tower's policy and its moves (core/tower_placement.hpp). A policy change that moves the tower
// (card: up) is applied before the answer, so the answer's state is the one after it.
Engine::TowerResult BatchEngine::tower_run(const TowerAsk &ask) {
  TowerResult r;
  TowerPlacement::Outcome o;
  switch (ask.op) {
    case TowerAsk::Op::set: {
      TowerPlacement::Set s;
      if (ask.policy) s.policy = *ask.policy;
      if (ask.demote_idle_s) s.demote_idle_s = *ask.demote_idle_s;
      if (ask.card_reserve_mib) s.card_reserve_mib = *ask.card_reserve_mib;
      if (ask.host_threads) s.host_threads = *ask.host_threads;
      o = tower_->set(s);
      if (o.ok) tower_->advance();
      break;
    }
    case TowerAsk::Op::promote: o = tower_->promote(); break;
    case TowerAsk::Op::demote: o = tower_->demote(); break;
  }
  r.ok = o.ok, r.reason = o.reason, r.changes = std::move(o.changes);
  return r;
}

int BatchEngine::spec_allow(const Req &r, int cap) {
  if (!r.params.speculative) return 0;
  return cap < 0 ? std::numeric_limits<int>::max() : cap;
}

// The drafter's runtime state (vLLM's spec.set). Same rules: the draft tokens per step move within the start number (above it
// the drafter's buffers and graphs are too small: a restart), off is a cap of 0 (the drafter stays loaded and keeps following
// the requests' tokens, so on again drafts at once), on restores the cap that was before the off, `reset_stats` zeroes the
// acceptance readout. The step thread reads the cap at the start of each speculative step.
Engine::SpecResult BatchEngine::spec_set(const SpecAsk &ask) {
  SpecResult r;
  const int k_max = std::max(m_.draft_depth(1), m_.wide_depth());
  r.tokens_max = k_max;
  if (k_max <= 0) {
    r.restart_required = true;
    r.reason = "no drafter in this engine: the drafter is loaded, and its buffers and graphs are sized, at start (--drafter)";
    return r;
  }
  if (ask.tokens && *ask.tokens < 0) {
    r.reason = "tokens must be an integer >= 0";
    return r;
  }
  if (ask.tokens && *ask.tokens > k_max) {
    r.restart_required = true;
    r.reason = "tokens " + std::to_string(*ask.tokens) + " is above " + std::to_string(k_max) +
               ", the number the drafter's buffers and graphs were sized for at start; restart with a deeper drafter setting";
    return r;
  }
  std::lock_guard<std::mutex> lk(spec_mu_);
  const int old_cap = spec_cap_.load(std::memory_order_relaxed);
  int cap = old_cap;
  if (ask.enabled && !*ask.enabled) cap = 0;
  else if (ask.tokens) cap = *ask.tokens;
  else if (ask.enabled && *ask.enabled) cap = old_cap == 0 ? -1 : old_cap;
  if (cap == k_max) cap = -1;
  r.tokens_before = old_cap < 0 ? k_max : std::min(old_cap, k_max);
  spec_cap_.store(cap, std::memory_order_relaxed);
  note_control([&](ControlValues &v) { v.drafting = cap != 0, v.max_draft_tokens = cap > 0 ? cap : cap < 0 ? k_max : v.max_draft_tokens; });
  r.tokens_after = cap < 0 ? k_max : std::min(cap, k_max);
  if (ask.reset_stats) {
    std::lock_guard<std::mutex> sl(stats_mu_);
    Stats::SpecMark &m = stats_.spec_mark;
    m.drafts = stats_.spec_drafts, m.draft_tokens = stats_.spec_draft_tokens, m.accepted_tokens = stats_.spec_accepted_tokens;
    for (int i = 0; i < Stats::kSpecPositions; ++i) m.accepted_at[i] = stats_.spec_accepted_at[i], m.drafted_at[i] = stats_.spec_drafted_at[i];
    r.stats_reset = true;
  }
  std::fprintf(stderr, "engine: runtime control spec.set: draft tokens per step %d -> %d (start number %d)%s\n", r.tokens_before, r.tokens_after, k_max,
               r.stats_reset ? ", acceptance readout reset" : "");
  r.ok = true;
  return r;
}

// ---- the runtime control's other verbs (core/runtime_control.hpp): sched.set, kv.set (the lend policy; the model adds the grow floor),
// defaults.set (the thinking budget; the server holds the sampling defaults), debug.set, and the model's eplb.*. A verb is posted to
// the step thread and applied between two steps, like kv_resize: the fields it moves are the ones that thread reads every loop.

CtlResult BatchEngine::runtime_set(const std::string &verb, const CtlArgs &args) {
  if (!thread_.joinable()) return ctl_apply(verb, args);  // before start() / after stop(): nothing runs, the caller is the engine thread
  auto job = std::make_shared<CtlJob>();
  job->verb = verb;
  job->args = args;
  std::future<CtlResult> answer = job->done.get_future();
  {
    std::lock_guard<std::mutex> lk(mu_);
    ctls_.push_back(job);
  }
  cv_.notify_one();
  if (answer.wait_for(std::chrono::seconds(kResizeWaitS)) != std::future_status::ready)
    return CtlResult::refuse("the engine did not answer in " + std::to_string(kResizeWaitS) + " s; `" + verb + "` is still queued");
  try {
    return answer.get();
  } catch (const std::future_error &) {  // the engine stopped with the verb still queued
    return CtlResult::refuse("the engine stopped before `" + verb + "` ran");
  }
}

std::vector<CtlParam> BatchEngine::runtime_params() const {
  std::lock_guard<std::mutex> lk(ctl_mu_);
  return ctl_params_;
}

void BatchEngine::ctl_refresh() {
  std::vector<CtlParam> ps = ctl_build();
  std::lock_guard<std::mutex> lk(ctl_mu_);
  ctl_params_ = std::move(ps);
}

CtlResult BatchEngine::ctl_apply(const std::string &verb, const CtlArgs &args) {
  CtlResult r;
  try {
    if (verb == "sched.set") r = ctl_sched(args);
    else if (verb == "kv.set") r = ctl_kv(args);
    else if (verb == "defaults.set") r = ctl_defaults(args);
    else if (verb == "debug.set") r = ctl_debug(args);
    else if (verb.rfind("eplb.", 0) == 0) r = m_.runtime_set(verb, args);
    else r = CtlResult::bad("unknown runtime verb `" + verb + "`");
  } catch (const std::exception &e) {
    r = CtlResult::refuse(std::string(verb) + " failed: " + e.what());
  }
  if (r.ok) {  // a value that was taken and does nothing now: said in the answer, not only in the schema
    std::string idle;
    const std::string part = verb.substr(0, verb.find('.') + 1);
    for (const auto &kv : args)
      if (const std::string why = ctl_no_effect(part + kv.first); !why.empty()) idle += (idle.empty() ? "" : "; ") + kv.first + ": " + why;
    if (!idle.empty()) r.extra.emplace_back("no_effect", CtlValue::text(idle));
  }
  if (r.ok && (verb == "sched.set" || verb == "eplb.pause" || verb == "eplb.resume"))
    note_control([&](ControlValues &v) {
      for (const auto &c : r.changes)
        if (c.name == "prefill_stall_ms") v.prefill_stall_ms = cfg_.prefill_stall_ms;
        else if (c.name == "prefill_part_ms") v.prefill_part_ms = cfg_.prefill_part_ms;
      if (verb != "sched.set") v.exchange_paused = verb == "eplb.pause";
    });
  if (r.ok) {
    for (const auto &c : r.changes)
      std::fprintf(stderr, "engine: runtime control %s: %s %s -> %s\n", verb.c_str(), c.name.c_str(),
                   c.before.kind == CtlValue::Kind::text ? c.before.s.c_str() : c.before.is_null() ? "none" : std::to_string(c.before.num()).c_str(),
                   c.after.kind == CtlValue::Kind::text ? c.after.s.c_str() : c.after.is_null() ? "none" : std::to_string(c.after.num()).c_str());
    if (r.changes.empty()) std::fprintf(stderr, "engine: runtime control %s: unchanged\n", verb.c_str());
  } else {
    std::fprintf(stderr, "engine: runtime control %s: refused: %s\n", verb.c_str(), r.reason.c_str());
  }
  ctl_refresh();
  return r;
}

namespace {
CtlValue ci(int64_t v) { return CtlValue::integer(v); }
CtlValue cr(double v) { return CtlValue::real(v); }
void note(CtlResult &r, const char *name, CtlValue before, CtlValue after) {
  if (before != after) r.changes.push_back({name, std::move(before), std::move(after)});
}
}  // namespace

// sched.set (vLLM's names: max_num_active_seqs, max_num_scheduled_tokens, long_prefill_token_threshold; the engine's own prefill / decode
// balance knobs beside them). Every number is a plain field the step thread reads in each loop; a cap above the slots the model was
// loaded with is a restart.
CtlResult BatchEngine::ctl_sched(const CtlArgs &args) {
  static constexpr std::initializer_list<const char *> kKnown = {"max_num_active_seqs", "max_num_scheduled_tokens", "max_num_batched_tokens", "long_prefill_token_threshold",
                                                                  "max_num_partial_prefills", "prefill_stall_ms", "prefill_part_ms", "max_decode_gap_ms", "prefill_merge"};
  if (const std::string u = ctl_unknown(args, kKnown); !u.empty()) return CtlResult::bad(u);
  const int nslots = std::min(m_.slots(), m_.max_rows());
  std::string why;
  std::optional<int64_t> active, sched, sched_alias, longp, partial, merge;
  std::optional<double> stall, part, gap;
  if (!ctl_int(args, "max_num_active_seqs", 1, 1 << 20, active, why) || !ctl_int(args, "max_num_scheduled_tokens", 0, 1 << 24, sched, why) ||
      !ctl_int(args, "max_num_batched_tokens", 0, 1 << 24, sched_alias, why) || !ctl_int(args, "long_prefill_token_threshold", 0, std::max<int64_t>(m_.capacity(), 1), longp, why) ||
      !ctl_int(args, "max_num_partial_prefills", 1, 64, partial, why) || !ctl_num(args, "prefill_stall_ms", 0, 60000, stall, why) || !ctl_num(args, "prefill_part_ms", 0, 60000, part, why) ||
      !ctl_num(args, "max_decode_gap_ms", 0, 60000, gap, why) || !ctl_int(args, "prefill_merge", 0, 64, merge, why))
    return CtlResult::bad(why);
  if (sched && sched_alias && *sched != *sched_alias) return CtlResult::bad("max_num_scheduled_tokens and its alias max_num_batched_tokens name one setting and differ");
  if (!sched) sched = sched_alias;
  if (active && *active > nslots)
    return CtlResult::refuse("max_num_active_seqs " + std::to_string(*active) + " is above the " + std::to_string(nslots) +
                                 " request slots the model was loaded with (--slots); the cap moves below them while serving",
                             true);
  if (merge && *merge > std::max(1, m_.prefill_merge_max()))
    return CtlResult::refuse("prefill_merge " + std::to_string(*merge) + " is above the " + std::to_string(std::max(1, m_.prefill_merge_max())) +
                             " sequences one prefill call of this model carries");
  CtlResult r;
  r.ok = true;
  if (active) {
    const int64_t before = max_active_ > 0 ? max_active_ : nslots;
    max_active_ = *active >= nslots ? 0 : static_cast<int>(*active);  // requests above a lower cap finish; new ones wait
    note(r, "max_num_active_seqs", ci(before), ci(*active));
  }
  if (sched) {
    note(r, "max_num_scheduled_tokens", ci(cfg_.max_num_batched_tokens), ci(*sched));
    cfg_.max_num_batched_tokens = static_cast<int>(*sched);
  }
  if (longp) {
    note(r, "long_prefill_token_threshold", ci(cfg_.long_prefill_token_threshold), ci(*longp));
    cfg_.long_prefill_token_threshold = static_cast<int>(*longp);
  }
  if (partial) {
    note(r, "max_num_partial_prefills", ci(cfg_.max_num_partial_prefills), ci(*partial));
    cfg_.max_num_partial_prefills = static_cast<int>(*partial);
  }
  if (stall) {
    note(r, "prefill_stall_ms", cr(cfg_.prefill_stall_ms), cr(*stall));
    cfg_.prefill_stall_ms = *stall;
  }
  if (part) {
    note(r, "prefill_part_ms", cr(cfg_.prefill_part_ms), cr(*part));
    cfg_.prefill_part_ms = *part;
  }
  if (gap) {
    note(r, "max_decode_gap_ms", cr(cfg_.max_decode_gap_ms), cr(*gap));
    cfg_.max_decode_gap_ms = *gap;
  }
  if (merge) {
    note(r, "prefill_merge", ci(cfg_.prefill_merge), ci(*merge));
    cfg_.prefill_merge = static_cast<int>(*merge);
  }
  return r;
}

// kv.set: vLLM's names release_chunk_mib and grow_floor_mib, plus the engine's lend policy. The grow floor is the model's (the memory
// a KV grow keeps free per card); the release chunk is the driver's physical granule here (a restart cannot move it either: it is
// not a setting) and the lend keep is cut into the lend layout at load: both are refused with the reason.
CtlResult BatchEngine::ctl_kv(const CtlArgs &args) {
  static constexpr std::initializer_list<const char *> kKnown = {"grow_floor_mib", "release_chunk_mib", "lend_keep", "lend_park_s", "lend_pressure", "lend_grace_s",
                                                                  "store_policy", "store_after_requests"};
  if (const std::string u = ctl_unknown(args, kKnown); !u.empty()) return CtlResult::bad(u);
  std::string why;
  std::optional<double> park, grace, floor_mib, chunk;
  std::optional<int64_t> keep, store_after;
  std::optional<std::string> pressure, store_policy;
  if (!ctl_num(args, "lend_park_s", 0, 30 * 86400.0, park, why) || !ctl_num(args, "lend_grace_s", 0, 30 * 86400.0, grace, why) || !ctl_text(args, "lend_pressure", {"kv", "lru", "idle"}, pressure, why) ||
      !ctl_num(args, "grow_floor_mib", 0, 1 << 20, floor_mib, why) || !ctl_num(args, "release_chunk_mib", 0, 1 << 20, chunk, why) || !ctl_int(args, "lend_keep", 0, 1LL << 40, keep, why) ||
      !ctl_text(args, "store_policy", {"fast", "ahead", "evict"}, store_policy, why) || !ctl_int(args, "store_after_requests", 1, 1 << 20, store_after, why))
    return CtlResult::bad(why);
  if (chunk)
    return CtlResult::refuse("release_chunk_mib: the pool gives physical memory back in the driver's own granules (rt/vmm.hpp); there is no chunk setting in this engine", true);
  if (keep)
    return CtlResult::refuse("lend_keep: the KV limit and the lent slots are cut at it when the engine loads (--kv-lend-keep); moving it while serving needs an eviction pass proven on cards", true);
  CtlResult r;
  if (floor_mib) {  // the model's: checked and applied whole or not at all, before this engine's own fields move
    CtlArgs margs;
    margs.emplace_back("grow_floor_mib", cr(*floor_mib));
    r = m_.runtime_set("kv.set", margs);
    if (!r.ok) return r;
  }
  r.ok = true;
  if (park) {
    note(r, "lend_park_s", cr(cfg_.lend_park_s), cr(*park));
    cfg_.lend_park_s = *park;
  }
  if (grace) {
    note(r, "lend_grace_s", cr(cfg_.lend_grace_s), cr(*grace));
    cfg_.lend_grace_s = *grace;
  }
  if (pressure) {
    note(r, "lend_pressure", CtlValue::text(cfg_.lend_pressure), CtlValue::text(*pressure));
    cfg_.lend_pressure = *pressure;
  }
  if (store_policy) {  // live: the next eviction, preemption or park follows it; copies already made or in flight stay
    note(r, "store_policy", CtlValue::text(cfg_.store_policy), CtlValue::text(*store_policy));
    cfg_.store_policy = *store_policy;
    store_mode_.store(*store_policy == "fast" ? kStoreFast : *store_policy == "ahead" ? kStoreAhead : kStoreEvict, std::memory_order_relaxed);
  }
  if (store_after) {
    note(r, "store_after_requests", ci(cfg_.store_after_requests), ci(*store_after));
    cfg_.store_after_requests = static_cast<int>(*store_after);
    store_after_.store(cfg_.store_after_requests, std::memory_order_relaxed);
  }
  return r;
}

// defaults.set, the engine's part: the reasoning-token budget a request without its own gets (0 = none). The sampling defaults and the
// Han mask default are the server's (they are read where a request is parsed).
CtlResult BatchEngine::ctl_defaults(const CtlArgs &args) {
  if (const std::string u = ctl_unknown(args, {"thinking_token_budget"}); !u.empty()) return CtlResult::bad(u);
  std::string why;
  std::optional<int64_t> budget;
  if (!ctl_int(args, "thinking_token_budget", 0, 1 << 24, budget, why)) return CtlResult::bad(why);
  CtlResult r;
  r.ok = true;
  if (budget) {
    note(r, "thinking_token_budget", ci(cfg_.thinking_budget), ci(*budget));
    cfg_.thinking_budget = static_cast<int>(*budget);
  }
  return r;
}

// debug.set {part, on, duration_s, count}: bounded lines of one part, off by itself (util/debug_parts.hpp). The prefill profile is a
// mode (count = prefill calls) and is the model's to check: modes 2 and 3 need profiling queues made at start.
CtlResult BatchEngine::ctl_debug(const CtlArgs &args) {
  namespace dbg = util::dbg;
  if (const std::string u = ctl_unknown(args, {"part", "on", "duration_s", "count", "mode"}); !u.empty()) return CtlResult::bad(u);
  std::string why;
  std::optional<std::string> part;
  std::optional<bool> on;
  std::optional<double> duration;
  std::optional<int64_t> count, mode;
  if (!ctl_text(args, "part", {}, part, why) || !ctl_bool(args, "on", on, why) || !ctl_num(args, "duration_s", 1e-3, dbg::kMaxDurationS, duration, why) ||
      !ctl_int(args, "count", 1, dbg::kMaxCount, count, why) || !ctl_int(args, "mode", 1, 3, mode, why))
    return CtlResult::bad(why);
  if (!part) return CtlResult::bad("part is required");
  const int p = dbg::find_part(*part);
  if (p < 0) {
    std::string list;
    for (int i = 0; i < dbg::kPartCount; ++i) list += (list.empty() ? "" : ", ") + std::string(dbg::kParts[i].name);
    return CtlResult::bad("part must be one of " + list + ", got `" + *part + "`");
  }
  if (mode && p != dbg::pf_profile) return CtlResult::bad("mode belongs to part pf_profile only");
  CtlResult r;
  if (p == dbg::pf_profile && on.value_or(true)) {
    CtlArgs margs;
    margs.emplace_back("mode", ci(mode.value_or(1)));
    r = m_.runtime_set("debug.set", margs);  // the model knows what its queues can profile
    if (!r.ok) return r;
  }
  r.ok = true;
  const bool was = dbg::armed(static_cast<dbg::Part>(p));
  if (on.value_or(true)) dbg::arm(static_cast<dbg::Part>(p), duration.value_or(dbg::kDefaultDurationS), count.value_or(dbg::kDefaultCount), static_cast<int>(mode.value_or(1)));
  else dbg::disarm(static_cast<dbg::Part>(p), "asked");
  note(r, dbg::kParts[p].name, CtlValue::boolean(was), CtlValue::boolean(on.value_or(true)));
  if (on.value_or(true) && was) r.changes.push_back({dbg::kParts[p].name, CtlValue::boolean(true), CtlValue::boolean(true)});  // re-armed: a new window
  return r;
}

// The reading of prompts beside decoding requests, as the loop decides it: with a gap every call is a whole chunk in parts of the gap; a
// model with long parts of its own does the same with prefill_part_ms; the token budget comes before the stall budget. (A prompt that asks
// for its own logprobs is read in budgeted calls in every mode.)
std::string BatchEngine::ctl_no_effect(const std::string &name) const {
  const bool gap = cfg_.max_decode_gap_ms > 0;
  const bool stall = name == "sched.prefill_stall_ms", tokens = name == "sched.max_num_scheduled_tokens" || name == "sched.max_num_batched_tokens";
  if (gap && (stall || tokens || name == "sched.prefill_part_ms")) return "max_decode_gap_ms is above 0 and replaces it";
  if ((stall || tokens) && m_.prefill_long_parts() && cfg_.prefill_part_ms > 0) return "prefill_part_ms is above 0 and this model reads whole chunks in parts of it";
  if (stall && cfg_.max_num_batched_tokens > 0) return "max_num_scheduled_tokens is above 0 and replaces it";
  if (name.rfind("kv.lend_", 0) == 0 && !m_.kv_lending()) return "KV lending is off in this engine";
  return {};
}

// The settings' values now, for the schema and the state readout: this engine's, then the model's (the expert planner's, the KV grow floor).
std::vector<CtlParam> BatchEngine::ctl_build() const {
  const int nslots = std::min(m_.slots(), m_.max_rows());
  std::vector<CtlParam> out;
  auto add = [&](CtlParam p) {
    if (p.live) p.no_effect = ctl_no_effect(p.name);
    out.push_back(std::move(p));
  };
  const char *sv = "sched.set";
  add(ctl_param("sched.max_num_active_seqs", "int", sv, "Requests running at once, at most (new ones wait; running ones finish).", ci(max_active_ > 0 ? max_active_ : nslots), "seqs", 1, nslots));
  {
    CtlParam p = ctl_param("sched.max_num_scheduled_tokens", "int", sv,
                           "Tokens one loop schedules: a prefill call beside decoding takes this less the decode rows (--max-num-batched-tokens; alias max_num_batched_tokens). 0 = off: "
                           "prefill_stall_ms sizes the call.",
                           ci(cfg_.max_num_batched_tokens), "tokens", 0, 1 << 24);
    add(std::move(p));
  }
  add(ctl_param("sched.long_prefill_token_threshold", "int", sv, "A prompt longer than this takes at most this many rows per call beside decoding. 0 = off.", ci(cfg_.long_prefill_token_threshold),
                "tokens", 0, std::max<int64_t>(m_.capacity(), 1)));
  add(ctl_param("sched.max_num_partial_prefills", "int", sv, "Prompts in flight at once, taking the prefill calls in turn (1: the first in the order, small prompts as they came and then the shortest, runs to its end; a long one kept waiting by small ones gets a call every 2 s).", ci(cfg_.max_num_partial_prefills), "prompts", 1, 64));
  add(ctl_param("sched.prefill_stall_ms", "float", sv, "While any request decodes a prefill call is sized to take about this long. 0 = off.", cr(cfg_.prefill_stall_ms), "ms", 0, 60000));
  add(ctl_param("sched.prefill_part_ms", "float", sv, "A short prompt whose call is predicted longer than this runs in parts of whole layers with a decode step between. 0 = off.", cr(cfg_.prefill_part_ms), "ms", 0, 60000));
  add(ctl_param("sched.max_decode_gap_ms", "float", sv,
                "The streams' longest gap between decode steps while a prompt is read; replaces max_num_scheduled_tokens, prefill_stall_ms and prefill_part_ms while above 0.", cr(cfg_.max_decode_gap_ms),
                "ms", 0, 60000));
  add(ctl_param("sched.prefill_merge", "int", sv, "Waiting prompts one prefill call may carry (0 / 1: one).", ci(cfg_.prefill_merge), "prompts", 0, std::max(1, m_.prefill_merge_max())));
  const char *kv = "kv.set";
  add(ctl_param("kv.lend_park_s", "float", kv, "A parked sequence holding pages above the lend keep is dropped after this long (its experts are lent again). 0 = never.", cr(cfg_.lend_park_s), "s", 0, 30 * 86400.0));
  add(ctl_param("kv.lend_pressure", "str", kv, "When a reservation would give lent experts back: kv = never drop parked sequences, lru = any above the keep, idle = those parked past lend_grace_s.",
                CtlValue::text(cfg_.lend_pressure)));
  add(ctl_param("kv.lend_grace_s", "float", kv, "lend_pressure idle: how long a sequence must have been parked before it may be dropped.", cr(cfg_.lend_grace_s), "s", 0, 30 * 86400.0));
  {
    CtlParam p = ctl_param("kv.store_policy", "str", kv,
                           "When a sequence's state is copied to the KV offload tier: fast = never at eviction or preemption (a sequence already in the tier reloads, any other is prefilled "
                           "again), ahead = fast plus a copy of a parked sequence in the background once it has served store_after_requests requests, evict = a copy at eviction and preemption.",
                           CtlValue::text(cfg_.store_policy));
    p.start = CtlValue::text(cfg0_store_policy_);
    add(std::move(p));
  }
  {
    CtlParam p = ctl_param("kv.store_after_requests", "int", kv,
                           "store_policy ahead: the request of a sequence (each continuing the state of the one before) at which its parked state is first copied; 1 copies after every request, "
                           "2 never copies a one-shot prompt.",
                           ci(cfg_.store_after_requests), "requests", 1, 1 << 20);
    p.start = ci(cfg0_store_after_);
    add(std::move(p));
  }
  {
    CtlParam p = ctl_param("kv.release_chunk_mib", "float", kv, "vLLM's chunk the extensible KV cache commits and releases in.", CtlValue::none(), "MiB");
    p.live = false;
    p.restart_reason = "the pool moves physical memory in the driver's own granules (rt/vmm.hpp); this engine has no chunk setting";
    add(std::move(p));
  }
  {
    CtlParam p = ctl_param("kv.lend_keep", "int", kv, "Tokens of KV the lend layout always keeps (--kv-lend-keep).", CtlValue::none(), "tokens");
    p.live = false;
    p.restart_reason = "the KV limit and the lent slots are cut at it when the engine loads; restart with --kv-lend-keep";
    add(std::move(p));
  }
  {
    CtlParam p = ctl_param("defaults.thinking_token_budget", "int", "defaults.set", "Reasoning tokens a request without its own thinking_token_budget may emit before the engine closes the block. 0 = none.",
                           ci(cfg_.thinking_budget), "tokens", 0, 1 << 24);
    p.start = ci(cfg0_thinking_budget_);
    add(std::move(p));
  }
  for (CtlParam &p : m_.runtime_params()) add(std::move(p));
  return out;
}

std::optional<Controls> BatchEngine::controls() const {
  std::lock_guard<std::mutex> lk(mu_);
  return ctl_;
}

uint64_t BatchEngine::control(const ControlValues &next) {
  uint64_t revision = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ctl_.asked = next;
    revision = ++ctl_.revision;
  }
  cv_.notify_one();
  return revision;
}

void BatchEngine::take_control(const ControlValues &v) {
  cfg_.prefill_stall_ms = v.prefill_stall_ms;
  cfg_.prefill_part_ms = v.prefill_part_ms;
  const int full = std::max(m_.draft_depth(1), m_.wide_depth());
  {
    std::lock_guard<std::mutex> lk(spec_mu_);
    spec_cap_.store(!v.drafting ? 0 : v.max_draft_tokens >= full ? -1 : v.max_draft_tokens, std::memory_order_relaxed);
  }
  take_draft_cap();
  m_.pause_expert_exchange(v.exchange_paused);
  ctl_refresh();
}

void BatchEngine::take_draft_cap() {
  const int asked = spec_cap_.load(std::memory_order_relaxed), cap = asked < 0 ? kNoDraftCap : asked;
  if (cap == draft_cap_) return;
  draft_cap_ = cap;
  auto drop = [&](Req &r) {  // drafts made before the change: a request that holds too many runs one row once
    if (r.drafts.size() <= static_cast<size_t>(draft_cap_)) return;
    r.drafts.clear(), r.tree.clear(), r.conf.clear();
    r.lk_used = r.jf_used = false;
  };
  for (auto &r : active_) drop(*r);
  for (auto &r : resume_) drop(*r);  // one paused in host memory keeps its drafts while it waits
}

Stats BatchEngine::stats() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  Stats s = stats_;
  s.spec_depth_max = std::max(m_.draft_depth(1), m_.wide_depth());
  {
    const int cap = spec_cap_.load(std::memory_order_relaxed);
    s.spec_tokens_now = cap < 0 ? s.spec_depth_max : std::min(cap, s.spec_depth_max);
  }
  s.loop_s = loop_clock_.read();
  if (tower_) s.tower = tower_->view();
  s.kv_offload = kv_info_;  // static; the warm-up's reset of stats_ does not touch it
  s.spill_index_write_failures = idx_flush_.failures();  // counted on the index writer's thread
  {
    const int mode = store_mode_.load(std::memory_order_relaxed);
    s.store_policy = mode == kStoreFast ? "fast" : mode == kStoreAhead ? "ahead" : "evict";
    s.store_after_requests = store_after_.load(std::memory_order_relaxed);
  }
  if (cfg_.kv_cpu_tier) {   // the pool's gauges are read live (a scrape between two saves still sees the occupancy)
    s.kv_cpu = m_.cpu_tier_stats();
    s.cpu_bytes = m_.spill_ram_bytes();
  }
  return s;
}

std::vector<SlotInfo> BatchEngine::slots() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return slots_pub_;
}

LoopClock::Phase BatchEngine::switch_phase(LoopClock::Phase p) {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return loop_clock_.switch_to(p);
}

void BatchEngine::publish_slots() {
  slots_pub_.clear();
  for (const auto &r : active_)
    slots_pub_.push_back({.slot = r->slot,
                          .request_id = r->id,
                          .state = r->prefilled < r->prompt.size() ? SlotState::prefill : SlotState::decode,
                          .context_tokens = r->pos,
                          .prompt_tokens = static_cast<int64_t>(r->prompt_len),
                          .prefilled_tokens = static_cast<int64_t>(std::min(r->prefilled, r->prompt_len))});
}

int BatchEngine::prepin() {
  int pinned = 0;
  if (pc_on_)
    for (int n; (n = m_.snap_prepin(16)) > 0;) pinned += n;
  ready_.store(true, std::memory_order_release);
  return pinned;
}

double BatchEngine::warm_up(const std::vector<std::vector<WarmRequest>> &waves) {
  struct Sink final : EventSink {
    std::mutex mu;
    std::condition_variable cv;
    size_t done = 0;
    std::string error;
    void on_events(const Event *e, size_t n) override {
      std::lock_guard<std::mutex> lk(mu);
      for (size_t i = 0; i < n; ++i)
        if (e[i].finish != Finish::none) {
          ++done;
          if (e[i].finish != Finish::length && e[i].finish != Finish::stop && error.empty())
            error = std::string("request ended with ") + finish_name(e[i].finish) + (e[i].error.empty() ? "" : ": " + e[i].error);
        }
      cv.notify_all();
    }
  } sink;
  const auto t0 = clock::now();
  start(&sink);
  uint64_t id = 0;
  size_t want = 0;
  for (const auto &wave : waves) {
    for (const auto &r : wave) submit(++id, r.prompt, r.params);
    want += wave.size();
    std::unique_lock<std::mutex> lk(sink.mu);
    sink.cv.wait(lk, [&] { return sink.done >= want; });
  }
  stop();
  sink_ = nullptr;
  {
    const bool so = spill_on_;
    spill_on_ = false;  // the scratch sequences are not offloaded to the persistent tier
    pc_clear();         // (the pool may be re-sized next: kv_fit)
    spill_on_ = so;
  }
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    const uint32_t slots = stats_.slots;
    stats_ = Stats{};
    stats_.slots = slots;
    stats_.expert_exchange = m_.expert_exchange();
    if (spill_on_) stats_.spill_bytes = m_.spill_disk_bytes();  // the disk keeps what the warm-up's reset does not see
    loop_clock_ = LoopClock{};  // the warm-up's time is not serving time
    slots_pub_.clear();
  }
  kv_stats();
  pc_stats();
  pf_samples_.clear();
  pf_skipped_ = false;
  step_ms_.clear();
  recent_steps_ = 0;
  log_prefill_tokens_ = 0;
  log_prefill_s_ = 0;
  log_prefill_calls_ = 0;
  if (!sink.error.empty()) throw std::runtime_error("warm-up: " + sink.error);
  return dsec(clock::now() - t0).count() * 1e3;
}

void BatchEngine::parallel(size_t n, const std::function<void(size_t)> &fn) {
  if (n == 0) return;
  if (!pool_ || n == 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  (*pool_)(n, fn);
}

void BatchEngine::record_prefill(int rows, double ms) {
  // A call over 3x its prediction is a first use (a shape's first launch, a page fault), not the cost: one such sample
  // stays out of the fit (as spec_step's step times). The next one is taken whatever it is, so a cost that did change
  // is learnt from its second call.
  if (!pf_samples_.empty() && !pf_skipped_) {
    const auto [a, b] = pf_fit();
    if (ms > 3 * (a + b * rows)) {
      pf_skipped_ = true;
      return;
    }
  }
  pf_skipped_ = false;
  pf_samples_.push_back({rows, ms});
  if (pf_samples_.size() > kPfSamples) pf_samples_.pop_front();
}

int BatchEngine::budget_rows() const {
  const int chunk = m_.prefill_chunk();
  if (cfg_.prefill_stall_ms <= 0) return chunk;
  const auto [a, b] = pf_fit();
  const double rows = (cfg_.prefill_stall_ms - a) / b;
  int r = static_cast<int>(rows) / kPfQuantum * kPfQuantum;
  return std::clamp(r, std::min(kPfQuantum, chunk), chunk);
}

void BatchEngine::note_step_ms(double ms) {
  recent_step_ms_[recent_steps_ % kRecentSteps] = ms;
  ++recent_steps_;
}

double BatchEngine::recent_step_ms() const {
  const size_t n = std::min(recent_steps_, kRecentSteps);
  if (n == 0) return 0;
  std::array<double, kRecentSteps> v = recent_step_ms_;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n / 2), v.begin() + static_cast<std::ptrdiff_t>(n));
  return v[n / 2];
}

double BatchEngine::prefill_part_budget_ms() const {
  if (cfg_.prefill_part_ms <= 0) return 0;
  return std::max(cfg_.prefill_part_ms, recent_step_ms());
}

std::pair<double, double> BatchEngine::pf_fit() const {
  // fit ms = a + b rows to the recent calls (least squares); one distinct size scales the defaults
  double a = kPfFixedMs, b = kPfRowMs;
  if (!pf_samples_.empty()) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int lo = std::numeric_limits<int>::max(), hi = 0;
    for (const auto &[r, t] : pf_samples_) {
      sx += r, sy += t, sxx += static_cast<double>(r) * r, sxy += r * t;
      lo = std::min(lo, r), hi = std::max(hi, r);
    }
    const double n = static_cast<double>(pf_samples_.size());
    const double var = sxx - sx * sx / n;
    if (hi - lo >= kPfQuantum && var > 0) {
      b = (sxy - sx * sy / n) / var;
      a = (sy - b * sx) / n;
    }
    if (!(hi - lo >= kPfQuantum && var > 0) || b <= 0.01 || a < 0) {
      // one size seen: the default per-row cost, scaled to the observed calls when they are large
      // enough to say something about it; the fixed part is what is left of the mean call
      const double mr = sx / n, mt = sy / n;
      b = kPfRowMs * (mr >= 2 * kPfQuantum ? mt / (kPfFixedMs + kPfRowMs * mr) : 1.0);
      a = std::max(0.0, mt - b * mr);
    }
  }
  return {a, b};
}

// The drafts against the request's grammar, walked on copies of its state (TokenConstraint::try_accept). A draft it
// rules out cannot be accepted, nor can any after it on its path, so:
// - a chain: at such a draft the drafter's best candidate there that the grammar allows takes its place
//   (BatchConfig::grammar_draft_pick; StepModel::draft_cands, best first) and the walk goes on; with none allowed the
//   grammar's forced tokens fill the rest (jump-forward), else the chain ends there (those rows are not verified). An
//   allowed draft stays: it is the model's own split of a forced text more often than the grammar's longest tokens are
//   (measured: forced drafts in place of allowed ones were accepted 77 times in 470 steps).
// - a tree: a node it rules out goes, with the nodes under it (the rest keep their preorder); a tree left with no node
//   becomes a chain of the drafter's best candidates, walked as above (at most as many rows: the step's layout holds).
// Counted (grammar_*). Returns true when forced tokens were put in: r.jf_from = the first forced row's draft index.
bool BatchEngine::jump_forward(Req &r) {
  r.jf_from = 0;
  // while the constraint waits and no draft starts it, every draft is allowed: its state is not copied
  if (r.drafts.empty() || r.lk_used || !constrains(r, r.drafts.data(), static_cast<int>(r.drafts.size()))) return false;
  const size_t n = r.drafts.size();
  if (!r.tree.empty()) {  // a preorder tree of these drafts (parents before children), or left as it is
    if (r.tree.size() != n + 1) return false;
    for (size_t j = 1; j <= n; ++j)
      if (r.tree[j] < 0 || static_cast<size_t>(r.tree[j]) >= j) return false;
  }
  DraftWalk w{.cands = m_.draft_cands(r.slot), .tree = !r.tree.empty()};
  std::unique_ptr<TokenConstraint> root = r.constraint->clone();
  if (!root) check_first_draft(r, w);
  else if (w.tree) walk_tree(r, w, std::move(root));
  else walk_chain(r, w, *root, static_cast<int>(n));
  if (w.rejected == 0) return false;
  if (w.picked > 0 || w.forced) r.conf.clear();
  else if (r.conf.size() > r.drafts.size()) r.conf.resize(r.drafts.size());
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.grammar_rejected_steps++;
  stats_.grammar_rejected_drafts += static_cast<uint64_t>(w.rejected);
  stats_.grammar_picked_drafts += static_cast<uint64_t>(w.picked);
  stats_.grammar_trimmed_drafts += n > r.drafts.size() ? n - r.drafts.size() : 0;
  return w.forced;
}

int32_t BatchEngine::draft_cand(const DraftCands &c, int pos, int rank) const {
  const int32_t t = c.ids[static_cast<size_t>(pos) * static_cast<size_t>(c.width) + static_cast<size_t>(rank)];
  return t >= 0 && t < m_.vocab() ? t : -1;
}

void BatchEngine::log_rejected(Req &r, const DraftWalk &w, int pos, const uint64_t *mask, TokenConstraint &c) {
  auto &x = r.rej;
  x = {};
  x.pos = pos;
  x.draft = r.drafts[static_cast<size_t>(pos)];
  x.tree = w.tree;
  if (pos < w.cands.positions()) {
    x.have = true;
    for (int q = 0; q < std::min<int>(w.cands.width, static_cast<int>(std::size(x.cand))); ++q) {
      x.cand[q] = draft_cand(w.cands, pos, q);
      if (x.cand[q] >= 0 && mask_allows(mask, x.cand[q])) x.allowed |= static_cast<uint16_t>(1u << q);
    }
  }
  std::vector<int32_t> f;
  c.forced(f, kLogForced);
  x.forced = static_cast<int>(f.size());
}

bool BatchEngine::pick_draft(Req &r, const DraftWalk &w, int pos, TokenConstraint &c) const {
  if (!cfg_.grammar_draft_pick || pos >= w.cands.positions()) return false;
  int32_t &draft = r.drafts[static_cast<size_t>(pos)];
  for (int q = 0; q < w.cands.width; ++q) {
    const int32_t t = draft_cand(w.cands, pos, q);
    if (t < 0 || t == draft || !c.try_accept(t)) continue;
    draft = t;
    return true;
  }
  return false;
}

void BatchEngine::walk_chain(Req &r, DraftWalk &w, TokenConstraint &c, int rows) {
  const int m = static_cast<int>(r.drafts.size());
  int i = 0;
  for (; i < m; ++i) {
    if (c.try_accept(r.drafts[static_cast<size_t>(i)])) continue;
    if (w.rejected == 0) {
      w.rejected = m - i;
      if (draft_log_) log_rejected(r, w, i, c.allowed(), c);
    }
    if (!pick_draft(r, w, i, c)) break;
    ++w.picked;
  }
  if (i == m && m > 0) return;
  std::vector<int32_t> f;
  if (cfg_.jump_forward) c.forced(f, rows - i);
  r.drafts.resize(static_cast<size_t>(i));
  if (f.empty()) return;
  r.drafts.insert(r.drafts.end(), f.begin(), f.end());
  r.jf_from = i;
  w.forced = true;
}

void BatchEngine::check_first_draft(Req &r, DraftWalk &w) {
  const uint64_t *mask = r.constraint->allowed();
  if (mask_allows(mask, r.drafts[0])) return;
  w.rejected = static_cast<int>(r.drafts.size());
  if (draft_log_) log_rejected(r, w, 0, mask, *r.constraint);
  std::vector<int32_t> f;
  if (cfg_.jump_forward) r.constraint->forced(f, w.rejected);
  r.drafts = std::move(f);
  r.tree.clear();
  w.forced = !r.drafts.empty();
}

std::vector<char> BatchEngine::allowed_nodes(const Req &r, std::unique_ptr<TokenConstraint> root) {
  const size_t nodes = r.drafts.size() + 1;
  const auto parent = [&](size_t j) { return static_cast<size_t>(r.tree[j]); };
  std::vector<size_t> last(nodes, 0);  // each node's last child: it takes the node's state, the others copy it
  for (size_t j = 1; j < nodes; ++j) last[parent(j)] = j;
  std::vector<std::unique_ptr<TokenConstraint>> state(nodes);  // after each node
  std::vector<char> keep(nodes, 0);
  state[0] = std::move(root);
  keep[0] = 1;
  for (size_t j = 1; j < nodes; ++j) {
    const size_t p = parent(j);
    if (!keep[p]) continue;  // under a dropped node
    std::unique_ptr<TokenConstraint> s = last[p] == j ? std::move(state[p]) : state[p] ? state[p]->clone() : nullptr;
    if (s && !s->try_accept(r.drafts[j - 1])) continue;  // (no state: a copy failed, the node stays unchecked)
    keep[j] = 1;
    state[j] = std::move(s);
  }
  return keep;
}

void BatchEngine::walk_tree(Req &r, DraftWalk &w, std::unique_ptr<TokenConstraint> root) {
  const int n = static_cast<int>(r.drafts.size());
  if (draft_log_) {
    const uint64_t *mask = r.constraint->allowed();
    if (!mask_allows(mask, r.drafts[0])) log_rejected(r, w, 0, mask, *r.constraint);
  }
  const std::vector<char> keep = allowed_nodes(r, std::move(root));
  const int kept = static_cast<int>(std::count(keep.begin(), keep.end(), 1));  // the root included
  w.rejected = n + 1 - kept;
  if (w.rejected == 0) return;
  if (kept == 1) {  // no node left: a chain of the drafter's best candidates
    r.tree.clear();
    r.drafts.clear();
    for (int i = 0; cfg_.grammar_draft_pick && i < std::min(n, w.cands.positions()); ++i) {
      const int32_t t = draft_cand(w.cands, i, 0);
      if (t < 0) break;
      r.drafts.push_back(t);
    }
    if (auto c = r.constraint->clone()) walk_chain(r, w, *c, n);
    return;
  }
  // the nodes left, in preorder, their parents renumbered
  std::vector<int> index(keep.size(), 0), parents{-1};
  std::vector<int32_t> drafts;
  for (size_t j = 1; j < keep.size(); ++j) {
    if (!keep[j]) continue;
    index[j] = static_cast<int>(parents.size());
    parents.push_back(index[static_cast<size_t>(r.tree[j])]);
    drafts.push_back(r.drafts[j - 1]);
  }
  r.drafts = std::move(drafts);
  r.tree = std::move(parents);
}

// A constrained request past its wait (a thinking chat's </think>) when picks or the draft log read the candidates. A
// request whose reasoning ends inside this step gets them from the next pass on (a step without them trims instead).
bool BatchEngine::wants_draft_cands(const Req &r) const {
  return r.constraint && r.constraint->waiting_for() < 0 && (cfg_.grammar_draft_pick || draft_log_);
}

bool BatchEngine::is_stop(const Req &r, int32_t tok) const {
  const auto &st = r.params.stop_token_ids;
  if (std::find(st.begin(), st.end(), tok) != st.end()) return true;
  if (r.params.ignore_eos) return false;
  return std::find(cfg_.eos_ids.begin(), cfg_.eos_ids.end(), tok) != cfg_.eos_ids.end();
}

Finish BatchEngine::emit(Req &r, int32_t tok, TokenLogprob *lp, Event &ev, bool forced, double *itl_out) {
  // A forced token (the thinking close) is not the model's pick: its logprob would be another token's, so an empty one
  // goes out in its place to keep `logprobs` aligned with `tokens`.
  if (lp) ev.logprobs.push_back(forced ? TokenLogprob{} : std::move(*lp));
  if (r.sampler) r.sampler->accept(tok);
  if (r.constraint) r.constraint->accept(tok);
  if (ev.n >= Event::kMaxTokens) throw std::logic_error("batch engine: a step kept more tokens than Event::kMaxTokens");
  ev.tokens[ev.n++] = tok;
  r.think_forced_tail = forced;
  if (cfg_.lookup > 0) r.lk_hist.push_back(tok);
  if (kv_shared_ || pc_on_ || tiers_ > 1) r.out.push_back(tok);  // a preempted request re-prefills them; the parked history
  if (r.generated == 0) r.t_first = clock::now();
  if (r.itl_epoch != itl_epoch_) {  // the first token of a new event: the gap since the request's previous event is one sample
    const auto t = clock::now();
    // a sampling worker of spec_step hands the gap back in its own slot (itl_out): only the engine thread touches itl_add_
    if (r.t_last_tok != clock::time_point{}) {
      const double dt = dsec(t - r.t_last_tok).count();
      if (itl_out) *itl_out = dt;
      else itl_add_.observe(dt);
    }
    r.t_last_tok = t;
    r.itl_epoch = itl_epoch_;
  }
  ++r.generated;
  r.next = tok;
  // The reasoning block's own accounting (BatchConfig::thinking_budget): the model's tokens spend the budget, and the
  // block ends when the model says so itself - then the engine never touches this request again.
  if (r.think_left >= 0) {
    if (!forced) {
      --r.think_left;
      if (tok == cfg_.thinking_end) r.think_left = -1;  // the model closed its reasoning: no cut
    } else if (r.think_force.empty())
      r.think_left = -1;  // the engine's close is out: the block is closed, the rest is the answer
  }
  if (r.constraint && !r.params.constraint_optional && r.constraint->failed()) {
    const std::string why = r.constraint->failure();
    ev.error = why.empty() ? "structured output: the constraint failed during the request; the output may not follow the requested format"
                           : "structured output: " + why;
    return Finish::error;
  }
  if (!forced && is_stop(r, tok)) {  // the close is the engine's token: a stop id inside it must not end the request
    ev.stop_token = true;
    return Finish::stop;
  }
  if (r.generated >= r.params.max_tokens) return Finish::length;
  if (r.pos >= m_.capacity()) return Finish::length;  // no position left to feed it
  return Finish::none;
}

bool BatchEngine::think_due(const Req &r) const {
  if (!think_open(r)) return false;
  if (r.think_left <= 0) return true;  // the budget's reasoning tokens are out
  // The other half of the failure this feature fixes: a request that reasons until `max_tokens` runs dry answers with
  // nothing. When what is left cannot hold the close and a real answer, close now.
  // the close is thinking_close plus the block's own end token when the string lacks it (think_cut appends it)
  int close = static_cast<int>(cfg_.thinking_close.size());
  if (cfg_.thinking_end >= 0 &&
      std::find(cfg_.thinking_close.begin(), cfg_.thinking_close.end(), cfg_.thinking_end) == cfg_.thinking_close.end())
    ++close;
  return r.params.max_tokens - r.generated <= close + BatchConfig::kThinkingHeadroom;
}

void BatchEngine::think_cut(Req &r) {
  r.think_left = -1;
  r.think_force = cfg_.thinking_close;
  // Whatever the user's --thinking-end-str holds, the block has to end with its own end token or the server's parser
  // would read the whole reply as reasoning.
  if (cfg_.thinking_end >= 0 &&
      std::find(r.think_force.begin(), r.think_force.end(), cfg_.thinking_end) == r.think_force.end())
    r.think_force.push_back(cfg_.thinking_end);
  // A constrained request's grammar starts at the end token: what the closing string holds after it would break the document.
  if (r.constraint)
    r.think_force.erase(std::next(std::find(r.think_force.begin(), r.think_force.end(), cfg_.thinking_end)), r.think_force.end());
  // The drafts waiting for the next step continue the reasoning this cut abandons: they go, and the request runs one row
  // until its close is out (spec_step sizes its segment from r.drafts).
  r.drafts.clear();
  r.tree.clear();
  r.conf.clear();  // (--conf-rows: the dropped drafts' probabilities)
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.thinking_cuts;
  }
}

void BatchEngine::publish_early(std::vector<Event> &evs) {
  if (evs.empty()) return;
  if (sink_) sink_->on_events(evs.data(), evs.size());
  ++itl_epoch_;
}

void BatchEngine::device_lps(const std::vector<const Req *> &reqs, const int32_t *toks, std::vector<TokenLogprob> &lps) {
  std::vector<int32_t> t(reqs.size(), -1);
  int top = -1;
  for (size_t i = 0; i < reqs.size(); ++i)
    if (reqs[i]) {
      t[i] = toks[i];
      top = std::max(top, reqs[i]->params.logprobs);
    }
  lps.assign(reqs.size(), TokenLogprob{});
  if (top < 0) return;
  m_.row_logprobs(static_cast<int>(reqs.size()), t.data(), top, lps.data());
  for (size_t i = 0; i < reqs.size(); ++i)  // each request its own count (a prefix of the best first list)
    if (reqs[i] && lps[i].top.size() > static_cast<size_t>(reqs[i]->params.logprobs)) lps[i].top.resize(static_cast<size_t>(reqs[i]->params.logprobs));
}

void BatchEngine::sample_rows(std::vector<Pick> &picks) {
  parallel(picks.size(), [&](size_t i) {
    Pick &p = picks[i];
    Req &r = *p.r;
    if (p.cn > 0) {  // candidates (no logprobs); -1 = nothing finite kept, or a mask they cannot decide: the full row below
      p.tok = r.constraint ? masked_pick(r, p.cid, p.cval, p.cn, p.cmasked) : r.sampler->sample_cands(p.cid, p.cval, p.cn);
      return;
    }
    const uint64_t *allowed = r.constraint ? r.constraint->allowed() : nullptr;
    if (r.sampler) p.tok = r.sampler->sample(p.row, m_.vocab(), nullptr, 0, allowed);
    if (r.params.logprobs >= 0) {
      Sampler::raw_logprobs(p.row, m_.vocab(), p.tok, r.params.logprobs, p.lp);
      p.has_lp = true;
    }
  });
}

int BatchEngine::cands_for(const std::vector<const Req *> &reqs) const {
  const int tmax = m_.cand_tiles();
  if (tmax <= 0) return 0;
  int T = 0;
  for (const Req *r : reqs) {
    if (!r->host) continue;
    // logprobs of a candidate row come from the model's records (device_logprobs)
    const bool lp_ok = r->params.logprobs < 0 || (m_.device_logprobs() && r->params.logprobs <= kDevLpTop);
    if (!r->sampler || !lp_ok) return 0;
    if (r->constraint) {
      // a token mask reads the row's allowed candidates (masked_cands): kMaskedTiles even for a small top_k, for the rows
      // whose tiles are selected without their mask
      if (m_.cand_cards() <= 0 || !r->sampler->cands_ok_masked(tmax)) return 0;
      // a request whose rows its candidates often cannot decide (a sampled one whose top_k reaches past the allowed
      // candidates) reads full rows: a step that falls back fetches both, a walk that stops early loses its drafts
      if (r->cand_miss > kCandMiss && ++r->cand_probe % kCandProbe != 0) return 0;
      T = std::max({T, std::min(tmax, kMaskedTiles), r->sampler->greedy_pick() ? 1 : r->params.top_k});
      continue;
    }
    if (!r->sampler->cands_ok(tmax)) return 0;
    T = std::max(T, r->params.top_k);
  }
  return T;
}

bool BatchEngine::step_masks(const std::vector<Req *> &reqs, const std::vector<int> &rr, const std::vector<int> &off, const int32_t *toks,
                             const std::vector<const int *> &parents, int rows) {
  const size_t W = static_cast<size_t>((m_.vocab() + 63) / 64);
  if (mask_buf_.size() < static_cast<size_t>(rows) * W) mask_buf_.resize(static_cast<size_t>(rows) * W);
  row_mask_.assign(static_cast<size_t>(rows), nullptr);
  std::atomic<bool> any{false};
  auto bit = [](const uint64_t *m, int32_t t) { return !m || ((m[static_cast<size_t>(t) >> 6] >> (t & 63)) & 1); };
  // each request on its own thread (its rows of row_mask_ / mask_buf_ are its own)
  parallel(reqs.size(), [&](size_t k) {
    Req *r = reqs[k];
    if (!r || !r->constraint) return;
    const int n = rr[k], o = off[k];
    const int32_t *t = toks + o;
    const int *par = parents[k];
    std::vector<std::unique_ptr<TokenConstraint>> st(static_cast<size_t>(n));
    std::vector<uint8_t> live(static_cast<size_t>(n), 0);  // row j's state is known (its path's drafts allowed)
    auto put = [&](int j, const uint64_t *m) {
      if (!m || std::all_of(m, m + W, [](uint64_t w) { return w == 0; })) return;  // an all-zero mask is no mask (Sampler::prepare)
      uint64_t *dst = mask_buf_.data() + static_cast<size_t>(o + j) * W;
      std::copy(m, m + W, dst);
      row_mask_[static_cast<size_t>(o + j)] = dst;
      any = true;
    };
    put(0, r->constraint->allowed());
    live[0] = 1;
    for (int j = 1; j < n; ++j) {
      const int p = par ? par[j] : j - 1;
      if (p < 0 || p >= j || !live[static_cast<size_t>(p)]) continue;
      if (!bit(row_mask_[static_cast<size_t>(o + p)], t[j])) continue;  // the path through a disallowed draft: never walked
      TokenConstraint *from = p == 0 ? r->constraint.get() : st[static_cast<size_t>(p)].get();
      // a chain steps one copy along (its parent row is done with it); a tree copies its parent's state
      std::unique_ptr<TokenConstraint> c = (!par && p > 0) ? std::move(st[static_cast<size_t>(p)]) : from->clone();
      if (!c) break;  // the constraint cannot copy itself: the rows after are selected without masks
      c->accept(t[j]);
      put(j, c->allowed());
      live[static_cast<size_t>(j)] = 1;
      st[static_cast<size_t>(j)] = std::move(c);
    }
  });
  return any.load();
}

int BatchEngine::cands_masked(int rows, int T, bool masks) {
  row_masked_.assign(static_cast<size_t>(rows), 0);
  if (!masks) return m_.logits_cands(rows, T, cand_ids_, cand_vals_);
  for (int i = 0; i < rows; ++i) row_masked_[static_cast<size_t>(i)] = row_mask_[static_cast<size_t>(i)] != nullptr;
  return m_.logits_cands_masked(rows, T, cand_ids_, cand_vals_, row_mask_.data());
}

void BatchEngine::cand_observe(const Req &r, bool decided) {
  r.cand_miss += ((decided ? 0.0f : 1.0f) - r.cand_miss) * 0.2f;
  if (!decided && r.cand_miss > kCandMiss) r.cand_probe = 0;
}

bool BatchEngine::masked_cands(const uint64_t *allowed, int64_t vocab, const int32_t *ids, const float *vals, int n, int T, int parts, int need,
                               std::vector<int32_t> &fid, std::vector<float> &fval, bool selected) {
  fid.clear();
  fval.clear();
  int64_t total = 0;
  for (int64_t w = 0; w < (vocab + 63) / 64; ++w) total += std::popcount(allowed[w]);
  if (total == 0) {  // no mask
    fid.assign(ids, ids + n);
    fval.assign(vals, vals + n);
    return true;
  }
  for (int i = 0; i < n; ++i)
    if (ids[i] >= 0 && ids[i] < vocab && ((allowed[ids[i] >> 6] >> (ids[i] & 63)) & 1)) fid.push_back(ids[i]), fval.push_back(vals[i]);
  if (static_cast<int64_t>(fid.size()) == total) return true;  // every allowed token is here
  if (need < 1 || static_cast<int>(fid.size()) < need || T < 1 || parts < 1 || n % 16 != 0 || (n / 16) % parts != 0) return false;
  const int per = n / 16 / parts;  // tiles per part
  if (per < T) return false;
  if (selected && need <= T) return true;
  float bound = -std::numeric_limits<float>::infinity();
  std::vector<float> mx(static_cast<size_t>(per));
  for (int c = 0; c < parts; ++c) {
    for (int i = 0; i < per; ++i) {
      const size_t at = (static_cast<size_t>(c) * per + i) * 16;
      const float *v = vals + at;
      if (!selected) {
        mx[static_cast<size_t>(i)] = *std::max_element(v, v + 16);
        continue;
      }
      float m = -std::numeric_limits<float>::infinity();  // the tile's best allowed value (its selection key)
      for (int j = 0; j < 16; ++j) {
        const int32_t id = ids[at + static_cast<size_t>(j)];
        if (id >= 0 && id < vocab && ((allowed[id >> 6] >> (id & 63)) & 1)) m = std::max(m, v[j]);
      }
      mx[static_cast<size_t>(i)] = m;
    }
    // the part's T-th best tile maximum: a tile it did not return has no larger maximum
    std::nth_element(mx.begin(), mx.begin() + (T - 1), mx.end(), std::greater<float>());
    bound = std::max(bound, mx[static_cast<size_t>(T - 1)]);
  }
  std::vector<float> top(fval);
  std::nth_element(top.begin(), top.begin() + (need - 1), top.end(), std::greater<float>());
  return top[static_cast<size_t>(need - 1)] > bound;
}

int32_t BatchEngine::masked_pick(Req &r, const int32_t *ids, const float *vals, int n, bool selected) {
  const uint64_t *allowed = r.constraint->allowed();
  if (!allowed) return r.sampler->sample_cands(ids, vals, n);  // waiting (</think>) or done: no mask
  thread_local std::vector<int32_t> fid;
  thread_local std::vector<float> fval;
  const int need = r.sampler->greedy_pick() ? 1 : r.params.top_k;
  const bool ok = masked_cands(allowed, m_.vocab(), ids, vals, n, cand_T_, m_.cand_cards(), need, fid, fval, selected);
  cand_observe(r, ok);  // plain decode steps count too (cands_for's switch to full rows)
  if (!ok) return -1;
  return r.sampler->sample_cands(fid.data(), fval.data(), static_cast<int>(fid.size()));
}

bool BatchEngine::constrains(const Req &r, const int32_t *t, int n) {
  if (!r.constraint) return false;
  if (r.constraint->waiting_for() < 0) return true;
  for (int j = 0; j < n; ++j)
    if (r.constraint->starts_at(t[j])) return true;
  return false;
}

void BatchEngine::spec_step(const std::vector<size_t> &dec_in, std::vector<std::pair<size_t, Finish>> &done, uint64_t &gen_add) {
  const int N = static_cast<int>(dec_in.size());
  const auto t_step = clock::now();  // the step's time per (sequences, rows per sequence)
  for (size_t i : dec_in) ++active_[i]->dec_steps, active_[i]->dec_peers += static_cast<uint64_t>(N - 1);
  // the drafter's runtime state (spec_set), read once for the step; drafts held from before it (or by a request that opted
  // out) are cut to what is allowed now: the verify runs the prefix as a shorter segment, the way a layout that gives a request
  // fewer rows does. A tree's rows are 1 + its drafts, any prefix is a tree.
  const int spec_cap = draft_cap_;
  for (size_t i : dec_in) {
    Req &r = *active_[i];
    const size_t allow = static_cast<size_t>(spec_allow(r, spec_cap));
    if (r.drafts.size() <= allow) continue;
    r.drafts.resize(allow);
    if (!r.tree.empty()) r.tree.resize(allow + 1);
    if (r.conf.size() > allow) r.conf.resize(allow);
    if (allow == 0) r.tree.clear(), r.conf.clear();
  }
  std::vector<size_t> dec = dec_in;
  std::vector<int> rr(static_cast<size_t>(N)), off(static_cast<size_t>(N));  // rows and first row of each segment
  int sr = 1;
  const bool uneq = unequal_on();
  if (!uneq) {
    // rows per segment: the fed token + the drafts the step's shape allows, as many as every request
    // has (segments are the same size) and as fit in each one's capacity
    sr = 1 + (N == 1 ? std::max(draft_depth(1), wide_depth()) : draft_depth(N));  // a held wide block
    for (size_t i : dec) {
      const Req &r = *active_[i];
      sr = std::min<int>(sr, 1 + static_cast<int>(r.drafts.size()));
      sr = static_cast<int>(std::min<int64_t>(sr, std::max<int64_t>(1, m_.capacity() - r.pos)));
    }
    sr = std::max(1, std::min(sr, m_.step_rows_at(N) / N));
    std::fill(rr.begin(), rr.end(), sr);
  } else {
    // Unequal segments. A request carries its drafts (the layout pick_layout chose at the last accept: B - 1 drafts
    // or none); the drafting ones first with B rows each, the rest one row (StepModel::unequal_segments); a request
    // with fewer drafts than B - 1 (its capacity, a fresh prompt's first drafts) runs one row, and the lowest-yield
    // drafting requests drop theirs while the rows exceed step_rows_at(N).
    // Two classes (StepModel::unequal_classes; pick_deep's layouts): the rest B2 rows each, 1 <= B2 < B.
    std::vector<int> d(static_cast<size_t>(N)), room(static_cast<size_t>(N));
    const int R = m_.step_rows_at(N);
    int B = 1;
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      room[static_cast<size_t>(k)] = static_cast<int>(std::min<int64_t>(R, std::max<int64_t>(1, m_.capacity() - r.pos)));  // rows its capacity takes
      d[static_cast<size_t>(k)] = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(r.drafts.size()), std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
      B = std::max(B, 1 + d[static_cast<size_t>(k)]);
    }
    B = std::min(B, R);
    // rows per request at segment sizes (b, b2): b for those holding b - 1 drafts or more (a request's drafts are a chain:
    // it may run fewer of them), b2 for the rest (one row; two classes: a request holding fewer than b2 - 1 drafts pads
    // its rows with its fed token, drafts like any other that are right by chance only); while the rows exceed
    // R, the b-row request with the fewest expected tokens runs b2 rows. -1: b2 rows do not fit (the step's rows
    // or a request's capacity).
    auto lay = [&](int b, int b2, std::vector<int> &out) {
      int total = 0;
      for (int k = 0; k < N; ++k) {
        total += out[static_cast<size_t>(k)] = d[static_cast<size_t>(k)] >= b - 1 && b > 1 ? b : b2;
        if (out[static_cast<size_t>(k)] > room[static_cast<size_t>(k)]) return -1;
      }
      while (total > R) {
        int w = -1;
        double wv = 0;
        for (int k = 0; k < N; ++k)
          if (out[static_cast<size_t>(k)] > b2) {
            const double v = expected_tokens(*active_[dec[static_cast<size_t>(k)]], b - 1);
            if (w < 0 || v < wv) w = k, wv = v;
          }
        if (w < 0) return b2 > 1 ? -1 : total;
        total -= out[static_cast<size_t>(w)] - b2;
        out[static_cast<size_t>(w)] = b2;
      }
      return total;
    };
    lay(B, 1, rr);
    // rows by the drafts' confidence (BatchConfig::conf_rows): the model's layout of the most expected tokens per ms;
    // else the cost search below
    const bool by_conf = cfg_.conf_rows && conf_layout(dec, d, rr);
    // B = the most drafts any request holds demotes the requests holding fewer to one row (a request that
    // joined at another sequence count, 1 x 8 + 1 x 1 at 2 streams). With the model's cost, (B, B2) are the segment
    // sizes among the held draft counts with the most expected tokens per ms of the verify (the drafter pass follows
    // either way).
    if (!by_conf && B > 2 && m_.spec_cost_rows(N, N, true) > 0) {
      auto value = [&](const std::vector<int> &x, int total) {
        double tok = 0;
        for (int k = 0; k < N; ++k) tok += expected_tokens(*active_[dec[static_cast<size_t>(k)]], std::min(d[static_cast<size_t>(k)], x[static_cast<size_t>(k)] - 1));
        const double ms = m_.spec_cost_rows(N, total, true);
        return ms > 0 ? tok / ms : 0.0;
      };
      int tb = 0;
      for (int k = 0; k < N; ++k) tb += rr[static_cast<size_t>(k)];
      double best = value(rr, tb);
      std::vector<int> x(static_cast<size_t>(N));
      const bool classes = m_.unequal_classes();
      for (int k = -1; k < N; ++k) {  // b: B, then each held count below it
        const int b = k < 0 ? B : 1 + d[static_cast<size_t>(k)];
        if (b < 2 || (k >= 0 && b >= B)) continue;
        for (int b2 = 1; b2 < (classes ? b : 2); ++b2) {  // b2: one row, then (two classes) every size below b
          if (k < 0 && b2 == 1) continue;  // (B, 1): rr
          const int t = lay(b, b2, x);
          if (t < 0) continue;
          const double v = value(x, t);
          if (v > best * (1 + 1e-9)) best = v, rr = x;
        }
      }
    }
    // the widest segments first (stable: the others keep their order)
    const int rmax = *std::max_element(rr.begin(), rr.end());
    std::vector<int> ord(static_cast<size_t>(N));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_partition(ord.begin(), ord.end(), [&](int k) { return rr[static_cast<size_t>(k)] == rmax && rmax > 1; });
    std::vector<size_t> dec2;
    std::vector<int> rr2;
    for (int k : ord) dec2.push_back(dec[static_cast<size_t>(k)]), rr2.push_back(rr[static_cast<size_t>(k)]);
    dec = std::move(dec2), rr = std::move(rr2);
    sr = rr[0];
  }
  int rows = 0;
  for (int k = 0; k < N; ++k) off[static_cast<size_t>(k)] = rows, rows += rr[static_cast<size_t>(k)];
  for (int k = 0; k < N; ++k) {  // the step the requests share: its rows, and each one's own
    RequestFacts &fx = active_[dec[static_cast<size_t>(k)]]->fx;
    ++fx.decode_steps;
    fx.decode_rows_own += static_cast<uint64_t>(rr[static_cast<size_t>(k)]);
    fx.decode_rows_batch += static_cast<uint64_t>(rows);
  }
  // a segment's rows that carry its request's drafts (a padded segment of the second class has fewer than its rows)
  std::vector<int> rv(static_cast<size_t>(N));
  for (int k = 0; k < N; ++k) rv[static_cast<size_t>(k)] = std::min(rr[static_cast<size_t>(k)], 1 + static_cast<int>(active_[dec[static_cast<size_t>(k)]]->drafts.size()));
  // where the model cannot verify trees in this step (StepModel::verifies_trees), a request's tree
  // goes as its first path: the rows past it are padding, as a padded segment's
  bool held_tree = false;
  for (int k = 0; k < N; ++k) held_tree |= !active_[dec[static_cast<size_t>(k)]]->tree.empty();
  bool step_trees = true;
  if (held_tree) {
    std::vector<int> step_slots(static_cast<size_t>(N));
    for (int k = 0; k < N; ++k) step_slots[static_cast<size_t>(k)] = active_[dec[static_cast<size_t>(k)]]->slot;
    step_trees = m_.verifies_trees(step_slots, rr);
  }
  if (!step_trees)
    for (int k = 0; k < N; ++k) {
      const std::vector<int> &parents = active_[dec[static_cast<size_t>(k)]]->tree;
      if (!parents.empty()) rv[static_cast<size_t>(k)] = first_path_rows(parents, rv[static_cast<size_t>(k)]);
    }
  std::vector<int32_t> toks(static_cast<size_t>(rows));
  std::vector<StepModel::SpecSeg> segs;
  bool host = false;
  // a request whose drafts are a tree verifies it as one, in a step of any number of sequences (the model drafts
  // trees only where it verifies them): a greedy request, and a sampled one too (the walk takes the sampler's draw
  // at each row: the draws a chain would make along the same tokens); constrained requests and the lookup's drafts
  // verify as a chain (exact either way, the rows of a chain follow the tokens before them)
  std::vector<uint8_t> is_tree(static_cast<size_t>(N), 0);
  std::vector<uint8_t> act(static_cast<size_t>(N), 0);  // the constraint constrains this step's rows (constrains())
  std::vector<int> paths(static_cast<size_t>(rows), 0);
  for (int k = 0; k < N; ++k) {
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    int32_t *t = toks.data() + off[static_cast<size_t>(k)];
    t[0] = r.next;
    for (int j = 1; j < rr[static_cast<size_t>(k)]; ++j) t[j] = j < rv[static_cast<size_t>(k)] ? r.drafts[static_cast<size_t>(j - 1)] : t[0];
    // a constraint still waiting for </think> with none among the drafts constrains none of the rows: the request
    // verifies and draws as an unconstrained one (tree, prepared rows, candidates)
    act[static_cast<size_t>(k)] = constrains(r, t + 1, rr[static_cast<size_t>(k)] - 1);
    // a constrained request walks its tree too: the walk takes one path from the root, its constraint accepting each
    // token before the next row's draw, so every row's mask is the state its path left (as along a chain)
    const bool tree = step_trees && rr[static_cast<size_t>(k)] > 1 && !r.lk_used &&
                      r.tree.size() >= static_cast<size_t>(rr[static_cast<size_t>(k)]);  // (a prefix of the tree's rows)
    is_tree[static_cast<size_t>(k)] = tree;
    segs.push_back({r.slot, t, rr[static_cast<size_t>(k)], tree ? r.tree.data() : nullptr});
    host |= r.host;
  }
  m_.verify(segs);
  // the rows' masks while the cards verify (the picks below wait for them)
  int cand_T = 0;
  bool masks = false;
  if (host) {
    std::vector<const Req *> hr;
    for (int k = 0; k < N; ++k) hr.push_back(active_[dec[static_cast<size_t>(k)]].get());
    cand_T = cands_for(hr);
    if (cand_T > 0 && m_.cand_masks()) {
      std::vector<Req *> rq;
      std::vector<const int *> par;
      for (int k = 0; k < N; ++k) {
        Req *q = active_[dec[static_cast<size_t>(k)]].get();
        rq.push_back(act[static_cast<size_t>(k)] ? q : nullptr);
        par.push_back(is_tree[static_cast<size_t>(k)] ? q->tree.data() : nullptr);
      }
      masks = step_masks(rq, rv, off, toks.data(), par, rows);  // the rows with drafts (rv), not the padding
    }
  }
  std::vector<int32_t> dev(static_cast<size_t>(rows));
  m_.picks(rows, dev.data());
  // when every host request reads only its top_k, each row's candidates (both cards' top T tiles) instead of the
  // whole rows; cn = candidates per row, 0 = full rows in logits_
  int cn = 0;
  if (host) {
    if (cand_T > 0) cand_T_ = cand_T, cn = cands_masked(rows, cand_T, masks);
    else m_.logits(rows, logits_);
  }
  // device logprobs: every row of a greedy request that wants them (its token there is the pick)
  std::vector<TokenLogprob> dlp;
  bool any_dlp = false;
  {
    std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.host && r.params.logprobs >= 0)
        for (int j = 0; j < rr[static_cast<size_t>(k)]; ++j) lr[static_cast<size_t>(off[static_cast<size_t>(k)] + j)] = &r, any_dlp = true;
    }
    if (any_dlp) device_lps(lr, dev.data(), dlp);
  }
  const auto V = static_cast<size_t>(m_.vocab());
  // every verify row of a sampled request is prepared at once (its kept set, as if the drafts before it were
  // accepted: the only case in which the chain below reads it) instead of one row after the other; the draws stay
  // in order on its RNG (the same tokens). Constrained requests keep the row-by-row path (their mask follows the
  // grammar state). The token-independent half of a host row's logprobs too.
  std::vector<uint8_t> prepared(static_cast<size_t>(N), 0), lp_ready(static_cast<size_t>(N), 0);
  auto prepare_all = [&] {
    std::vector<std::pair<int, int>> jobs;
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      prepared[static_cast<size_t>(k)] = lp_ready[static_cast<size_t>(k)] = 0;
      if (!r.host) continue;
      prepared[static_cast<size_t>(k)] = r.sampler && !act[static_cast<size_t>(k)];
      lp_ready[static_cast<size_t>(k)] = r.params.logprobs >= 0;
      if (!prepared[static_cast<size_t>(k)] && !lp_ready[static_cast<size_t>(k)]) continue;
      const int rk = rr[static_cast<size_t>(k)];
      if (r.prep.size() < static_cast<size_t>(rk)) r.prep.resize(static_cast<size_t>(rk));
      if (r.prep_lp.size() < static_cast<size_t>(rk)) r.prep_lp.resize(static_cast<size_t>(rk));
      for (int j = 0; j < rk; ++j) jobs.push_back({k, j});
    }
    parallel(jobs.size(), [&](size_t q) {
      const auto [k, j] = jobs[q];
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      const size_t row_i = static_cast<size_t>(off[static_cast<size_t>(k)]) + static_cast<size_t>(j);
      if (cn > 0) {  // every host request here is a plain top_k sampler (cands_for)
        r.sampler->prepare_cands(cand_ids_.data() + row_i * cn, cand_vals_.data() + row_i * cn, cn, r.prep[static_cast<size_t>(j)]);
        return;
      }
      const float *row = logits_.data() + row_i * V;
      const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
      if (prepared[static_cast<size_t>(k)] && is_tree[static_cast<size_t>(k)]) {  // a tree row follows its path's tokens
        int32_t path[kTreePathMax];
        int d = 0;
        for (int x = j; x > 0 && d < kTreePathMax; x = r.tree[static_cast<size_t>(x)]) path[d++] = t[x];
        std::reverse(path, path + d);
        r.sampler->prepare_row(row, m_.vocab(), path, d, r.prep[static_cast<size_t>(j)]);
      } else if (prepared[static_cast<size_t>(k)]) {
        r.sampler->prepare_row(row, m_.vocab(), t + 1, j, r.prep[static_cast<size_t>(j)]);
      }
      if (lp_ready[static_cast<size_t>(k)]) Sampler::raw_logprob_stats(row, m_.vocab(), r.params.logprobs, r.prep_lp[static_cast<size_t>(j)]);
    });
  };
  if (host && (rows > N || cn > 0)) prepare_all();
  if (cn > 0) {  // a kept set left empty (every candidate -inf) is decided on the full row: fetch it and prepare again
    bool empty = false;
    for (int k = 0; k < N && !empty; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      for (int j = 0; r.host && prepared[static_cast<size_t>(k)] && j < rr[static_cast<size_t>(k)]; ++j)
        empty |= r.prep[static_cast<size_t>(j)].idx.empty() && r.prep[static_cast<size_t>(j)].pick < 0;
    }
    // a constrained request's first row on its allowed candidates (its mask now: the state before the step) must be
    // decidable there; a later row that is not ends the request's walk at that row (the chain below)
    std::vector<int32_t> fid;
    std::vector<float> fval;
    for (int k = 0; k < N && !empty; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.host || !r.sampler || prepared[static_cast<size_t>(k)]) continue;
      const size_t row_i = static_cast<size_t>(off[static_cast<size_t>(k)]);
      const int32_t *ci = cand_ids_.data() + row_i * cn;
      const float *cv = cand_vals_.data() + row_i * cn;
      Sampler::Row w;
      const uint64_t *al = r.constraint ? r.constraint->allowed() : nullptr;
      const bool ok = !al || masked_cands(al, m_.vocab(), ci, cv, cn, cand_T_, m_.cand_cards(), r.sampler->greedy_pick() ? 1 : r.params.top_k, fid, fval,
                                          row_masked_[row_i] != 0);
      if (al) cand_observe(r, ok);
      if (!ok) {
        empty = true;
        break;
      }
      if (al) r.sampler->prepare_cands(fid.data(), fval.data(), static_cast<int>(fid.size()), w);
      else r.sampler->prepare_cands(ci, cv, cn, w);
      empty |= w.idx.empty() && w.pick < 0;
    }
    if (empty) {
      cn = 0;
      m_.logits(rows, logits_);
      if (rows > N) {
        prepare_all();
      } else {  // nothing was prepared from full rows: neither the draws nor the logprobs' half
        std::fill(prepared.begin(), prepared.end(), 0);
        std::fill(lp_ready.begin(), lp_ready.end(), 0);
      }
    }
  }
  std::vector<int32_t> next(static_cast<size_t>(rows));
  std::vector<StepModel::SpecAccept> acc(static_cast<size_t>(N));
  std::vector<Finish> fin(static_cast<size_t>(N), Finish::none);
  std::vector<char> cut(static_cast<size_t>(N), 0);  // this segment's walk ended on a thinking close, not on a stop (written by the walks in parallel: not a bit vector)
  std::vector<Event> evs(static_cast<size_t>(N));
  // a candidate row's logprobs, scored once its token is drawn: (event index, row, token)
  struct LpLater {
    size_t at;
    size_t row;
    int32_t tok;
  };
  std::vector<std::vector<LpLater>> lp_later(static_cast<size_t>(N));
  // this step's inter-token gaps, one slot per request: the walks run on the sampling pool and emit() writes only its own
  // slot (b-line 27789900: an unsynchronised itl_add_ lost samples, +Inf bucket != _count); merged on the engine thread
  // after the walks. -1 = no gap this step.
  std::vector<double> itl_s(static_cast<size_t>(N), -1.0);
  // the requests' rows: independent of each other (own sampler / constraint), so in parallel
  parallel(static_cast<size_t>(N), [&](size_t k) {
    Req &r = *active_[dec[k]];
    const int rk = rr[k];
    const int32_t *t = toks.data() + off[k];
    int32_t *nx = next.data() + off[k];
    Event &e = evs[k];
    e.id = r.id;
    int keep = 0;
    Finish f = Finish::none;
    if (is_tree[k]) {  // from the root, the child whose token is the row's pick (greedy: the device picks)
      std::vector<int32_t> tfid;  // a constrained row's allowed candidates (this request's thread)
      std::vector<float> tfval;
      Sampler::Row trow;
      const int *par = r.tree.data();
      int *path = paths.data() + off[k];
      for (int j = 0;;) {
        const size_t row_i = static_cast<size_t>(off[k]) + static_cast<size_t>(j);
        int32_t tok = dev[row_i];
        if (r.sampler) {  // the sampler's draw at this row (prepared along the row's path)
          const float *srow = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
          if (prepared[k]) {
            tok = r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], srow, m_.vocab(), -1);
          } else if (cn > 0) {  // constrained, on candidates (as the chain below; the root was checked above)
            const int32_t *ci = cand_ids_.data() + row_i * static_cast<size_t>(cn);
            const float *cv = cand_vals_.data() + row_i * static_cast<size_t>(cn);
            const uint64_t *al = r.constraint ? r.constraint->allowed() : nullptr;
            if (al && !masked_cands(al, m_.vocab(), ci, cv, cn, cand_T_, m_.cand_cards(), r.sampler->greedy_pick() ? 1 : r.params.top_k, tfid, tfval,
                                    row_masked_[row_i] != 0)) {
          cand_observe(r, false);
          break;
        }
            if (al) r.sampler->prepare_cands(tfid.data(), tfval.data(), static_cast<int>(tfid.size()), trow);
            else r.sampler->prepare_cands(ci, cv, cn, trow);
            if (trow.idx.empty() && trow.pick < 0) break;
            tok = r.sampler->speculate_row(trow, nullptr, m_.vocab(), -1);
          } else {
            tok = r.sampler->speculate(srow, m_.vocab(), -1, r.constraint ? r.constraint->allowed() : nullptr);
          }
        }
        const bool forced = think_pending(r);  // an armed thinking close takes this row
        tok = think_take(r, tok);
        TokenLogprob lp;
        if (!forced && r.params.logprobs >= 0) {  // a greedy request's logprobs: the device's, or the host's from the row (as a chain's)
          const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
          if (r.host && cn > 0) lp_later[k].push_back({e.logprobs.size(), row_i, tok});
          else if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
          else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
          else lp = dlp[row_i];
        }
        path[keep] = j;
        nx[keep++] = tok;
        r.pos += 1;
        f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e, forced, &itl_s[k]);
        if (f == Finish::none && think_due(r)) {  // the reasoning budget is out: close the block and stop walking
          think_cut(r);
          cut[static_cast<size_t>(k)] = 1;
          break;
        }
        int c = -1;
        for (int x = j + 1; x < rk && c < 0; ++x)
          if (par[x] == j && t[x] == tok) c = x;
        if (f != Finish::none || c < 0) break;
        j = c;
      }
      fin[k] = f;
      acc[k].n = keep;
      acc[k].next = nx;
      acc[k].path = path;
      return;
    }
    std::vector<int32_t> cfid;  // a constrained row's allowed candidates (this request's thread)
    std::vector<float> cfval;
    Sampler::Row crow;
    for (int j = 0; j < rk; ++j) {
      // row j's distribution gives the token after t[j]; the draft there is t[j + 1]
      const size_t row_i = static_cast<size_t>(off[k]) + static_cast<size_t>(j);
      const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;  // candidates = prepared rows
      const int32_t draft = j + 1 < rk ? t[j + 1] : -1;
      int32_t tok = dev[row_i];
      if (r.sampler && prepared[k]) {
        tok = r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], row, m_.vocab(), draft);
      } else if (r.sampler && r.host && cn > 0) {
        // a constrained row on its allowed candidates (the mask of the state its earlier rows left); one they cannot
        // decide ends the walk here: the tokens so far stand, the next step decides this row (row 0 was checked above)
        const int32_t *ci = cand_ids_.data() + row_i * static_cast<size_t>(cn);
        const float *cv = cand_vals_.data() + row_i * static_cast<size_t>(cn);
        const uint64_t *al = r.constraint ? r.constraint->allowed() : nullptr;
        if (al && !masked_cands(al, m_.vocab(), ci, cv, cn, cand_T_, m_.cand_cards(), r.sampler->greedy_pick() ? 1 : r.params.top_k, cfid, cfval,
                                row_masked_[row_i] != 0)) {
          cand_observe(r, false);
          break;
        }
        if (al) r.sampler->prepare_cands(cfid.data(), cfval.data(), static_cast<int>(cfid.size()), crow);
        else r.sampler->prepare_cands(ci, cv, cn, crow);
        if (crow.idx.empty() && crow.pick < 0) break;
        tok = r.sampler->speculate_row(crow, nullptr, m_.vocab(), draft);
      } else if (r.sampler) {
        tok = r.sampler->speculate(row, m_.vocab(), draft, r.constraint ? r.constraint->allowed() : nullptr);
      }
      const bool forced = think_pending(r);  // an armed thinking close takes this row
      tok = think_take(r, tok);
      TokenLogprob lp;
      if (!forced && r.params.logprobs >= 0 && r.host && cn > 0) {
        lp_later[k].push_back({e.logprobs.size(), row_i, tok});  // from the model's records after the walk
      } else if (!forced && r.params.logprobs >= 0) {
        if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
        else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
        else lp = dlp[row_i];
      }
      nx[keep++] = tok;
      r.pos += 1;
      f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e, forced, &itl_s[k]);
      if (f == Finish::none && think_due(r)) {  // the reasoning budget is out: close the block and stop walking
        think_cut(r);
        cut[static_cast<size_t>(k)] = 1;
        break;
      }
      if (f != Finish::none || tok != draft) break;  // finished, or the draft was not this token
    }
    fin[k] = f;
    acc[k].n = keep;
    acc[k].next = nx;
  });
  for (double dt : itl_s)  // engine thread: every walk is back
    if (dt >= 0.0) itl_add_.observe(dt);
  if (std::any_of(lp_later.begin(), lp_later.end(), [](const auto &v) { return !v.empty(); })) {
    std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
    std::vector<int32_t> lt(static_cast<size_t>(rows), -1);
    for (int k = 0; k < N; ++k)
      for (const LpLater &x : lp_later[static_cast<size_t>(k)]) lr[x.row] = active_[dec[static_cast<size_t>(k)]].get(), lt[x.row] = x.tok;
    std::vector<TokenLogprob> lps;
    device_lps(lr, lt.data(), lps);
    for (int k = 0; k < N; ++k)
      for (const LpLater &x : lp_later[static_cast<size_t>(k)]) evs[static_cast<size_t>(k)].logprobs[x.at] = std::move(lps[x.row]);
  }
  // the drafts a segment's rows confirmed (a chain: the leading drafts equal to the tokens emitted at their rows;
  // a tree: the walked rows past the root)
  auto confirmed = [&](int k) {
    const auto &a = acc[static_cast<size_t>(k)];
    if (is_tree[static_cast<size_t>(k)]) return a.n - 1;
    const int rk = rr[static_cast<size_t>(k)];
    const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
    int accepted = 0;
    while (accepted < a.n && accepted + 1 < rk && a.next[accepted] == t[accepted + 1]) ++accepted;
    return accepted;
  };
  std::vector<size_t> going_i;
  for (int k = 0; k < N; ++k)
    if (fin[static_cast<size_t>(k)] == Finish::none) going_i.push_back(dec[static_cast<size_t>(k)]);
  const int going = static_cast<int>(going_i.size());
  // the acceptance of this step first (it informs the depth of the next)
  int wide_acc = -1;  // the lone going request's accepted drafts this step
  for (int k = 0; k < N; ++k) {
    const int rk = rv[static_cast<size_t>(k)];  // the rows of its drafts (padded rows are not the drafter's)
    if (rk < 2) continue;
    auto &a = acc[static_cast<size_t>(k)];
    if (fin[static_cast<size_t>(k)] != Finish::none) continue;  // a stop cuts the row walk short: not an acceptance
    if (cut[static_cast<size_t>(k)]) continue;  // neither is a thinking close: its walk ends on the engine's token
    (void)a;
    const int accepted = confirmed(k);
    Req &r = *active_[dec[static_cast<size_t>(k)]];
    if (!r.lk_used && !r.jf_used) wide_acc = std::min(accepted, rk - 1);
    if (r.lk_used || r.jf_used) continue;  // the lookup's or the grammar's drafts: the drafter's acceptance is not observed
    depth_observe(r, rk - 1, std::min(accepted, rk - 1));
    if (cfg_.conf_rows) conf_observe(r, rk - 1, std::min(accepted, rk - 1));
    if (cfg_.lookup > 0) r.df_yield += (static_cast<float>(std::min(accepted, rk - 1) + 1) - r.df_yield) * kLkAlpha;
  }
  // one depth for all (pick_depth); where that is no drafts and the model takes unequal segments, each going
  // request its own depth (pick_layout: some draft, the rest run one row)
  std::vector<int> req_depth;
  int depth = going > 0 ? pick_depth(going_i, draft_depth(going)) : 0;
  // one going request that accepted wide_from() or more drafts drafts the wide block next
  if (going == 1 && depth > 0 && m_.wide_from() > 0 && wide_depth() > depth && wide_acc >= m_.wide_from()) depth = wide_depth();
  explore_now_ = false;
  lay_steady_ = true;  // every request drafting after this step drafted after the last one too
  if (uneq && going > 0 && depth == 0) {
    req_depth = pick_layout(going_i);
    for (size_t j = 0; j < going_i.size(); ++j) {
      Req &r = *active_[going_i[j]];
      lay_steady_ &= req_depth[j] == 0 || r.lay_draft;
      if (!explore_now_) r.lay_draft = req_depth[j] > 0;
    }
  } else if (uneq) {
    req_depth.assign(static_cast<size_t>(going), depth);
    // where that depth leaves rows free, some requests draft deeper (two classes)
    if (depth > 0 && going > 1 && m_.unequal_classes()) pick_deep(going_i, depth, req_depth);
  }
  if (uneq) depth = 0;  // the per-request depths rule (req_depth)
  // lookup drafting (BatchConfig::lookup): this step's proposals scored, the next ones made; the lookup drafts the next
  // step when it leads for every going request (one drafter per step: a verify's segments have the same rows; with
  // unequal segments at the largest picked depth, for all)
  int lk_depth = depth;
  for (int d : req_depth) lk_depth = std::max(lk_depth, d);
  // Deep lookup: a copying request's lookup proposes as many tokens as one sequence's segment can carry (up to
  // kDepthMax and the model's segment rows), not only the drafter's depth for this many sequences: a copy is right far
  // more often than a draft, so at 2-4 streams it can fill segments the drafter's depth table keeps short. The
  // proposals are still scored against the tokens that came (lk_yield) and the step's layout still fits the rows.
  if (cfg_.lookup_deep && cfg_.lookup > 0 && going > 0)
    lk_depth = std::max(lk_depth, std::min({kDepthMax, m_.step_rows_at(going) - 1, m_.seg_rows_max() - 1}));
  lk_depth = std::min(lk_depth, draft_cap_);
  bool lk_step = cfg_.lookup > 0 && lk_depth > 0 && going > 0;
  std::vector<std::vector<int32_t>> lk_props(static_cast<size_t>(N));
  if (cfg_.lookup > 0)
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (fin[static_cast<size_t>(k)] != Finish::none) continue;
      lk_score(r);
      if (lk_depth > 0 && spec_allow(r, spec_cap) > 0) lk_props[static_cast<size_t>(k)] = lk_propose(r, lk_depth);
      lk_step = lk_step && !lk_props[static_cast<size_t>(k)].empty() && r.lk_yield > r.df_yield;
    }
  size_t gi = 0;  // the going requests in order (req_depth)
  for (int k = 0; k < N; ++k) {
    auto &a = acc[static_cast<size_t>(k)];
    const bool goes = fin[static_cast<size_t>(k)] == Finish::none;
    // a request with a thinking close queued drafts nothing: its next rows carry the engine's tokens
    // (also none when the step's last token was the close's own: the drafts were made from the model's pick, which the close replaced)
    a.depth = goes && !lk_step && !think_pending(*active_[dec[static_cast<size_t>(k)]]) && !active_[dec[static_cast<size_t>(k)]]->think_forced_tail
                  ? (uneq ? req_depth[gi] : depth)
                  : 0;
    a.depth = std::min(a.depth, spec_allow(*active_[dec[static_cast<size_t>(k)]], spec_cap));  // off, a request that opted out, a lower cap
    gi += goes;
    gen_add += static_cast<uint64_t>(a.n);
    const int rk = rv[static_cast<size_t>(k)];
    if (rk > 1) {
      const int accepted = confirmed(k);  // drafts equal to the token emitted at their row
      const int got = std::min(accepted, rk - 1);
      Event &e = evs[static_cast<size_t>(k)];  // what the step did for this request (the trace of a reply)
      e.drafted = static_cast<uint8_t>(rk - 1);
      e.accepted = static_cast<uint8_t>(got);
      e.draft_source = active_[dec[static_cast<size_t>(k)]]->lk_used ? DraftSource::lookup : DraftSource::drafter;
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.spec_drafts++;
      stats_.spec_draft_tokens += static_cast<uint64_t>(rk - 1);
      stats_.spec_accepted_tokens += static_cast<uint64_t>(got);
      for (int j = 0; j < got && j < Stats::kSpecPositions; ++j) stats_.spec_accepted_at[j]++;
      for (int j = 0; j < rk - 1 && j < Stats::kSpecPositions; ++j) stats_.spec_drafted_at[j]++;
    }
  }
  for (int k = 0; k < N; ++k) {  // coupled drafts for sampled requests (argmax for the rest)
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
    m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
    m_.want_draft_cands(r.slot, wants_draft_cands(r));
  }
  {  // the going requests' tokens go to the client here, before the drafter pass below
    std::vector<Event> now;
    for (int k = 0; k < N; ++k)
      if (fin[static_cast<size_t>(k)] == Finish::none) now.push_back(std::move(evs[static_cast<size_t>(k)]));
    publish_early(now);
  }
  const auto t_acc0 = clock::now();
  auto drafts = m_.accept(acc);
  const auto t_acc1 = clock::now();
  bool drafts_after = false;  // the accept ran a drafting pass
  for (const auto &a : acc) drafts_after |= a.depth > 0;
  if (drafts_after) draft_add_.observe(std::chrono::duration<double>(t_acc1 - t_acc0).count());  // the drafted pass, per engine step
  for (int k = 0; k < N; ++k) {
    const size_t i = dec[static_cast<size_t>(k)];
    Req &r = *active_[i];
    const int rk = rv[static_cast<size_t>(k)];
    if (rk > 1 && r.lk_used) {  // the step's drafts were the lookup's: its accepted tokens
      const int accepted = confirmed(k);
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.lookup_steps++;
      stats_.lookup_accepted_tokens += static_cast<uint64_t>(std::min(accepted, rk - 1));
    }
    if (draft_log_ && r.rej.pos >= 0) {  // the target's token at the logged position, when the verify reached it
      auto &x = r.rej;
      const auto &a = acc[static_cast<size_t>(k)];
      const int accepted = confirmed(k);
      const bool reached = !r.jf_used && x.pos < a.n && (x.tree ? x.pos == 0 : accepted >= x.pos);
      const int32_t tgt = reached ? a.next[x.pos] : -1;
      int rank = -1;
      for (int b = 0; x.have && b < 16; ++b)
        if (x.cand[b] == tgt) { rank = b; break; }
      int best = -1;
      for (int b = 0; x.have && b < 16; ++b)
        if ((x.allowed >> b) & 1) { best = b; break; }
      std::string line = std::format("{{\"id\":{},\"pos\":{},\"tree\":{},\"draft\":{},\"target\":{},\"rank\":{},\"best_allowed\":{},\"allowed\":{},\"forced\":{},\"jf\":{},\"cands\":[",
                                     r.id, x.pos, x.tree ? 1 : 0, x.draft, tgt, rank, best, std::popcount(x.allowed), x.forced, r.jf_used ? 1 : 0);
      for (int b = 0; b < (x.have ? 16 : 0); ++b) line += std::format("{}{}", b ? "," : "", x.cand[b]);
      line += "]}\n";
      std::fwrite(line.data(), 1, line.size(), draft_log_);
      std::fflush(draft_log_);
      x.pos = -1;
    }
    if (rk > 1 && r.jf_used) {  // the forced drafts accepted (those from jf_from on; the drafter's before them are its own)
      const int accepted = confirmed(k);
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.jf_steps++;
      stats_.jf_accepted_tokens += static_cast<uint64_t>(std::max(0, std::min(accepted, rk - 1) - r.jf_from));
    }
    r.lk_used = lk_step && fin[static_cast<size_t>(k)] == Finish::none;
    if (r.lk_used) r.drafts = std::move(lk_props[static_cast<size_t>(k)]);
    else r.drafts = k < static_cast<int>(drafts.size()) ? std::move(drafts[static_cast<size_t>(k)]) : std::vector<int32_t>{};
    r.tree = r.lk_used ? std::vector<int>{} : m_.draft_parents(r.slot);
    if (think_pending(r)) {  // the close is queued: nothing drafts until it is out (think_cut already dropped them)
      r.drafts.clear();
      r.tree.clear();
    }
    r.conf = cfg_.conf_rows && !r.lk_used && r.tree.empty() && !r.drafts.empty() ? m_.draft_probs(r.slot) : std::vector<float>{};
    drafts_in_vocab(r);
    r.jf_used = false;
    if (fin[static_cast<size_t>(k)] != Finish::none) {  // a finishing event at the iteration's end (the going ones went above)
      Event &e = evs[static_cast<size_t>(k)];
      e.finish = fin[static_cast<size_t>(k)];
      events_.push_back(std::move(e));
      done.push_back({i, fin[static_cast<size_t>(k)]});
    }
  }
  // the next drafts against the grammars (jump_forward), each request on its own thread
  parallel(static_cast<size_t>(N), [&](size_t k) {
    Req &r = *active_[dec[k]];
    if (fin[k] == Finish::none && r.constraint) r.jf_used = jump_forward(r);
  });
  const bool recorded = m_.step_recorded();  // a step that recorded a graph is not timed
  if (uneq && N <= kSeqMax && rows <= kHetRows && !recorded) {  // the verify per (sequences, rows), the accept per drafts after
    const double pass = std::chrono::duration<double, std::milli>(t_acc1 - t_acc0).count();
    const double ver = std::chrono::duration<double, std::milli>(clock::now() - t_step).count() - pass;
    auto ema = [](double ms, double &e, int &n) {
      if (n < 0) {
        ++n;
      } else if (n == 0 || ms < 3 * e) {
        e = n == 0 ? ms : e + (ms - e) * (n < 8 ? 1.0 / (n + 1) : 0.125);
        ++n;
      }
    };
    ema(ver, ver_ms_[N][rows], ver_n_[N][rows]);
    // a drafting pass is timed only when its requests drafted the last step too: one that starts drafting also reads
    // the context rows deferred while it ran plain, once per stint.
    // The accept per deepest draft after it (pick_deep's cost) is timed on steps whose requests all drafted before
    // and after (no deferred rows to catch up in the pass); a step of two classes stays out of pick_layout's average
    int dmax = 0, dmin = kDepthMax + 1;
    bool all = true;
    for (int k = 0; k < N; ++k) {
      const int dk = acc[static_cast<size_t>(k)].depth;
      dmax = std::max(dmax, dk), all &= dk > 0 && rv[static_cast<size_t>(k)] > 1;
      if (dk > 0) dmin = std::min(dmin, dk);
    }
    if (!explore_now_ && (!drafts_after || lay_steady_) && dmax <= dmin) ema(pass, pass_ms_[N][drafts_after], pass_n_[N][drafts_after]);
    if (all && dmax <= kDepthMax) ema(pass, deep_ms_[N][dmax], deep_n_[N][dmax]);
  }
  if (rows == N * sr && N <= kSeqMax && sr <= kDepthMax + 1 && !recorded) {  // this shape's step time (verify, rows, pass 1, chains)
    // The first steps of a shape record its graphs: kWarmSteps are not timed, and a step over 3x the
    // average (a recording on a new segment layout, a page fault) is dropped.
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t_step).count();
    double &e = spec_ms_[N][sr];
    int &n = step_n_[N][sr];
    if (n < 0) {
      ++n;
    } else if (n == 0 || ms < 3 * e) {
      e = n == 0 ? ms : e + (ms - e) * (n < 8 ? 1.0 / (n + 1) : 0.125);
      ++n;
    }
  }
  ++spec_steps_;
}

// Position j's acceptance given j - 1 accepted, per request (recent steps) and over every request
// (the prior of a request's unseen positions).
void BatchEngine::depth_observe(Req &r, int drafted, int accepted) {
  // Running means that start from a prior worth kPriorN observations (the engine's mean for a request, 0.6 for the
  // engine), then follow the last ~20 (requests) / ~50 (engine) observations: one early rejection must not zero a
  // position (a request at depth 0 sees its positions only on the exploring steps).
  constexpr float kPriorN = 4.f;
  for (int j = 0; j < drafted && j <= accepted && j < kDepthMax; ++j) {
    const float x = j < accepted ? 1.f : 0.f;
    float &g = glob_p_[j], &p = r.acc_p[j];
    if (g < 0) g = 0.6f;
    if (p < 0) p = g, r.acc_n[j] = 0;
    const float a = std::max(0.05f, 1.f / (kPriorN + static_cast<float>(++r.acc_n[j])));
    p += (x - p) * a;
    g += (x - g) * 0.02f;
  }
}

// Lookup drafting (BatchConfig::lookup). A window = the `lookup` tokens ending at a position; lk_idx maps its hash to the
// position after its latest occurrence whose next token is known (windows ending at the last token wait for it), so the
// last window's entry is always an earlier occurrence. Hash collisions only cost a wrong proposal (drafts are verified).
namespace {
uint64_t lk_hash(const int32_t *t, int n) {
  uint64_t h = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < n; ++i) h = (h ^ static_cast<uint32_t>(t[i])) * 0x100000001b3ull + (h >> 29);
  return h;
}
}  // namespace

void BatchEngine::lk_index(Req &r) {
  const size_t n = static_cast<size_t>(cfg_.lookup), L = r.lk_hist.size();
  if (r.lk_indexed < n) r.lk_indexed = n;
  for (; r.lk_indexed < L; ++r.lk_indexed)  // the window ending at lk_indexed - 1, followed by lk_hist[lk_indexed]
    r.lk_idx[lk_hash(r.lk_hist.data() + r.lk_indexed - n, static_cast<int>(n))] = static_cast<int32_t>(r.lk_indexed);
}

// A proposal made at position p yields 1 + its tokens equal to the ones that came at p, p + 1, ... (what a step it drafted
// keeps); scored once the tokens decide it, also when the drafter drafted that step.
void BatchEngine::lk_score(Req &r) {
  const size_t L = r.lk_hist.size();
  while (!r.lk_pend.empty()) {
    const auto &[p, prop] = r.lk_pend.front();
    size_t a = 0;
    while (a < prop.size() && p + a < L && prop[a] == r.lk_hist[p + a]) ++a;
    if (a < prop.size() && p + a >= L) break;  // undecided: the tokens after p are not all there yet
    r.lk_yield += (static_cast<float>(a + 1) - r.lk_yield) * kLkAlpha;
    r.lk_pend.pop_front();
  }
}

std::vector<int32_t> BatchEngine::lk_propose(Req &r, int k) {
  const size_t n = static_cast<size_t>(cfg_.lookup), L = r.lk_hist.size();
  std::vector<int32_t> prop;
  if (L <= n || k <= 0) return prop;
  lk_index(r);
  const auto it = r.lk_idx.find(lk_hash(r.lk_hist.data() + L - n, static_cast<int>(n)));
  if (it == r.lk_idx.end()) return prop;
  const size_t j = static_cast<size_t>(it->second);
  if (j < n || !std::equal(r.lk_hist.begin() + static_cast<std::ptrdiff_t>(j - n), r.lk_hist.begin() + static_cast<std::ptrdiff_t>(j),
                           r.lk_hist.begin() + static_cast<std::ptrdiff_t>(L - n)))
    return prop;  // a hash collision
  // The history holds the prompt, whose image rows are ids >= the vocabulary (the vision input's virtual ids): a
  // proposal stops before the image and before the marker token that opens it (the model writes neither).
  const auto in_vocab = [&](int32_t t) { return t >= 0 && t < m_.vocab(); };
  for (size_t q = j; q < L && prop.size() < static_cast<size_t>(k); ++q) {
    if (!in_vocab(r.lk_hist[q]) || (q + 1 < L && !in_vocab(r.lk_hist[q + 1]))) {
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.lookup_image_stops++;
      break;
    }
    prop.push_back(r.lk_hist[q]);
  }
  if (prop.empty()) return prop;
  if (r.lk_pend.size() < 64) r.lk_pend.emplace_back(L, prop);
  return prop;
}

// A draft is a verify row's input: a token outside the vocabulary has no row in the embedding table (on a GPU, a read
// past the table: a page fault on every card). A chain's drafts end before it; in a tree it becomes token 0 (exact
// either way: a verify keeps only the drafts the model itself picks). No drafter should make one: counted and logged
// (the first 10, then every 1000th).
void BatchEngine::drafts_in_vocab(Req &r) {
  const int64_t V = m_.vocab();
  size_t bad = 0, at = 0;
  int32_t tok = 0;
  for (size_t j = 0; j < r.drafts.size(); ++j) {
    const int32_t t = r.drafts[j];
    if (t >= 0 && t < V) continue;
    if (bad++ == 0) at = j, tok = t;
    if (r.tree.empty()) {
      r.drafts.resize(j);
      if (r.conf.size() > j) r.conf.resize(j);
      break;
    }
    r.drafts[j] = 0;
  }
  if (bad == 0) return;
  uint64_t n;
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    n = stats_.drafts_out_of_vocab += bad;
  }
  if (n <= 10 || n / 1000 != (n - bad) / 1000)
    std::fprintf(stderr, "engine: request %llu drafted token %d outside the vocabulary (%lld) at draft %zu (%s): dropped; %llu so far\n",
                 static_cast<unsigned long long>(r.id), tok, static_cast<long long>(V), at, r.lk_used ? "lookup" : "drafter",
                 static_cast<unsigned long long>(n));
}

// The step's depth: the one in [0, depth_max] with the most expected tokens per ms over the going requests. Expected tokens
// of a request at depth d: 1 + p1 + p1 p2 + ... (its own averages, the engine's for positions it has not seen, 0.6 before
// any); ms per step: this engine's measured time of the shape, else a measured neighbour scaled by the model's relative
// cost (StepModel::spec_cost), else no change. Held unless another depth wins by depth_margin; every depth_explore-th step
// drafts depth_max (StepModel::depth_probe: each depth in turn). StepModel::depth_fixed: always depth_max.
int BatchEngine::pick_depth(const std::vector<size_t> &going, int depth_max) {
  const int N = static_cast<int>(going.size());
  if (!cfg_.adaptive_depth || depth_max <= 0 || N > kSeqMax || m_.depth_fixed(N)) return depth_max;
  depth_max = std::min(depth_max, kDepthMax);
  int &cur = cur_depth_[N];
  if (cur < 0 || cur > depth_max) cur = depth_max;
  if (const uint64_t ex = static_cast<uint64_t>(std::max(0, cfg_.depth_explore)); ex > 0) {
    if (m_.depth_probe(N)) {  // StepModel::depth_probe: each depth in turn, two steps in a row
      if (ex > 2 && spec_steps_ % ex < 2) return static_cast<int>(spec_steps_ / ex % static_cast<uint64_t>(depth_max + 1));
    } else if (spec_steps_ % ex == 0) {
      return depth_max;
    }
  }
  auto ms_of = [&](int d) -> double {
    const int rows = 1 + d;
    if (step_n_[N][rows] >= 3) return spec_ms_[N][rows];
    // a measured neighbour at this N, scaled by the model's relative cost
    for (int dd = 0; dd <= kDepthMax; ++dd) {
      const int r2 = 1 + dd;
      if (step_n_[N][r2] < 3) continue;
      const double a = m_.spec_cost(N, rows), b = m_.spec_cost(N, r2);
      if (a > 0 && b > 0) return spec_ms_[N][r2] * a / b;
    }
    return 0;
  };
  double best_v = 0, cur_v = 0;
  int best = cur;
  for (int d = 0; d <= depth_max; ++d) {
    const double ms = ms_of(d);
    if (ms <= 0) continue;
    double tok = 0;
    for (size_t i : going) {
      const Req &r = *active_[i];
      double e = 1, run = 1;
      for (int j = 0; j < d; ++j) {
        const float p = r.acc_p[j] >= 0 ? r.acc_p[j] : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
        run *= p;
        e += run;
      }
      tok += e;
    }
    const double v = tok / ms;
    if (d == cur) cur_v = v;
    if (v > best_v) best_v = v, best = d;
  }
  if (best != cur && spec_steps_ - depth_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + cfg_.depth_margin))) {
    depth_since_[N] = spec_steps_;
    static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
    if (trace) std::fprintf(stderr, "engine: draft depth at %d sequences %d -> %d (%.4f -> %.4f tokens per ms)\n", N, cur, best, cur_v, best_v);
    cur = best;
  }
  return cur;
}

double BatchEngine::expected_tokens(const Req &r, int d) const {
  double e = 1, run = 1;
  for (int j = 0; j < d && j < kDepthMax; ++j) {
    const float p = r.acc_p[j] >= 0 ? r.acc_p[j] : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    run *= p;
    e += run;
  }
  return e;
}

// Rows by the drafts' confidence (BatchConfig::conf_rows). A draft's chance is the acceptance learned for its position
// and the bin of its probability under the drafter (the position's engine-wide mean until that bin is seen).
namespace {
int conf_bin(float p, int bins) { return std::clamp(static_cast<int>(p * static_cast<float>(bins)), 0, bins - 1); }
}  // namespace

double BatchEngine::conf_tokens(const Req &r, int d) const {
  double e = 1, run = 1;
  for (int j = 0; j < d && j < kDepthMax && j < static_cast<int>(r.conf.size()); ++j) {
    const float c = conf_p_[j][conf_bin(r.conf[static_cast<size_t>(j)], kConfBins)];
    run *= c >= 0 ? c : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    e += run;
  }
  return e;
}

// Running means per (position, bin), each starting from the position's engine-wide mean and following the last ~100
// outcomes (kConfAlpha): at 16 streams a bin sees many a second, so a slower drift than a request's own acc_p.
void BatchEngine::conf_observe(const Req &r, int drafted, int accepted) {
  constexpr float kConfAlpha = 0.01f;
  for (int j = 0; j < drafted && j <= accepted && j < kDepthMax && j < static_cast<int>(r.conf.size()); ++j) {
    float &p = conf_p_[j][conf_bin(r.conf[static_cast<size_t>(j)], kConfBins)];
    if (p < 0) p = glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    p += ((j < accepted ? 1.f : 0.f) - p) * kConfAlpha;
  }
}

// The step's rows per request (dec's order) from the model's layout set at N requests: for each layout (k requests b
// rows, the rest b2), the k requests whose expected tokens gain most from b rows over b2 take b; among the layouts
// that fit every request's capacity and replay a recorded step graph (StepModel::conf_replays, checked in the order
// the verify lays them out: the widest first), the one of the most expected tokens per ms of its update. A request's
// expected tokens come from its drafts' probabilities (conf_tokens), or from its acceptance history when it has none
// (a fresh prompt's drafts). drafts_held[k]: the drafts request k may verify. false: no request holds probabilities
// (a lookup step) or no layout qualifies; rr stays.
bool BatchEngine::conf_layout(const std::vector<size_t> &dec, const std::vector<int> &drafts_held, std::vector<int> &rr) const {
  const int N = static_cast<int>(dec.size());
  const std::vector<StepModel::RowClasses> set = m_.conf_layouts(N);
  if (set.empty()) return false;
  bool any_probs = false;
  for (size_t i : dec) {
    if (!active_[i]->tree.empty()) return false;  // a tree verifies on its own key (the set's graphs are chains)
    any_probs |= !active_[i]->conf.empty();
  }
  if (!any_probs) return false;
  auto value = [&](int k, int rows) {
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    const int d = std::min(drafts_held[static_cast<size_t>(k)], rows - 1);
    return r.conf.empty() ? expected_tokens(r, d) : conf_tokens(r, d);
  };
  double best = -1;
  std::vector<int> best_rr, cand(static_cast<size_t>(N)), ord(static_cast<size_t>(N)), slots, rows;
  for (const StepModel::RowClasses &L : set) {
    if (L.k < 0 || L.k > N || L.b2 < 1 || L.b < L.b2) continue;
    const double ms = m_.conf_update_ms(N, L.rows(N));
    if (ms <= 0) continue;
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return value(x, L.b) - value(x, L.b2) > value(y, L.b) - value(y, L.b2); });
    double tok = 0;
    bool fits = true;
    for (int i = 0; i < N && fits; ++i) {
      const int k = ord[static_cast<size_t>(i)], r = i < L.k ? L.b : L.b2;
      cand[static_cast<size_t>(k)] = r;
      tok += value(k, r);
      fits = r <= m_.capacity() - active_[dec[static_cast<size_t>(k)]]->pos;
    }
    if (!fits) continue;
    slots.clear(), rows.clear();
    for (const bool wide : {true, false})  // spec_step's verify order: the widest segments first, stable
      for (int k = 0; k < N; ++k)
        if ((cand[static_cast<size_t>(k)] == L.b) == wide) slots.push_back(active_[dec[static_cast<size_t>(k)]]->slot), rows.push_back(cand[static_cast<size_t>(k)]);
    if (!m_.conf_replays(slots, rows)) continue;
    if (tok / ms > best * (1 + 1e-9)) best = tok / ms, best_rr = cand;
  }
  if (best < 0) return false;
  rr = std::move(best_rr);
  return true;
}

double BatchEngine::ver_est(int N, int rows) const {
  if (N < 1 || N > kSeqMax) return 0;
  const int R = std::min(m_.step_rows_at(N), kHetRows);
  if (rows < N || rows > R) return 0;
  if (ver_n_[N][rows] >= 3) return ver_ms_[N][rows];
  double best = 0;
  int bd = 1 << 30;
  for (int r2 = N; r2 <= R; ++r2) {
    const double a = m_.spec_cost_rows(N, rows, false), b = m_.spec_cost_rows(N, r2, false);
    if (ver_n_[N][r2] < 3 || a <= 0 || b <= 0) continue;
    if (std::abs(r2 - rows) < bd) bd = std::abs(r2 - rows), best = ver_ms_[N][r2] * a / b;
  }
  return best;
}

// Two classes. The one depth for all (pick_depth, d > 0) leaves max_rows - N (1 + d) rows free; k of the N going
// requests draft dhi > d, the k with the most expected tokens gained (the product of their acceptance through
// position dhi). Every (k, dhi) with N (1 + d) + k (dhi - d) <= max_rows and dhi <= StepModel::deep_depth is valued
// by expected tokens per ms: the verify of its rows (ver_est) + the accept at its deepest draft (measured per
// (sequences, depth), else a measured depth plus the model's difference, else the model's). Held unless another
// wins by kLayMargin, one change per depth_hold steps; pick_depth's exploring step keeps the one depth (its times
// stay measured), and midway between two of those the deeper class goes to the requests in turn (every request's
// position dhi keeps being observed).
void BatchEngine::pick_deep(const std::vector<size_t> &going, int d, std::vector<int> &depth) {
  const int N = static_cast<int>(going.size()), R = std::min(m_.step_rows_at(N), kHetRows);
  auto none = [&] {
    for (size_t i : going) active_[i]->lay_deep = false;
  };
  if (N < 2 || N > kSeqMax || d < 1) return none();
  const int dcap = std::min({kDepthMax, m_.deep_depth(N), draft_cap_}), base = N * (1 + d);
  if (dcap <= d || base >= R || m_.draft_pass_ms(N, d) <= 0) return none();
  if (cfg_.depth_explore > 0 && spec_steps_ % static_cast<uint64_t>(cfg_.depth_explore) == 0) return;  // (the classes keep their requests)
  auto pass_of = [&](int x) -> double {
    if (deep_n_[N][x] >= 3) return deep_ms_[N][x];
    for (int off = 1; off <= kDepthMax; ++off)
      for (int y : {x - off, x + off})
        if (y >= 1 && y <= kDepthMax && deep_n_[N][y] >= 3) return std::max(0.0, deep_ms_[N][y] + m_.draft_pass_ms(N, x) - m_.draft_pass_ms(N, y));
    return m_.draft_pass_ms(N, x);
  };
  auto ms_of = [&](int rows, int x) -> double {
    double v = ver_est(N, rows);
    if (v <= 0) v = m_.spec_cost_rows(N, rows, false);
    return v > 0 ? v + pass_of(x) : 0.0;
  };
  // the requests by the tokens depth dhi adds to the one depth (best first)
  std::vector<int> ord(static_cast<size_t>(N));
  auto gain = [&](int i, int dhi) {
    const Req &r = *active_[going[static_cast<size_t>(i)]];
    return expected_tokens(r, dhi) - expected_tokens(r, d);
  };
  auto rank = [&](int dhi) {
    std::iota(ord.begin(), ord.end(), 0);
    auto key = [&](int i) { return gain(i, dhi) * (active_[going[static_cast<size_t>(i)]]->lay_deep ? kLayStick : 1.0); };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
  };
  double tok0 = 0;
  for (size_t i : going) tok0 += expected_tokens(*active_[i], d);
  auto value = [&](int k, int dhi) -> double {
    if (k < 0 || k > N || (k > 0 && (dhi <= d || dhi > dcap)) || base + k * (dhi - d) > R) return -1;
    const double ms = ms_of(k > 0 ? base + k * (dhi - d) : base, k > 0 ? dhi : d);
    if (ms <= 0) return -1;
    double tok = tok0;
    if (k > 0) {
      rank(dhi);
      for (int i = 0; i < k; ++i) tok += gain(ord[static_cast<size_t>(i)], dhi);
    }
    return tok / ms;
  };
  int &ck = cur_k2_[N], &cd = cur_d2_[N];
  if (ck > 0 && value(ck, cd) < 0) ck = cd = 0;  // the held class does not fit this depth
  double best_v = value(0, 0), cur_v = value(ck, cd);
  int bk = 0, bdp = 0;
  for (int dhi = d + 1; dhi <= dcap; ++dhi)
    for (int k = 1; k <= N && base + k * (dhi - d) <= R; ++k) {
      const double v = value(k, dhi);
      if (v > best_v) best_v = v, bk = k, bdp = dhi;
    }
  if ((bk != ck || (bk > 0 && bdp != cd)) && spec_steps_ - deep_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + kLayMargin))) {
    deep_since_[N] = spec_steps_;
    static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
    if (trace)
      std::fprintf(stderr, "engine: deeper class at %d sequences (depth %d) %d x depth %d -> %d x depth %d (%.4f -> %.4f tokens per ms)\n", N, d, ck, cd, bk, bdp, cur_v,
                   best_v);
    ck = bk, cd = bdp;
  }
  // in turn (the class's requests are not changed by it); without a held class every 4th of those steps runs the widest
  // one at d + 1, so its accept's time and position d + 1 stay measured
  const uint64_t ex = static_cast<uint64_t>(cfg_.depth_explore);
  if (ex >= 2 && spec_steps_ % ex == ex / 2 && (ck > 0 ? ck < N : (spec_steps_ / ex) % 4 == 0)) {
    const int tk = ck > 0 ? ck : std::min(N - 1, R - base), td = ck > 0 ? cd : d + 1;
    const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(N));
    for (int i = 0; i < tk; ++i) depth[static_cast<size_t>((first + i) % N)] = td;
    return;
  }
  if (ck <= 0) return none();
  rank(cd);
  for (int i = 0; i < N; ++i) {
    const int j = ord[static_cast<size_t>(i)];
    active_[going[static_cast<size_t>(j)]]->lay_deep = i < ck;
    if (i < ck) depth[static_cast<size_t>(j)] = cd;
  }
}

// The next step's layout with unequal segments. k of the N going requests draft d tokens each
// (the k with the most expected tokens at d), the rest none; the (k, d), N + k d <= max_rows, with the most expected
// tokens per ms. ms = the verify of N + k d rows + the accept (a drafting pass or the context-only one), each this
// engine's measured time at N (the step's time split at the accept), else scaled from a measured neighbour by
// StepModel::spec_cost_rows, else the model's cost. The layout is held unless another wins by depth_margin, at most one
// change per depth_hold steps at a sequence count; every depth_explore-th step drafts for the requests in turn (each
// request's positions keep being observed), or under a drafting layout runs plain. The drafting requests themselves
// follow the expected tokens every step (the same cost). Called where pick_depth's one depth is 0.
std::vector<int> BatchEngine::pick_layout(const std::vector<size_t> &going) {
  const int N = static_cast<int>(going.size()), R = std::min(m_.step_rows_at(N), kHetRows);
  std::vector<int> out(static_cast<size_t>(N), 0);
  const int dcap = std::min({kDepthMax, m_.layout_depth(N), R - N, draft_cap_});  // the model's cap at N
  if (N < 1 || N > kSeqMax || dcap <= 0) return out;
  explore_now_ = false;
  // under a drafting layout every depth_explore-th step runs plain: the plain verify's and the context accept's times
  // come from steady steps, not only from those around an admission. Under a plain layout every 4th of those drafts
  // for some requests in turn: such a pass also reads every context row deferred since the request last drafted,
  // so it is not timed and runs a quarter as often.
  const uint64_t ex = static_cast<uint64_t>(cfg_.depth_explore) * (cur_k_[N] > 0 ? 1 : 4);
  if (cfg_.depth_explore > 0 && spec_steps_ % ex == 0) {
    if (cur_k_[N] > 0) return out;
    explore_now_ = true;
    const int d = std::min(dcap, std::max(1, R / N - 1)), k = std::min(N, (R - N) / d);
    const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(N));
    for (int i = 0; i < k; ++i) out[static_cast<size_t>((first + i) % N)] = d;
    return out;
  }
  // ms of a layout = its verify (rows) + its accept (drafts after it or not): measured, else a measured neighbour scaled
  // by the model's relative verify cost / the other accept plus the model's difference, else the model's whole cost
  auto ver_of = [&](int rows) -> double { return ver_est(N, rows); };
  auto pass_of = [&](bool dr) -> double {
    if (pass_n_[N][dr] >= 3) return pass_ms_[N][dr];
    const double md = m_.spec_cost_rows(N, N, dr) - m_.spec_cost_rows(N, N, !dr);
    return pass_n_[N][!dr] >= 3 ? std::max(0.0, pass_ms_[N][!dr] + md) : -1;
  };
  auto ms_of = [&](int rows, bool dr) -> double {
    const double v = ver_of(rows), p = pass_of(dr);
    if (v > 0 && p >= 0) return v + p;
    return m_.spec_cost_rows(N, rows, dr);
  };
  // the requests by expected tokens at depth d (best first)
  std::vector<int> ord(static_cast<size_t>(N));
  auto rank = [&](int d) {
    std::iota(ord.begin(), ord.end(), 0);
    auto key = [&](int i) {
      const Req &r = *active_[going[static_cast<size_t>(i)]];
      return expected_tokens(r, d) * (r.lay_draft ? kLayStick : 1.0);
    };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
  };
  auto value = [&](int k, int d) -> double {
    if (k < 0 || k > N || (k > 0 && (d < 1 || d > dcap)) || N + k * d > R) return -1;
    const double ms = ms_of(N + k * d, k > 0);
    if (ms <= 0) return -1;
    double tok = N - k;
    if (k > 0) {
      rank(d);
      for (int i = 0; i < k; ++i) tok += expected_tokens(*active_[going[static_cast<size_t>(ord[static_cast<size_t>(i)])]], d);
    }
    return tok / ms;
  };
  int &ck = cur_k_[N], &cd = cur_d_[N];
  if (ck < 0 || value(ck, cd) < 0) {  // start from one depth for all (as without unequal segments), else no drafts
    const int d0 = std::min(dcap, R / N - 1);
    ck = d0 > 0 ? N : 0, cd = d0 > 0 ? d0 : 0;
  }
  double best_v = value(0, 0), cur_v = value(ck, cd);
  int bk = 0, bdp = 0;
  for (int d = 1; d <= dcap; ++d)
    for (int k = 1; k <= N && N + k * d <= R; ++k) {
      const double v = value(k, d);
      if (v > best_v) best_v = v, bk = k, bdp = d;
    }
  if ((bk != ck || (bk > 0 && bdp != cd)) && spec_steps_ - lay_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + kLayMargin))) {
    lay_since_[N] = spec_steps_;
    static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
    if (trace) std::fprintf(stderr, "engine: layout at %d sequences %d x depth %d -> %d x depth %d (%.4f -> %.4f tokens per ms)\n", N, ck, cd, bk, bdp, cur_v, best_v);
    ck = bk, cd = bdp;
  }
  if (ck > 0) {
    rank(cd);
    for (int i = 0; i < ck; ++i) out[static_cast<size_t>(ord[static_cast<size_t>(i)])] = cd;
  }
  return out;
}

void BatchEngine::retire(size_t i, Finish f) {
  Req &r = *active_[i];
  const bool req_log = util::dbg::take(util::dbg::req_log);
  if (req_log) {
    const auto now = clock::now();
    const bool any = r.generated > 0 && r.t_first != clock::time_point{};
    const double ttft = any ? dsec(r.t_first - r.t_submit).count() : -1.0, dec_s = any ? dsec(now - r.t_first).count() : 0.0;
    std::fprintf(stderr, "REQ_DONE id=%llu slot=%d prompt=%zu cached=%zu gen=%d ttft_s=%.2f decode_s=%.2f tok_s=%.1f steps=%u tok_per_step=%.2f peers=%.2f finish=%d\n",
                 static_cast<unsigned long long>(r.id), r.slot, r.prompt_len, r.cached, r.generated, ttft, dec_s,
                 dec_s > 0 && r.generated > 1 ? (r.generated - 1) / dec_s : 0.0, r.dec_steps,
                 r.dec_steps ? static_cast<double>(r.generated) / r.dec_steps : 0.0,
                 r.dec_steps ? static_cast<double>(r.dec_peers) / r.dec_steps : 0.0, static_cast<int>(f));
  }
  // the request's counters ride its last event (this loop's, still in events_: they go to the sink after the retirements)
  for (auto ev = events_.rbegin(); ev != events_.rend(); ++ev)
    if (ev->id == r.id) {
      if (ev->finish != Finish::none) ev->facts = facts_of(r);
      break;
    }
  if (r.slot >= 0) {
    m_.steer_end(r.slot, false);
    if (pc_on_) pc_park(r, f);           // the slot keeps its sequence (pages, live state, snapshots)
    else if (kv_shared_) m_.kv_release(r.slot);  // the pages back to the pool
    free_slots_.push_back(r.slot);
  }
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.finished_by[static_cast<int>(f)]++;
    stats_.e2e.observe(dsec(clock::now() - r.t_submit).count());
    stats_.request_prompt_tokens.observe(static_cast<double>(r.prompt_len));
    stats_.request_prefill_computed.observe(static_cast<double>(r.prompt_len - std::min(r.cached, r.prompt_len)));
    if (f != Finish::cancelled) stats_.requests_finished++;
    stats_.running = static_cast<uint32_t>(active_.size() - 1);
  }
  active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
}

// The model recovered from an error (StepModel::recover): every running request ends with Finish::error (one finish
// event each, on the last event this loop made for it, so its tokens so far still go out), the slots' states are dropped
// (a fresh sequence at the next admission) and the queue goes on.
void BatchEngine::fail_active(const std::string &what) {
  std::fprintf(stderr, "engine: model error, %zu running request(s) end with an error, the engine goes on: %s\n", active_.size(), what.c_str());
  pf_pend_ = PfPending{};
  for (auto it = resume_.begin(); it != resume_.end();) {  // one paused in host memory holds a slot: it ends with the others
    if (!(*it)->paused) {
      ++it;
      continue;
    }
    active_.push_back(std::move(*it));
    it = resume_.erase(it);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.waiting--;
  }
  for (size_t i = active_.size(); i-- > 0;) {
    Req &r = *active_[i];
    r.aborted = true;
    auto ev = std::find_if(events_.rbegin(), events_.rend(), [&](const Event &e) { return e.id == r.id; });
    if (ev == events_.rend()) {
      Event e;
      e.id = r.id;
      events_.push_back(std::move(e));
      ev = events_.rbegin();
    }
    ev->finish = Finish::error;
    ev->error = "model error: " + what;
    retire(i, Finish::error);
  }
  const int slots = std::min(m_.slots(), m_.max_rows());
  if (pc_on_)
    for (int s = 0; s < slots; ++s) pc_evict(s);
  free_slots_.clear();  // also a slot that an admission took before the throw
  for (int s = slots - 1; s >= 0; --s) free_slots_.push_back(s);
  if (!events_.empty() && sink_) sink_->on_events(events_.data(), events_.size());
  ++itl_epoch_;
  events_.clear();
}

void BatchEngine::wire_recover(const util::WireTimeoutError &x, std::vector<std::pair<size_t, Finish>> &done) {
  if (x.prompt()) pf_pend_ = PfPending{};
  const bool kept = kv_shared_ || pc_on_ || tiers_ > 1;  // r.out holds every token sent (finish())
  int again = 0, failed = 0;
  for (size_t i = 0; i < active_.size(); ++i) {
    Req &r = *active_[i];
    if (std::ranges::find(x.slots(), r.slot) == x.slots().end()) continue;
    if (std::ranges::any_of(done, [i](const auto &d) { return d.first == i; })) continue;
    if (r.preempt) continue;  // (it leaves its slot in this loop already, and starts again)
    if (pc_on_) {
      pc_[static_cast<size_t>(r.slot)].hist.clear();  // (nothing goes to the offload tier)
      pc_evict(r.slot);
    } else if (kv_shared_) {
      m_.kv_release(r.slot);
    }
    if (++r.wire_timeouts < kWireTimeoutsMax && (kept || r.generated == 0)) {
      r.preempt = true;
      ++again;
      continue;
    }
    r.aborted = r.pc_dropped = true;
    auto at = std::find_if(events_.rbegin(), events_.rend(), [&](const Event &ev) { return ev.id == r.id; });
    if (at == events_.rend()) {
      events_.emplace_back().id = r.id;
      at = events_.rbegin();
    }
    Event &e = *at;  // (the tokens this loop made for it still go out)
    e.finish = Finish::error;
    e.error = r.wire_timeouts >= kWireTimeoutsMax ? "the waits between the cards expired " + std::to_string(r.wire_timeouts) + " times while this request ran"
                                                  : "a wait between the cards expired, and this server keeps no tokens to compute the answer again from";
    done.push_back({i, Finish::error});
    ++failed;
  }
  std::fprintf(stderr, "engine: %d request(s) computed again after an expired wait between the cards, %d ended with an error\n", again, failed);
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.wire_recomputed += static_cast<uint64_t>(again);
}

void BatchEngine::recover_late(std::vector<std::pair<size_t, Finish>> &done) {
  for (const auto &x : std::exchange(wire_late_, {})) wire_recover(x, done);
}

bool BatchEngine::lost_late(const Req &r) const {
  return std::ranges::any_of(wire_late_, [&](const auto &x) { return std::ranges::find(x.slots(), r.slot) != x.slots().end(); });
}

void BatchEngine::kv_stats() {
  const int64_t pool = m_.kv_pool_tokens();
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.kv_pool_tokens = pool;
  stats_.kv_used_tokens = pool > 0 ? pool - m_.kv_free_tokens() : 0;
  // The pages parked prefix-cache sequences hold (their slot has no request): a request that needs pages takes them first
  // (free_cached), so they are free the way vLLM's cached-free blocks are. A page a parked slot shares with a running one
  // is counted in both; the sum stays within the pages in use.
  int64_t parked = 0;
  if (pool > 0 && pc_on_)
    for (int s = 0, n = std::min(m_.slots(), m_.max_rows()); s < n; ++s)
      if (is_free(s)) parked += m_.kv_held_tokens(s);
  stats_.kv_cached_free_tokens = std::min(parked, stats_.kv_used_tokens);
  stats_.kv_committed_bytes = m_.kv_committed_bytes();
  stats_.kv_host_tokens = m_.kv_host_tokens();
  stats_.kv_host_used_tokens = stats_.kv_host_tokens - m_.kv_host_free_tokens();
}

// Every member's first token of a finished call for several requests, read before anything reuses the head
// (the first member's first drafts, a decode step): the logits row of a sampled request, the device's pick, the
// logprobs of a greedy one.
void BatchEngine::pf_group_read() {
  for (auto &mb : pf_pend_.group) {
    if (mb.read) continue;
    const auto it = std::find_if(active_.begin(), active_.end(), [&](const auto &q) { return q->id == mb.id; });
    if (it == active_.end()) throw std::logic_error("batch engine: a merged prefill call lost a request");
    Req &r = **it;
    m_.prefill_result(r.slot);
    if (r.host) m_.prefill_logits(mb.row);
    mb.tok = m_.prefill_pick();
    if (!r.host && r.params.logprobs >= 0) {
      m_.prefill_logprobs(mb.tok, r.params.logprobs, mb.lp);
      mb.has_lp = true;
    }
    mb.read = true;
  }
}

// A request leaves (cancelled, preempted) while the call it shares is in parts: the call runs to its end now (an abort
// would break every member's slot), the others' first tokens are read and they complete in the loop's prefill stage.
// True when id was a member.
bool BatchEngine::pf_group_leave(uint64_t id) {
  if (!pf_pend_.active || pf_pend_.group.empty()) return false;
  const auto it = std::find_if(pf_pend_.group.begin(), pf_pend_.group.end(), [&](const auto &mb) { return mb.id == id; });
  if (it == pf_pend_.group.end()) return false;
  if (!pf_pend_.finished) {
    const auto ta = clock::now();
    try {
      while (!m_.prefill_advance(std::max(1, m_.prefill_layers()))) {
      }
    } catch (const util::WireTimeoutError &x) {  // the call is over; the members that stay are seen to in the loop
      wire_late_.push_back(x);
      pf_pend_ = PfPending{};
      return true;
    }
    pf_pend_.ms += std::chrono::duration<double, std::milli>(clock::now() - ta).count();
    ++pf_pend_.parts;
    pf_pend_.finished = true;
  }
  pf_pend_.group.erase(it);
  pf_group_read();
  if (pf_pend_.group.empty()) pf_pend_.active = false;
  return true;
}

bool BatchEngine::inputs_wait(Req &r, double budget_ms) {
  if (r.inputs_ready) return false;
  const int rest = static_cast<int>(r.prompt.size() - r.prefilled);
  if (tower_ && m_.prefill_inputs_need_tower(r.prompt.data() + r.prefilled, rest) && !tower_->ensure()) {
    // The tower is not on the cards and could not be brought there yet. Admission brings it up before a prompt takes a slot and the idle
    // release leaves it while an admitted prompt needs it (Port::busy), so this is not reached in a run; if it is, the prompt waits (the
    // next try after TowerPlacement::kRetryS), the other streams decode meanwhile.
    if (budget_ms <= 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));  // nothing decodes: not a spin
    return true;
  }
  if (!m_.prefill_inputs_begin(r.slot, r.prompt.data() + r.prefilled, rest)) {
    r.inputs_ready = true;
    return false;
  }
  in_pend_ = InputsPending{.id = r.id};
  inputs_part(budget_ms);
  return budget_ms > 0;
}

void BatchEngine::inputs_part(double budget_ms) {
  if (tower_) tower_->note_use();
  const auto t0 = clock::now();
  bool done = m_.prefill_inputs_advance(budget_ms);
  while (!done && budget_ms <= 0) done = m_.prefill_inputs_advance(budget_ms);
  const double ms = dsec(clock::now() - t0).count() * 1e3;
  in_pend_->ms += ms;
  ++in_pend_->parts;
  const bool part_log = util::dbg::take(util::dbg::pf_log);  // each part of a prompt's input work
  if (part_log)
    std::fprintf(stderr, "pf-inputs at %.1f took %.1f ms%s\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), ms,
                 done ? std::format(" (last; {} parts, {:.1f} ms)", in_pend_->parts, in_pend_->ms).c_str() : "");
  if (!done) return;
  for (auto &a : active_)
    if (a->id == in_pend_->id) a->inputs_ready = true;
  in_pend_.reset();
}

void BatchEngine::inputs_drop(uint64_t id) {
  if (!in_pend_ || in_pend_->id != id) return;
  m_.prefill_inputs_abort();
  in_pend_.reset();
}

void BatchEngine::preempt_now(size_t i) {
  Req &r = *active_[i];
  inputs_drop(r.id);
  if (pf_group_leave(r.id)) {
  } else if (pf_pend_.active && pf_pend_.id == r.id) {  // its split prefill call ends here
    m_.prefill_abort();
    pf_pend_.active = false;
  }
  if (spill_on_) {  // the tokens its next turn will ask for: its prompt and every token it emitted so far
    std::vector<int32_t> hist;
    hist.reserve(static_cast<size_t>(r.prompt_len) + r.out.size());
    hist.insert(hist.end(), r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(r.prompt_len));
    hist.insert(hist.end(), r.out.begin(), r.out.end());
    pc_tier2_write(r.slot, hist, true, /*release_after=*/true);  // its KV pages and its newest snapshot go to the tier before the pages go back (store_policy evict)
    note_eviction(hist);
  }
  m_.kv_release(r.slot);
  if (pc_on_) pc_free_snaps(r.slot);  // its pages are gone, and every snapshot over them
  r.preempt = true;
}

bool BatchEngine::in_prefill_call(const Req &r) const {
  return pf_pend_.active && (pf_pend_.id == r.id || std::ranges::any_of(pf_pend_.group, [&](const auto &mb) { return mb.id == r.id; }));
}

bool BatchEngine::host_could_hold(const Req &r) const {
  if (!pc_on_ || m_.kv_host_tokens() <= 0) return false;
  int64_t room = m_.kv_host_free_tokens();
  for (int s : free_slots_) room += m_.kv_host_held_tokens(s);
  return room >= static_cast<int64_t>(r.prompt.size()) + m_.kv_page_tokens();
}

bool BatchEngine::pause_to_host(size_t i) {
  Req &r = *active_[i];
  if (!pc_on_ || in_prefill_call(r) || lost_late(r) || r.pos <= 0) return false;
  pc_[static_cast<size_t>(r.slot)].tick = ++pc_tick_;  // in use now: every parked sequence yields its host pages to it
  if (!pc_host_room(r.slot, r.pos, -1, -1) || !m_.kv_move_out(r.slot, r.pos)) return false;
  inputs_drop(r.id);
  r.preempt = r.paused = true;
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.kv_host_moves_out++;
  stats_.preemptions_paused++;
  return true;
}

bool BatchEngine::unpause(Req &r) {
  const int64_t page = std::max(1, m_.kv_page_tokens());
  auto whole_pages = [&](int64_t tokens) { return (tokens + page - 1) / page * page; };
  const int64_t held = std::max(r.pos, static_cast<int64_t>(r.prompt.size()));  // (paused inside its prompt: all of it)
  const int64_t need = std::min(m_.capacity(), held + std::max<int64_t>(kv_step_ahead(), m_.max_rows()));
  int64_t room = m_.kv_free_tokens();
  for (int s : free_slots_) room += m_.kv_held_tokens(s);  // parked sequences yield theirs
  auto runway = [&](const Req &q) { return whole_pages(std::clamp<int64_t>(q.params.max_tokens - q.generated, 0, kUnpauseRunwayTokens)); };
  int64_t spare = active_.empty() ? 0 : runway(r);  // alone it needs none: nothing else would ever free more
  for (const auto &q : active_) spare += runway(*q);
  if (room < whole_pages(need) + spare) return false;
  lend_pressure(r.slot, need, -1, -1);
  while (!m_.kv_reserve(r.slot, need))
    if (!pc_evict_lru(-1, -1)) return false;
  {
    const PhaseScope restoring(*this, LoopClock::Phase::restore);
    m_.kv_move_in(r.slot, r.pos);
  }
  r.paused = false;
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.kv_host_moves_in++;
  return true;
}

// The step's rows (1 + drafts) and the drafter passes after it (up to the next drafts), the wide step's too.
int64_t BatchEngine::kv_step_ahead() const { return m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth())); }

std::vector<size_t> BatchEngine::kv_ensure(const std::vector<size_t> &cand0, std::vector<std::pair<size_t, Finish>> &done) {
  std::vector<size_t> cand = cand0;
  auto in_done = [&](size_t i) { return std::any_of(done.begin(), done.end(), [&](const auto &d) { return d.first == i; }); };
  if (tiers_ > 1) {  // a step past its YaRN tier's positions: it resumes (re-prefills) in the tier that holds it
    const int64_t ahead = kv_step_ahead();
    bool any = false;
    for (size_t i : cand) {
      Req &r = *active_[i];
      if (r.preempt || in_done(i) || r.tier + 1 >= tiers_ || r.pos + ahead <= m_.rope_tier_limit(r.tier)) continue;
      preempt_now(i);
      any = true;
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.yarn_retiers++;
    }
    if (any) {
      std::vector<size_t> keep;
      for (size_t i : cand)
        if (!active_[i]->preempt) keep.push_back(i);
      cand.swap(keep);
    }
  }
  if (!kv_shared_) return cand;
  // requests that ended in this loop's prefill: their pages are free now (the prefix cache: they keep them until
  // retire parks them, unless a reservation below needs them)
  if (!pc_on_)
    for (const auto &d : done)
      if (active_[d.first]->slot >= 0) m_.kv_release(active_[d.first]->slot);
  // pages for a step come from parked sequences first, then from the requests that just ended
  auto free_cached = [&]() -> bool {
    if (!pc_on_) return false;
    if (pc_evict_lru(-1, -1)) return true;
    for (const auto &d : done) {
      Req &q = *active_[d.first];
      if (q.slot >= 0 && !q.pc_dropped && m_.kv_held_tokens(q.slot) > 0) {
        m_.kv_release(q.slot);
        pc_free_snaps(q.slot);
        q.pc_dropped = true;
        return true;
      }
    }
    return false;
  };
  const int64_t ahead = kv_step_ahead();
  std::vector<size_t> order = cand;  // oldest admitted first: the youngest are the ones preempted
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return active_[a]->t_admit < active_[b]->t_admit; });
  std::vector<size_t> sits_out;  // short of pages until the youngest request's prefill call ends
  for (size_t i : order) {
    Req &r = *active_[i];
    if (r.preempt) continue;
    const int64_t need = std::min<int64_t>(m_.capacity(), r.pos + ahead);
    lend_pressure(r.slot, need, -1, -1);
    while (!m_.kv_reserve(r.slot, need)) {
      // pages that saves in flight hold are on their way back (the copy hands them over block by block): wait for those, not for another
      // parked sequence to be evicted for pages the pool is about to have. The model counts the time (KvOffloadIo::save_wait_s).
      {
        const auto t_sw = clock::now();
        if (m_.kv_save_wait()) {
          ++r.fx.save_waits;
          r.fx.save_wait_s += dsec(clock::now() - t_sw).count();
          continue;
        }
      }
      if (free_cached()) continue;  // 
      // the youngest request still holding pages, this one included (an older request never yields to a younger)
      size_t victim = active_.size();
      int holders = 0;
      for (size_t k = 0; k < active_.size(); ++k) {
        const Req &v = *active_[k];
        if (v.preempt || in_done(k)) continue;
        ++holders;
        if (victim == active_.size() || v.t_admit > active_[victim]->t_admit) victim = k;
      }
      if (holders <= 1) {  // alone and still short: a pool smaller than this request's need (the model forbids it)
        Event e;
        e.id = r.id;
        e.finish = Finish::length;
        events_.push_back(std::move(e));
        done.push_back({i, Finish::length});
        break;
      }
      if (in_prefill_call(*active_[victim]) && host_could_hold(*active_[victim])) {
        sits_out.push_back(i);
        break;
      }
      if (!pause_to_host(victim)) preempt_now(victim);
      if (victim == i) break;
    }
  }
  std::vector<size_t> dec;
  for (size_t i : cand)
    if (!active_[i]->preempt && !in_done(i) && std::ranges::find(sits_out, i) == sits_out.end()) dec.push_back(i);
  return dec;
}

// ----: the prefix cache ----
//
// Every slot's cache entry (pc_[slot]) describes what a new request may continue from it:
//   - while a request runs on the slot: its snapshots (taken after its prefill calls, positions <= what it prefilled);
//     the tokens behind them are the request's own (prompt, then output);
//   - once it finished (parked): hist = the tokens behind the slot's state plus the one after them (the drafter's KV row
//     before a position was written from the token at that position), live = the position its live state stands at,
//     and the snapshots. The slot keeps its KV pages until it is evicted (a request needs them) or taken.
// A state at position R serves a prompt T when T[0, R) == hist[0, R), R < |T| (one token is left to prefill: its row
// gives the first output) and, for a model with a drafter (prefix_strict), T[R] == hist[R] too.

namespace {
// the length of the common prefix of a and the concatenation b1 ++ b2
int64_t lcp2(const std::vector<int32_t> &a, const int32_t *b1, size_t n1, const std::vector<int32_t> &b2) {
  const size_t n = std::min(a.size(), n1 + b2.size());
  size_t i = 0;
  for (; i < n; ++i)
    if (a[i] != (i < n1 ? b1[i] : b2[i - n1])) break;
  return static_cast<int64_t>(i);
}
}  // namespace

const BatchEngine::Req *BatchEngine::busy(int slot) const {
  for (const auto &r : active_)
    if (r->slot == slot) return r.get();
  for (const auto &r : resume_)
    if (r->paused && r->slot == slot) return r.get();
  return nullptr;
}

bool BatchEngine::is_free(int slot) const { return std::find(free_slots_.begin(), free_slots_.end(), slot) != free_slots_.end(); }

// Where a request's prefill call is cut so a snapshot exists for the conversation's next turn: its prefix_mark rounded
// down to snap_align, and at least snap_align rows before the prompt's end (on the dense 27B the rows of a call under 64
// rows differ in the last bits from the same rows inside a longer call; 64+ rows at multiples of 64 are bit-identical),
// so both sides of the cut keep a cold prefill's numerics. -1: no cut.
int64_t BatchEngine::pc_cut(const Req &r) const {
  if (!pc_on_ || r.params.prefix_mark < 0 || r.params.prefix_mark < cfg_.prefix_mark_min) return -1;
  const int64_t al = std::max(1, m_.snap_align()), TN = static_cast<int64_t>(r.prompt.size());
  const int64_t mk = std::min<int64_t>(r.params.prefix_mark, TN - 1);
  if (m_.prefill_min_rows() > 0) {  // the mark's aligned position with a whole call's rows after it
    const int64_t c = std::min(mk, TN - pc_tail_rows());
    return c >= al ? c / al * al : -1;
  }
  const int64_t a = std::min<int64_t>(r.params.prefix_mark / al * al, (TN - al) / al * al);
  // prefix_mark_last: the mark's aligned position when it is the cold run's last call start (a call ends there anyway)
  if (cfg_.prefix_mark_last) {
    const int64_t ch = std::max(1, m_.prefill_chunk()), a2 = mk / al * al;
    if (a2 > a && a2 > 0 && a2 == (TN - 1) / ch * ch) return a2;
  }
  return a > 0 && TN - al >= 0 ? a : -1;
}

// Where a request's prefill call is cut so a snapshot exists at the end of its fixed head (prefix_mark_head): its
// prefix_head rounded down to snap_align, at least prefix_min_tokens in, at least snap_align rows before the prompt's end,
// and before the reply cut (pc_cut; at or past it that one serves). Always a call end, never a capture inside a call:
// a call captures one position, and the reply cut keeps it. -1: no cut.
int64_t BatchEngine::pc_head(const Req &r) const {
  if (!pc_on_ || !cfg_.prefix_mark_head || r.params.prefix_head < 0) return -1;
  const int64_t al = std::max(1, m_.snap_align()), TN = static_cast<int64_t>(r.prompt.size());
  const int64_t h = r.params.prefix_head / al * al;
  if (h <= 0 || h < cfg_.prefix_min_tokens || h > TN - pc_tail_rows()) return -1;
  if (const int64_t a = pc_cut(r); a >= 0 && h >= a) return -1;
  return h;
}

// The rows of r's next prefill call when nothing decodes. Up to prefill_chunk rows, ending at the request's cut (pc_cut)
// and never leaving fewer than snap_align rows to a later call, except the one a cold prefill has too: from position 0
// that is the schedule (calls at multiples of the chunk, the last one possibly short); from a cached prefix R (a
// multiple of snap_align) every boundary is a multiple of snap_align and every call has snap_align+ rows or is the cold
// run's own short last call, so the rows keep a cold prefill's numerics.
bool BatchEngine::pc_inside(const Req &r) const {
  return cfg_.prefix_inside && m_.snap_inside() && !(r.params.prompt_logprobs >= 0 && !r.resumed);
}

int64_t BatchEngine::pc_tail_rows() const {
  const int least = m_.prefill_min_rows();
  return least > 0 ? least : std::max(1, m_.snap_align());
}

int BatchEngine::pf_call_rows(const Req &r) const {
  const int64_t p = static_cast<int64_t>(r.prefilled), TN = static_cast<int64_t>(r.prompt.size());
  const int64_t ch = std::max(1, m_.prefill_chunk()), al = std::max(1, m_.snap_align());
  if (const int64_t least = m_.prefill_min_rows(); least > 0) {
    int64_t n = std::min(ch, TN - p);
    if (const int64_t rest = TN - p - n; rest > 0 && rest < least) n = (TN - p - least) / least * least;
    // (every cut leaves `least` rows after it; one closer than that to the call's start ends no call)
    if (!pc_inside(r))
      for (const int64_t a : {pc_cut(r), r.share_cut})
        if (a - p >= least) n = std::min(n, a - p);
    if (const int64_t h = pc_head(r); h - p >= least) n = std::min(n, h - p);
    return static_cast<int>(std::max<int64_t>(n, 1));
  }
  int64_t t = TN;  // the next boundary every run has
  // a cut the model snapshots inside a call ends no call
  if (const int64_t a = pc_cut(r); a > p && !pc_inside(r)) t = std::min(t, a);
  if (const int64_t h = r.share_cut; h > p && !pc_inside(r)) t = std::min(t, h);  // a waiting request continues from there (pc_leader)
  if (const int64_t hc = pc_head(r); hc > p) t = std::min(t, hc);  // the shared head's snapshot ends a call
  if (const int64_t c_last = (TN - 1) / ch * ch; TN - c_last < al && c_last > p) t = std::min(t, c_last);
  int64_t n = std::min(ch, t - p);
  if (const int64_t rest = t - p - n; rest > 0 && rest < al) n = (t - p - al) / al * al;
  return static_cast<int>(std::max<int64_t>(n, 1));
}

int64_t BatchEngine::pc_tip(int slot) const {
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  int64_t t = c.live;
  if (!c.snaps.empty()) t = std::max(t, c.snaps.back().pos);
  return t;
}

void BatchEngine::pc_stats() {
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.prefix_snapshots = static_cast<uint32_t>(pc_count_);
  if (snap_host_bytes_) stats_.prefix_host_bytes = static_cast<uint64_t>(pc_count_) * *snap_host_bytes_;
}

void BatchEngine::pc_free_snaps(int slot) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  for (const Snap &s : c.snaps) m_.snap_free(s.id);
  pc_count_ -= static_cast<int>(c.snaps.size());
  c.snaps.clear();
}

void BatchEngine::pc_drop(int slot, int64_t above) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  while (!c.snaps.empty() && c.snaps.back().pos > above) {
    m_.snap_free(c.snaps.back().id);
    c.snaps.pop_back();
    --pc_count_;
  }
}

void BatchEngine::pc_evict(int slot) {
  SlotCache &c0 = pc_[static_cast<size_t>(slot)];
  // a parked sequence with something to continue from is a real eviction; a slot that kept nothing (pc_park's "nothing to continue from") is not
  const bool real = spill_on_ && !c0.hist.empty() && (c0.live >= 0 || !c0.snaps.empty());
  pc_tier2_write(slot, c0.hist, true, /*release_after=*/true);  // store_policy evict: what the RAM tier gives up goes to the tier first
  if (real) note_eviction(c0.hist);
  pc_free_snaps(slot);
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  c.hist.clear();
  c.hist.shrink_to_fit();
  c.live = -1;
  c.pend = -1;
  c.chain = 0;
  c.ahead_rec = 0;
  c.ahead_pos = 0;
  c.head = -1;
  c.turn = -1;
  c.served = false;
  if (kv_shared_) m_.kv_release(slot);
}

// ---- KV offloading to the file-system tier (BatchConfig::kv_spill_dir, model/kv_spill.hpp) -------------------------
//
// The prefix cache's RAM tier throws state away in three places: a parked sequence's KV pages are needed for another
// request's step (kv_ensure -> pc_evict_lru -> pc_evict), a parked slot is taken by a new request (place -> pc_evict),
// and a running request is preempted (preempt_now). After that, the next turn of the same conversation prefills its
// whole prompt again from token 0. With the tier on, what is about to go is written to the directory first: the newest
// snapshot's bytes (the state outside the KV pages: the GDN states and conv windows, the QSA rings, the PLE context)
// and the slot's KV page image below that position. The engine keeps the tokens behind the state in spill_idx_, so the
// next request whose prompt starts with them continues from that position instead of from 0.
//
// Only a snapshot's worth of state can go: what a sequence holds mid-decode outside a snapshot is not something the
// model can write, and the KV pages alone would resume nothing. A slot with no snapshot is dropped exactly as before.
//
// Nothing here runs unless spill_on_: a directory in the config and the model's store open.

KvOffloadIo BatchEngine::tier2_publish_io(const KvOffloadIo &before, bool store) {
  const KvOffloadIo now = m_.spill_io();
  std::lock_guard<std::mutex> lk(stats_mu_);
  const uint64_t moved = store ? now.store_bytes - before.store_bytes : now.load_bytes - before.load_bytes;
  if (moved > 0) (store ? stats_.kv_offload_store_size : stats_.kv_offload_load_size).observe(static_cast<double>(moved));
  stats_.kv_offload_io = now;
  stats_.spill_bytes = m_.spill_disk_bytes();
  stats_.spill_evictions = m_.spill_evictions();  // what the store's cap removed (engine.hpp: Stats)
  if (cfg_.kv_cpu_tier) {
    stats_.kv_cpu = m_.cpu_tier_stats();
    stats_.cpu_bytes = m_.spill_ram_bytes();
  }
  return now;
}

// The pool gives records up on its own (a save that needs room evicts the oldest): the index entries whose bytes are gone
// leave with them, and a record whose other half went is dropped with them. Without it a pool that cycles would grow the
// index with token histories of sequences nothing can reload.
void BatchEngine::tier2_prune_gone() {
  spill_idx_.prune([&](const model::KvSpillIndex::Entry &e) {
    if (m_.spill_has(e.snap_key) && (e.kv_key == 0 || m_.spill_has(e.kv_key))) return true;
    m_.spill_drop(e.kv_key, e.snap_key);
    return false;
  });
}

// A sequence's GPU state was dropped (an eviction, a preemption, a snapshot given up): whether the tier holds its state, for the stats.
void BatchEngine::note_eviction(const std::vector<int32_t> &hist) {
  if (!spill_on_ || hist.empty()) return;
  const bool held = spill_idx_.holds_any(hist);
  std::lock_guard<std::mutex> lk(stats_mu_);
  (held ? stats_.evictions_with_copy : stats_.evictions_without_copy)++;
}

// The write-ahead copy (store_policy ahead): pc_park calls it for a sequence that stays parked with its snapshot, once it has served
// store_after_requests requests that each continued the one before. A parked sequence that served fewer (a one-shot prompt) is counted and
// left alone. The copy is the eviction's, made earlier and off the engine thread: the pages stay, the record joins the index at once and is
// ready when the model's worker commits it; eviction then only drops the pages (pc_tier2_write finds the record held).
void BatchEngine::pc_store_ahead(int slot) {
  if (!spill_on_ || store_mode_.load(std::memory_order_relaxed) != kStoreAhead) return;
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (c.snaps.empty() || c.hist.empty() || m_.kv_host_held_tokens(slot) > 0) return;  // (moved to host memory: its pool pages are others' now)
  const int64_t pos = c.snaps.back().pos;
  if (pos < std::max<int64_t>(cfg_.kv_spill_min_tokens, cfg_.prefix_min_tokens) || pos >= static_cast<int64_t>(c.hist.size())) return;
  if (spill_idx_.holds(c.hist, pos)) return;
  if (c.ahead_rec != 0)  // the copy this sequence already has stands at the same position: its tokens up to there are the same, nothing to add
    if (const model::KvSpillIndex::Entry *e = spill_idx_.get(spill_idx_.find(c.ahead_rec)); e && e->pos == pos) return;
  if (c.chain < store_after_.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.store_skipped_one_shot++;
    return;
  }
  pc_tier2_write(slot, c.hist, true, /*release_after=*/false, Tier2Why::ahead);
}

void BatchEngine::pc_tier2_write(int slot, const std::vector<int32_t> &hist, bool save_idx, bool release_after, Tier2Why why) {
  if (!spill_on_ || hist.empty() || m_.kv_host_held_tokens(slot) > 0) return;  // (moved to host memory: its pool pages are others' now)
  // fast and ahead: an eviction or a preemption copies nothing and waits for nothing; a sequence whose state is in the tier already reloads from it
  if (why == Tier2Why::evict && store_mode_.load(std::memory_order_relaxed) != kStoreEvict) return;
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (c.snaps.empty()) return;  // the newest snapshot is the resume point; without one there is nothing to write
  const int64_t pos = c.snaps.back().pos;
  if (pos < std::max<int64_t>(cfg_.kv_spill_min_tokens, cfg_.prefix_min_tokens)) return;
  if (pos >= static_cast<int64_t>(hist.size())) return;  // the tokens behind it are not the whole state's history
  if (spill_idx_.holds(hist, pos)) return;               // the same state is already in the tier
  // what this costs the scheduler (every running request waits for it: a soak test's 30-35 s pauses were
  // three of these, 258K tokens each). One stderr line when it held the loop over 1 s, every save with XEN_SPILL_LOG.
  const auto t_spill = clock::now();
  const KvOffloadIo io0 = m_.spill_io();
  const uint64_t snap_key = m_.snap_spill(slot, c.snaps.back().id);
  if (snap_key == 0) {  // nothing written (the store is closed, or the record did not commit): the cold path, as without the tier
    tier2_publish_io(io0, true);
    return;
  }
  // paired with its snapshot record. A slot whose pages go back right after (release_after) is copied off this thread: the key is
  // returned with the record still being written (spill_has true, spill_ready false until it commits), the pages come back to the
  // pool as the copy covers them, and the index entry below is published now, so a request that wants it waits for it alone
  // a write-ahead copy keeps the slot's pages: the model copies them off this thread and none come back to the pool (keep)
  const bool ahead = why == Tier2Why::ahead;
  const uint64_t kv_key = !kv_shared_ ? 0 : ahead ? m_.kv_spill_async(slot, pos, snap_key, /*keep=*/true)
                                         : release_after ? m_.kv_spill_async(slot, pos, snap_key) : m_.kv_spill_for(slot, pos, snap_key);
  if (kv_key != 0 && (release_after || ahead)) save_busy_ = true;
  if (kv_shared_ && kv_key == 0) {  // the page image did not commit: the pages are about to be released, so an entry would resume nothing
    m_.spill_drop(0, snap_key);
    tier2_publish_io(io0, true);
    return;
  }
  model::KvSpillIndex::Entry e;
  e.hist = hist;
  e.pos = pos;
  e.tier = c.tier;
  e.snap_key = snap_key;
  e.kv_key = kv_key;
  e.kv_tokens = kv_key != 0 ? pos : 0;
  e.chain = c.chain;
  e.turn = c.turn;
  const uint64_t rec = spill_idx_.add(std::move(e));
  if (ahead) {  // this sequence's copy is the newest one: the one it made before is a shorter state of the same sequence
    if (const int old = spill_idx_.find(c.ahead_rec); old >= 0 && c.ahead_rec != rec) {
      const model::KvSpillIndex::Entry *oe = spill_idx_.get(old);
      m_.spill_drop(oe->kv_key, oe->snap_key);
      spill_idx_.erase(old);
    }
    c.ahead_rec = rec;
    c.ahead_pos = pos;
  }
  for (const auto &[kv, sn] : spill_idx_.take_trimmed()) m_.spill_drop(kv, sn);  // the record bound's victims leave the store too
  if (cfg_.kv_cpu_tier) tier2_prune_gone();
  // written by the flusher thread, not here: the scheduler only copies the index (b-line 4d9607b2: the fsync on this
  // thread held every user 1-9 s on a busy disk)
  if (save_idx && idx_flush_.started()) idx_flush_.save(spill_idx_.serialize_index(m_.spill_model_tag()));
  {
    // the time the scheduler spent on this save: with the image copied by the model's worker, the planning and the snapshot; the
    // copy's own wall time is the model's line ("off the engine thread") and KvOffloadIo::save_wall_s
    const double ms = dsec(clock::now() - t_spill).count() * 1e3;
    const bool sp_log = util::dbg::take(util::dbg::spill_log);
    if (sp_log || ms > 1000.0)
      std::fprintf(stderr, "engine: KV offload save of slot %d (%lld tokens) held the scheduler %.0f ms (%zu requests running)\n", slot,
                   static_cast<long long>(pos), ms, active_.size());
  }
  tier2_publish_io(io0, true);
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.spill_saves++;
  (ahead ? stats_.store_copies_ahead : stats_.store_copies_evict)++;
}

bool BatchEngine::pc_tier2_in(const PcCand &c, int dst, const std::vector<int32_t> &T, int tier, int64_t &start) {
  start = 0;
  // The record by its id, not by the place pc_find saw it at: place() evicted parked sequences for this request since then
  // (pc_evict -> pc_tier2_write), and once the index holds kv_spill_records records every write drops the least recently
  // used one, which moves every record behind it down by one. The place then named the NEXT record: another conversation's
  // state came onto the slot, and when that record's position was past the end of T the request's prefill read past its
  // prompt every loop (r.prompt.data() + r.prefilled) until the slot reached its KV capacity or the read left mapped memory.
  int entry = spill_idx_.find(c.rec);
  if (entry != c.snap) {
    const model::KvSpillIndex::Entry *o = spill_idx_.get(c.snap);  // what the place alone names now
    const char *was = !o ? "no record"
                      : model::KvSpillIndex::continues(*o, T, tier, cfg_.prefix_min_tokens) ? "a record that also continues this prompt"
                      : o->pos >= static_cast<int64_t>(T.size())                              ? "another sequence's record that ends past this prompt"
                                                                                               : "another sequence's record";
    std::fprintf(stderr, "engine: KV offload record %llu (%lld tokens) for a %zu-token prompt moved in the index from place %d to %d before its reload "
                         "(the place alone now names %s)\n",
                 static_cast<unsigned long long>(c.rec), static_cast<long long>(c.R), T.size(), c.snap, entry, was);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.spill_index_moved++;
  }
  if (entry < 0) entry = spill_idx_.match(T, tier, cfg_.prefix_min_tokens);  // it left the index: another record may still continue T
  model::KvSpillIndex::Entry *e = spill_idx_.get(entry);
  if (!e) return false;
  // what the request relies on from here: a state at a position inside T (one token left) over T's own first tokens
  if (!model::KvSpillIndex::continues(*e, T, tier, cfg_.prefix_min_tokens)) {
    std::fprintf(stderr, "engine: KV offload record %llu at position %lld does not continue a %zu-token prompt: not reloaded (a cold prefill)\n",
                 static_cast<unsigned long long>(e->id), static_cast<long long>(e->pos), T.size());
    return false;
  }
  const int64_t r = e->pos;
  const uint64_t kv_key = e->kv_key, snap_key = e->snap_key;
  const int64_t kv_tokens = e->kv_tokens;
  const auto t_in = clock::now();  // the scheduler's time in the reload (a line over 1 s, as for a save)
  const KvOffloadIo io0 = m_.spill_io();
  // the snapshot first. Without it the KV image resumes nothing, and an earlier version read the whole image (GiBs from the
  // tier, a CRC, four cards' copies, all on the scheduler) before it found the snapshot record gone.
  if (kv_key != 0 && snap_key != 0 && !m_.spill_has(snap_key)) {
    spill_idx_.erase(entry);
    m_.spill_drop(kv_key, snap_key);
    return false;
  }
  if (kv_key != 0 && !m_.kv_restore(dst, kv_key, kv_tokens)) {
    spill_idx_.erase(entry);          // the bytes are gone (the cap took the record): cold prefill
    m_.spill_drop(kv_key, snap_key);  // the dead record's files no longer leak against the cap
    tier2_publish_io(io0, false);
    return false;
  }
  if (!m_.snap_restore_disk(dst, snap_key)) {
    spill_idx_.erase(entry);
    m_.spill_drop(kv_key, snap_key);
    tier2_publish_io(io0, false);
    return false;
  }
  m_.spill_drop(kv_key, snap_key);  // the bytes live on the slot now: the room they took comes back to the cap
  start = r;  // the restored state stands at position r, the prompt continues from there
  // The RAM tier keeps its own resume point: the state that stands on the slot is snapshotted, so a second eviction of
  // this sequence is written again instead of finding nothing to write.
  const int nid = m_.snap_save(dst);
  if (nid >= 0) {
    pc_[static_cast<size_t>(dst)].snaps.push_back({r, nid, true});
    ++pc_count_;
  }
  spill_idx_.erase(entry);  // its bytes live on the slot now; a later eviction writes it again if it is worth it
  const KvOffloadIo io1 = tier2_publish_io(io0, false);
  // What the request waited for: the scheduler's time in the reload, by the tier the bytes came from (the file-system tier's read
  // counter moved during it: NVMe; else the copy was out of memory: the CPU tier, or a record the read-ahead had staged already).
  const double reload_s = dsec(clock::now() - t_in).count();
  if (io1.tier_read_bytes > io0.tier_read_bytes) {
    ++place_fx_.kv_reloads_nvme;
    place_fx_.kv_reload_nvme_bytes += io1.load_bytes - io0.load_bytes;
    place_fx_.kv_reload_nvme_s += reload_s;
  } else {
    ++place_fx_.kv_reloads_ram;
    place_fx_.kv_reload_ram_bytes += io1.load_bytes - io0.load_bytes;
    place_fx_.kv_reload_ram_s += reload_s;
  }
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.prefix_snapshots = static_cast<uint32_t>(pc_count_);
  stats_.spill_restores++;
  stats_.spill_hits++;
  stats_.external_prefix_hits += static_cast<uint64_t>(r);
  const bool sp_log = util::dbg::take(util::dbg::spill_log);
  const double ms = reload_s * 1e3;
  if (sp_log || ms > 1000.0)
    std::fprintf(stderr, "engine: KV offload: %lld prompt tokens from the file-system tier onto slot %d (the scheduler held %.0f ms)\n", static_cast<long long>(r), dst, ms);
  return true;
}

void BatchEngine::pc_clear() {
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    if (busy(s)) continue;
    pc_evict(s);
  }
  pc_stats();
}

void BatchEngine::pc_park(Req &r, Finish f) {
  SlotCache &c = pc_[static_cast<size_t>(r.slot)];
  c.tick = ++pc_tick_;
  c.parked = clock::now();
  if (r.pc_dropped || f == Finish::error) {  // its pages went to a decode step this loop (or its state is not trusted)
    pc_evict(r.slot);
    return;
  }
  c.hist.clear();
  c.pend = static_cast<int64_t>(r.prefilled == r.prompt.size() ? r.prompt_len : r.prefilled);
  c.head = pc_head(r);
  c.turn = r.params.prefix_mark > 0 ? std::min<int64_t>(r.params.prefix_mark, c.pend) : c.pend;
  c.served = r.prefilled == r.prompt.size();
  if (r.prefilled == r.prompt.size()) {  // the prompt, then every emitted token (the last one not fed yet)
    c.hist.assign(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(r.prompt_len));
    c.hist.insert(c.hist.end(), r.out.begin(), r.out.end());
  } else {  // inside its prompt: the tokens fed and the next one
    c.hist.assign(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(std::min(r.prompt.size(), r.prefilled + 1)));
  }
  // a live state whose rows past the prompt came from decode steps continues only with prefix_live: the cold run would
  // prefill those tokens (other numerics); one made of prefill rows only, at the alignment, always. Decode rows written
  // under activation steering continue nothing: a prompt is read unsteered, so no request's cold run gives those rows
  const bool exact = r.pos <= static_cast<int64_t>(r.prompt.size()) && r.pos % std::max(1, m_.snap_align()) == 0;
  // a steered reply's live state is not continued (its rows were written under steering): its snapshots stay
  const bool decode_rows_continue = cfg_.prefix_live && !r.params.steer.on;
  c.live = !r.aborted && r.pos >= cfg_.prefix_min_tokens && (exact || decode_rows_continue) && m_.snap_live(r.slot) ? r.pos : -1;
  // With live resumes the finished reply's state can survive a restart too, where the model can still save it: a marked
  // snapshot of it, queued for the disk.
  if (disk_ && c.live > 0 && static_cast<size_t>(c.live) <= c.hist.size() && (c.snaps.empty() || c.snaps.back().pos < c.live) && m_.snap_savable(r.slot)) {
    int id = m_.snap_save(r.slot);
    while (id < 0 && pc_free_one(r.slot, true)) id = m_.snap_save(r.slot);
    if (id >= 0) pc_add_snap(r.slot, {.pos = c.live, .id = id, .mark = true}, c.hist, r.tier);
  }
  if (c.live < 0 && c.snaps.empty()) {
    pc_evict(r.slot);  // nothing to continue from: the pages go back
    return;
  }
  pc_store_ahead(r.slot);  // store_policy ahead: a sequence that has served enough requests is copied to the tier now, while it is parked
}

// The snapshot of slot c the store gives up first: not the newest one and not the newest two marks; of the rest, the one
// whose removal leaves the smallest gap relative to its distance from the newest (so snapshots thin out geometrically
// away from where the sequence is: an edit near its end recomputes little, one near its start up to about its distance).
size_t BatchEngine::pc_victim(const SlotCache &c) const {
  const size_t k = pc_spare(c);
  return k < c.snaps.size() ? k : 0;  // every one kept: the oldest
}

// The same, or c.snaps.size() when every one is kept.
size_t BatchEngine::pc_spare(const SlotCache &c) const {
  const size_t n = c.snaps.size();
  if (n <= 1) return n;
  std::vector<bool> keep(n, false);
  keep[n - 1] = true;
  for (size_t i = n, marks = 0; i-- > 0 && marks < 2;)
    if (c.snaps[i].mark) keep[i] = true, ++marks;
  const double tip = static_cast<double>(c.snaps[n - 1].pos);
  size_t best = n;
  double cost = 1e300;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (keep[i]) continue;
    const double lo = i > 0 ? static_cast<double>(c.snaps[i - 1].pos) : 0.0, hi = static_cast<double>(c.snaps[i + 1].pos);
    const double v = (hi - lo) / (tip - lo + 1.0);
    if (v < cost) cost = v, best = i;
  }
  return best;
}

// A running slot: all of them. A parked one: those its last prompt's rows are behind (a drafter: a state at p continues
// only a prompt that matches token p too).
size_t BatchEngine::pc_next_snaps(int slot) const {
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  size_t n = c.snaps.size();
  if (busy(slot) || c.pend <= 0) return n;
  const bool strict = m_.prefix_strict();
  while (n > 0 && (strict ? c.snaps[n - 1].pos >= c.pend : c.snaps[n - 1].pos > c.pend)) --n;
  return n;
}

// The next request of a conversation repeats the last prompt up to its reply header, so a parked sequence whose turn T holds whole is the
// one T goes on from; the longest such turn, when several do. Where T's state comes from says nothing about it: the newest snapshot can
// lie any distance before the last prompt's end (short turns leave none), and a tie takes any slot with the same head. A prompt that was
// cancelled while it was read keeps the count for the request that repeats it, and adds nothing to it.
int BatchEngine::pc_follows(const std::vector<int32_t> &T) const {
  int64_t turn = 0;
  int chain = 1;
  for (size_t s = 0; s < pc_.size(); ++s) {
    const SlotCache &c = pc_[s];
    if (c.turn <= turn || c.turn > static_cast<int64_t>(std::min(T.size(), c.hist.size())) || busy(static_cast<int>(s))) continue;
    if (!std::equal(c.hist.begin(), c.hist.begin() + static_cast<std::ptrdiff_t>(c.turn), T.begin())) continue;
    turn = c.turn;
    chain = std::max(1, c.chain + (c.served ? 1 : 0));
  }
  return chain;
}

// The prompt shares no more than the parked sequence's head (the system turns), and the sequence has a later state its own
// next turn continues from, which the prompt would overwrite there.
bool BatchEngine::pc_other_chat(int slot, int64_t R) const {
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (R > c.head) return false;
  const size_t n = pc_next_snaps(slot);
  return std::max(c.live, n > 0 ? c.snaps[n - 1].pos : -1) > R;
}

// prefix_slot_reserve: another slot's newest snapshot (the furthest point its sequence continues from: on a parked slot
// with prefix_mark_last its prompt's last aligned call end, where the next turn resumes) is kept; one per slot, so a
// store of more than twice the slots always leaves the asking slot room. Its own snapshots are never reserved against it.
bool BatchEngine::pc_reserved(int slot, size_t k, int current) const {
  if (!cfg_.prefix_slot_reserve || slot == current) return false;
  const size_t n = pc_next_snaps(slot);
  return n > 0 && k == n - 1;
}

// With prefill_min_rows nearly every prompt leaves a mark in its own text, and pc_free_one's rule (the plain snapshots of
// the least recently used slot first) would trade the call-end snapshots that other prompts share for them. The slot that
// holds the most (the asking one with its new snapshot counted; ties: the least recently used) thins out by pc_victim
// instead, so every slot keeps its newest state, its last two marks and a spread below them.
bool BatchEngine::pc_free_balanced(int current) {
  int victim = -1;
  size_t most = 0;
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (c.snaps.empty() || pc_reserved(s, pc_victim(c), current)) continue;
    const size_t n = c.snaps.size() + (s == current ? 1 : 0);
    if (n > most || (n == most && c.tick < pc_[static_cast<size_t>(victim)].tick)) most = n, victim = s;
  }
  if (victim < 0) return false;
  SlotCache &c = pc_[static_cast<size_t>(victim)];
  const size_t k = pc_victim(c);
  m_.snap_free(c.snaps[k].id);
  c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
  --pc_count_;
  if (c.snaps.empty() && c.live < 0 && !busy(victim)) pc_evict(victim);
  return true;
}

bool BatchEngine::pc_free_one(int current, bool mark) {
  if (m_.prefill_min_rows() > 0) return pc_free_balanced(current);
  // a full store gives up a plain (unmarked) snapshot first: of the least recently used slot (the asking slot last), not
  // a slot's newest unless no other is left. A plain snapshot never displaces a marked one (the next turns' resume points)
  {
    int vs = -1;
    size_t vk = 0;
    int vlevel = 9;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      for (size_t k = 0; k < c.snaps.size(); ++k) {
        if (c.snaps[k].mark || pc_reserved(s, k, current)) continue;
        const int level = (k + 1 == c.snaps.size() ? 2 : 0) + (s == current ? 1 : 0);
        const bool better = vs < 0 || level < vlevel || (level == vlevel && c.tick < pc_[static_cast<size_t>(vs)].tick);
        if (better) vs = s, vk = k, vlevel = level;
      }
    }
    if (vs >= 0) {
      SlotCache &c = pc_[static_cast<size_t>(vs)];
      // the slot's last snapshot is its resume point; written to the tier before it goes (pc_evict below finds none left)
      if (vk + 1 == c.snaps.size() && c.live < 0 && !busy(vs)) {
        pc_tier2_write(vs, c.hist);
        if (spill_on_ && !c.hist.empty()) note_eviction(c.hist);  // its last snapshot goes: the sequence is gone from the GPU
      }
      m_.snap_free(c.snaps[vk].id);
      c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(vk));
      --pc_count_;
      if (c.snaps.empty() && c.live < 0 && !busy(vs)) pc_evict(vs);
      return true;
    }
  }
  if (!mark) {
    // every one held is a mark: a plain snapshot takes the place of one that thinning would drop next (pc_spare: none of a slot's newest two
    // marks, nor its newest), of the least recently used slot. Else a store full of old turns refuses every chunk's snapshot, and a prompt
    // that is cancelled while it is read starts over from its last turn. The next chunk's snapshot then takes this one's place (above), so a
    // full store keeps how far the prompt is, not every chunk of it.
    int vs = -1;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const size_t k = pc_spare(c);
      if (k >= c.snaps.size() || pc_reserved(s, k, current)) continue;
      if (vs < 0 || (s != current && (vs == current || c.tick < pc_[static_cast<size_t>(vs)].tick))) vs = s;
    }
    if (vs < 0) return false;
    SlotCache &c = pc_[static_cast<size_t>(vs)];
    const size_t k = pc_spare(c);
    m_.snap_free(c.snaps[k].id);
    c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
    --pc_count_;
    return true;
  }
  // the snapshot slot s gives up (pc_victim; with prefix_slot_reserve the oldest unreserved one when that is reserved);
  // n = none it may give
  auto pick = [&](int s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    size_t k = pc_victim(c);
    if (!pc_reserved(s, k, current)) return k;
    for (k = 0; k < c.snaps.size(); ++k)
      if (!pc_reserved(s, k, current)) return k;
    return c.snaps.size();
  };
  int victim = -1;
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (c.snaps.empty() || pick(s) >= c.snaps.size()) continue;
    // the least recently used slot; the slot asking only when no other holds a snapshot
    const bool better = victim < 0 || (s != current && (victim == current || c.tick < pc_[static_cast<size_t>(victim)].tick));
    if (better) victim = s;
  }
  if (victim < 0) return false;
  SlotCache &c = pc_[static_cast<size_t>(victim)];
  const size_t k = pick(victim);
  if (k + 1 == c.snaps.size() && c.live < 0 && !busy(victim)) {  // as above
    pc_tier2_write(victim, c.hist);
    if (spill_on_ && !c.hist.empty()) note_eviction(c.hist);
  }
  m_.snap_free(c.snaps[k].id);
  c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
  --pc_count_;
  if (c.snaps.empty() && c.live < 0 && !busy(victim)) pc_evict(victim);
  return true;
}

void BatchEngine::pc_snapshot(const Req &r, int64_t pos, bool mark, bool inside) {
  const int slot = r.slot;
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (!c.snaps.empty() && c.snaps.back().pos >= pos) pc_drop(slot, pos - 1);  // the same position again: the newer state
  auto save = [&] { return inside ? m_.snap_take() : m_.snap_save(slot); };
  int id = save();
  if (id == -2) return;  // nothing captured inside the call, or not a state to continue from
  while (id < 0) {
    if (!pc_free_one(slot, mark)) return;  // nothing it may displace
    id = save();
  }
  pc_add_snap(slot, {.pos = pos, .id = id, .mark = mark}, r.prompt, r.tier);
}

void BatchEngine::pc_add_snap(int slot, Snap snap, const std::vector<int32_t> &sequence, int tier) {
  constexpr size_t kSlotSnaps = 8;  // per slot: what pc_victim thins down to
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  snap.tag = ++snap_tag_;
  c.snaps.push_back(snap);
  ++pc_count_;
  if (disk_ && snap.mark) disk_queue(slot, snap, sequence, tier);
  while (c.snaps.size() > kSlotSnaps) {
    const size_t k = pc_victim(c);
    m_.snap_free(c.snaps[k].id);
    c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
    --pc_count_;
  }
}

// ---- the prefix cache's disk tier (BatchConfig::prefix_disk_dir) ----

bool BatchEngine::names_media(const std::vector<int32_t> &tokens, int64_t n) const {
  return std::any_of(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(n), [V = m_.vocab()](int32_t t) { return t >= V; });
}

void BatchEngine::disk_open() {
  const std::string key = m_.snap_disk_key();
  if (key.empty()) {
    std::fprintf(stderr, "engine: prefix disk cache off (model has no disk snapshots)\n");
    return;
  }
  const int64_t longest = m_.capacity();
  const uint64_t longest_bytes = PrefixDiskCache::file_bytes(key.size(), m_.snap_disk_bytes(0, longest), static_cast<uint64_t>(longest));
  const uint64_t cap = cfg_.prefix_disk_gib ? static_cast<uint64_t>(*cfg_.prefix_disk_gib * kBytesPerGib) : PrefixDiskCache::auto_cap_bytes(longest_bytes);
  disk_ = std::make_unique<PrefixDiskCache>();
  disk_->open(cfg_.prefix_disk_dir, cap, cfg_.prefix_disk_max_age_s, key);
  std::fprintf(stderr, "engine: prefix disk cache %s: %zu checkpoints, %.2f of %.2f GiB (a prompt of %lld tokens takes %.2f GiB), max age %lld s\n",
               disk_->dir().c_str(), disk_->entries().size(), gib_of(disk_->total_bytes()), gib_of(cap), static_cast<long long>(longest),
               gib_of(longest_bytes), static_cast<long long>(cfg_.prefix_disk_max_age_s));
}

void BatchEngine::disk_queue(int slot, const Snap &snap, const std::vector<int32_t> &sequence, int tier) {
  // A strict model's drafter state at pos depends on the token at pos, which the snapshot at a prompt's end has not seen.
  const bool strict = m_.prefix_strict();
  const int64_t known = snap.pos + (strict ? 1 : 0);
  if (snap.pos <= 0 || known > static_cast<int64_t>(sequence.size()) || names_media(sequence, known)) return;
  disk_jobs_.push_back({.slot = slot,
                        .snap = snap.id,
                        .pos = snap.pos,
                        .tag = snap.tag,
                        .tokens = {sequence.begin(), sequence.begin() + static_cast<std::ptrdiff_t>(snap.pos)},
                        .has_guard = strict,
                        .guard = strict ? sequence[static_cast<size_t>(snap.pos)] : 0,
                        .tier = tier});
  if (util::env_flag("XEN_PF_LOG")) std::fprintf(stderr, "engine: prefix disk cache: queued %lld tokens from slot %d\n", static_cast<long long>(snap.pos), slot);
}

bool BatchEngine::disk_idle_work() {
  if (!disk_) return false;
  if (disk_jobs_.empty()) {
    disk_->maintain();
    return false;
  }
  DiskJob job = std::move(disk_jobs_.front());
  disk_jobs_.pop_front();
  bool alive = false;
  for (const Snap &s : pc_[static_cast<size_t>(job.slot)].snaps)
    if (s.id == job.snap && s.pos == job.pos && s.tag == job.tag) alive = true;
  if (!alive) {
    if (util::env_flag("XEN_PF_LOG")) std::fprintf(stderr, "engine: prefix disk cache: skipped stale snapshot %lld\n", static_cast<long long>(job.pos));
    return true;
  }
  const size_t bytes = m_.snap_disk_bytes(job.slot, job.pos);
  if (bytes == 0) return true;
  if (!disk_->fits(bytes, job.tokens.size())) {
    std::fprintf(stderr, "engine: prefix disk cache: a prompt of %lld tokens is not kept: it takes %.2f GiB, the cap is %.2f GiB (XEN_PREFIX_CACHE_DISK_GIB)\n",
                 static_cast<long long>(job.pos), gib_of(PrefixDiskCache::file_bytes(disk_->key().size(), bytes, job.tokens.size())), gib_of(disk_->cap_bytes()));
    return true;
  }
  const bool wrote = disk_->write_stream(job.pos, job.tokens, bytes, [&](uint8_t *dst, size_t n) {
    return m_.snap_disk_export(job.slot, job.snap, job.pos, dst, n);
  }, job.has_guard, job.guard, job.tier);
  if (!wrote || util::env_flag("XEN_PF_LOG"))
    std::fprintf(stderr, "engine: prefix disk cache: %s %lld tokens (%zu bytes) in %s\n", wrote ? "wrote" : "could not write",
                 static_cast<long long>(job.pos), bytes, disk_->dir().c_str());
  return true;
}

bool BatchEngine::pc_evict_lru(int keep_a, int keep_b) {
  int victim = -1;
  for (int s : free_slots_) {
    if (s == keep_a || s == keep_b || m_.kv_held_tokens(s) <= 0) continue;
    if (victim < 0 || pc_[static_cast<size_t>(s)].tick < pc_[static_cast<size_t>(victim)].tick) victim = s;
  }
  if (victim < 0) return false;
  pc_yield_pages(victim, keep_a, keep_b);
  return true;
}

void BatchEngine::pc_yield_pages(int slot, int keep_a, int keep_b) {
  const int64_t tip = pc_tip(slot);
  if (tip < cfg_.prefix_min_tokens || !pc_host_room(slot, tip, keep_a, keep_b) || !m_.kv_move_out(slot, tip)) {
    pc_evict(slot);
    return;
  }
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.kv_host_moves_out++;
}

bool BatchEngine::pc_host_room(int slot, int64_t tokens, int keep_a, int keep_b) {
  if (m_.kv_host_tokens() <= 0) return false;
  const int64_t page = std::max(1, m_.kv_page_tokens()), need = (tokens + page - 1) / page * page;
  // least recently used first, and none used later than the sequence that asks
  std::vector<int> older;
  int64_t room = m_.kv_host_free_tokens();
  for (int s : free_slots_) {
    if (s == slot || s == keep_a || s == keep_b || m_.kv_host_held_tokens(s) <= 0) continue;
    if (pc_[static_cast<size_t>(s)].tick >= pc_[static_cast<size_t>(slot)].tick) continue;
    older.push_back(s);
    room += m_.kv_host_held_tokens(s);
  }
  if (room < need) return false;
  std::ranges::sort(older, {}, [&](int s) { return pc_[static_cast<size_t>(s)].tick; });
  for (int s : older) {
    if (m_.kv_host_free_tokens() >= need) break;
    pc_evict(s);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.kv_host_drops++;
  }
  return true;
}

// ---- KV lending vs the prefix cache (BatchConfig::lend_park_s / lend_pressure) ----

void BatchEngine::lend_park_timeout() {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_park_s <= 0) return;
  const auto now = clock::now();
  for (int s : free_slots_) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s) || dsec(now - c.parked).count() < cfg_.lend_park_s) continue;
    std::fprintf(stderr, "engine: KV lending: a parked sequence (slot %d, %lld tokens) out of VRAM after %.0f s parked: its pages go back to the lent experts\n",
                 s, static_cast<long long>(m_.kv_held_tokens(s)), dsec(now - c.parked).count());
    pc_yield_pages(s, -1, -1);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.lend_park_drops++;
  }
  pc_stats();
}

double BatchEngine::lend_park_wait_s() const {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_park_s <= 0) return -1;
  const auto now = clock::now();
  double w = -1;
  for (int s : free_slots_) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s)) continue;
    const double left = std::max(0.0, cfg_.lend_park_s - dsec(now - c.parked).count());
    w = w < 0 ? left : std::min(w, left);
  }
  return w;
}

void BatchEngine::lend_pressure(int slot, int64_t tokens, int keep_a, int keep_b) {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_pressure == "kv") return;
  const bool idle_only = cfg_.lend_pressure == "idle";
  const auto now = clock::now();
  while (m_.kv_reserve_lends(slot, tokens)) {
    int victim = -1;
    for (int s : free_slots_) {
      if (s == slot || s == keep_a || s == keep_b || m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s)) continue;
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      if (idle_only && dsec(now - c.parked).count() < cfg_.lend_grace_s) continue;
      if (victim < 0 || c.tick < pc_[static_cast<size_t>(victim)].tick) victim = s;
    }
    if (victim < 0) return;
    pc_yield_pages(victim, keep_a, keep_b);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.lend_pressure_drops++;
  }
}

int BatchEngine::tier_for(int64_t n, int64_t rem) const {
  const int64_t margin = std::max<int64_t>(64, 2 * m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth())));
  for (int t = 0; t + 1 < tiers_; ++t) {
    const int64_t L = m_.rope_tier_limit(t);
    if (n + std::max(margin, std::min(rem, L / 4)) <= L) return t;
  }
  return tiers_ - 1;
}

// The longest usable cached prefix of T: a parked slot's live state or any slot's snapshot (src -1: none).
BatchEngine::PcCand BatchEngine::pc_find(const std::vector<int32_t> &T, int tier) const {
  PcCand best;
  const bool strict = m_.prefix_strict();
  const int64_t TN = static_cast<int64_t>(T.size());
  const int64_t al = pc_tail_rows(), chunk = std::max(1, m_.prefill_chunk());
  const bool own_last = m_.prefill_min_rows() <= 0;  // a cold prefill's short last call may start at R
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    const Req *b = busy(s);
    if (tiers_ > 1 && c.tier != tier) continue;  // another YaRN tier's rows
    if (b ? c.snaps.empty() : (c.hist.empty() || (c.live < 0 && c.snaps.empty()))) continue;
    const int64_t L = b ? lcp2(T, b->prompt.data(), b->prompt_len, b->out) : lcp2(T, c.hist.data(), c.hist.size(), {});
    // the calls from R keep a cold prefill's numerics (pf_call_rows) unless fewer than snap_align rows are left and
    // the cold run's last call does not start at R
    auto continues = [&](int64_t R) { return R >= cfg_.prefix_min_tokens && R < TN && (strict ? R < L : R <= L); };
    auto usable = [&](int64_t R) { return continues(R) && (TN - R >= al || (own_last && R == (TN - 1) / chunk * chunk)); };
    // prefix_live gives up a cold prefill's numerics for the live state already (its rows past the prompt came from
    // decode steps), so it continues a prompt however few rows follow it; refusing a short follow-up turn re-reads
    // it from an older snapshot, or from position 0 once a full store has given the slot's snapshots up
    auto live_usable = [&](int64_t R) { return cfg_.prefix_live ? continues(R) : usable(R); };
    // ties: a parked slot's live state (nothing to copy), then its snapshot, then a running slot's snapshot
    auto better = [&](int64_t R, int rank) { return best.src < 0 || R > best.R || (R == best.R && rank > best.rank); };
    if (!b && c.live >= 0 && live_usable(c.live) && better(c.live, 2)) best = {s, c.live, -1, 2};
    for (size_t k = c.snaps.size(); k-- > 0;)
      if (usable(c.snaps[k].pos)) {
        if (better(c.snaps[k].pos, b ? 0 : 1)) best = {s, c.snaps[k].pos, static_cast<int>(k), b ? 0 : 1};
        break;
      }
  }
  best.ram_R = best.src >= 0 ? best.R : 0;  // what the RAM tier alone continues (the tier's query is for the rest)
  // The file-system tier: a sequence the RAM tier gave up but the directory still holds. It loses a tie with anything in
  // RAM (rank -1): the copy back costs a read of the record, so a state already in memory or on a slot is taken first.
  if (spill_on_) {
    const int i = spill_idx_.match(T, tier, cfg_.prefix_min_tokens);
    if (i >= 0) {
      const model::KvSpillIndex::Entry *e = spill_idx_.get(i);
      if (e && (best.src < 0 || e->pos > best.R)) {
        const int64_t ram = best.ram_R;
        best = {-2, e->pos, i, -1, e->id};
        best.ram_R = ram;
        // the record's file read starts now, on the reader threads (a no-op when it is read already or in memory): by the
        // time a slot is free for this request its bytes are in staging, and placement only copies them to the cards
        m_.spill_prefetch(e->kv_key, e->snap_key);
      }
    }
  }
  return best;
}

// In-flight prefix sharing (BatchConfig::prefix_share). A waiting request whose prompt starts like the prompt a running
// request is still prefilling would be placed before that prefill has left a snapshot, and prefill the common part
// again (N requests on one document: N prefills of it). pc_leader names the running request to wait for and the
// position `cut` (a multiple of snap_align both prompts can be cut at): the leader's snapshot is taken there
// (Req::share_cut: inside its call when the model can, StepModel::snap_inside, so the leader's calls and rows are the
// ones it runs alone; else its call ends there), then the waiting request is placed as any other and forks from it.
// A request arriving while the leader's call over `cut` is already running continues from the call end before it. It
// waits only while that
// saves it at least prefix_min_tokens the leader has not prefilled yet, and only when no cached state would take it
// further than the leader is now (prefill calls run one at a time, so the wait is the time of rows it would have
// prefilled itself). Null: place it now.
BatchEngine::Req *BatchEngine::pc_leader(const std::vector<int32_t> &T, int tier, int64_t &cut) const {
  cut = -1;
  if (!pc_on_ || !cfg_.prefix_share) return nullptr;
  const int64_t TN = static_cast<int64_t>(T.size()), al = std::max(1, m_.snap_align());
  const int64_t tail = pc_tail_rows();
  const int64_t gain = std::max(1, cfg_.prefix_min_tokens), strict = m_.prefix_strict() ? 1 : 0;
  Req *lead = nullptr;
  for (const auto &up : active_) {
    Req &b = *up;
    const int64_t TB = static_cast<int64_t>(b.prompt.size()), pb = static_cast<int64_t>(b.prefilled);
    if (pb >= TB || b.aborted || (tiers_ > 1 && b.tier != tier)) continue;
    if (std::min(TN, TB) - tail - pb < gain) continue;  // nothing to gain whatever they share
    const int64_t L = lcp2(T, b.prompt.data(), b.prompt_len, b.out);
    const int64_t c = std::min({L - strict, TN - tail, TB - tail}) / al * al;
    if (c < cfg_.prefix_min_tokens || c - pb < gain) continue;
    if (c > cut) lead = &b, cut = c;
  }
  if (lead && pc_find(T, tier).R > static_cast<int64_t>(lead->prefilled)) lead = nullptr;
  if (!lead) cut = -1;
  return lead;
}

int BatchEngine::pc_pick_free(int not_this) const {
  int pick = -1;
  for (int s : free_slots_) {
    if (s == not_this) continue;
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    const bool empty = c.hist.empty() && c.snaps.empty() && c.live < 0;
    if (pick < 0) {
      pick = s;
      continue;
    }
    const SlotCache &p = pc_[static_cast<size_t>(pick)];
    const bool pempty = p.hist.empty() && p.snaps.empty() && p.live < 0;
    if (empty != pempty) {
      if (empty) pick = s;
    } else if (!empty && c.tick < p.tick) {
      pick = s;
    }
  }
  return pick;
}

// A checkpoint longer than the best prefix in RAM (ram_tokens), read into a free slot. -1: none fits, or it did not
// restore (the file is then gone, and the slot it was read into is free and empty).
int BatchEngine::place_from_disk(const std::vector<int32_t> &T, int64_t need, int64_t ram_tokens, int tier, int64_t &start) {
  disk_->maintain();
  const PrefixDiskCache::Entry *e = disk_->find(T, m_.prefix_strict(), tier);
  if (!e || e->pos <= ram_tokens || e->pos < cfg_.prefix_min_tokens || e->pos % std::max(1, m_.snap_align()) != 0) return -1;
  const int64_t pos = e->pos, TN = static_cast<int64_t>(T.size()), chunk = std::max(1, m_.prefill_chunk());
  const bool last_chunk = m_.prefill_min_rows() <= 0 && pos == (TN - 1) / chunk * chunk;
  if ((TN - pos < pc_tail_rows() && !last_chunk) || names_media(T, pos)) return -1;
  if (kv_shared_) {  // nothing is evicted for a request that has to wait anyway
    const int64_t page = std::max(1, m_.kv_page_tokens());
    int64_t room = m_.kv_free_tokens();
    for (int s : free_slots_) room += m_.kv_held_tokens(s);
    if (room < (need + page - 1) / page * page) return -1;
  }
  const int slot = pc_pick_free(-1);
  free_slots_.erase(std::find(free_slots_.begin(), free_slots_.end(), slot));
  pc_evict(slot);
  m_.begin(slot);
  if (tiers_ > 1) m_.set_rope_tier(slot, tier);
  bool reserved = true;
  if (kv_shared_) {
    lend_pressure(slot, need, slot, -1);
    while (!(reserved = m_.kv_reserve(slot, need)) && pc_evict_lru(slot, -1)) {}
  }
  bool restored = false;
  if (reserved) {
    const PhaseScope restoring(*this, LoopClock::Phase::restore);
    restored = disk_->read_stream(*e, [&](const uint8_t *payload, size_t bytes) { return m_.snap_disk_import(slot, pos, payload, bytes); });
  }
  if (!restored) {
    if (reserved) {
      std::fprintf(stderr, "engine: prefix disk cache: %s does not restore; removed\n", e->path.c_str());
      disk_->remove(*e);
    }
    pc_evict(slot);
    m_.begin(slot);
    free_slots_.push_back(slot);
    return -1;
  }
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  c.tier = tier;
  c.tick = ++pc_tick_;
  disk_->touch(*e);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.prefix_queries += static_cast<uint64_t>(TN);
    stats_.prefix_hits += static_cast<uint64_t>(pos);
    stats_.prefix_disk_restores++;
  }
  m_.note_prompt(slot, TN, pos);
  if (util::env_flag("XEN_PF_LOG"))
    std::fprintf(stderr, "prefix: %lld of %lld prompt tokens from disk %s into slot %d\n", static_cast<long long>(pos), static_cast<long long>(TN),
                 e->path.c_str(), slot);
  start = pos;
  return slot;
}

int BatchEngine::place(const std::vector<int32_t> &T, int64_t need, bool use_cache, int64_t &start, int tier) {
  start = 0;
  place_fx_ = RequestFacts{};
  place_save_defer_ = false;
  place_ext_ = false;
  place_record_wait_ = false;
  if (free_slots_.empty()) return -1;
  if (!pc_on_) {  // the last free slot, a fresh sequence
    const int slot = free_slots_.back();
    if (kv_shared_ && !m_.kv_reserve(slot, need)) return -1;
    free_slots_.pop_back();
    m_.begin(slot);  // a fresh sequence (it drops the slot's pages) ...
    if (tiers_ > 1) m_.set_rope_tier(slot, tier);
    if (kv_shared_ && !m_.kv_reserve(slot, need)) throw std::logic_error("batch engine: pages taken between reserve and begin");  // ... taken again
    m_.note_prompt(slot,static_cast<int64_t>(T.size()),0);
    return slot;
  }
  // 1. the longest usable cached prefix: a parked slot's live state or any slot's snapshot
  const auto t_lookup = clock::now();
  PcCand best = use_cache ? pc_find(T, tier) : PcCand{};
  if (use_cache && spill_on_) lookup_sync_add_.observe(dsec(clock::now() - t_lookup).count());
  if (best.src == -2) {
    // The record's file is still being read ahead (or written back by the background writer): this request waits for its own
    // record and no one else's. The slots that run keep stepping; the engine thread never blocks on a file here.
    if (const model::KvSpillIndex::Entry *re = spill_idx_.get(best.snap); re && !m_.spill_ready(re->kv_key, re->snap_key)) {
      if (active_.empty()) std::this_thread::sleep_for(std::chrono::microseconds(200));  // nothing else to step: not a busy spin
      place_record_wait_ = true;
      return -1;
    }
  }
  const int64_t ram_R = best.ram_R;
  const int64_t TN = static_cast<int64_t>(T.size());
  // XEN_PC_LCP_LOG=1 (diagnostic): per placement, every slot's common prefix with the prompt and its snapshots
  // (position, m = a mark), so a re-prefill can be told apart: the snapshot gone (evicted) or the prompt differing earlier
  static const bool lcp_log = util::env_flag("XEN_PC_LCP_LOG");
  if (lcp_log && use_cache) {
    std::string line;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const Req *b = busy(s);
      if (b ? c.snaps.empty() : c.hist.empty()) continue;
      const int64_t L = b ? lcp2(T, b->prompt.data(), b->prompt_len, b->out) : lcp2(T, c.hist.data(), c.hist.size(), {});
      line += " | slot " + std::to_string(s) + (b ? " running" : " parked") + " lcp=" + std::to_string(L) + " hist=" +
              std::to_string(b ? static_cast<int64_t>(b->prompt_len) : static_cast<int64_t>(c.hist.size())) + " live=" + std::to_string(c.live) + " snaps=";
      for (const Snap &sn : c.snaps) line += std::to_string(sn.pos) + (sn.mark ? "m" : "") + (m_.prefix_tracked(s, sn.id) ? "" : "u") + ",";
    }
    std::fprintf(stderr, "PC_LCP prompt=%lld chosen_src=%d chosen_R=%lld store=%d%s\n", static_cast<long long>(TN), best.src,
                 static_cast<long long>(best.R), pc_count_, line.c_str());
  }
  // 2. where it runs: in place on a parked source when that keeps at least half of what the slot could continue and is
  //    not another chat's sequence (pc_other_chat), or when no other slot is free; else a copy into another slot (an empty
  //    one first, else the least recently used parked one)
  auto pick_free = [&](int not_this) { return pc_pick_free(not_this); };
  if (use_cache && disk_) {
    if (const int slot = place_from_disk(T, need, best.R, tier, start); slot >= 0) return slot;
    best = pc_find(T, tier);  // a restore that failed may have cleared the slot `best` named
  }
  bool in_place = false, fork = false;
  int dst = -1;
  if (best.src >= 0) {
    const bool parked = is_free(best.src);
    const bool own = parked && 2 * best.R >= pc_tip(best.src) && !pc_other_chat(best.src, best.R);
    if (parked && (own || pick_free(best.src) < 0)) in_place = true;
    else if (best.snap >= 0 && pick_free(best.src) >= 0) fork = true;
    else if (parked) in_place = true;
    if (in_place) dst = best.src;
    else if (fork) dst = pick_free(best.src);
  } else if (best.src == -2) {  // an offload record: no source slot, it comes onto a free one
    dst = pick_free(-1);
    // chosen is used: the parked sequences evicted below go to the tier first, and the record bound then drops the least
    // recently used record, which must not be the one about to come back
    spill_idx_.touch(best.rec);
  }
  if (dst < 0) {  // no usable prefix: a fresh sequence on an empty slot, else on the least recently used parked one
    best = PcCand{};
    dst = pick_free(-1);
  }
  // kv store policy: how many requests of its conversation this one makes (pc_follows, or the record it reloads); one that only shares a
  // prefix other sequences have (a system prompt) starts at 1. Read before the evictions below clear the parked entries.
  const int parked_chain = spill_on_ && use_cache ? pc_follows(T) : 1;
  int rec_chain = 1;
  if (best.src == -2)
    if (const model::KvSpillIndex::Entry *re = spill_idx_.get(spill_idx_.find(best.rec));
        re && (re->turn < 0 || lcp2(T, re->hist.data(), re->hist.size(), {}) >= re->turn))
      rec_chain = std::max(1, re->chain) + 1;
  // 3. pages: positions [0, need) on dst, evicting other parked sequences while the pool is short (the source's too, when
  //    it is not dst); first check that it can work at all, so nothing is evicted for a request that waits anyway. A fork
  //    keeps its source's pages: when that is what the pool lacks, the request runs in place on a parked source or from
  //    position 0 instead (with nothing running, waiting would never end)
  // prefix_fork_unshared: a fork whose pages below R the model shares with the source (StepModel:kv_fork_shares) needs
  // free pages for [R, need) only, and takes them after the fork (today: the whole [0, need) first, then the share lets
  // [0, R) go again - a transient that can evict parked sequences or turn the fork into a cold prefill)
  // (a source in host memory has no pages to share: its fork copies them)
  const bool from_host = best.src >= 0 && m_.kv_host_held_tokens(best.src) > 0;
  const bool fork_share = kv_shared_ && cfg_.prefix_fork_unshared && m_.kv_fork_shares() && !from_host;
  auto fits = [&](bool ip, int d, int keep) {
    if (!kv_shared_) return true;
    const int64_t P = std::max(1, m_.kv_page_tokens());
    auto up = [&](int64_t t) { return (t + P - 1) / P * P; };
    int64_t avail = m_.kv_free_tokens();
    for (int s : free_slots_) {
      if (s == keep) continue;
      const int64_t h = m_.kv_held_tokens(s);
      avail += s == d && ip ? std::max<int64_t>(0, h - up(best.R)) : h;
    }
    const int64_t shared = fork_share && keep >= 0 && best.R % P == 0 ? std::min(best.R, up(need)) : 0;  // (keep >= 0: the fork)
    return avail >= up(need) - (ip ? std::min(up(best.R), m_.kv_held_tokens(d)) : shared);
  };
  if (!fits(in_place, dst, fork ? best.src : -1)) {
    if (fork && is_free(best.src) && fits(true, best.src, -1)) {
      fork = false, in_place = true, dst = best.src;
    } else if (best.src != -1) {  // a RAM prefix or an offload record the pool cannot hold: run cold rather than wait
      best = PcCand{};
      fork = in_place = false;
      dst = pick_free(-1);
      if (!fits(false, dst, -1)) return -1;
    } else {
      return -1;
    }
  }
  // A request that continues a parked sequence in place from a position below where its write-ahead copy stands would write into pages the
  // copy is still reading (the copy covers [0, ahead_pos)); it waits for that copy alone. From the live state or a later position it writes
  // past what the copy covers and does not wait.
  if (in_place && best.src >= 0) {
    const SlotCache &sc = pc_[static_cast<size_t>(dst)];
    if (sc.ahead_rec != 0 && best.R < sc.ahead_pos)
      if (const model::KvSpillIndex::Entry *ae = spill_idx_.get(spill_idx_.find(sc.ahead_rec)); ae && !m_.spill_ready(ae->kv_key, ae->snap_key)) {
        if (active_.empty()) std::this_thread::sleep_for(std::chrono::microseconds(200));  // nothing else to step: not a busy spin
        place_save_defer_ = true;
        return -1;
      }
  }
  const int keep_src = fork ? best.src : -1;
  free_slots_.erase(std::find(free_slots_.begin(), free_slots_.end(), dst));
  SlotCache &dc = pc_[static_cast<size_t>(dst)];
  if (in_place) {
    if (kv_shared_) m_.kv_trim(dst, best.R);
    pc_drop(dst, best.R);  // it writes from R on: later snapshots are over pages it overwrites
  } else {
    pc_evict(dst);
    m_.begin(dst);
    if (tiers_ > 1) m_.set_rope_tier(dst, tier);  // a fork's snapshot brings the same tier
  }
  dc.tier = tier;
  dc.hist.clear();
  dc.hist.shrink_to_fit();
  dc.live = -1;
  dc.pend = -1;
  dc.head = -1;
  dc.turn = -1;
  dc.served = false;
  dc.tick = ++pc_tick_;
  lend_pressure(dst, need, dst, keep_src);
  // (prefix_fork_unshared: a sharing fork maps [0, R) onto the source's pages first, then reserves the rest)
  const bool late = fork && fork_share && best.R % std::max(1, m_.kv_page_tokens()) == 0;
  if (late) {
    const PhaseScope restoring(*this, LoopClock::Phase::restore);
    m_.snap_fork(dst, best.src, pc_[static_cast<size_t>(best.src)].snaps[static_cast<size_t>(best.snap)].id);
  }
  while (kv_shared_ && !m_.kv_reserve(dst, need)) {
    // pages held for a save in flight are not free yet: this request waits for them (the other slots keep stepping) instead of evicting
    // another parked sequence for pages that are on their way back, or the scheduler waiting for the copy
    const bool save_pending = m_.kv_save_pending();
    if (save_pending || !pc_evict_lru(dst, keep_src)) {  // else counted free above, so not expected: the slot goes back empty, the request waits
      place_save_defer_ = save_pending;
      if (save_pending && active_.empty()) std::this_thread::sleep_for(std::chrono::microseconds(200));  // the copy's next block: not a busy spin
      pc_evict(dst);
      if (late) m_.begin(dst);  // the forked state is dropped with its pages
      free_slots_.push_back(dst);
      return -1;
    }
  }
  if (best.src >= 0) {
    {
      const PhaseScope restoring(*this, LoopClock::Phase::restore);
      if (in_place && from_host) m_.kv_move_in(dst, best.R);
      if (in_place && best.snap < 0) m_.resume(dst);
      else if (in_place) m_.snap_restore(dst, pc_[static_cast<size_t>(dst)].snaps[static_cast<size_t>(best.snap)].id);
      else if (!late) m_.snap_fork(dst, best.src, pc_[static_cast<size_t>(best.src)].snaps[static_cast<size_t>(best.snap)].id);
    }
    pc_[static_cast<size_t>(best.src)].tick = pc_tick_;
    start = best.R;
  } else if (best.src == -2) {
    const PhaseScope restoring(*this, LoopClock::Phase::restore);
    if (!pc_tier2_in(best, dst, T, tier, start)) best = PcCand{};  // the record's bytes are gone (the cap took them, or a file read failed): the cold prefill runs
  }
  place_ext_ = best.src == -2;
  dc.chain = std::max(parked_chain, best.src == -2 ? rec_chain : 1);  // (a reload that failed left no record to count from)
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.prefix_queries += static_cast<uint64_t>(TN);
    stats_.prefix_hits += best.src >= 0 ? static_cast<uint64_t>(start) : 0;  // (the tier's tokens are vllm:external_prefix_cache_hits)
    if (spill_on_ && use_cache) {  // the file-system tier was asked about the tokens the RAM tier did not continue
      stats_.spill_queries++;
      stats_.external_prefix_queries += static_cast<uint64_t>(std::max<int64_t>(0, TN - ram_R));
    }
    if (best.src >= 0) (in_place ? (best.snap < 0 ? stats_.prefix_live : stats_.prefix_restores) : stats_.prefix_forks)++;
    if (best.src >= 0 && from_host) stats_.kv_host_moves_in++;
  }
  const bool pc_log = util::dbg::take(util::dbg::pf_log);
  if (pc_log && best.src >= 0)
    std::fprintf(stderr, "prefix: %lld of %lld prompt tokens from slot %d (%s) into slot %d\n", static_cast<long long>(start),
                 static_cast<long long>(TN), best.src, in_place ? (best.snap < 0 ? "live state" : "snapshot, in place") : "snapshot, copied", dst);
  m_.note_prompt(dst,TN,start);
  return dst;
}

// KV images the model copies off this thread (pc_tier2_write, release_after): pages of the finished blocks go back to the pool, and
// the counters and gauges are published once the saves in flight are done or moved on.
void BatchEngine::poll_saves() {
  if (!spill_on_) return;
  if (!save_busy_) {  // nothing was in flight at the last look
    m_.spill_poll();
    return;
  }
  const KvOffloadIo io0 = m_.spill_io();
  m_.spill_poll();
  save_busy_ = m_.spill_io().saves_inflight > 0;
  tier2_publish_io(io0, true);
}

void BatchEngine::loop() {
  // Finish pinning every prefix-cache snapshot host buffer before advertising readiness (/health -> 200) or admitting
  // requests, so on-demand host pinning never races with early GPU copy-engine (bcs) transfers.
  if (pc_on_ && !ready_.load(std::memory_order_relaxed)) {
    while (true) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
      }
      if (m_.snap_prepin(1) <= 0) break;
    }
    ready_.store(true, std::memory_order_release);
  }
  std::vector<Submit> submits;
  std::vector<uint64_t> cancels;
  std::vector<std::shared_ptr<KvResizeJob>> resizes;
  std::vector<std::shared_ptr<CtlJob>> ctls;
  std::vector<std::shared_ptr<TowerJob>> towers;
  std::optional<ControlValues> change;
  log_at_ = clock::now();
  xchg_seen_ = m_.expert_exchange();  // what ran before the first request is nobody's
  while (true) {
    const bool idle = active_.empty() && waiting_.empty() && resume_.empty();
    if (idle) switch_phase(LoopClock::Phase::idle);
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (idle) {
        // the model's idle work (KV lending's refills) until it is done or a request arrives;
        // parked sequences past lend_park_s are dropped first (their pages become lendable), and the wait wakes for the next
        bool more = true;
        while (more) {
          lk.unlock();
          lend_park_timeout();
          if (tower_) tower_->advance();  // idle: an idle tower goes back to host memory
          int n = 0;
          do {
            n = m_.idle_work(kIdleBudget);
            const bool dw = disk_idle_work();
            std::lock_guard<std::mutex> l2(mu_);
            if (stop_ || !submits_.empty() || !cancels_.empty() || !resizes_.empty() || !ctls_.empty() || !towers_.empty() || control_waits()) break;
            if (n <= 0 && !dw) break;
          } while (true);
          double w = lend_park_wait_s();
          if (const double tw = tower_ ? tower_->wait_s() : -1.0; tw >= 0 && (w < 0 || tw < w)) w = tw;
          if (disk_) {
            const double de = disk_->next_expiry_s();
            if (de >= 0.0 && (w < 0.0 || de < w)) w = de;
          }
          lk.lock();
          auto wake = [&] { return stop_ || !submits_.empty() || !cancels_.empty() || !resizes_.empty() || !ctls_.empty() || !towers_.empty() || control_waits(); };
          if (w < 0) {
            cv_.wait(lk, wake);
            more = false;
          } else {
            more = !cv_.wait_for(lk, std::chrono::duration<double>(w + 0.05), wake);
          }
        }
      }
      if (stop_) return;
      submits.swap(submits_);
      cancels.swap(cancels_);
      resizes.swap(resizes_);
      ctls.swap(ctls_);
      towers.swap(towers_);
      if (control_waits()) change = ctl_.asked;
    }
    if (change) {
      take_control(*change);
      std::lock_guard<std::mutex> lk(mu_);
      if (ctl_.asked == *change) ctl_.applied_revision = ctl_.revision;  // else another was asked meanwhile: the next loop's
      change.reset();
    }
    if (idle) switch_phase(LoopClock::Phase::decode);
    take_draft_cap();
    poll_saves();
    for (auto &job : resizes) job->done.set_value(kv_resize_now(job->ask));  // the pool's resizes, between steps
    resizes.clear();
    for (auto &job : ctls) job->done.set_value(ctl_apply(job->verb, job->args));  // the runtime control's verbs, between steps
    ctls.clear();
    for (auto &job : towers) job->done.set_value(tower_run(job->ask));  // the tower's placement, between steps
    towers.clear();
    if (tower_) tower_->advance();
    events_.clear();
    try {  // a model error the model recovers from (StepModel::recover) ends the running requests; body not re-indented
    for (auto &s : submits) waiting_.push_back(std::move(s));
    submits.clear();

    // 1. cancels: waiting ones never run; running ones free their slot now.
    for (uint64_t id : cancels) {
      std::shared_ptr<const RequestFacts> cancel_facts;  // a running request's: its cancelled event carries them
      const auto w = std::find_if(waiting_.begin(), waiting_.end(), [&](const Submit &s) { return s.id == id; });
      bool found = false;
      if (w != waiting_.end()) {
        waiting_.erase(w);
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
        found = true;
      } else {
        for (size_t i = 0; i < active_.size(); ++i)
          if (active_[i]->id == id) {
            inputs_drop(id);
            if (pf_group_leave(id)) {
              active_[i]->aborted = true;  // the call moved its slot on by rows the request does not count: no live state to continue
            } else if (pf_pend_.active && pf_pend_.id == id) {  // its split prefill call ends here
              m_.prefill_abort();
              pf_pend_.active = false;
              active_[i]->aborted = true;  // its live state is undefined (its snapshots stay valid)
            }
            cancel_facts = facts_of(*active_[i]);
            retire(i, Finish::cancelled);
            found = true;
            break;
          }
        // a preempted request waiting to resume
        for (auto it = resume_.begin(); !found && it != resume_.end(); ++it)
          if ((*it)->id == id) {
            found = true;
            if ((*it)->paused) {  // it holds a slot: it ends as a running one does, its sequence parked in host memory
              cancel_facts = facts_of(**it);
              active_.push_back(std::move(*it));
              resume_.erase(it);
              {
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.waiting--;
              }
              retire(active_.size() - 1, Finish::cancelled);
              break;
            }
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.waiting--;
            stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
            stats_.e2e.observe(dsec(clock::now() - (*it)->t_submit).count());
            resume_.erase(it);
            break;
          }
      }
      if (found) {
        Event e;
        e.id = id;
        e.finish = Finish::cancelled;
        e.facts = std::move(cancel_facts);
        events_.push_back(std::move(e));
      }
    }
    cancels.clear();

    // 2. queue deadline, then admission into free slots
    {
      const auto now = clock::now();
      const auto late = admission_expired(waiting_, cfg_.admission, [&](const Submit &s) { return dsec(now - s.t_submit).count(); });
      for (auto it = late.rbegin(); it != late.rend(); ++it) {
        Event e;
        e.id = waiting_[*it].id;
        e.finish = Finish::expired;
        e.error = "queue deadline exceeded";
        events_.push_back(std::move(e));
        waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(*it));
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::expired)]++;
      }
    }
    // a shared KV pool admits a request only when its prompt's pages (+ headroom for its first token and
    // drafts) are free; preempted requests resume first, oldest preemption first. place() picks the slot and
    // continues a cached prefix of the prompt (prefilled = pos = the tokens already on the slot).
    auto pf_need = [&](size_t prompt) { return std::min<int64_t>(m_.capacity(), static_cast<int64_t>(prompt) + m_.max_rows()); };
    bool kv_blocked = false;
    auto readmit_front = [&] {
      active_.push_back(std::move(resume_.front()));
      resume_.pop_front();
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.waiting--;
      stats_.running = static_cast<uint32_t>(active_.size());
    };
    while (!resume_.empty()) {
      if (max_active_ > 0 && active_.size() >= static_cast<size_t>(max_active_)) break;  // (a paused one holds a slot and counts when it goes on)
      Req &r = *resume_.front();
      if (r.paused) {  // on its own slot, from where it stopped
        if (!unpause(r)) {
          kv_blocked = true;
          break;
        }
        readmit_front();
        continue;
      }
      if (free_slots_.empty()) break;
      int64_t start = 0;
      const bool lps = !r.resumed && r.params.prompt_logprobs >= 0;  // preempted inside its prompt: every row's logprobs again
      const int tier = tier_for(static_cast<int64_t>(r.prompt.size()), r.params.max_tokens - r.generated);
      const int slot = place(r.prompt, pf_need(r.prompt.size()), !lps && !r.no_cache, start, tier);
      if (slot < 0) {
        if (place_record_wait_ && r.lookup_wait == clock::time_point{}) r.lookup_wait = clock::now();
        if (place_save_defer_) ++r.fx.save_defers;
        kv_blocked = true;
        break;
      }
      r.slot = slot;
      r.fx.merge(place_fx_);
      r.tier = tier;
      if (r.lookup_wait != clock::time_point{}) {
        lookup_async_add_.observe(dsec(clock::now() - r.lookup_wait).count());
        r.lookup_wait = {};
      }
      if (r.prompt_counted == 0) {  // none of its prompt is counted yet: this placement's hits are the ones its first count splits by
        r.hit_ext = place_ext_ ? static_cast<size_t>(start) : 0;
        r.hit_local = place_ext_ ? 0 : static_cast<size_t>(start);
      }
      r.prefilled = static_cast<size_t>(start);
      r.pos = start;
      m_.deny_slot(slot, r.params.deny_tokens);
      m_.steer_begin(slot, r.id, r.params, r.resumed ? std::span<const int32_t>(r.out) : std::span<const int32_t>());
      m_.frame_begin(slot, r.params);
      if (!r.resumed) r.cached = static_cast<size_t>(start);  // preempted inside its prompt: its first token comes from this prefill
      readmit_front();
    }
    // In-flight prefix sharing (pc_leader): the requests still waiting for a running request's prefix keep waiting (a
    // free slot stays theirs), the others are released; each leader's next cut is the nearest one waited for.
    size_t nheld = 0;
    for (auto &a : active_) a->share_cut = -1;
    for (Submit &w : waiting_) {
      if (!w.held) continue;
      Req *b = nullptr;
      for (auto &a : active_)
        if (a->id == w.hold_id) b = a.get();
      if (b && !b->aborted && static_cast<int64_t>(b->prefilled) < w.hold_len) {
        b->share_cut = b->share_cut < 0 ? w.hold_len : std::min(b->share_cut, w.hold_len);
        ++nheld;
      } else {
        w.held = false;
      }
    }
    // the waiting requests admission picks from (queue order): the ones not held
    struct Elig {
      const std::deque<Submit> &q;
      std::vector<size_t> idx;
      const Submit &operator[](size_t i) const { return q[idx[i]]; }
      size_t size() const { return idx.size(); }
    } elig{waiting_, {}};
    for (size_t i = 0; i < waiting_.size(); ++i)
      if (!waiting_[i].held) elig.idx.push_back(i);
    bool tower_blocked = false;  // a prompt with an image waits for the vision tower (core/tower_placement.hpp): it holds no KV pages meanwhile
    while (!kv_blocked && resume_.empty() && elig.size() > 0 && free_slots_.size() > nheld && (max_active_ <= 0 || active_.size() < static_cast<size_t>(max_active_))) {
      const auto now = clock::now();
      const size_t ke = admission_pick(
          elig, cfg_.admission, [](const Submit &s) { return s.params.max_tokens; },
          [&](const Submit &s) { return dsec(now - s.t_submit).count(); });
      const size_t k = elig.idx[ke];
      int slot = -1, tier = 0;
      int64_t start = 0;
      {
        Submit &w = waiting_[k];
        const bool bad_w = w.prompt.empty() || static_cast<int64_t>(w.prompt.size()) >= m_.capacity() || w.params.max_tokens <= 0 ||
                           (w.params.prompt_logprobs >= 0 && !m_.prompt_logprobs());
        if (!bad_w) {
          // prompt logprobs need every prompt row's logits: no cached prefix
          tier = tier_for(static_cast<int64_t>(w.prompt.size()), w.params.max_tokens);
          int64_t cut = -1;
          if (Req *b = w.params.prompt_logprobs < 0 ? pc_leader(w.prompt, tier, cut) : nullptr) {
            w.held = true;  // it waits for b's prefill to pass `cut`; the requests behind it go on
            w.hold_id = b->id;
            w.hold_len = cut;
            b->share_cut = b->share_cut < 0 ? cut : std::min(b->share_cut, cut);
            ++nheld;
            elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
            const bool hold_log = util::dbg::take(util::dbg::pf_log);
            if (hold_log)
              std::fprintf(stderr, "prefix: request %llu waits for request %llu's prefill to reach %lld of its %zu prompt tokens (at %zu)\n",
                           static_cast<unsigned long long>(w.id), static_cast<unsigned long long>(b->id), static_cast<long long>(cut), w.prompt.size(), b->prefilled);
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.prefix_holds++;
            continue;
          }
          // An image prompt brings the vision tower up before it takes a slot: the room comes from the KV pool, and the pages this request
          // would hold sit above the ones the shrink has to free. Not yet (the pool is held, the upload failed): it waits in the queue, the
          // requests behind it go on, the next try is TowerPlacement::kRetryS later.
          if (tower_ && m_.prefill_inputs_need_tower(w.prompt.data(), static_cast<int>(w.prompt.size())) && !tower_->ensure()) {
            tower_blocked = true;
            elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
            continue;
          }
          slot = place(w.prompt, pf_need(w.prompt.size()), w.params.prompt_logprobs < 0, start, tier);
          if (slot < 0) {  // waits for pages (the pick stays first)
            if (place_record_wait_ && w.lookup_wait == clock::time_point{}) w.lookup_wait = clock::now();
            if (place_save_defer_) ++w.save_defers;
            break;
          }
        }
      }
      Submit s = std::move(waiting_[k]);
      waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(k));
      elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
      for (size_t &x : elig.idx) x -= x > k;
      {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.queue_time.observe(dsec(now - s.t_submit).count());
      }
      if (slot < 0) {  // a request that cannot run
        Event e;
        e.id = s.id;
        e.finish = s.params.max_tokens <= 0 ? Finish::length : Finish::error;
        if (e.finish == Finish::error) {
          const bool no_lp = s.params.prompt_logprobs >= 0 && !m_.prompt_logprobs();
          e.error_status = 400;
          e.error = no_lp ? "this engine cannot return prompt logprobs"
                          : "This model's maximum context length is " + std::to_string(m_.capacity()) + " tokens. Your prompt has " +
                                std::to_string(s.prompt.size()) + " tokens, which does not fit.";
        }
        events_.push_back(std::move(e));
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.finished_by[static_cast<int>(e.finish)]++;
        continue;
      }
      auto r = std::make_unique<Req>();
      r->id = s.id;
      r->prompt = std::move(s.prompt);
      r->params = s.params;
      // greedy requests with logprobs stay on the device's pick when the model computes logprobs itself
      r->host = !r->params.greedy() || (r->params.logprobs >= 0 && !m_.device_logprobs());
      if (!r->params.greedy()) {
        const int64_t V = m_.vocab();
        if (std::any_of(r->prompt.begin(), r->prompt.end(), [V](int32_t t) { return t >= V; })) {  // image ids
          std::vector<int32_t> ids;
          ids.reserve(r->prompt.size());
          for (const int32_t t : r->prompt)
            if (t < V) ids.push_back(t);
            else if (const int32_t mt = media_lp(t); mt >= 0) ids.push_back(mt);
          r->sampler = std::make_unique<Sampler>(r->params, ids, m_.couples_filtered());
        } else {
          r->sampler = std::make_unique<Sampler>(r->params, r->prompt, m_.couples_filtered());
        }
      }
      if (r->params.constraint) r->constraint = budget_constraint(r->params.constraint->start(), cfg_.grammar_match);
      // The thinking budget starts counting with this request's first output token (BatchConfig::thinking_budget; -1 = the
      // request has no budget, does not start inside its reasoning block, or there is nothing to close it with). Its own
      // budget (SamplingParams::thinking_budget, >= 0) wins; -2 takes the engine-wide one, where 0 means none.
      {
        const int32_t tb = r->params.thinking_budget == -2 ? (cfg_.thinking_budget > 0 ? cfg_.thinking_budget : -1) : r->params.thinking_budget;
        r->think_left = think_on() && r->params.reasoning_open && tb >= 0 ? tb : -1;
      }
      if (r->params.prompt_logprobs >= 0) {
        r->prompt_lps.resize(r->prompt.size());
        r->prompt_lps[0].logprob = std::numeric_limits<float>::quiet_NaN();
      }
      r->slot = slot;
      r->fx.merge(place_fx_);
      r->fx.save_defers = s.save_defers;
      m_.deny_slot(slot, r->params.deny_tokens);
      m_.steer_begin(slot, r->id, r->params, {});
      m_.frame_begin(slot, r->params);
      r->tier = tier;
      if (s.lookup_wait != clock::time_point{}) lookup_async_add_.observe(dsec(clock::now() - s.lookup_wait).count());
      r->hit_ext = place_ext_ ? static_cast<size_t>(start) : 0;
      r->hit_local = place_ext_ ? 0 : static_cast<size_t>(start);
      r->prefilled = static_cast<size_t>(start);
      r->cached = static_cast<size_t>(start);
      r->pos = start;
      r->prompt_len = r->prompt.size();
      if (cfg_.lookup > 0) {  // the lookup's history starts from the prompt (a resumed request's holds its output too)
        r->lk_hist = r->prompt;
        r->lk_idx.clear();
        r->lk_indexed = 0;
        r->lk_pend.clear();
        r->lk_used = false;
      }
      r->t_submit = s.t_submit;
      r->t_admit = now;
      active_.push_back(std::move(r));
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.running = static_cast<uint32_t>(active_.size());
    }
    if (tower_blocked && active_.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(5));  // only prompts waiting for the tower: not a spin

    Histogram ttft_add, prefill_add;
    StepHistogram step_add;
    uint64_t prompt_add = 0, gen_add = 0, computed_add = 0;
    uint64_t src_compute_add = 0, src_local_add = 0, src_ext_add = 0;  // prompt_add by source (Stats::prompt_src_*)
    std::vector<std::pair<size_t, Finish>> done;  // (active index, reason), applied after the step
    // Before a prompt call or a step can run on the slots of a shared call that was lost as a cancelled member left it.
    recover_late(done);
    const auto leaves = [&](size_t i) {  // it gives its slot back at the end of this loop: no further call for it
      return active_[i]->preempt || std::ranges::any_of(done, [i](const auto &d) { return d.first == i; });
    };

    // 3. one prefill call: the small prompts as they were admitted, then the one with the fewest tokens left
    //    (pfplan::shorter), a long prompt that waited too long in between (pfplan::pick); sized to the stall budget while other requests decode
    {
      const PhaseScope prefilling(*this, LoopClock::Phase::prefill);
      size_t best = active_.size();
      bool decoding = false;
      int dec_rows = 0;  // the rows the loop's decode step carries: a token and its drafts per decoding request
      const auto waiter = [now = clock::now()](const Req &r) {
        return pfplan::Waiter{r.prompt.size(), r.prompt.size() - r.prefilled,
                              static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(r.t_admit.time_since_epoch()).count()), r.pf_served,
                              std::chrono::duration<double, std::milli>(now - std::max(r.t_admit, r.pf_t)).count()};
      };
      std::vector<pfplan::Waiter> ws;  // the prompts not read yet, and where they are in active_
      std::vector<size_t> at;
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        if (leaves(i)) continue;
        if (r.prefilled == r.prompt.size()) {
          decoding |= r.next >= 0;
          if (r.next >= 0) dec_rows += 1 + static_cast<int>(r.drafts.size());
          continue;
        }
        ws.push_back(waiter(r));
        at.push_back(i);
      }
      // the order of the calls, and with --max-num-partial-prefills above 1 the prompts in flight that take them in turn (core/prefill_plan.hpp)
      const pfplan::Policy pfp{cfg_.max_num_batched_tokens, cfg_.max_num_partial_prefills, cfg_.long_prefill_token_threshold,
                               std::max(1, m_.prefill_chunk()), kPfQuantum};
      if (!ws.empty()) best = at[static_cast<size_t>(pfplan::pick(pfp, ws, pf_long_last_))];
      if (!decoding) recent_steps_ = 0;  // the part length follows the steps of the current decoding streams only
      // The call's tail: the prompt's position advances; the last prompt row gives the first token.
      // ms: the model's call alone (the parts' sum of a split call). The first token's sampling and the first drafts
      // below are not prefill rows, so they stay out of the fit.
      // pre: a member of a call for several requests - its first token was read with the other members'
      // (pf_group_read), before the first member's first drafts reuse the head; such a call's time is not a sample of the fit.
      auto complete = [&](size_t i, int n, size_t depth, bool rows_lp, std::pair<double, double> fit, clock::time_point t0, double ms, int parts,
                          PfPending::Member *pre = nullptr) {
        const auto t_tail = clock::now();
        Req &r = *active_[i];
        ++r.fx.prefill_calls;
        r.fx.prefill_rows += static_cast<uint64_t>(n);
        r.fx.prefill_s += (pre ? pf_pend_.ms : ms) * 1e-3;  // a member of a merged call waited for the whole call (only its first member carries the time in `ms`)
        r.prefilled += static_cast<size_t>(n);
        r.pos += n;
        computed_add += static_cast<uint64_t>(n);
        // the cut's snapshot captured inside this call (before the call end's: positions ascend)
        if (r.snap_armed > 0) {
          if (pc_on_ && r.snap_armed >= cfg_.prefix_min_tokens) pc_snapshot(r, r.snap_armed, r.snap_armed == pc_cut(r), true);
          r.snap_armed = -1;
        }
        // a snapshot of the sequence state after every call that ends at a multiple of the model's snap_align
        // (the prefix cache keeps the useful ones); a mark when the call ends at the request's cut (pc_cut) or ends its
        // prompt
        if (const int64_t e = static_cast<int64_t>(r.prefilled), al = std::max(1, m_.snap_align());
            pc_on_ && e >= cfg_.prefix_min_tokens && e % al == 0 && n >= m_.prefill_min_rows())  // (a shorter one: a whole short prompt)
          pc_snapshot(r, e, r.prefilled == r.prompt.size() || e == pc_cut(r) || e == pc_head(r) ||
                                     (cfg_.prefix_mark_last && e == (static_cast<int64_t>(r.prompt.size()) - 1) / al * al));
        // prompt tokens counted once (a recompute after a preemption is not new prompt input)
        if (const size_t hi = std::min(r.prefilled, r.prompt_len); hi > r.prompt_counted) {
          prompt_add += static_cast<uint64_t>(hi - r.prompt_counted);
          // the tokens the placement continued come first in the prompt: of the newly counted ones, those below hit_local + hit_ext are
          // cache hits (of the slot's own state or of an offload record), the others the model computed
          const size_t cached_end = r.hit_local + r.hit_ext;
          const uint64_t hits = cached_end > r.prompt_counted ? std::min(hi, cached_end) - r.prompt_counted : 0;
          (r.hit_ext > 0 ? src_ext_add : src_local_add) += hits;
          src_compute_add += static_cast<uint64_t>(hi - r.prompt_counted) - hits;
          r.prompt_counted = hi;
        }
        if (r.prefilled == r.prompt.size()) {  // the prompt's last row gives the first token
          Event e;
          e.id = r.id;
          std::vector<float> row;
          if (pre) row = std::move(pre->row);
          else if (r.host) m_.prefill_logits(row);
          std::vector<Pick> pk(1);
          pk[0].r = &r;
          pk[0].row = r.host ? row.data() : nullptr;
          pk[0].tok = pre ? pre->tok : m_.prefill_pick();  // greedy requests keep the device's pick (a sampler overrides it)
          if (r.host) sample_rows(pk);
          else if (pre && pre->has_lp) {
            pk[0].lp = std::move(pre->lp);
            pk[0].has_lp = true;
          } else if (!pre && r.params.logprobs >= 0) {
            m_.prefill_logprobs(pk[0].tok, r.params.logprobs, pk[0].lp);
            pk[0].has_lp = true;
          }
          if (!r.prompt_lps.empty()) e.prompt_logprobs = std::move(r.prompt_lps);
          if (!r.resumed) {
            e.cached_tokens = static_cast<int32_t>(r.cached);
            e.queue_s = static_cast<float>(dsec(r.t_admit - r.t_submit).count());
          }
          if (think_due(r)) think_cut(r);  // a budget of 0 (or no room left): the block closes before the model's first token
          const bool th_forced = think_pending(r);  // a thinking close queued before the prompt's end (a 1-token budget)
          const int32_t th_tok = think_take(r, pk[0].tok);
          pk[0].tok = th_tok;
          const Finish f = emit(r, th_tok, pk[0].has_lp ? &pk[0].lp : nullptr, e, th_forced);
          if (f == Finish::none && think_due(r)) think_cut(r);
          // a first token that does not finish its request goes to the client here (before its first
          // drafts and the other requests' step); TTFT is taken when it is handed over
          const auto t1 = clock::now();
          if (!r.resumed) {
            ttft_add.observe(dsec(t1 - r.t_submit).count());
            prefill_add.observe(dsec(t1 - r.t_admit).count());
          }
          if (f == Finish::none) {
            std::vector<Event> now(1);
            now[0] = std::move(e);
            publish_early(now);
          }
          if (f == Finish::none && m_.draft_depth(1) > 0 && r.think_force.empty() && !r.think_forced_tail) {
            // the drafts for the step it joins: as many as a step of the decoding requests allows
            int dec_n = 0;
            for (const auto &q : active_) dec_n += q->prefilled == q->prompt.size();
            const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
            m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
            // (the drafter's runtime cap, a request's opt-out: depth 0 still runs the drafter's own prompt pass, nothing is drafted)
            const int first_depth = std::min(draft_depth(std::max(1, dec_n)), spec_allow(r, draft_cap_));
            m_.want_draft_cands(r.slot, wants_draft_cands(r));
            r.drafts = m_.first_drafts(r.slot, pk[0].tok, first_depth, std::max(1, dec_n));
            r.tree = m_.draft_parents(r.slot);
            r.conf = cfg_.conf_rows && r.tree.empty() && !r.drafts.empty() ? m_.draft_probs(r.slot) : std::vector<float>{};
            drafts_in_vocab(r);
            r.jf_used = jump_forward(r);
          }
          r.resumed = false;
          ++gen_add;
          if (f != Finish::none) {
            e.finish = f;
            events_.push_back(std::move(e));
            done.push_back({i, f});
          }
        }
        // XEN_PF_LOG=1 (diagnostic): every prefill call, its prediction, the decode gap and the call's tail (the
        // snapshots, the first token and the first drafts)
        const bool pf_log = util::dbg::take(util::dbg::pf_log);
        if (pf_log)
          std::fprintf(stderr, "pf-call at %.1f rows %d depth %zu decoding %d predicted %.1f took %.1f ms in %d parts; since the last decode step %.1f ms; tail %.1f ms\n",
                       std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), n, depth, decoding ? 1 : 0, fit.first + fit.second * n, ms, parts,
                       dsec(clock::now() - last_step_end_).count() * 1e3, dsec(clock::now() - t_tail).count() * 1e3);
        if (!rows_lp && !pre) record_prefill(n, ms);
        log_prefill_tokens_ += static_cast<uint64_t>(n);
        log_prefill_s_ += ms * 1e-3;
        ++log_prefill_calls_;
      };
      // the members of a call for several requests complete in the call's order: every first token was read
      // first (pf_group_read), then each member's snapshots, first token and first drafts
      auto finish_group = [&]() {
        pf_group_read();
        bool first = true;
        for (auto &mb : pf_pend_.group) {
          size_t i = active_.size();
          for (size_t k = 0; k < active_.size(); ++k)
            if (active_[k]->id == mb.id) i = k;
          if (i == active_.size()) throw std::logic_error("batch engine: a merged prefill call lost a request");
          complete(i, mb.n, mb.depth, false, pf_pend_.fit, pf_pend_.t0, first ? pf_pend_.ms : 0.0, pf_pend_.parts, &mb);
          first = false;
        }
        pf_pend_.group.clear();
      };
      // XEN_PREFILL_SHARE=s (0<s<1): while other requests decode, prefill gets about s of the loop's wall time (a credit
      // earned at s x loop time and spent by each prefill call / part); unset: one prefill call or part every loop.
      static const double pf_share = util::env_real_or("XEN_PREFILL_SHARE", 0.0);
      const bool pf_shared = decoding && pf_share > 0 && pf_share < 1;
      const auto pf_now = clock::now();
      if (!pf_shared) pf_credit_ms_ = 0;
      else if (pf_loop_t_ != clock::time_point{}) pf_credit_ms_ = std::min(pf_credit_ms_ + pf_share * dsec(pf_now - pf_loop_t_).count() * 1e3, 250.0);
      pf_loop_t_ = pf_now;
      const bool pf_hold = pf_shared && pf_credit_ms_ < 0;
      // --max-decode-gap-ms: whole-chunk calls in parts of G less the decode step (pfplan::part_ms); else the model's part length
      const bool gap_on = cfg_.max_decode_gap_ms > 0;
      // (without it: prefill_part_budget_ms, prefill_part_ms or the recent decode step when that is longer)
      const double part_target = gap_on ? pfplan::part_ms(cfg_.max_decode_gap_ms, dec_step_ms_) : prefill_part_budget_ms();
      // A prompt's input work (its images' encode) runs beside decoding streams in parts, else whole. A part is about
      // prefill_part_ms; where the loop's prefill is sized by --max-num-batched-tokens (not the TP4 whole-call parts) it
      // is at least the time of the call that budget gives that prompt, so an image takes the loop's share a text call
      // takes: the budget is the one knob for both.
      auto inputs_budget = [&](const Req *q) {
        if (!decoding || part_target <= 0) return 0.0;
        double ms = part_target;
        if (q && pfp.step_tokens > 0 && !m_.prefill_long_parts() && !gap_on) {
          const pfplan::Waiter w{q->prompt.size(), q->prompt.size() - q->prefilled, 0, 0};
          const int n = std::min(std::max(1, m_.prefill_chunk()), pfplan::rows_cap(pfp, w, dec_rows));
          const auto [fa, fb] = pf_fit();
          ms = std::max(ms, fa + fb * n);
        }
        return ms;
      };
      const Req *in_req = nullptr;
      if (in_pend_)
        for (const auto &a : active_)
          if (a->id == in_pend_->id) in_req = a.get();
      try {  // (util::WireTimeoutError: this call's requests are computed again; body not re-indented)
      if (pf_hold) {
      } else if (in_pend_) {
        inputs_part(inputs_budget(in_req));  // the next part of a prompt's input work (the call starts in a later loop)
      } else if (pf_pend_.active && !pf_pend_.group.empty()) {
        if (!pf_pend_.finished) {  // the next part (all the rest once nothing decodes)
          const auto ta = clock::now();
          pf_pend_.finished = m_.prefill_advance(decoding ? pf_pend_.layers : m_.prefill_layers());
          pf_pend_.ms += dsec(clock::now() - ta).count() * 1e3;
          ++pf_pend_.parts;
        }
        if (pf_pend_.finished) {
          pf_pend_.active = false;
          finish_group();
        }
      } else if (pf_pend_.active) {
        // the next part of a split call (all the rest once nothing decodes)
        size_t i = active_.size();
        for (size_t k = 0; k < active_.size(); ++k)
          if (active_[k]->id == pf_pend_.id) i = k;
        if (i == active_.size()) throw std::logic_error("batch engine: a split prefill call lost its request");
        const auto ta = clock::now();
        const bool fin = m_.prefill_advance(decoding ? pf_pend_.layers : m_.prefill_layers());
        pf_pend_.ms += dsec(clock::now() - ta).count() * 1e3;
        const bool part_log = util::dbg::take(util::dbg::pf_log);  // each part of a split call
        if (part_log)
          std::fprintf(stderr, "pf-part at %.1f took %.1f ms%s\n", std::chrono::duration<double, std::milli>(ta.time_since_epoch()).count(),
                       dsec(clock::now() - ta).count() * 1e3, fin ? " (last)" : "");
        ++pf_pend_.parts;
        if (fin) {
          pf_pend_.active = false;
          complete(i, pf_pend_.n, pf_pend_.depth, false, pf_pend_.fit, pf_pend_.t0, pf_pend_.ms, pf_pend_.parts);
        }
      } else if (best < active_.size() && inputs_wait(*active_[best], inputs_budget(active_[best].get()))) {
        // its prompt's input work began in parts: the call starts once it is done
      } else if (best < active_.size()) {
        const size_t i = best;
        Req &r = *active_[i];
        try {
        const bool rows_lp = r.params.prompt_logprobs >= 0 && !r.resumed;  // a resumed prompt sent them already
        const int L = m_.prefill_layers();
        // whole calls in parts for every prompt (StepModel:prefill_long_parts)
        const bool long_parts = decoding && !rows_lp && part_target > 0 && L > 1 && (m_.prefill_long_parts() || gap_on);
        // the next call of a request: its rows (the call it runs alone: who else waits changes nothing)
        auto call_rows = [&](const Req &q, bool lp_rows) {
        const bool lp_long = decoding && !lp_rows && part_target > 0 && L > 1 && (m_.prefill_long_parts() || gap_on);
        int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(m_.prefill_chunk()), q.prompt.size() - q.prefilled));
        // beside decoding streams: --max-num-batched-tokens (the loop's token budget less the decode rows) when set, else
        // the time budget --prefill-stall-ms; a prompt past --long-prefill-token-threshold takes at most that many rows
        if (decoding && lp_long && gap_on && pfp.long_threshold > 0) {  // the gap mode keeps a long prompt's call cap (not the token budget)
          pfplan::Policy tp = pfp;
          tp.step_tokens = 0;
          const pfplan::Waiter w{q.prompt.size(), q.prompt.size() - q.prefilled, 0, 0};
          n = std::min(n, pfplan::rows_cap(tp, w, dec_rows));
        }
        if (decoding && !lp_long) {
          const pfplan::Waiter w{q.prompt.size(), q.prompt.size() - q.prefilled, 0, 0};
          n = std::min(n, pfplan::rows_cap(pfp, w, dec_rows));
          if (pfp.step_tokens <= 0) n = std::min(n, budget_rows());
        }
        if (decoding && !lp_long) {
          // a budgeted call keeps the model's alignment rule too (a multiple of it, no tail under it left behind): the model's
          // calls of fewer rows run another GDN path (the chunked scan needs 64-row chunks), which gives other bits than
          // one call
          const int64_t al = std::max(1, m_.prefill_budget_align()), rem = static_cast<int64_t>(q.prompt.size() - q.prefilled);
          int64_t nn = n;
          if (al > 1 && nn < rem) {
            nn = std::max(al, nn / al * al);
            if (nn >= rem) nn = rem;
            else if (rem - nn < al) nn = rem - al >= al ? (rem - al) / al * al : rem;
          }
          n = static_cast<int>(nn);
        }
        if (!decoding) {
          n = pf_call_rows(q);
        } else {
          const int64_t p = static_cast<int64_t>(q.prefilled);
          // a call ends where a waiting request continues from (pc_leader), and at the request's cut, unless the model
          // snapshots inside a call (below)
          const int64_t min_rows = m_.prefill_min_rows(), least = std::max<int64_t>(min_rows, 1);
          if (const int64_t h = q.share_cut; h - p >= least && h < p + n && !pc_inside(q)) n = static_cast<int>(h - p);
          if (const int64_t a = pc_cut(q); a - p >= least && a < p + n && !pc_inside(q)) n = static_cast<int>(a - p);
          if (const int64_t hc = pc_head(q); hc - p >= least && hc < p + n) n = static_cast<int>(hc - p);
          // no rest under prefill_min_rows, as in pf_call_rows (the cuts leave that many)
          if (const int64_t rem = static_cast<int64_t>(q.prompt.size()) - p; min_rows > 0 && rem > n && rem - n < min_rows)
            n = static_cast<int>(std::max<int64_t>((rem - min_rows) / min_rows * min_rows, 1));
        }
        return n;
        };
        const int n = call_rows(r, rows_lp);
        // the position a request's call of nq rows captures a snapshot at (-1: none)
        auto arm_pos = [&](const Req &q, int nq) -> int64_t {
          if (!pc_inside(q)) return -1;
          const int64_t lo = static_cast<int64_t>(q.prefilled), hi = lo + nq, a = pc_cut(q), h = q.share_cut;
          return h > lo && h < hi ? h : a > lo && a < hi ? a : -1;
        };
        // a cut inside this call: the model captures its snapshot there
        // One position per call: where a waiting request continues from (pc_leader) before the request's own cut. The
        // call itself is the one the request runs alone, so its rows do not depend on who waits for it.
        // EngineConfig::prefill_merge: the other waiting prompts whose whole remaining prompt is the one
        // call they would run alone, with nothing captured inside it, share this call when the model says each may
        // (StepModel::prefill_mergeable); the members' rows are their own calls', so a reply does not depend on who waited.
        std::vector<std::pair<size_t, int>> grp;  // (active index, rows), the best request first
        int grp_rows = 0;                         // the call's rows with the padding
        if (const int mmax = std::min(cfg_.prefill_merge, m_.prefill_merge_max()); mmax > 1 && !rows_lp) {
          auto whole = [&](const Req &q, int nq) {
            return static_cast<size_t>(nq) == q.prompt.size() - q.prefilled && arm_pos(q, nq) < 0 && m_.prefill_mergeable(q.slot, q.prompt.data() + q.prefilled, nq);
          };
          if (whole(r, n)) {
            std::vector<size_t> cand;
            for (size_t k = 0; k < active_.size(); ++k)
              if (k != i && !leaves(k) && active_[k]->prefilled < active_[k]->prompt.size() && !(active_[k]->params.prompt_logprobs >= 0 && !active_[k]->resumed)) cand.push_back(k);
            std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
              return pfplan::shorter(waiter(*active_[a]), a, waiter(*active_[b]), b);  // the order the calls of one take
            });
            const int pad = std::max(1, m_.prefill_merge_pad()), cap = m_.prefill_merge_rows();
            int total = n;
            grp.push_back({i, n});
            for (size_t k : cand) {
              if (static_cast<int>(grp.size()) >= mmax) break;
              const Req &q = *active_[k];
              const int nq = call_rows(q, false);
              const int at = (total + pad - 1) / pad * pad;
              if (at + nq > cap || !whole(q, nq)) continue;
              grp.push_back({k, nq});
              total = at + nq;
            }
            if (grp.size() < 2 || total > cap) grp.clear();
            grp_rows = total;
          }
        }
        r.snap_armed = -1;
        if (const int64_t arm = arm_pos(r, n); arm > 0) {
          m_.snap_arm(r.slot, arm);
          r.snap_armed = arm;
        }
        const auto t0 = clock::now();
        const auto fit = pf_fit();
        const size_t depth = r.prefilled;
        const size_t end = r.prefilled + static_cast<size_t>(n);
        const int32_t next = end < r.prompt.size() ? r.prompt[end] : -1;
        r.pf_served = ++pf_seq_;
        r.pf_t = t0;
        for (const auto &g : grp) {
          active_[g.first]->pf_served = pf_seq_;
          active_[g.first]->pf_t = t0;
        }
        pf_long_last_ = r.prompt.size() - r.prefilled > pfplan::kSmallRows;  // the call's first request says whose turn it was
        // with prompts taking turns the next call is likely another prompt's: no read-ahead hint for this one's
        const bool turns = pfp.max_partial > 1 && std::count_if(active_.begin(), active_.end(), [](const auto &a) { return a->prefilled < a->prompt.size(); }) > 1;
        // the next call's tokens (at most a chunk), so the model can read ahead what they need while this call runs
        if (grp.empty() && end < r.prompt.size() && !turns)
          m_.prefill_ahead(r.slot, r.prompt.data() + r.prefilled, n, r.prompt.data() + end,
                           static_cast<int>(std::min<size_t>(static_cast<size_t>(std::max(1, m_.prefill_chunk())), r.prompt.size() - end)));
        // while others decode, a prompt prefilled in this one call (a short prompt) whose call
        // is predicted longer than part_ms runs in parts of whole layers, a decode step between
        // them (bit-identical to one call). Longer prompts keep their stall-budget calls whole.
        int parts = 1;
        if (decoding && !rows_lp && part_target > 0 && L > 1 && (long_parts || (r.prefilled == 0 && end == r.prompt.size())))
          parts = pfplan::parts(fit.first + fit.second * n, part_target, L);
        if (!grp.empty()) {  // one call for the group, in parts while others decode
          const int total = grp_rows;
          int gparts = 1;
          if (decoding && part_target > 0 && L > 1)
            gparts = pfplan::parts(fit.first + fit.second * total, part_target, L);
          pf_pend_ = PfPending{};
          pf_pend_.active = true;
          pf_pend_.id = r.id;
          pf_pend_.n = total;
          pf_pend_.layers = (L + gparts - 1) / gparts;
          pf_pend_.fit = fit;
          pf_pend_.t0 = t0;
          std::vector<StepModel::PrefillSeg> segs;
          for (const auto &[k, nq] : grp) {
            Req &q = *active_[k];
            q.snap_armed = -1;
            pf_pend_.group.push_back(PfPending::Member{q.id, nq, q.prefilled});
            segs.push_back(StepModel::PrefillSeg{q.slot, q.prompt.data() + q.prefilled, nq, -1});
          }
          m_.prefill_begin_many(segs);
          pf_pend_.finished = m_.prefill_advance(std::max(1, pf_pend_.layers));
          pf_pend_.ms = dsec(clock::now() - t0).count() * 1e3;
          pf_pend_.parts = 1;
          if (pf_pend_.finished) {
            pf_pend_.active = false;
            finish_group();
          }
        } else if (parts > 1) {
          pf_pend_ = PfPending{};
          pf_pend_.active = true;
          pf_pend_.id = r.id;
          pf_pend_.n = n;
          pf_pend_.depth = depth;
          pf_pend_.layers = (L + parts - 1) / parts;
          pf_pend_.fit = fit;
          pf_pend_.t0 = t0;
          m_.prefill_begin(r.slot, r.prompt.data() + r.prefilled, n, next);
          const bool fin = m_.prefill_advance(pf_pend_.layers);
          pf_pend_.ms = dsec(clock::now() - t0).count() * 1e3;
          if (util::dbg::take(util::dbg::pf_log))  // each part of a split call
            std::fprintf(stderr, "pf-part at %.1f took %.1f ms (first)\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), pf_pend_.ms);
          pf_pend_.parts = 1;
          if (fin) {
            pf_pend_.active = false;
            complete(i, n, depth, false, fit, t0, pf_pend_.ms, 1);
          }
        } else {
        if (rows_lp && m_.device_logprobs()) {
          const size_t base = r.prefilled;
          const int k = r.params.prompt_logprobs;
          // row j scores prompt token base + j + 1 (the last prompt row scores the first output: none)
          std::vector<int32_t> tg(static_cast<size_t>(n), -1);
          for (int j = 0; j < n; ++j) {
            const size_t p = base + static_cast<size_t>(j) + 1;
            if (p < r.prompt.size()) tg[static_cast<size_t>(j)] = media_lp(r.prompt[p]);
          }
          std::vector<TokenLogprob> all(static_cast<size_t>(n));
          // one many-row head per chunk when the model has it, else a head per 4-row group
          if (m_.prefill_row_logprobs(r.slot, r.prompt.data() + r.prefilled, n, next, tg.data(), k, all.data())) {
            for (int j = 0; j < n; ++j)
              if (tg[static_cast<size_t>(j)] >= 0) r.prompt_lps[base + static_cast<size_t>(j) + 1] = std::move(all[static_cast<size_t>(j)]);
          } else {
          std::vector<int32_t> t;
          std::vector<TokenLogprob> lps;
          m_.prefill_each(r.slot, r.prompt.data() + r.prefilled, n, next, [&](int row0, int rows) {
            t.assign(tg.begin() + row0, tg.begin() + row0 + rows);
            lps.assign(static_cast<size_t>(rows), TokenLogprob{});
            m_.row_logprobs(rows, t.data(), k, lps.data());
            for (int j = 0; j < rows; ++j)
              if (t[static_cast<size_t>(j)] >= 0) r.prompt_lps[base + static_cast<size_t>(row0 + j) + 1] = std::move(lps[static_cast<size_t>(j)]);
          });
          }
        } else if (rows_lp) {
          const size_t base = r.prefilled;
          const int k = r.params.prompt_logprobs;
          m_.prefill_rows(r.slot, r.prompt.data() + r.prefilled, n, next, [&](int row0, int rows, const float *lg) {
            // row j's logits score prompt token base + j + 1 (the last prompt row scores the first output)
            parallel(static_cast<size_t>(rows), [&](size_t j) {
              const size_t p = base + static_cast<size_t>(row0) + j + 1;
              if (p < r.prompt.size() && media_lp(r.prompt[p]) >= 0)
                Sampler::raw_logprobs(lg + j * static_cast<size_t>(m_.vocab()), m_.vocab(), media_lp(r.prompt[p]), k, r.prompt_lps[p]);
            });
          });
        } else {
          m_.prefill(r.slot, r.prompt.data() + r.prefilled, n, next);
        }
        complete(i, n, depth, rows_lp, fit, t0, dsec(clock::now() - t0).count() * 1e3, 1);
        }
        } catch (const util::KvCapacityError &ex) {
          // The model refused this request's call before it touched the device: the slot's position + the call's rows are past
          // the slot's KV. One request's error, never the server's (it used to escape the engine thread: std::terminate).
          m_.prefill_abort();
          pf_pend_ = PfPending{};
          if (!r.no_cache && static_cast<int64_t>(r.prompt.size()) < m_.capacity()) {
            // The prompt itself fits (admission checked), so the slot's state was ahead of what the engine thought (a cached
            // prefix it continued from): drop what the slot held and run the request again from token 0, no cache. The
            // preempted-request path (step 5) takes it back to the waiting list and places it afresh.
            std::fprintf(stderr, "engine: request %llu: %s; its prompt has %zu tokens and fits, so it runs again from token 0 without the prefix cache\n",
                         static_cast<unsigned long long>(r.id), ex.what(), r.prompt.size());
            pc_free_snaps(r.slot);
            SlotCache &c = pc_[static_cast<size_t>(r.slot)];
            c.hist.clear();
            c.live = -1;
            c.pend = -1;
            if (kv_shared_) m_.kv_release(r.slot);
            r.no_cache = true;
            r.preempt = true;
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.kv_state_retries++;
          } else {
            // It cannot fit even from token 0: it ends alone, with the counts; its slot and pages go back (Finish::error: its state is
            // not trusted, pc_park drops it); every other request goes on.
            r.aborted = true;
            Event e;
            e.id = r.id;
            e.finish = Finish::error;
            e.error_status = 400;
            e.error = "This model's maximum context length is " + std::to_string(m_.capacity()) + " tokens per request. Your prompt has " +
                      std::to_string(r.prompt.size()) + " tokens (" + std::to_string(r.prefilled) + " already prefilled; the next call of " +
                      std::to_string(ex.rows()) + " rows starts at position " + std::to_string(ex.pos()) + "), which does not fit.";
            std::fprintf(stderr, "engine: request %llu failed alone: %s\n", static_cast<unsigned long long>(r.id), ex.what());
            events_.push_back(std::move(e));
            done.push_back({i, Finish::error});
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.kv_capacity_errors++;
          }
        }
      }
      } catch (const util::WireTimeoutError &x) {
        wire_recover(x, done);
      }
      if (pf_shared && !pf_hold) pf_credit_ms_ -= dsec(clock::now() - pf_now).count() * 1e3;
    }

    // 4. one decode step over every request with a token to feed
    try {  // (util::WireTimeoutError: the step's requests are computed again)
      std::vector<size_t> dec;
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        const bool finished = std::any_of(done.begin(), done.end(), [&](const auto &d) { return d.first == i; });
        // a request whose prompt completed above joins this step: its first token went out
        // early and its first drafts were made for this step.
        if (!finished && !r.preempt && r.prefilled == r.prompt.size() && r.next >= 0 &&
            !std::any_of(events_.begin(), events_.end(), [&](const Event &e) { return e.id == r.id; }))
          dec.push_back(i);
      }
      if (!dec.empty()) dec = kv_ensure(dec, done);  // the step's pages (a shared pool may preempt)
      if (!dec.empty() && m_.draft_depth(1) > 0) {
        const auto t0 = clock::now();
        spec_step(dec, done, gen_add);
        step_ms_.push_back(dsec(clock::now() - t0).count() * 1e3);
        note_step_ms(step_ms_.back());
        step_add.observe(step_ms_.back() * 1e-3);
        if (cfg_.max_decode_gap_ms > 0) dec_step_ms_ += 0.2 * (step_ms_.back() - dec_step_ms_);
        last_step_end_ = clock::now();
      } else if (!dec.empty()) {
        std::vector<int> slots;
        std::vector<int32_t> toks;
        bool host = false;
        for (size_t i : dec) {
          slots.push_back(active_[i]->slot);
          toks.push_back(active_[i]->next);
          host |= active_[i]->host;
        }
        const auto t0 = clock::now();
        m_.step(slots, toks.data());
        const int rows = static_cast<int>(dec.size());
        for (size_t i : dec) {
          RequestFacts &fx = active_[i]->fx;
          ++fx.decode_steps;
          ++fx.decode_rows_own;
          fx.decode_rows_batch += static_cast<uint64_t>(rows);
        }
        int cand_T = 0;  // the candidates' T and the rows' masks while the cards run the step
        bool masks = false;
        if (host) {
          std::vector<const Req *> hr;
          for (size_t i : dec) hr.push_back(active_[i].get());
          cand_T = cands_for(hr);
          if (cand_T > 0 && m_.cand_masks()) {
            std::vector<Req *> rq;
            std::vector<int> one(static_cast<size_t>(rows), 1), at(static_cast<size_t>(rows));
            for (int k = 0; k < rows; ++k) {
              Req *q = active_[dec[static_cast<size_t>(k)]].get();
              rq.push_back(q->constraint ? q : nullptr);
              at[static_cast<size_t>(k)] = k;
            }
            masks = step_masks(rq, one, at, toks.data(), std::vector<const int *>(static_cast<size_t>(rows), nullptr), rows);
          }
        }
        std::vector<int32_t> dev(static_cast<size_t>(rows));
        m_.picks(rows, dev.data());
        const int frame_width = m_.frame_width();
        std::vector<int32_t> frames(static_cast<size_t>(rows) * static_cast<size_t>(std::max(0, frame_width)));
        if (frame_width > 0) m_.step_frames(rows, frames.data());
        const bool step_log = util::dbg::take(util::dbg::pf_log);  // the steps beside the calls
        if (step_log)
          std::fprintf(stderr, "step at %.1f rows %d took %.1f ms\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), rows,
                       dsec(clock::now() - t0).count() * 1e3);
        int cn = 0;  // candidate rows (cands_for), 0 = full rows
        if (host) {
          if (cand_T > 0) cand_T_ = cand_T, cn = cands_masked(rows, cand_T, masks);
          else m_.logits(rows, logits_);
        }
        std::vector<Pick> pk(static_cast<size_t>(rows));
        std::vector<Pick> hp;  // the host rows
        for (int k = 0; k < rows; ++k) {
          Pick &p = pk[static_cast<size_t>(k)];
          p.r = active_[dec[static_cast<size_t>(k)]].get();
          p.tok = dev[static_cast<size_t>(k)];
          if (p.r->host && cn > 0) {
            p.cid = cand_ids_.data() + static_cast<size_t>(k) * cn;
            p.cval = cand_vals_.data() + static_cast<size_t>(k) * cn;
            p.cn = cn;
            p.cmasked = row_masked_[static_cast<size_t>(k)] != 0;
          } else if (p.r->host) {
            p.row = logits_.data() + static_cast<size_t>(k) * static_cast<size_t>(m_.vocab());
          }
        }
        for (auto &p : pk)
          if (p.r->host) hp.push_back(std::move(p));
        sample_rows(hp);
        if (cn > 0 && std::any_of(hp.begin(), hp.end(), [](const Pick &p) { return p.tok < 0; })) {
          // a kept set left empty (every candidate -inf, nothing drawn): those rows on the full row (sample())
          m_.logits(rows, logits_);
          std::vector<Pick> again;
          std::vector<size_t> at;
          for (size_t h = 0, k = 0; k < pk.size(); ++k) {
            if (!pk[k].r->host) continue;
            if (hp[h].tok < 0) {
              Pick p = std::move(hp[h]);
              p.cn = 0;
              p.row = logits_.data() + k * static_cast<size_t>(m_.vocab());
              again.push_back(std::move(p));
              at.push_back(h);
            }
            ++h;
          }
          sample_rows(again);
          for (size_t i = 0; i < at.size(); ++i) hp[at[i]] = std::move(again[i]);
        }
        for (size_t k = 0, h = 0; k < pk.size(); ++k)
          if (pk[k].r->host) pk[k] = std::move(hp[h++]);
        {  // device logprobs of the greedy rows that want them, and of the sampled candidate rows' draws
          std::vector<const Req *> lr(pk.size(), nullptr);
          std::vector<int32_t> lt(dev);
          bool any = false;
          for (size_t k = 0; k < pk.size(); ++k)
            if (pk[k].r->params.logprobs >= 0 && (!pk[k].r->host || (pk[k].cn > 0 && !pk[k].has_lp))) lr[k] = pk[k].r, lt[k] = pk[k].tok, any = true;
          if (any) {
            std::vector<TokenLogprob> lps;
            device_lps(lr, lt.data(), lps);
            for (size_t k = 0; k < pk.size(); ++k)
              if (lr[k]) {
                pk[k].lp = std::move(lps[k]);
                pk[k].has_lp = true;
              }
          }
        }
        step_ms_.push_back(dsec(clock::now() - t0).count() * 1e3);
        note_step_ms(step_ms_.back());
        step_add.observe(step_ms_.back() * 1e-3);
        if (cfg_.max_decode_gap_ms > 0) dec_step_ms_ += 0.2 * (step_ms_.back() - dec_step_ms_);
        last_step_end_ = clock::now();
        std::vector<Event> now;  // the going requests' tokens at once (a finish at the iteration's end)
        for (int k = 0; k < rows; ++k) {
          Pick &p = pk[static_cast<size_t>(k)];
          Req &r = *p.r;
          r.pos += 1;
          Event e;
          e.id = r.id;
          if (frame_width > 0) {
            const auto first = frames.begin() + static_cast<std::ptrdiff_t>(k) * frame_width;
            e.frame.assign(first, first + frame_width);
          }
          const bool th_forced = think_pending(r);  // the row's pick gives way to an armed thinking close
          const int32_t th_tok = think_take(r, p.tok);
          p.tok = th_tok;
          const Finish f = emit(r, th_tok, p.has_lp ? &p.lp : nullptr, e, th_forced);
          if (f == Finish::none && think_due(r)) think_cut(r);
          ++gen_add;
          e.finish = f;
          if (f == Finish::none) {
            now.push_back(std::move(e));
          } else {
            events_.push_back(std::move(e));
            done.push_back({dec[static_cast<size_t>(k)], f});
          }
        }
        publish_early(now);
      }
    } catch (const util::WireTimeoutError &x) {
      wire_recover(x, done);
    }

    // The expert exchange's rounds in this loop's step tail: every request running through it went through them, and their host
    // time is the stall it saw (RequestFacts). Read before the retirements below, so a request that ends in this loop has them.
    {
      const ExpertExchangeInfo xi = m_.expert_exchange();
      if (xi.on && (xi.rounds > xchg_seen_.rounds || xi.host_s > xchg_seen_.host_s)) {
        const uint32_t dr = static_cast<uint32_t>(xi.rounds - std::min(xi.rounds, xchg_seen_.rounds));
        const uint32_t dw = static_cast<uint32_t>(xi.swaps - std::min(xi.swaps, xchg_seen_.swaps));
        const double dh = std::max(0.0, xi.host_s - xchg_seen_.host_s);
        for (auto &a : active_) {
          a->fx.exchange_rounds += dr;
          a->fx.exchange_swaps += dw;
          a->fx.exchange_stall_s += dh;
        }
      }
      xchg_seen_ = xi;
    }
    recover_late(done);  // (a preempted member's call)

    // 5. retire (highest index first so the others stay valid), stats, hand off; the preempted requests leave
    //    their slots for resume_ (the same pass, so every index stays valid)
    {
      std::vector<std::pair<size_t, int>> out;  // (index, 0 retire / 1 preempted)
      for (const auto &d : done) out.push_back({d.first, 0});
      for (size_t i = 0; i < active_.size(); ++i)
        if (active_[i]->preempt) out.push_back({i, 1});
      std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
      std::vector<std::unique_ptr<Req>> pre;
      for (const auto &[i, kind] : out) {
        if (kind == 0) {
          const auto f = std::find_if(done.begin(), done.end(), [&](const auto &d) { return d.first == i; })->second;
          retire(i, f);
          continue;
        }
        auto r = std::move(active_[i]);
        active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
        ++r->fx.preemptions;
        r->preempt = false;
        if (r->paused) {  // it waits on its slot, its drafts and position as they are
          pre.push_back(std::move(r));
          continue;
        }
        free_slots_.push_back(r->slot);  // its pages went back in kv_ensure
        m_.steer_end(r->slot, true);
        r->slot = -1;
        if (r->generated > 0) {  // recompute the prompt + every emitted token; the next token then comes from that prefill
          r->prompt.resize(r->prompt_len);
          r->prompt.insert(r->prompt.end(), r->out.begin(), r->out.end());
          r->resumed = true;
        }
        r->prompt_lps.clear();
        if (!r->resumed && r->params.prompt_logprobs >= 0) {  // preempted inside its prompt: they are computed again
          r->prompt_lps.resize(r->prompt.size());
          r->prompt_lps[0].logprob = std::numeric_limits<float>::quiet_NaN();
        }
        r->prefilled = 0;
        r->pos = 0;
        r->drafts.clear();
        r->tree.clear();
        pre.push_back(std::move(r));
      }
      // oldest admitted resumes first
      std::sort(pre.begin(), pre.end(), [](const auto &a, const auto &b) { return a->t_admit < b->t_admit; });
      for (auto &r : pre) resume_.push_back(std::move(r));
      if (!pre.empty()) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.preemptions += pre.size();
        stats_.waiting += static_cast<uint32_t>(pre.size());
        stats_.running = static_cast<uint32_t>(active_.size());
      }
    }
    if (kv_shared_) kv_stats();
    if (pc_on_) pc_stats();
    const PleCacheInfo ple_cache = m_.ple_cache();
    const ExpertExchangeInfo expert_exchange = m_.expert_exchange();
    const GraphCacheInfo graph_cache = m_.graph_cache();
    std::shared_ptr<const ExpertStoreInfo> expert_store = m_.expert_store();
    const auto wire_timeouts = m_.wire_timeouts();
    {
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.wire_timeouts.assign(wire_timeouts.begin(), wire_timeouts.end());
      stats_.ple_cache = ple_cache;
      stats_.expert_exchange = expert_exchange;
      stats_.graph_cache = graph_cache;
      stats_.expert_store = std::move(expert_store);
      ++stats_.steps;
      stats_.prompt_tokens += prompt_add;
      stats_.prompt_tokens_computed += computed_add;
      stats_.prompt_src_compute += src_compute_add;
      stats_.prompt_src_local += src_local_add;
      stats_.prompt_src_external += src_ext_add;
      if (computed_add + gen_add > 0) stats_.iteration_tokens.observe(static_cast<double>(computed_add + gen_add));
      stats_.waiting_deferred = static_cast<uint32_t>(std::count_if(waiting_.begin(), waiting_.end(), [](const Submit &w) { return w.held; }));
      stats_.inter_token.merge(itl_add_);
      itl_add_ = InterTokenHistogram{};
      stats_.lookup_sync.merge(lookup_sync_add_);
      lookup_sync_add_ = LookupSyncHistogram{};
      stats_.lookup_async.merge(lookup_async_add_);
      lookup_async_add_ = LookupAsyncHistogram{};
      stats_.generation_tokens += gen_add;
      merge(stats_.ttft, ttft_add);
      merge(stats_.prefill_time, prefill_add);
      stats_.decode_step.merge(step_add);
      stats_.drafter_step.merge(draft_add_);
      draft_add_ = StepHistogram{};
      publish_slots();
    }
    log_gen_tokens_ += gen_add;
    if (!events_.empty() && sink_) sink_->on_events(events_.data(), events_.size());
  ++itl_epoch_;

    if (cfg_.log_interval_s > 0) {
      const auto now = clock::now();
      if (dsec(now - log_at_).count() >= cfg_.log_interval_s && (!step_ms_.empty() || log_prefill_tokens_)) {
        std::vector<double> v = step_ms_;
        std::sort(v.begin(), v.end());
        char kvs[96] = "", khs[128] = "", pcs[320] = "";
        const auto st = stats();
        if (kv_shared_)
          std::snprintf(kvs, sizeof kvs, "; KV pool %lld / %lld tokens used, %llu preemptions", static_cast<long long>(st.kv_used_tokens),
                        static_cast<long long>(st.kv_pool_tokens), static_cast<unsigned long long>(st.preemptions));
        if (st.kv_host_tokens > 0)
          std::snprintf(khs, sizeof khs, "; in host memory %lld / %lld tokens, %llu moved out, %llu back, %llu dropped", static_cast<long long>(st.kv_host_used_tokens),
                        static_cast<long long>(st.kv_host_tokens), static_cast<unsigned long long>(st.kv_host_moves_out),
                        static_cast<unsigned long long>(st.kv_host_moves_in), static_cast<unsigned long long>(st.kv_host_drops));
        if (pc_on_)  // 
          std::snprintf(pcs, sizeof pcs, "; prefix cache %llu / %llu prompt tokens hit, %u snapshots", static_cast<unsigned long long>(st.prefix_hits),
                        static_cast<unsigned long long>(st.prefix_queries), st.prefix_snapshots);
        if (pc_on_ && spill_on_) {  // the offload tier's counters in the periodic line (a resume that missed was invisible before)
          const size_t used = std::strlen(pcs);
          std::snprintf(pcs + used, sizeof pcs - used, "; kv offload %llu saves, %llu reloads, %llu prompt tokens from the fs tier, %.1f GiB on disk",
                        static_cast<unsigned long long>(st.spill_saves), static_cast<unsigned long long>(st.spill_restores),
                        static_cast<unsigned long long>(st.external_prefix_hits), static_cast<double>(st.spill_bytes) / 1073741824.0);
        }
        // host RAM: a growing RSS shows up here long before the kernel's OOM killer ends the process (exit 137, no log)
        char hms[96] = "";
        const util::HostMem hm = util::host_mem();
        if (hm.ok)
          std::snprintf(hms, sizeof hms, "; host RSS %.1f GiB, %.1f / %.1f GiB free", static_cast<double>(util::self_rss()) / 1073741824.0,
                        static_cast<double>(hm.available) / 1073741824.0, static_cast<double>(hm.total) / 1073741824.0);
        std::fprintf(stderr, "engine: %zu running, %zu waiting; %zu decode steps median %.2f ms p90 %.2f; prefill %llu tokens in %llu calls at %.0f tok/s%s%s%s%s\n",
                     active_.size(), waiting_.size() + resume_.size(), v.size(), v.empty() ? 0.0 : v[v.size() / 2],
                     v.empty() ? 0.0 : v[std::min(v.size() - 1, v.size() * 9 / 10)],
                     static_cast<unsigned long long>(log_prefill_tokens_), static_cast<unsigned long long>(log_prefill_calls_),
                     log_prefill_s_ > 0 ? static_cast<double>(log_prefill_tokens_) / log_prefill_s_ : 0.0, kvs, khs, pcs, hms);
        if (const std::string note = m_.status_note(v.empty() ? 0.0 : v[v.size() / 2], log_gen_tokens_); !note.empty())
          std::fprintf(stderr, "engine: %s\n", note.c_str());
        step_ms_.clear();
        log_prefill_tokens_ = 0;
        log_gen_tokens_ = 0;
        log_prefill_s_ = 0;
        log_prefill_calls_ = 0;
        log_at_ = now;
      }
    }
    } catch (const std::exception &e) {
      if (!m_.recover(e)) throw;
      fail_active(e.what());
    }
  }
}

}  // namespace xenithium::core
