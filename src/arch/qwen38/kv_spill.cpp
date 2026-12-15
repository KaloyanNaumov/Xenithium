// Xenithium · qwen38 KV offloading: the CPU primary tier (a pinned host pool, ram_tier_init) and the file-system tier
// (model/kv_spill.hpp; the server's --kv-offloading-size and the `fs` secondary tier of --kv-transfer-config). The two
// share one store and one record format: with the pool a record is written to arena slots through the same Out / In as a
// file, on the engine thread (a host memcpy per bounce, no fsync); a record the pool gives up goes to the directory when
// one is configured. What follows speaks of "the tier" and a record's bytes; where it says file, the pool is the same code.
//
// The prefix cache's RAM tier (prefix.cpp) holds a sequence's state outside its KV pages in pinned host memory. When
// the batch engine gives that state up - a parked sequence whose KV pages were handed to another request, a preempted
// request, an evicted cache entry - the bytes go to a directory on NVMe and the tokens behind them stay in the engine's
// Tier-2 index (core/batch_engine.cpp). The next turn whose prompt starts with those tokens reads the bytes back onto a
// slot and prefills only its new tail, instead of the whole prompt from token 0.
//
// Standard file I/O only: the store does open / write / fsync / rename, one file per record. Nothing is registered with
// the driver and nothing lives in /dev/shm (the store refuses such a directory), so the tier costs no pinned memory
// beyond the one bounce buffer here, and every file is a plain file another process can read after a restart.
//
// Two record kinds per spilled sequence:
//   kSnapshot - the snapshot's host bytes: the PLE n-gram context, then each card's snapshot pieces in snap_pieces()
//     order. pos / rope_delta / gdn_par and the card count ride in the header's own fields, so the record applies to a
//     slot exactly as snap_restore does.
//   kSlotKv   - the slot's KV page image for positions [0, tokens): for every card, every QSA layer's page buffers in
//     the fork's order (k, v, ks, vs, kc, then the drafter layer's), page by page in LOGICAL order. Physical page
//     numbers are not stored: a resume writes the bytes into whatever pages the destination slot holds, in the same
//     order, which is what makes a record portable across slots and across a pool that has moved pages around since.
//
// Device bytes move through one pinned bounce buffer, copied on that card's compute queue and waited on before the
// bytes go to the file, so what lands on disk is what the device held. A record the byte cap removed reads as a miss
// and the engine takes its cold prefill: nothing here throws, and with the store closed no part of it runs.
//
// Why batched and background (a soak test: three all-user pauses of 30-35 s while the pool shed 258K-token sessions). Every
// function here runs on the batch engine's one thread, so while a record is written no request decodes. The page-by-page path copied a
// KV image one page at a time (a ~5 KiB device copy and a queue wait per page and buffer: ~1.04 M waits for 258K tokens
// on four cards), folded its CRC a byte at a time and fsynced the 5.8 GB file before returning: 1-55.bin / 2-56.bin of
// that run took 0.47 s + 27.6 s + ~6.7 s = the 34.9 s every user waited. Now:
//   - batched copies (default; XEN_SPILL_BATCH=0 = the page-by-page path): the image's pages as runs of
//     consecutive physical pages (model::kv_spill_runs), one copy per run and buffer into a XEN_SPILL_BOUNCE_MIB (64)
//     bounce, one wait per bounce; the record's bytes are the same, in the same order. The reload is batched the same way.
//   - XEN_SPILL_ASYNC=1: the copies land in XEN_SPILL_STAGE_MIB (6144) of pinned staging chunks and a
//     model::KvSpillWriter thread writes, folds the CRC, fsyncs, renames and applies the cap; the engine thread only
//     waits when every chunk is queued. A reload or a drop of a record still being written waits for it first.
//   - a line on stderr for every save or reload that held the engine thread over 1 s (all of them with XEN_SPILL_LOG).
//   - the transfer counters of vLLM's offloading metrics (KvOffloadIo, spill_io()): bytes and seconds of the device
//     copies (GPU <-> the offload buffers) and of the file I/O (offload buffers <-> the tier), cumulative.
//
// Also:
//   - keys come from the store (KvSpill::next_key(): above every key in the directory it swept), not from a counter
//     that restarted at 1 over a directory still holding the last run's records;
//   - spill_init can run twice (writer stopped, staging and bounce released, store closed first); XEN_SPILL_BATCH=0
//     refuses XEN_SPILL_ASYNC=1 (the kill switch is the page-by-page path, writes on the engine thread); a pinned allocation
//     that fails is a smaller staging or a missed save, never an exception out of the boot or the engine loop
//     (fab_.alloc_host throws), and a short staging allocation gives a quarter back as headroom;
//   - spill_drop cancels a record still being written instead of waiting for its whole write and fsync, and unlinks a
//     committed one on the writer's commit thread (and the qwen38 adapter now forwards spill_drop at all: before, the
//     engine's drops never reached the model, so consumed records stayed on disk until the cap evicted them);
//   - a KV image carries its snapshot's key (Meta::companion): the cap keeps or evicts the two together, and a save
//     stops copying off the cards as soon as the writer failed on it (a full disk) or its snapshot record is gone;
//   - the staging chunk and the open record are released on every way out of a save (exceptions included).
//
// The pool's saves leave the engine thread too (spill_kv_async; XEN_SPILL_SAVE_ASYNC=0 = the synchronous save above). An eviction or a
// preemption plans the copy, gives the slot's physical pages one more holder (KvPages::hold) and queues it on a worker with its own
// pinned bounce (model::KvAsyncSave); kv_release(slot) then frees nothing the copy still reads. The worker copies the image in blocks of
// logical pages through a Level Zero copy queue of its own per card (never a compute queue: the engine thread records command graphs
// there) and writes each block at its record offset; the engine thread settles the compute queues before it queues the save; the pages a block covered go back to the
// pool on the engine thread (spill_poll, kv_reserve, kv_save_wait), and the record joins the catalog only at the end. The engine publishes
// the index entry at once; spill_ready is false until the record commits, so a request that continues it waits for that record alone. A
// request that needs pages the save still holds waits for the next block (kv_save_wait; KvOffloadIo::save_wait_s is the time it
// waited), and the engine does not evict another parked sequence for pages that are on their way back.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "xenithium/util/debug_parts.hpp"
#include <vector>

#include "model_internal.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/kv_offload_plan.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/model/kv_pages.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::qwen38 {

// The record header word that holds the card count: ONE constant for every writer and reader (spill_snapshot / spill_kv write it,
// both loaders check it), so a record kind cannot be written to one word and checked at another again.
static constexpr int kAuxCards = 2;

namespace k = xenithium::kernels;
using sp = model::KvSpill;

namespace {
// The pinned bounce buffer of the page-by-page path (XEN_SPILL_BATCH=0): one page buffer's bytes at a time (a QSA
// page is tens of KiB; the largest of the shapes this arch builds stays well under it).
constexpr size_t kSpillBounce = model::kKvSpillPageBounce;

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

bool spill_log() { return util::dbg::take(util::dbg::spill_log); }

// fab.alloc_host throws when the driver refuses (rt/l0.cpp); a spill buffer that cannot be pinned is a smaller
// staging or a missed save here, not an exception out of the server's boot (spill_init) or the engine's loop.
void *try_alloc_host(Fabric &fab, size_t bytes) {
  try {
    return fab.alloc_host(bytes);
  } catch (...) {
    return nullptr;
  }
}

// runs f on every way out of a scope (an exception from a device copy or a queue wait included).
template <class F>
struct ScopeExit {
  F f;
  ~ScopeExit() { f(); }
};
template <class F>
ScopeExit(F) -> ScopeExit<F>;
}  // namespace

uint64_t Model::spill_model_tag() const {
  // FNV-1a 64-bit over KvSpill::kVersion/kLayoutVersion, config.json, shard names/sizes/mtimes, architecture shape,
  // KV format, TP width, page size, and drafter settings so a layout change, different bake, KV type, or drafter never
  // loads an older index.bin.
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
  };
  auto mix_str = [&](const std::string &s) {
    const uint64_t len = s.size();
    mix(&len, sizeof(len));
    if (!s.empty()) mix(s.data(), s.size());
  };
  const uint16_t spill_ver = model::KvSpill::kVersion;
  const uint32_t layout_ver = model::KvSpill::kLayoutVersion;
  mix(&spill_ver, sizeof(spill_ver));
  mix(&layout_ver, sizeof(layout_ver));
  mix_str(model_dir_);
  if (!model_dir_.empty()) {
    const int cfd = ::open((model_dir_ + "/config.json").c_str(), O_RDONLY);
    if (cfd >= 0) {
      uint8_t buf[8192];
      for (;;) {
        const ssize_t r = ::read(cfd, buf, sizeof(buf));
        if (r <= 0) break;
        mix(buf, static_cast<size_t>(r));
      }
      ::close(cfd);
    }
  }
  for (const auto &sh : ck_.shards()) {
    mix_str(sh.path);
    struct stat sb {};
    if (::stat(sh.path.c_str(), &sb) == 0) {
      const int64_t sz = sb.st_size;
      const int64_t mt = sb.st_mtime;
      mix(&sz, sizeof(sz));
      mix(&mt, sizeof(mt));
    }
  }
  mix(&cfg_.vocab, sizeof(cfg_.vocab));
  mix(&cfg_.layers, sizeof(cfg_.layers));
  mix(&cfg_.hidden, sizeof(cfg_.hidden));
  mix(&cfg_.experts, sizeof(cfg_.experts));
  const uint32_t kv = static_cast<uint32_t>(opt_.kv);
  const uint32_t kvs = static_cast<uint32_t>(opt_.kv_split);
  const int32_t page = kernels::kQsaPage;
  mix(&kv, sizeof(kv));
  mix(&kvs, sizeof(kvs));
  if (opt_.qsa_index_keys != kernels::QsaIndexKeys::bf16) {  // the pages carry kc8 + kcs, not kc: a record of the other form must not load
    const uint32_t ik = static_cast<uint32_t>(opt_.qsa_index_keys);
    mix(&ik, sizeof(ik));
  }
  mix(&page, sizeof(page));
  mix(&nc_, sizeof(nc_));
  mix_str(opt_.mtp_dir);
  mix_str(opt_.dflash_dir);
  mix(&opt_.dflash_dense_bytes, sizeof(opt_.dflash_dense_bytes));
  mix(&opt_.dflash_a8, sizeof(opt_.dflash_a8));  // the drafter's ring K / V are part of a record: W8A8 writes other values
  return h;
}

core::KvOffloadIo Model::spill_io() const {
  core::KvOffloadIo io = spill_io_;
  const auto st = spill_.stats();
  if (spill_.ram() && spill_.has_fs()) {  // the pool's demotions to the directory (written by the store's writer threads)
    io.tier_write_bytes += st.demote_bytes;
    io.tier_write_s += st.demote_s;
  }
  io.backpressure_dropped += st.backpressure_drops;  // demotions dropped for want of staging or queue
  io.tier_read_bytes += st.pre_bytes;                // the read-ahead's file reads (the reload itself then copies out of memory)
  io.tier_read_s += st.pre_s;
  if (spill_writer_.running()) {  // the background writer's file time (its chunk tasks' writes, the commits' fsync and rename)
    const auto w = spill_writer_.stats();
    io.tier_write_s += (w.write_ms + w.commit_ms) / 1000.0;
    io.write_queue_records += spill_writer_.pending_records();
    io.write_staged_bytes += static_cast<uint64_t>(spill_writer_.chunks() - spill_writer_.free_chunks()) * spill_writer_.chunk_bytes();
  }
  io.saves_async = saves_async_;
  io.save_wall_s = save_wall_s_;
  io.save_wait_s = save_wait_s_;
  io.saves_inflight = saves_.size();
  const auto g = spill_.io_gauges();
  io.write_queue_records += g.write_records;
  io.write_staged_bytes += g.write_staged_bytes;
  io.read_queue_records = g.read_records;
  io.read_staged_bytes = g.read_staged_bytes;
  return io;
}

void Model::spill_purge() {
  if (!spill_.is_open()) return;
  spill_clear();
  const std::string idx = spill_.dir() + "/index.bin";
  ::unlink(idx.c_str());
}

void Model::spill_clear() {
  for (uint64_t k : spill_.keys()) spill_drop(k, 0);
}

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, uint64_t stage_bytes, std::string *err) {
  model::KvIoConfig io;
  io.n_read = io.n_write = 16;  // vLLM's defaults
  io.write_stage_bytes = io.read_stage_bytes = stage_bytes > 0 ? stage_bytes : (uint64_t{4096} << 20);
  return spill_init(std::vector<std::string>{dir}, cap_bytes, io, err);
}

bool Model::spill_init(const std::vector<std::string> &dirs, uint64_t cap_bytes, const model::KvIoConfig &io, std::string *err) {
  // a second call starts from nothing. An earlier version reopened the store under a running writer, released the staging
  // chunks that writer was still writing from, and kept a 4 MiB bounce that a later 64 MiB batched copy overran.
  spill_close();  // the writer drained and stopped, its staging and the bounce released
  spill_.close();
  spill_io_ = {};
  if (dirs.empty() || dirs[0].empty()) {
    if (err) *err = "no spill directory given";
    return false;
  }
  std::string e;
  spill_.set_io(io);  // the reader threads (read-ahead) and the writer pool the background writer's chunk tasks run on
  if (!spill_.open(dirs, cap_bytes, &e)) {
    if (err) *err = e;
    return false;
  }
  model::KvSpillConfig cfg = model::kv_spill_config_from_env();
  if (cfg.batch && io.n_write > 0 && util::env_unless_zero("XEN_SPILL_ASYNC")) {
    // The NVMe tier writes through the background writer unless XEN_SPILL_ASYNC=0: the engine thread copies a record into
    // pinned staging and goes on, the writer threads do the file I/O. The staging is `io.write_stage_bytes`
    // (XEN_SPILL_STAGE_MIB, the b-line name, wins when set); a save that finds no room in it is dropped and counted.
    cfg.async = true;
    cfg.async_refused = false;
    cfg.chunk_bytes = std::max<size_t>(cfg.bounce_bytes, 1u << 20);
    const size_t asked = util::env_int("XEN_SPILL_STAGE_MIB") ? model::kv_spill_env_mib("XEN_SPILL_STAGE_MIB", 6144, 128, 65536) << 20
                                                              : static_cast<size_t>(io.write_stage_bytes);
    cfg.stage_chunks = std::max<size_t>(2, asked / cfg.chunk_bytes);
  }
  spill_batch_ = cfg.batch;
  spill_bounce_bytes_ = cfg.bounce_bytes;
  spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_);  // the copies' one buffer, kept for the run (none yet: the first save tries again)
  std::string note = cap_bytes > 0 ? "cap " + std::to_string(cap_bytes) + " bytes" : "uncapped";
  note += spill_batch_ ? "; batched device copies through a " + std::to_string(spill_bounce_bytes_ >> 20) + " MiB bounce"
                       : "; page-by-page device copies (XEN_SPILL_BATCH=0)";
  if (cfg.async_refused) note += "; async writer OFF: XEN_SPILL_BATCH=0 is the page-by-page path, which writes on the engine thread";
  if (cfg.async) {
    // the background writer's staging: chunks of the bounce's size (64 MiB unless XEN_SPILL_BOUNCE_MIB), pinned once
    for (size_t i = 0; i < cfg.stage_chunks; ++i) {
      void *c = try_alloc_host(fab_, cfg.chunk_bytes);
      if (!c) break;
      spill_stage_.push_back(c);
    }
    const size_t got = spill_stage_.size(), keep = model::kv_spill_stage_keep(got, cfg.stage_chunks);
    while (spill_stage_.size() > keep) {  // a short allocation: headroom back for the pinned memory the run still needs
      fab_.release(spill_stage_.back());
      spill_stage_.pop_back();
    }
    if (keep >= 2 && spill_writer_.start(spill_, spill_stage_, cfg.chunk_bytes)) {
      spill_writer_.set_queue_depth(static_cast<size_t>(std::max(1, io.queue_depth)));
      char buf[320];
      std::snprintf(buf, sizeof buf, "; async writer: %zu x %zu MiB pinned staging chunks (%.2f GiB), %d writer threads, queue depth %d; %d reader threads",
                    spill_stage_.size(), cfg.chunk_bytes >> 20, static_cast<double>(spill_stage_.size() * cfg.chunk_bytes) / 1073741824.0, io.n_write,
                    io.queue_depth, io.n_read);
      note += buf;
      if (got < cfg.stage_chunks) {
        std::snprintf(buf, sizeof buf, " (%zu asked; pinning stopped at %zu, %zu given back as headroom)", cfg.stage_chunks, got, got - keep);
        note += buf;
      }
    } else {
      for (void *c : spill_stage_) fab_.release(c);
      spill_stage_.clear();
      note += "; async writer OFF (no pinned staging): records are written on the engine thread";
    }
  }
  if (err) *err = note;
  return true;
}

// The n-gram (PLE) table's bytes in the checkpoint it is read from: what the host's page cache holds for the engine's row
// reads, and what the pool's pinned memory must not push out (model/kv_offload_plan.hpp, check_kv_ram_tier).
uint64_t Model::ple_table_bytes() const {
  const auto sum = [](const model::Checkpoint &ck) {
    uint64_t n = 0;
    for (const auto &t : ck.tensors())
      if (t.name.find("ple_embedding.ngram_embedding") != std::string::npos) n += t.bytes;
    return n;
  };
  try {
    if (opt_.ple_dir.empty()) return sum(ck_);
    return sum(model::Checkpoint::open(opt_.ple_dir, false));
  } catch (...) {
    return 0;
  }
}

// The KV bytes one token takes over every card (the pools of the cards over the pool's tokens).
uint64_t Model::kv_token_bytes() const {
  const int64_t t = kvp_.pool_tokens();
  if (t <= 0) return 0;
  uint64_t b = 0;
  for (int c = 0; c < nc_; ++c) b += kv_bytes_[c];
  return b / static_cast<uint64_t>(t);
}

bool Model::ram_tier_init(uint64_t ram_bytes, const std::string &fs_dir, uint64_t fs_cap, std::string *err) {
  model::KvIoConfig io;
  io.n_read = io.n_write = 16;  // vLLM's defaults
  io.write_stage_bytes = io.read_stage_bytes = uint64_t{4096} << 20;
  return ram_tier_init(ram_bytes, fs_dir.empty() ? std::vector<std::string>{} : std::vector<std::string>{fs_dir}, fs_cap, io, err);
}

bool Model::ram_tier_init(uint64_t ram_bytes, const std::vector<std::string> &fs_dirs, uint64_t fs_cap, const model::KvIoConfig &io, std::string *err) {
  spill_close();
  spill_.close();
  spill_io_ = {};
  const auto fail = [&](const std::string &why) {
    for (void *p : ram_arena_) fab_.release(p);
    ram_arena_.clear();
    if (err) *err = why;
    return false;
  };
  constexpr double kGiB = 1073741824.0;
  constexpr size_t kSlot = static_cast<size_t>(model::kCpuSlotBytes), kBlock = 1u << 30;  // a 2 MiB slot; the arena pinned in 1 GiB blocks
  // the host's room, judged before one byte is pinned and after the model loaded: MemAvailable then holds the page cache of
  // the n-gram table the loader read, and the pool may not push it out
  model::KvRamBudget b;
  if (!model::read_host_memory(b.mem_total, b.mem_available)) return fail("--kv-offloading-size: /proc/meminfo cannot be read, so the host's room for a pinned pool cannot be checked");
  b.ple_cache_bytes = ple_table_bytes();
  std::string why;
  if (!model::check_kv_ram_tier(ram_bytes, b, why)) return fail(why);
  const size_t want = static_cast<size_t>(ram_bytes / kSlot) * kSlot;
  std::vector<sp::RamRegion> regions;
  size_t got = 0;
  while (got < want) {
    const size_t n = std::min(kBlock, want - got);
    void *p = try_alloc_host(fab_, n);
    if (!p) break;
    ram_arena_.push_back(p);
    regions.push_back({p, n});
    got += n;
  }
  if (got < want) {
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "--kv-offloading-size: the driver pinned %.2f GiB of the %.2f GiB asked and refused the next block (MemAvailable %.2f GiB of %.2f GiB); "
                  "nothing is kept pinned. Lower the size",
                  static_cast<double>(got) / kGiB, static_cast<double>(want) / kGiB, static_cast<double>(b.mem_available) / kGiB,
                  static_cast<double>(b.mem_total) / kGiB);
    return fail(buf);
  }
  // the device copies go through one pinned bounce, as for the directory tier; the pool itself takes the bytes on this thread
  model::KvSpillConfig cfg = model::kv_spill_config_from_env();
  spill_batch_ = cfg.batch;
  spill_bounce_bytes_ = cfg.bounce_bytes;
  spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_);  // (none yet: the first save tries again)
  // the pool's saves go off the engine thread (spill_kv_async) with a bounce of their own and one worker; XEN_SPILL_SAVE_ASYNC=0 keeps
  // the synchronous save. The pages of a block (the bounce over one page of every card's buffers) must fit, or the save stays synchronous.
  spill_save_async_ = false;
  spill_save_bounce_bytes_ = spill_bounce_bytes_;
  if (cfg.batch && util::env_unless_zero("XEN_SPILL_SAVE_ASYNC") && kvp_.shared()) {
    spill_save_bounce_ = try_alloc_host(fab_, spill_save_bounce_bytes_);
    if (spill_save_bounce_) {
      try {  // one copy queue per card for the worker (a driver that refuses one: the synchronous save)
        for (int c = 0; c < nc_; ++c) save_q_.push_back(fab_.make_copy_queue(static_cast<size_t>(c), "kv-save"));
        save_pool_ = std::make_unique<model::KvIoPool>(1);
        spill_save_async_ = true;
      } catch (...) {
        save_q_.clear();
        fab_.release(spill_save_bounce_);
        spill_save_bounce_ = nullptr;
      }
    }
  }
  std::string e;
  spill_.set_io(fs_dirs.empty() ? model::KvIoConfig{} : io);  // writer threads: what the pool gives up is staged and written to the directory in the background (none without one)
  if (!spill_.open_ram(regions, kSlot, fs_dirs, fs_cap, &e)) return fail(e);
  if (err) {
    char buf[320];
    std::snprintf(buf, sizeof buf, "%.2f GiB pinned host pool in %zu x 2 MiB slots (MemAvailable was %.2f GiB; the n-gram table's cache %.2f GiB); %s",
                  static_cast<double>(got) / kGiB, got / kSlot, static_cast<double>(b.mem_available) / kGiB, static_cast<double>(b.ple_cache_bytes) / kGiB,
                  spill_batch_ ? (spill_save_async_ ? "batched device copies through the bounce, saves on a worker thread" : "batched device copies through the bounce")
                                       : "page-by-page device copies (XEN_SPILL_BATCH=0)");
    *err = buf;
  }
  return true;
}

void Model::spill_close() {
  for (auto &[k, r] : saves_) r.job->cancel();  // a save in flight stops at its next block; its pages come back below
  save_pool_.reset();                          // the worker joins (every queued save ran or was cancelled)
  save_reap(false);
  saves_.clear();
  save_q_.clear();                             // (a queue waits for its last submit before it goes)
  if (spill_save_bounce_) {
    fab_.release(spill_save_bounce_);
    spill_save_bounce_ = nullptr;
  }
  spill_writer_.stop();  // every queued record committed (or dropped) before its chunks go
  if (!ram_arena_.empty()) {  // the pool's pinned memory: the store lets go of it first
    spill_.close();
    for (void *p : ram_arena_) fab_.release(p);
    ram_arena_.clear();
  }
  for (void *c : spill_stage_) fab_.release(c);
  spill_stage_.clear();
  if (spill_bounce_) {  // spill_init sizes it afresh
    fab_.release(spill_bounce_);
    spill_bounce_ = nullptr;
  }
  for (int c = 0; c < kMaxCards; ++c)
    if (spill_snap_host_[c]) {
      fab_.release(spill_snap_host_[c]);
      spill_snap_host_[c] = nullptr;
    }
}

void Model::spill_wait(uint64_t key) const {
  if (key == 0 || !spill_writer_.running() || !spill_writer_.pending(key)) return;
  const auto t0 = clk::now();
  spill_writer_.wait(key);
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr, "qwen38 spill: waited %.0f ms for record %llu's background write before using it\n", ms,
                 static_cast<unsigned long long>(key));
}

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  for (const uint64_t k : {kv_key, snap_key}) {
    if (k == 0) continue;
    if (const auto it = saves_.find(k); it != saves_.end()) {  // an image still being copied: it never commits (its pages come back at the reap)
      it->second.job->cancel();
      it->second.dropped = true;
    }
    // with the writer, a record still being written is cancelled (an earlier version waited here for its whole write and
    // fsync, and its commit could evict older sessions under the cap, for a record about to be deleted); a committed
    // one leaves the catalog now and its file is unlinked on the writer's commit thread, not on this one.
    if (spill_writer_.running()) spill_writer_.drop(k);
    else spill_.erase(k);
  }
}

bool Model::spill_has(uint64_t key) const {
  if (key == 0 || !spill_.is_open()) return false;
  if (const auto it = saves_.find(key); it != saves_.end() && !it->second.dropped) return !(it->second.job->finished() && !it->second.job->ok());  // on its way, or committed
  spill_wait(key);  // a record still being written: its outcome first
  return spill_.has(key);
}

void Model::spill_drain() {
  save_reap(true);  // the images being copied finish first (shutdown's flush)
  if (spill_writer_.running()) spill_writer_.drain();
  spill_.drain();
}

void Model::spill_prefetch(uint64_t kv_key, uint64_t snap_key) {
  if (!spill_.is_open()) return;
  // the snapshot first: it is small, and the image is useless without it. A record still being written by the background writer
  // is not a file yet: nothing to read ahead until it commits (the engine asks again while the request waits).
  for (const uint64_t k : {snap_key, kv_key}) {
    if (k == 0 || (spill_writer_.running() && spill_writer_.pending(k))) continue;
    spill_.prefetch(k);
  }
}

bool Model::spill_ready(uint64_t kv_key, uint64_t snap_key) const {
  if (!spill_.is_open()) return true;
  for (const uint64_t k : {snap_key, kv_key}) {
    if (k == 0) continue;
    if (const auto it = saves_.find(k); it != saves_.end() && !it->second.job->finished()) return false;  // an image still being copied
    if (spill_writer_.running() && spill_writer_.pending(k)) return false;  // still being written
    if (spill_.ready(k) == sp::Ready::kLoading) return false;               // being read ahead
  }
  return true;
}

// The page buffers of one card in the fork's order (prefix.cpp's snap_fork): every QSA layer's K, V, scales and
// compressed keys, then the drafter layer's with its own KV dtype. `second` is the bytes of ONE page of that buffer.
std::vector<std::pair<void *, size_t>> Model::spill_page_bufs(int c) const {
  const Card &K = *cards_[static_cast<size_t>(c)];
  std::vector<std::pair<void *, size_t>> v;
  auto add = [&](const k::QsaCache &cc, const k::QsaShape &sh) {
    for (const auto &pb : k::qsa_cache_buffers(cc, sh)) v.push_back(pb);
  };
  for (int l : qs_.layers) add(K.qc[static_cast<size_t>(l)], qs_.shape_of(c));
  if (mtp_) {  // the drafter's layer: the target's shape with its own KV dtype (drafter.cpp)
    auto sh = qs_.shape_of(c);
    sh.kv = opt_.mtp_kv;
    add(mtp_->cards[static_cast<size_t>(c)].qc, sh);
  }
  return v;
}

// ---- the snapshot's bytes ----

uint64_t Model::spill_snapshot(int id) {
  if (!spill_.is_open() || id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) return 0;
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  try {
    snap_wait(r);  // the copies that touch this record's host buffers are done before the host reads them (per-record events)
  } catch (...) {
    ++spill_io_.stores_dropped;
    return 0;
  }
  const auto t_snap = clk::now();
  uint64_t rec_bytes = sizeof r.ple;  // the record's payload: the PLE context, then every card's pieces
  for (int c = 0; c < nc_; ++c) rec_bytes += snap_bytes(c);
  sp::Meta m;
  m.key = spill_.next_key();  // the store's (above every key on disk), not a counter that restarts at 1
  m.kind = sp::kSnapshot;
  m.slot = -1;  // the record belongs to the sequence, not to the slot: a resume lands it on any slot
  m.pos = r.pos;
  m.aux[0] = r.rope_delta;  // the sequence's YaRN tier (no M-RoPE state on this line: the record is b-line's text-only word)
  m.aux[1] = r.gdn_par;
  m.aux[kAuxCards] = nc_;
  if (spill_writer_.running()) {  // XEN_SPILL_ASYNC: the bytes into staging chunks, the file in the background
    for (int c = 0; c < nc_; ++c)
      if (!r.host[c]) return 0;
    const auto t0 = clk::now();
    double back = 0;
    // admission: the record is taken only when staging has room for all of it now, so the engine thread never waits for the
    // writers; otherwise it is not stored (counted as vLLM's backpressure_stores_dropped) and the sequence's next turn prefills cold
    const size_t cb = spill_writer_.chunk_bytes();
    if (!spill_writer_.begin(m, static_cast<size_t>((rec_bytes + cb - 1) / cb))) {
      ++spill_io_.stores_dropped;
      ++spill_io_.backpressure_dropped;
      return 0;
    }
    bool staged = true;
    ScopeExit unstage{[&] {
      if (staged) spill_writer_.abort();  // an exception between begin and end leaves no record open in the writer
    }};
    // put_bytes packs the pieces into one rolling chunk (an earlier version took a 64 MiB chunk per piece: five for a few KiB
    // of PLE context and four cards' tens of MiB)
    spill_writer_.put_bytes(&r.ple, sizeof r.ple, &back);
    for (int c = 0; c < nc_; ++c) spill_writer_.put_bytes(r.host[c], snap_bytes(c), &back);
    spill_writer_.end();
    staged = false;
    const double ms = ms_since(t0);
    if (spill_log() || ms > 1000.0)
      std::fprintf(stderr, "qwen38 spill: snapshot record %llu (position %lld) staged in %.0f ms (%.0f ms waiting for the writer)\n",
                   static_cast<unsigned long long>(m.key), static_cast<long long>(r.pos), ms, back);
    spill_io_.tier_write_bytes += rec_bytes;
    return m.key;
  }
  sp::Out out;
  auto dropped = [&]() -> uint64_t {
    ++spill_io_.stores_dropped;
    return 0;
  };
  if (!out.open(spill_, m, nullptr)) return dropped();
  if (!out.reserve(rec_bytes)) return dropped();  // the pool cannot hold it (nothing was evicted for it)
  if (!out.write(&r.ple, sizeof r.ple)) {
    out.close();
    return dropped();
  }
  for (int c = 0; c < nc_; ++c) {
    const size_t n = snap_bytes(c);
    if (!r.host[c] || !out.write(r.host[c], n)) {
      out.close();
      return dropped();
    }
  }
  std::string e;
  if (!out.finish(&e)) {
    std::fprintf(stderr, "qwen38 spill: the snapshot record did not commit: %s\n", e.c_str());
    return dropped();
  }
  if (spill_.ram()) {
    spill_io_.store_bytes += rec_bytes;  // the pool: the snapshot's host bytes into it (its device copies were the prefix cache's)
  } else {
    spill_io_.tier_write_bytes += rec_bytes;
    spill_io_.tier_write_s += ms_since(t_snap) / 1000.0;
  }
  return m.key;
}

bool Model::spill_load_snapshot(uint64_t key, int slot) {
  if (!spill_.is_open() || slot < 0 || slot >= slots()) return false;
  spill_wait(key);  // a record the background writer still holds is whole before it is read
  const auto t_ld = clk::now();
  sp::Meta m;
  sp::In in;
  std::string e;
  if (!in.open(spill_, key, &m, &e)) return false;  // gone (the cap took it, or it was never written): the cold path
  // the tier's file I/O is counted only when this read is it: a record in the pool, or in staging (read ahead, or a demotion not
  // yet on its file), is a copy out of memory (the read-ahead's own file time is the store's: spill_io())
  const bool from_file = in.source() == sp::In::Source::kFile;
  if (m.kind != sp::kSnapshot || m.aux[kAuxCards] != nc_) {  // not a snapshot record of this card count: nothing to apply
    in.close();
    return false;
  }
  SnapRec r;  // a record of its own: the live snapshot ids are the prefix cache's, and this state comes from disk
  // r.host[c] are the model's persistent staging buffers (spill_snap_host_): a pinned host allocation and its release are a
  // VM_BIND and an unbind, which need page-table memory on a card the KV pool filled and must not run beside kernels of
  // either compute queue; a reload used to do both for every record.
  ScopeExit release_snap{[&] {
    snap_wait(r, false);  // every queued copy out of r.host[i] completes before the buffer is read or reused, even on unwind
    for (int i = 0; i < nc_; ++i) r.host[i] = nullptr;
  }};
  r.pos = m.pos;
  r.rope_delta = static_cast<int64_t>(m.aux[0]);
  r.gdn_par = static_cast<int>(m.aux[1]);
  if (in.read(&r.ple, sizeof r.ple) != sizeof r.ple) {
    in.close();
    return false;
  }
  if (!spill_snap_host_[0]) {  // the first reload of the run: every queue idle (both compute queues, the side and copy queues) before the pinning
    quiesce_for_kv();
    for (int c = 0; c < nc_; ++c) {
      spill_snap_bytes_[c] = std::max<size_t>(snap_bytes(c), 4096);
      spill_snap_host_[c] = try_alloc_host(fab_, spill_snap_bytes_[c]);
      if (!spill_snap_host_[c]) {
        for (int i = 0; i < c; ++i) {
          fab_.release(spill_snap_host_[i]);
          spill_snap_host_[i] = nullptr;
        }
        in.close();
        return false;
      }
    }
  }
  for (int c = 0; c < nc_; ++c) {
    const size_t n = snap_bytes(c);
    r.host[c] = spill_snap_host_[c];  // the previous reload's copies out of it were waited on (snap_wait above)
    if (!r.host[c] || n > spill_snap_bytes_[c] || in.read(r.host[c], n) != n) {
      in.close();
      return false;
    }
  }
  if (!in.finish(&e)) return false;  // a torn or rotted record: dropped, and the sequence prefills cold
  if (kv_held_tokens(slot) < r.pos) return false;  // the caller's reservation does not cover the record's positions: a miss, not a throw
  uint64_t rec_bytes = sizeof r.ple;
  for (int c = 0; c < nc_; ++c) rec_bytes += snap_bytes(c);
  const double read_s = ms_since(t_ld) / 1000.0;  // the file's reads (and the pinned buffers' allocation)
  const auto t_dev = clk::now();
  snap_apply(slot, r);  // the same application snap_restore does, from this record's buffers
  snap_wait(r);         // the copies out of the record's buffers are done before they are freed
  if (from_file) {
    spill_io_.tier_read_bytes += rec_bytes;
    spill_io_.tier_read_s += read_s;
  }
  spill_io_.load_bytes += rec_bytes;  // (the snapshot's host buffers go back onto the slot's state: a host-to-device load)
  spill_io_.load_s += ms_since(t_dev) / 1000.0;
  return true;
}

// ---- the slot's KV page image ----

uint64_t Model::spill_kv(int slot, int64_t tokens, uint64_t snap_key) {
  if (!spill_.is_open() || slot < 0 || slot >= slots() || tokens <= 0) return 0;
  const int n = std::min(model::KvPages::pages_for(tokens), kvp_.held_pages(slot));
  if (n <= 0) return 0;
  const bool async = spill_writer_.running();
  if (!spill_bounce_) {
    quiesce_for_kv();  // every queue idle before the pinning (see spill_load_snapshot)
    if (!(spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce))) {
      ++spill_io_.stores_dropped;
      return 0;
    }
  }
  sp::Meta m;
  m.key = spill_.next_key();  // the store's (above every key on disk)
  m.kind = sp::kSlotKv;
  m.slot = slot;
  m.pos = tokens;  // the positions the image covers (its logical page count follows it)
  m.aux[0] = nc_;  // kept for old readers
  m.aux[kAuxCards] = nc_;  // the card count spill_load_kv checks (it once checked aux[2], which spill_kv never wrote: every KV load was rejected)
  m.companion = snap_key;  // the cap keeps or evicts the image with its snapshot record; without it the image is not committed
  const auto t0 = clk::now();
  double dev_ms = 0, file_ms = 0, back_ms = 0, commit_ms = 0;
  uint64_t bytes = 0;
  size_t nruns = 0;
  sp::Out out;  // (its destructor removes the .tmp on any way out before finish())
  bool staged = false;  // a record open in the background writer
  ScopeExit unstage{[&] {
    if (staged) spill_writer_.abort();  // every way out before end(): the open record goes (its .tmp too)
  }};
  if (!async && !out.open(spill_, m, nullptr)) {
    ++spill_io_.stores_dropped;
    return 0;
  }
  if (!async && spill_.ram()) {  // the pool: the image's whole size is known (pages x the buffers' bytes per page), so the room is made once
    uint64_t total = 0;                   // before a byte leaves the cards; an image the pool cannot hold costs no device copy and evicts nothing
    for (int c = 0; c < nc_; ++c)
      for (const auto &[base, per] : spill_page_bufs(c))
        if (base && per != 0) total += static_cast<uint64_t>(per) * static_cast<uint64_t>(n);
    if (!out.reserve(total)) {
      ++spill_io_.stores_dropped;
      return 0;
    }
  }
  if (!spill_batch_ && !async) {  // one page at a time (XEN_SPILL_BATCH=0)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      q.wait();  // what the slot held is settled before its pages are read
      for (const auto &[base, per] : spill_page_bufs(c)) {
        if (!base || per == 0) continue;
        unsigned char *buf = static_cast<unsigned char *>(spill_bounce_);
        void *big = nullptr;
        if (per > kSpillBounce) {  // a shape larger than the bounce (none of this arch's are): an exact allocation
          big = try_alloc_host(fab_, per);
          if (!big) {
            out.close();
            ++spill_io_.stores_dropped;
            return 0;
          }
          buf = static_cast<unsigned char *>(big);
        }
        for (int i = 0; i < n; ++i) {
          const int phys = kvp_.page(slot, i);
          const auto tw = clk::now();
          q.memcpy(buf, static_cast<unsigned char *>(base) + static_cast<size_t>(phys) * per, per);
          q.wait();
          dev_ms += ms_since(tw);
          const auto tf = clk::now();
          if (!out.write(buf, per)) {
            if (big) fab_.release(big);
            out.close();
            ++spill_io_.stores_dropped;
            return 0;
          }
          file_ms += ms_since(tf);
          bytes += per;
        }
        if (big) fab_.release(big);
      }
    }
    nruns = static_cast<size_t>(n);
  } else {
    // runs of consecutive physical pages, one copy per run and buffer into a bounce (or a staging chunk), one
    // queue wait per bounce. The walk's order is the page-by-page order above, so the record's bytes are the same.
    const auto runs = model::kv_spill_runs(n, [&](int i) { return kvp_.page(slot, i); });
    nruns = runs.size();
    const size_t cap = async ? spill_writer_.chunk_bytes() : spill_bounce_bytes_;
    bool ok = true;
    // the save stops at the next chunk once it can no longer commit: the writer failed on it (a full disk, an
    // I/O error) or its snapshot record is gone (failed, or the cap took it). An earlier version copied the rest of a 5.8 GB image off
    // the cards into chunks the writer then threw away.
    const auto doomed = [&] {
      if (spill_writer_.failed(m.key)) return true;
      return snap_key != 0 && !spill_writer_.pending(snap_key) && !spill_.has(snap_key);
    };
    if (async) {
      // admission (as for the snapshot): every card's pieces go through its own chunks, the last one part-filled
      const size_t cb = spill_writer_.chunk_bytes();
      size_t need_chunks = 0;
      for (int c = 0; c < nc_; ++c) {
        uint64_t card_bytes = 0;
        for (const auto &[base, per_page] : spill_page_bufs(c))
          if (base && per_page != 0) card_bytes += static_cast<uint64_t>(per_page) * static_cast<uint64_t>(n);
        need_chunks += static_cast<size_t>((card_bytes + cb - 1) / cb);
      }
      if (!spill_writer_.begin(m, need_chunks)) {
        ++spill_io_.stores_dropped;
        ++spill_io_.backpressure_dropped;
        return 0;
      }
      staged = true;
    }
    for (int c = 0; c < nc_ && ok; ++c) {
      auto &q = fab_.compute(c);
      q.wait();  // what the slot held is settled before its pages are read
      const auto bufs = spill_page_bufs(c);
      std::vector<size_t> per(bufs.size());
      for (size_t b = 0; b < bufs.size(); ++b) per[b] = bufs[b].first ? bufs[b].second : 0;
      unsigned char *chunk = nullptr;  // taken when the first piece needs it, so the last flush takes none it would not use
      // a chunk still held on the way out of this card (a stop, an exception from a copy or a wait): the copies
      // into it are waited for first (the bounce too: a later spill_close frees it), then a staging chunk goes back to
      // the writer; an earlier version lost it, and take() then waited for ever.
      ScopeExit return_chunk{[&] {
        if (!chunk) return;
        try {
          q.wait();
        } catch (...) {
        }
        if (async) spill_writer_.give_back(chunk);
        chunk = nullptr;
      }};
      model::kv_spill_walk(
          per, runs, cap,
          [&](size_t b, size_t src, size_t dst, size_t len) {
            if (!ok) return;
            if (!chunk) chunk = async ? spill_writer_.take(&back_ms) : static_cast<unsigned char *>(spill_bounce_);
            q.memcpy(chunk + dst, static_cast<unsigned char *>(bufs[b].first) + src, len);
          },
          [&](size_t fill) {
            if (!ok || !chunk) return;
            const auto tw = clk::now();
            q.wait();
            dev_ms += ms_since(tw);
            bytes += fill;
            if (async) {
              spill_writer_.put(chunk, fill);
              chunk = nullptr;
              if (doomed()) ok = false;
            } else {
              const auto tf = clk::now();
              ok = out.write(chunk, fill);
              file_ms += ms_since(tf);
              chunk = nullptr;
            }
          });
    }
    if (!ok) {  // a write failed (synchronous), or the writer can no longer commit the record (async)
      if (async) {
        std::fprintf(stderr, "qwen38 spill: KV image of slot %d (record %llu) stopped after %.2f GiB: %s\n", slot,
                     static_cast<unsigned long long>(m.key), static_cast<double>(bytes) / 1073741824.0,
                     spill_writer_.failed(m.key) ? "the writer could not write it" : "its snapshot record is gone");
      }
      out.close();
      ++spill_io_.stores_dropped;
      return 0;  // (unstage aborts the writer's record)
    }
  }
  if (async) {
    spill_writer_.end();
    staged = false;
  } else {
    const auto tc = clk::now();
    std::string e;
    if (!out.finish(&e)) {
      std::fprintf(stderr, "qwen38 spill: the KV page record did not commit: %s\n", e.c_str());
      ++spill_io_.stores_dropped;
      return 0;
    }
    commit_ms = ms_since(tc);
    if (!spill_.ram()) spill_io_.tier_write_s += (file_ms + commit_ms) / 1000.0;  // (the async writer's own time is read from it in spill_io())
  }
  spill_io_.store_bytes += bytes;       // GPU -> the offload buffer: the device copies
  spill_io_.store_s += dev_ms / 1000.0;
  if (!spill_.ram()) spill_io_.tier_write_bytes += bytes;  // -> the tier: the file (committed in the background with the writer)
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr,
                 "qwen38 spill: KV image of slot %d, %lld tokens (%.2f GiB, %zu runs of pages): %.0f ms on the engine thread "
                 "(device copies %.0f ms, file writes %.0f ms, fsync + commit %.0f ms, waiting for the writer %.0f ms)%s\n",
                 slot, static_cast<long long>(tokens), static_cast<double>(bytes) / 1073741824.0, nruns, ms, dev_ms, file_ms, commit_ms,
                 back_ms, async ? "; the writer commits it in the background" : (spill_batch_ ? "" : "; page by page (XEN_SPILL_BATCH=0)"));
  return m.key;
}

// ---- the slot's KV image to the CPU tier, off the engine thread ----
//
// The synchronous spill_kv held the scheduler for the whole device-to-host copy (about a second for a 250K-token slot) while the
// slot's pages were about to be given back anyway. Here the engine thread only plans the copy and takes a hold on the pages
// (KvPages::hold: they stay allocated after kv_release(slot)), and one worker (model::KvAsyncSave) copies them block by block
// into the pool's slots, with its own pinned bounce. Pages go back to the pool as the copy covers them, on the engine thread
// (save_reap); a request that needs pages waits for the next block (kv_save_wait), not for the whole image, and the
// engine does not evict another sequence for pages that are on their way back. The record is in the catalog only when it
// commits.
uint64_t Model::spill_kv_async(int slot, int64_t tokens, uint64_t snap_key, bool keep) {
  if (!spill_save_async_ || !spill_.is_open() || !spill_.ram() || !kvp_.shared() || spill_writer_.running() || !spill_save_bounce_ || !save_pool_ ||
      save_q_.size() != static_cast<size_t>(nc_) || slot < 0 || slot >= slots() || tokens <= 0)
    return spill_kv(slot, tokens, snap_key);
  const int n = std::min(model::KvPages::pages_for(tokens), kvp_.held_pages(slot));
  if (n <= 0) return 0;
  const auto t0 = clk::now();
  model::KvSavePlan plan;
  plan.per.resize(static_cast<size_t>(nc_));
  auto bases = std::make_shared<std::vector<std::vector<unsigned char *>>>(static_cast<size_t>(nc_));
  for (int c = 0; c < nc_; ++c)
    for (const auto &[base, per] : spill_page_bufs(c)) {
      (*bases)[static_cast<size_t>(c)].push_back(static_cast<unsigned char *>(base));
      plan.per[static_cast<size_t>(c)].push_back(base ? per : 0);
    }
  plan.phys.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) plan.phys[static_cast<size_t>(i)] = kvp_.page(slot, i);
  sp::Meta m;
  m.key = spill_.next_key();
  m.kind = sp::kSlotKv;
  m.slot = slot;
  m.pos = tokens;
  m.aux[0] = nc_;
  m.aux[kAuxCards] = nc_;
  m.companion = snap_key;
  // What the slot held (its last steps) is settled here, on the engine thread, as the synchronous save settles it: the worker must not
  // touch a compute queue (the engine thread records command graphs on them; a copy submitted from another thread is recorded into
  // the graph and a wait on the queue throws). (Not wait_and_throw: an asynchronous error of the queue is the engine thread's to see.)
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  // The copies of a block go to the card's own save queue (Level Zero copy engine) as one batch, which the worker waits for on that queue
  // alone; it submits nothing to, and waits on nothing of, the compute queues.
  auto batch = std::make_shared<model::KvCopyBatch>(nc_, [this](int c, const std::vector<model::KvCopyBatch::Op> &ops) {
    std::vector<l0::Queue::CopyOp> v;
    v.reserve(ops.size());
    for (const auto &o : ops) v.push_back({o.dst, o.src, o.bytes});
    save_q_[static_cast<size_t>(c)].copy_batch(v, true);
    return true;
  });
  auto copy = [bases, batch](int c, size_t b, uint64_t off, size_t bytes, unsigned char *dst) {
    batch->add(c, dst, (*bases)[static_cast<size_t>(c)][b] + off, bytes);
  };
  auto sync = [batch](int c) { return batch->flush(c); };
  auto job = std::make_shared<model::KvAsyncSave>(spill_, m, std::move(plan), static_cast<unsigned char *>(spill_save_bounce_), spill_save_bounce_bytes_,
                                                  std::move(copy), std::move(sync));
  if (!job->start()) {  // the pool cannot hold it (nothing was evicted for it): the cold path, as the synchronous save
    ++spill_io_.stores_dropped;
    return 0;
  }
  SaveRec rec;
  rec.job = job;
  rec.hold = kvp_.hold(slot, n);
  rec.keep = keep;
  rec.slot = slot;
  rec.tokens = tokens;
  rec.t0 = t0;
  saves_[m.key] = std::move(rec);
  save_pool_->submit([job] { job->run(); });
  if (spill_log())
    std::fprintf(stderr, "qwen38 spill: KV image of slot %d, %lld tokens (%d pages): queued for the copy worker after %.1f ms on the engine thread\n", slot,
                 static_cast<long long>(tokens), n, ms_since(t0));
  return m.key;
}

bool Model::kv_save_pending() const {
  for (const auto &[k, r] : saves_)
    if (!r.keep && r.released < static_cast<int>(r.hold.size())) return true;  // (a write-ahead copy hands no pages back: nothing to wait for)
  return false;
}

// The slot's pages are being released or trimmed: a write-ahead copy of it still reading them is a save like any other from here on.
void Model::save_unkeep(int slot) {
  for (auto &[k, r] : saves_)
    if (r.slot == slot) r.keep = false;
}

// Pages the copies have covered go back to the pool; a finished save is folded into the counters (and a commit that raced a drop is erased).
void Model::save_reap(bool all) {
  for (auto it = saves_.begin(); it != saves_.end();) {
    SaveRec &r = it->second;
    if (all) r.job->wait_finished();
    const bool fin = r.job->finished();
    const int done = fin ? static_cast<int>(r.hold.size()) : std::min<int>(r.job->pages_done(), static_cast<int>(r.hold.size()));
    if (done > r.released) {
      kvp_.unhold(r.hold.data() + r.released, done - r.released);
      r.released = done;
    }
    if (!fin) {
      ++it;
      continue;
    }
    const double wall = r.job->wall_ms();
    if (r.job->ok()) {
      spill_io_.store_bytes += r.job->bytes();
      spill_io_.store_s += wall / 1000.0;
      ++saves_async_;
      save_wall_s_ += wall / 1000.0;
      if (r.dropped) spill_.erase(it->first);
    } else {
      ++spill_io_.stores_dropped;
      if (!r.job->cancelled())
        std::fprintf(stderr, "qwen38 spill: KV image of slot %d (record %llu, %lld tokens) was not saved: %s\n", r.slot, static_cast<unsigned long long>(it->first),
                     static_cast<long long>(r.tokens), r.job->error().c_str());
    }
    if (r.job->ok() && (spill_log() || wall > 1000.0))
      std::fprintf(stderr, "qwen38 spill: KV image of slot %d, %lld tokens (%.2f GiB, %d pages): %.0f ms, off the engine thread\n", r.slot,
                   static_cast<long long>(r.tokens), static_cast<double>(r.job->bytes()) / 1073741824.0, r.job->pages(), wall);
    it = saves_.erase(it);
  }
}

void Model::spill_poll() {
  if (!saves_.empty()) save_reap(false);
}

bool Model::kv_save_wait() {
  save_reap(false);
  for (auto &[k, r] : saves_) {
    if (r.keep || r.released >= static_cast<int>(r.hold.size())) continue;
    const auto t0 = clk::now();
    r.job->wait_progress(r.job->pages_done(), std::chrono::milliseconds(20));
    save_wait_s_ += ms_since(t0) / 1000.0;
    save_reap(false);
    return true;
  }
  return false;
}

bool Model::spill_load_kv(uint64_t key, int slot, int64_t tokens) {
  if (!spill_.is_open() || slot < 0 || slot >= slots() || tokens <= 0) return false;
  spill_wait(key);  // a record the background writer still holds is whole before it is read
  const int n = model::KvPages::pages_for(tokens);
  if (kvp_.held_pages(slot) < n) return false;  // the caller must reserve the positions the record covers
  sp::Meta m;
  sp::In in;
  std::string e;
  if (!in.open(spill_, key, &m, &e)) return false;
  const bool from_file = in.source() == sp::In::Source::kFile;  // (see spill_load_snapshot)
  if (m.kind != sp::kSlotKv || m.aux[kAuxCards] != nc_) {
    in.close();
    return false;
  }
  if (!spill_bounce_) {
    quiesce_for_kv();  // every queue idle before the pinning (see spill_load_snapshot)
    if (!(spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce))) return false;
  }
  const auto t0 = clk::now();
  double read_ms = 0, dev_ms = 0;  // the file's reads / the device copies and their waits (KvOffloadIo)
  uint64_t got = 0;                // the payload bytes read
  if (!spill_batch_) {  // one page at a time (XEN_SPILL_BATCH=0)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      for (const auto &[base, per] : spill_page_bufs(c)) {
        if (!base || per == 0) continue;
        unsigned char *buf = static_cast<unsigned char *>(spill_bounce_);
        void *big = nullptr;
        if (per > kSpillBounce) {
          big = try_alloc_host(fab_, per);
          if (!big) {
            in.close();
            return false;
          }
          buf = static_cast<unsigned char *>(big);
        }
        for (int i = 0; i < n; ++i) {
          const auto tr = clk::now();
          if (in.read(buf, per) != per) {
            if (big) fab_.release(big);
            in.close();
            return false;
          }
          read_ms += ms_since(tr);
          got += per;
          const int phys = kvp_.page(slot, i);
          const auto td = clk::now();
          q.memcpy(static_cast<unsigned char *>(base) + static_cast<size_t>(phys) * per, buf, per);
          q.wait();
          dev_ms += ms_since(td);
        }
        if (big) fab_.release(big);
      }
    }
  } else {
    // the same walk as the save: a bounce's bytes read from the file, then one copy per run piece, one wait
    const auto runs = model::kv_spill_runs(n, [&](int i) { return kvp_.page(slot, i); });
    struct Piece {
      size_t b, src, dst, len;
    };
    std::vector<Piece> pend;
    unsigned char *buf = static_cast<unsigned char *>(spill_bounce_);
    bool ok = true;
    for (int c = 0; c < nc_ && ok; ++c) {
      auto &q = fab_.compute(c);
      // an exception between a flush's copies and its wait leaves copies out of the bounce in flight;
      // they are waited for on the way out (a later spill_close frees the bounce). An idle queue's wait otherwise.
      ScopeExit settle_copies{[&] {
        try {
          q.wait();
        } catch (...) {
        }
      }};
      const auto bufs = spill_page_bufs(c);
      std::vector<size_t> per(bufs.size());
      for (size_t b = 0; b < bufs.size(); ++b) per[b] = bufs[b].first ? bufs[b].second : 0;
      model::kv_spill_walk(
          per, runs, spill_bounce_bytes_, [&](size_t b, size_t src, size_t dst, size_t len) { pend.push_back({b, src, dst, len}); },
          [&](size_t fill) {
            const auto tr = clk::now();
            if (ok && in.read(buf, fill) != fill) ok = false;
            read_ms += ms_since(tr);
            if (ok) {
              got += fill;
              const auto td = clk::now();
              for (const Piece &p : pend) q.memcpy(static_cast<unsigned char *>(bufs[p.b].first) + p.src, buf + p.dst, p.len);
              q.wait();  // the bounce is read again by the next flush
              dev_ms += ms_since(td);
            }
            pend.clear();
          });
    }
    if (!ok) {
      in.close();
      return false;
    }
  }
  if (!in.finish(&e)) return false;  // the bytes are not the ones that were written: the cold prefill runs instead
  spill_io_.load_bytes += got;       // the offload buffer -> the GPU
  spill_io_.load_s += dev_ms / 1000.0;
  if (from_file) {
    spill_io_.tier_read_bytes += got;  // the tier -> the offload buffer
    spill_io_.tier_read_s += read_ms / 1000.0;
  }
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr, "qwen38 spill: KV image of %lld tokens back onto slot %d in %.0f ms on the engine thread%s\n",
                 static_cast<long long>(tokens), slot, ms, spill_batch_ ? "" : " (page by page, XEN_SPILL_BATCH=0)");
  return true;
}

}  // namespace xenithium::arch::qwen38
