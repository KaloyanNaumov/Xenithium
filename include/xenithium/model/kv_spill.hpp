// Xenithium · Tier-2 KV spillover: what the host-RAM prefix tier gives up goes to NVMe instead of being recomputed.
//
// The prefix cache (arch/qwen38/prefix.cpp, core/batch_engine.cpp) keeps a slot's sequence state in pinned host RAM:
// the snapshot's pieces (the GDN state, the conv windows, the indexer rings, the PLE ring) and the slot's KV pages.
// When the RAM store is full, or a parked sequence's pages are handed to another request, that state is dropped today
// and the next turn with the same prompt prefills from token 0. This is the second tier: the bytes go to a directory on
// NVMe and come back on resume, so the work of a whole prompt is not repeated for want of RAM.
//
// Standard file I/O only — open / write / read / fsync / rename, one file per record. No /dev/shm and no host-buffer
// registration with the driver (open() refuses a directory under /dev/shm): the bytes are the caller's own buffer,
// streamed through it, so the tier costs no pinned memory beyond the caller's bounce buffer, survives a restart of the
// server, and is readable by any process afterwards (a spill file is a plain file, not a shared mapping).
//
// A record is `<kind>-<key>.bin`, 80 bytes of header then the payload:
//   magic | version | kind | slot | pos | payload bytes | four words of the caller's metadata | CRC32
// The CRC covers the header and the payload, so a torn header, a truncated file (a crash mid-write on a filesystem
// that keeps the length) and a bit rot all read as a miss, never as half-trusted state.
//
// Writes are atomic: the payload goes to `<final>.tmp.<pid>.<n>`, is fsynced, then rename()d into place. A reader only ever
// opens a whole record; an interrupted write leaves a `.tmp.<pid>` file that no lookup can see and sweep() deletes.
// The cap is applied at the commit, after the .tmp is whole: the filesystem needs room for the cap plus the largest
// record being written (a 258K-token KV image on 4 cards is ~5.8 GB). A write that runs out of room fails and the
// record is dropped (the cold path), and with the background writer the engine stops copying it at its next chunk.
//
// The cap (--kv-spill-gib): bytes over the directory. Every save enforces it, evicting the oldest-written record that
// is not the one just written, until the total fits. A record the store cannot keep is gone: a later load answers a
// miss and the engine takes its cold path (prefill from token 0), which is the behaviour of a store with no Tier-2.
//
// Background writer (after 30-35 s all-user pauses in a soak test): the store is safe to share between the engine thread and one
// KvSpillWriter thread (its catalog and counters sit behind one mutex), the CRC runs eight bytes a step instead of one
// (the same value), and kv_spill_runs / kv_spill_walk plan a KV image's device copies as runs of consecutive pages into a
// large bounce buffer, so a 258K-token image takes about a hundred device waits instead of about a million.
//
// Keys are the store's (next_key(): above every key it has seen, in this run or in the
// directory it swept), so a key is never reused after a restart; a record rewritten under another kind replaces the old
// file; a KV image and its snapshot (Meta::companion) are kept or evicted by the cap together; the writer cancels a
// dropped record instead of waiting for it, commits on a second thread (fsync no longer holds the staging chunks back),
// packs small pieces into one chunk and unlinks on its own threads.
// Directory trust (ours, on top of b-line's): KvSpill::open() refuses a directory path with a symlink component, a
// directory not owned by the server's uid or with any group/other permission, and one under /dev/shm; every file the
// store or the index creates is created O_EXCL | O_NOFOLLOW at mode 0600; reads use O_NOFOLLOW.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "xenithium/model/kv_cpu_tier_stats.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::model {

// ---- the NVMe tier's I/O machinery: worker threads, bounded staging, ordered CRCs -------------------------------------
//
// The tier's file I/O never runs on the engine thread. A record's bytes are copied into bounded staging by the engine
// thread (the one cost it pays), and worker threads write them out (pwrite at the record's offsets, one task per staging
// chunk, the CRC of each chunk computed on the worker) or read them ahead (pread into staging, CRC checked there). Staging
// is bounded and never waited for: a write that finds no room (bytes or queue depth) is dropped and counted
// (vllm:kv_offload_tiering_backpressure_stores_dropped), so a slow disk costs recompute, never a stalled engine.

// The CRC of the concatenation A||B from crc(A), crc(B) and |B| (raw accumulation as KvSpill::crc32: init 0, no inversion),
// so the chunks of one record can be summed on different threads and folded in order.
uint32_t kv_crc32_combine(uint32_t crc_a, uint32_t crc_b, uint64_t len_b);

// A fixed set of threads running queued tasks. The destructor finishes everything queued and joins. A task submitted with
// `first` waits behind the tasks already running only: the threads take every first-lane task before any other (the expert
// store's reads for a request that waits, ahead of its read-ahead).
class KvIoPool {
 public:
  explicit KvIoPool(int threads);
  ~KvIoPool();
  KvIoPool(const KvIoPool &) = delete;
  KvIoPool &operator=(const KvIoPool &) = delete;
  void submit(std::function<void()> task, bool first = false);
  int threads() const { return static_cast<int>(th_.size()); }
  size_t queued() const;  // tasks waiting for a thread (both lanes)

 private:
  void run();
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> q_, qfirst_;
  std::vector<std::thread> th_;
  bool stop_ = false;
};

// Chunks of host memory handed out and taken back without waiting: the staging between the engine thread and the workers.
// Allocated on first use up to `max_chunks` and then reused, so the memory it holds is what the traffic needed, bounded.
class KvStagePool {
 public:
  KvStagePool() = default;
  ~KvStagePool();
  KvStagePool(const KvStagePool &) = delete;
  KvStagePool &operator=(const KvStagePool &) = delete;
  void configure(size_t chunk_bytes, size_t max_chunks);  // nothing may be out; frees what it held
  // `n` chunks or none (never waits): false when the pool is at its bound.
  bool acquire(size_t n, std::vector<unsigned char *> *out);
  void release(std::vector<unsigned char *> &chunks);
  size_t chunk_bytes() const { return chunk_; }
  size_t max_chunks() const { return max_; }
  size_t in_use() const {
    std::lock_guard<std::mutex> lk(mu_);
    return out_;
  }

 private:
  mutable std::mutex mu_;
  size_t chunk_ = 0, max_ = 0, out_ = 0, made_ = 0;
  std::vector<unsigned char *> free_;
};

// A record's bytes held in staging: a demotion's copy while its file is written (readable meanwhile), or a file read ahead.
struct KvStaged {
  KvStagePool *pool = nullptr;
  std::vector<unsigned char *> chunks;
  size_t chunk = 0;
  uint64_t bytes = 0;
  std::atomic<bool> cancelled{false};  // the engine dropped the record: its write is abandoned, nothing commits
  // read-ahead: 0 = being read, 1 = whole and CRC-checked, 2 = failed
  std::atomic<int> state{1};
  double read_s = 0;        // the file time the read-ahead took (summed over its tasks)
  double ready_s = 0;       // steady-clock seconds when it became ready (LRU of the unclaimed)
  std::mutex mu;
  std::condition_variable cv;
  ~KvStaged() {
    if (pool) pool->release(chunks);
  }
};

// What the NVMe tier's I/O is configured with (KvSpill::set_io).
struct KvIoConfig {
  int n_read = 0;                     // read-ahead threads (0 = no read-ahead: a reload reads the file itself)
  int n_write = 0;                    // writer threads (0 = a demotion is written synchronously on the saving thread)
  uint64_t write_stage_bytes = 0;     // staging for demotions (the engine thread copies into it; at its bound a demotion is dropped)
  uint64_t read_stage_bytes = 0;      // staging for read-ahead
  int queue_depth = 16;               // records in flight to the writers at most
  size_t chunk_bytes = 8u << 20;      // one staging chunk, and the size of one write or read task
};

class KvSpill {
 public:
  enum Kind : uint16_t { kSnapshot = 1, kSlotKv = 2 };  // a prefix snapshot; a slot's KV page image
  static constexpr uint32_t kMagic = 0x50534E58;  // "XNSP"
  static constexpr uint16_t kVersion = 1;
  static constexpr uint32_t kLayoutVersion = 1;   // bump on any KV/snapshot binary layout change so index.bin invalidates
  static constexpr size_t kHeaderBytes = 80;

  struct Meta {
    uint64_t key = 0;  // the record's name: unique among live records (a fresh number per spill, never a recycled id)
    uint16_t kind = kSnapshot;
    int32_t slot = -1;
    int64_t pos = 0;                 // the sequence position the state stands at
    int64_t aux[4] = {0, 0, 0, 0};   // the caller's own (a snapshot: rope delta, GDN parity, the PLE cursor, its card count)
    uint64_t bytes = 0;              // payload bytes (set by the store)
    // the record this one is useless without (a KV image's snapshot record; 0 = none). Held in the catalog only,
    // not in the file: the cap evicts the two together, and a record whose companion is already gone at its commit is
    // not committed (it would resume nothing). The engine's index of what a record means lives in RAM, so a record found
    // in the directory after a restart has no reader anyway: it is the cap's first victim.
    uint64_t companion = 0;

    bool operator==(const Meta &o) const {
      return key == o.key && kind == o.kind && slot == o.slot && pos == o.pos && aux[0] == o.aux[0] && aux[1] == o.aux[1] &&
             aux[2] == o.aux[2] && aux[3] == o.aux[3];
    }
  };

  struct Stats {
    uint64_t saves = 0;        // records written
    uint64_t loads = 0;        // records read back whole
    uint64_t misses = 0;       // loads of a record the store does not hold (or no longer holds)
    uint64_t evictions = 0;    // records the cap removed
    uint64_t crc_failures = 0;  // a file that failed its CRC (a torn write, a truncation, a bit rot): dropped
    uint64_t tmp_swept = 0;    // interrupted .tmp files removed
    // The rename is the commit point, and it is only durable if the directory's entry for the new name is synced too.
    uint64_t dir_syncs = 0;         // the directory fsynced after a rename
    uint64_t dir_sync_failures = 0;  // of them, the open or fsync failed: the record is live, its rename is not crash-durable
    uint64_t bytes = 0;        // payload bytes the directory holds now (the file-system tier)
    // the host-RAM backend (open_ram): payload bytes its committed records hold, records it dropped for room, and
    // records it moved on to the file-system tier instead
    uint64_t ram_bytes = 0;
    uint64_t ram_evictions = 0;
    uint64_t demotions = 0;
    uint64_t demote_bytes = 0;  // payload bytes those demotions wrote to the directory
    double demote_s = 0;        // and the seconds they took (the records' file writes and commits, summed over the writer threads)
    // the I/O workers (set_io)
    uint64_t backpressure_drops = 0;  // demotions dropped because staging or the queue was full (the record is gone: the cold path)
    uint64_t demote_failed = 0;       // demotions whose file write did not commit
    uint64_t pre_reads = 0, pre_bytes = 0, pre_failed = 0;  // records read ahead, their payload bytes, reads that failed
    uint64_t pre_hits = 0;            // reloads served from a record read ahead (or one still being written)
    double pre_s = 0;                 // the file seconds the read-ahead took (summed over the reader threads)
  };

  // The I/O workers' queues now (engine-only gauges: xenithium:kv_offload_fs_*).
  struct IoGauges {
    uint64_t write_records = 0;       // demotions staged or being written
    uint64_t write_staged_bytes = 0;  // staging held by them
    uint64_t read_records = 0;        // records being read ahead, or read ahead and not yet used
    uint64_t read_staged_bytes = 0;
  };

  KvSpill() = default;
  ~KvSpill() { shutdown_io(); }
  KvSpill(const KvSpill &) = delete;
  KvSpill &operator=(const KvSpill &) = delete;

  // Starts the I/O workers (before open / open_ram, or between a close() and the next open): `n_write` writer threads
  // that write the records the RAM tier gives up, `n_read` reader threads that read records ahead (prefetch()), each with
  // its bounded staging. 0 threads = that side stays synchronous on the calling thread. Stops the previous workers first.
  void set_io(const KvIoConfig &c);
  // A test seam, empty in the server: called on the I/O worker before it writes (write = true) or reads a chunk of record `key` at
  // payload offset `off`. The host gate injects delay, blocks a write on a latch, or ends the process there (a crash mid-write).
  // Set before the first record, not while workers run.
  std::function<void(bool write, uint64_t key, uint64_t off)> io_probe;
  void shutdown_io();                  // finishes what is queued, joins the workers, frees the staging
  void drain();                        // returns when no demotion write and no read-ahead is in flight
  IoGauges io_gauges() const;
  bool async_demote() const { return wpool_ != nullptr; }
  KvIoPool *write_pool() const { return wpool_.get(); }  // the writer threads (null: none configured)
  const KvIoConfig &io_config() const { return io_; }
  // Starts reading record `key` ahead (a file record not already in staging): reader threads read it into staging and check
  // its CRC, so the reload that follows is a copy out of memory. false: nothing started (no reader threads, the record is
  // not a file, it is already read or being read, or the read-ahead staging is full of records in use).
  bool prefetch(uint64_t key);
  enum class Ready { kMissing, kReady, kLoading };
  // `key` is readable now (Ready::kReady), is being read ahead or written (kLoading: wait, or ask again), or is not held.
  Ready ready(uint64_t key) const;
  // The store at `dir`, capped at cap_bytes (0 = uncapped). Creates the directory when missing; refuses one under
  // /dev/shm (this tier is a filesystem tier, not a shared-memory mapping) and a cap of 0 bytes. false + reason otherwise.
  // Opening an open store reopens it (the catalog is rebuilt from the new directory); no KvSpillWriter may be running
  // over it then (Model::spill_init stops its writer first).
  bool open(const std::string &dir, uint64_t cap_bytes, std::string *err);
  // Several directories (several NVMes): records are striped by key (`key % dirs`), the cap applies to all of them together,
  // each directory is judged by the same rules, and `dirs[0]` is the store's own (index.bin). One directory = open(dir).
  bool open(const std::vector<std::string> &dirs, uint64_t cap_bytes, std::string *err);

  // ---- the host-RAM backend: vLLM's CPU primary tier -------------------------------------------------------------
  // The store over pinned host memory the caller allocated once (`regions`, each pinned and kept alive by the caller until
  // close()), cut into `chunk_bytes` slots: a record is a list of slots, written and read through the same Out / In as a
  // file record, so the engine's index, keys and companion rule are the file store's. The slots are the tier's whole
  // capacity (the byte cap does not apply to them). A save that finds no free slot evicts the oldest-written records (a
  // record and its companion go together; a record being read is not touched) until it fits, and fails (the record is
  // dropped: the cold path) when the tier cannot hold it at all.
  // `fs_dir` non-empty opens the file-system tier behind it, capped at `fs_cap` bytes: a record the RAM tier would drop is
  // first written to a file (synchronously, on the evicting thread) and stays in the catalog under its key; reads find it
  // wherever it is. Empty: nothing is written to disk. false + reason: the arena is below two slots, or the directory is
  // refused (the file store's own rules).
  struct RamRegion {
    void *p = nullptr;
    size_t bytes = 0;
  };
  bool open_ram(const std::vector<RamRegion> &regions, size_t chunk_bytes, const std::string &fs_dir, uint64_t fs_cap, std::string *err);
  bool open_ram(const std::vector<RamRegion> &regions, size_t chunk_bytes, const std::vector<std::string> &fs_dirs, uint64_t fs_cap, std::string *err);
  bool ram() const { return ram_; }
  bool has_fs() const { return !dir_.empty(); }  // a directory is open (the file store, or the secondary tier of the RAM one)
  const std::vector<std::string> &dirs() const { return dirs_; }
  KvCpuTierStats cpu_stats() const;              // the RAM tier's gauges and counters (vllm:kv_offload_cpu_*); on = false without one
  // closed again (the files stay; a later open sweeps them). The same rule: no writer running over it.
  void close();
  bool is_open() const { return open_.load(std::memory_order_acquire); }
  const std::string &dir() const { return dir_; }
  uint64_t cap_bytes() const { return cap_; }
  // a key no record of this store has had: above every key written in this process and every key found in the
  // directory by sweep() (an earlier version numbered records from 1 again after a restart, over a directory that still held the old
  // run's 1, 2, ... : a failed write under a reused key left the OLD record readable under it). Never 0.
  uint64_t next_key() {
    std::lock_guard<std::mutex> lk(mu_);
    return ++max_key_;
  }
  // A copy under the store's lock (before: a KvSpillWriter thread commits records while the engine reads the counters).
  Stats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
  }

  // A whole payload in one write (a snapshot's pieces copied into the caller's buffer first).
  bool save(const Meta &m, const void *data, size_t bytes, std::string *err);

  // Chunked write: a GiB-scale KV image goes out through the caller's bounce buffer, one chunk at a time, so the tier
  // never needs the whole image in RAM. finish() fsyncs and renames; close() without finish() leaves nothing behind.
  class Out {
   public:
    Out() = default;
    ~Out() { close(); }  // an exception between open() and finish() leaves no fd and no .tmp behind
    Out(const Out &) = delete;
    Out &operator=(const Out &) = delete;
    // On a RAM store the record goes to arena slots (`to_file` writes it as a file instead: the demotion of a record the
    // arena gave up, on a store that has the file-system tier behind it).
    bool open(class KvSpill &s, const Meta &m, std::string *err, bool to_file = false);
    bool write(const void *data, size_t bytes);
    // A file record written out of order from several threads: `bytes` of payload at payload offset `off` (pwrite; safe to
    // call concurrently for disjoint ranges). The caller sums the CRCs (kv_crc32_combine) and gives the whole's size and CRC to
    // set_payload() before finish(). An arena record takes it too, after reserve() of its whole size (false: past what was
    // reserved): the bytes are copied to their slots, the CRC is not kept (the length is the check), and set_payload() gives
    // the size finish() commits (KvAsyncSave writes a KV image this way, off the engine thread).
    bool write_at(uint64_t off, const void *data, size_t bytes);
    void set_payload(uint64_t total_bytes, uint32_t crc) {
      off_ = total_bytes;
      crc_ = crc;
    }
    // The record's whole size, when the caller knows it before it writes (a KV image: pages x bytes per page; a snapshot): on a RAM
    // store takes every slot it needs now, evicting for them once, and false = it cannot fit and NOTHING was evicted for it, so
    // a record bigger than the pool does not wear the pool away piece by piece. A file store: true, nothing to do. A record that
    // grows past what was reserved takes its further slots as it writes.
    bool reserve(uint64_t total_bytes);
    // fsync, rename into place, enforce the cap. a record whose Meta::companion the store no longer holds is
    // not committed (false, the .tmp removed): its partner is gone and it would resume nothing. Nor is one whose
    // `abandon` flag is set by the time it would enter the catalog (KvSpillWriter: the engine dropped it during its
    // fsync), so it evicts nothing under the cap.
    bool finish(std::string *err, const std::atomic<bool> *abandon = nullptr);
    void close();                   // the file descriptor, and the .tmp when finish() never ran
    bool active() const { return fd_ >= 0 || ram_open_; }
    uint64_t written() const { return off_; }

   private:
    bool write_ram(const void *data, size_t bytes);
    bool finish_ram(std::string *err, const std::atomic<bool> *abandon);
    friend class KvSpill;
    class KvSpill *sp_ = nullptr;
    Meta m_;
    int fd_ = -1;
    uint64_t off_ = 0;
    uint32_t crc_ = 0;
    std::string tmp_, final_;
    bool ram_open_ = false;         // a record being written to arena slots
    std::vector<uint32_t> chunks_;  // its slots, in order
  };

  // Chunked read of one record. open() reads and checks the header; read() fills the caller's buffer with payload bytes
  // (fewer at the end); finish() checks that the whole payload was read and its CRC matched, and drops a file that did not.
  class In {
   public:
    In() = default;
    ~In() { close(); }
    In(const In &) = delete;
    In &operator=(const In &) = delete;
    bool open(class KvSpill &s, uint64_t key, Meta *m, std::string *err);  // false: no such record (or an unreadable one)
    size_t read(void *data, size_t bytes);
    bool finish(std::string *err);
    void close();
    bool active() const { return fd_ >= 0 || ram_pinned_ || staged_; }
    bool in_ram() const { return ram_pinned_; }  // the open record is in arena slots (else a file)
    // where the open record's bytes come from: the arena, staging (a demotion being written, or a file read ahead), or the
    // file itself (this read is then the tier's file I/O)
    enum class Source { kNone, kArena, kStaged, kFile };
    Source source() const { return ram_pinned_ ? Source::kArena : staged_ ? Source::kStaged : fd_ >= 0 ? Source::kFile : Source::kNone; }

   private:
    friend class KvSpill;
    class KvSpill *sp_ = nullptr;
    Meta m_;
    int fd_ = -1;
    std::shared_ptr<KvStaged> staged_;  // a record held in staging: read from there, the file (if any) untouched
    bool ram_pinned_ = false;       // a record in arena slots, pinned against eviction while it is read
    std::vector<uint32_t> chunks_;  // its slots (a copy: the catalog's list does not change while the record is pinned)
    uint64_t off_ = 0;
    uint32_t want_ = 0;  // the payload CRC the header carries
    uint32_t fold_ = 0;  // the CRC of the bytes read so far
    bool short_read_ = false;  // the file ended before the payload it claims
    std::string path_;
    bool open_file(class KvSpill &s, uint64_t key, Meta *m, std::string *err);  // open()'s file branch (the read-ahead's too)
  };

  bool has(uint64_t key) const;                        // the store holds a record with this key
  std::vector<uint64_t> keys() const;                  // every key currently in the catalog
  bool meta(uint64_t key, Meta *m) const;              // its sizes and metadata, without reading the payload
  bool erase(uint64_t key);                            // the record and its file (a miss is not an error)
  // the record leaves the catalog now (its bytes leave the cap's total) and *path is its file, for the caller to
  // unlink on a thread of its choosing (a multi-GiB unlink is not for the engine thread). false: no such record.
  bool forget(uint64_t key, std::string *path);
  // After a restart: the .tmp files of interrupted writes are removed, the catalog is rebuilt from the directory and
  // the cap is enforced (the newest records are kept: a spill of the same key overwrote an older one). two files
  // of one key (`1-K.bin` and `2-K.bin`, a key an earlier version reused under another kind) keep the newer one and unlink the
  // other, and next_key() moves above every key found.
  void sweep(std::string *err);
  // The cap, applied now (evicting the oldest-written records that are not `keep`). Returns the number removed.
  int enforce_cap(uint64_t keep_key);

  // IEEE 802.3, reflected, raw accumulation (no pre / post inversion). eight bytes a step (slice-by-8 tables),
  // bit-identical to the bytewise loop it replaces (crc32_bytewise, kept as the gate's reference).
  static uint32_t crc32(uint32_t crc, const void *data, size_t bytes);
  static uint32_t crc32_bytewise(uint32_t crc, const void *data, size_t bytes);

 private:
  using Clock = std::chrono::steady_clock;
  static double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
  struct Entry {
    Meta m;
    uint64_t seq = 0;  // save order (the cap evicts the lowest first)
    // the RAM backend: the record lives in these arena slots (`ram`), not in a file. `readers` pin it against eviction
    // (a reload in flight); `demoting` marks one whose file is being written (the eviction that chose it is its owner).
    bool ram = false;
    std::vector<uint32_t> chunks{};
    int readers = 0;
    bool demoting = false;
    bool used = false;           // a reload asked for it at least once (vllm's ever_used)
    double ready_s = 0, demand_s = 0;  // when it became readable / its last demand (steady clock, seconds)
    // The NVMe tier's staging. `staged`: a demotion's copy, the record's only home until its file commits (readable meanwhile;
    // the entry is not a file yet, and no file name for it is visible). `pre`: a file record's bytes read ahead (the file stays).
    std::shared_ptr<KvStaged> staged{}, pre{};
  };
  // ---- the RAM backend's arena (all under mu_ unless noted) ----
  // Takes `n` free slots into *out, evicting (or demoting) records until there are enough; keep_a / keep_b are records that
  // may not be touched (the companion of the record being written). Called WITHOUT mu_ held (demotion writes files).
  bool ram_reserve(size_t n, uint64_t keep_a, uint64_t keep_b, std::vector<uint32_t> *out);
  void ram_give_back(std::vector<uint32_t> &slots);          // takes mu_
  void ram_free_locked(std::vector<uint32_t> &slots);        // the caller holds mu_
  void ram_note_evict_locked(const Entry &e, bool demoted);  // the eviction counters and age histograms
  bool demote(uint64_t key);                                 // writes the record's slots to a file; no lock held on entry
  // The asynchronous demotion (set_io with writer threads): the record's slots are copied into staging (the one cost the
  // saving thread pays), the slots go back to the pool at once, and the writer threads write the file and commit it; until
  // then the record is readable from staging. false = nothing was staged (the queue or the staging is full): the caller drops
  // the record and counts it. No lock held on entry.
  bool demote_async(uint64_t key);
  unsigned char *slot(uint32_t i) const { return chunk_ptr_[i]; }
  std::string path_of(const Meta &m) const;
  const std::string &dir_of(uint64_t key) const { return dirs_[static_cast<size_t>(key % dirs_.size())]; }
  bool path_of_key(uint64_t key, std::string *p) const;
  void note_bytes(int64_t delta) { st_.bytes = static_cast<uint64_t>(std::max<int64_t>(0, static_cast<int64_t>(st_.bytes) + delta)); }
  // enforce_cap's body; the caller holds mu_. The victims leave the catalog here; their paths go to *gone, for the
  // caller to unlink once the lock is let go. a record and its companion leave together, and the companion of
  // keep_key (or a record whose companion is keep_key) is kept with it.
  void cap_victims_locked(uint64_t keep_key, std::vector<std::string> *gone);
  void count(uint64_t Stats::*field) {
    std::lock_guard<std::mutex> lk(mu_);
    ++(st_.*field);
  }

  bool open_dir(const std::vector<std::string> &dirs, uint64_t cap_bytes, std::string *err);  // open()'s body after the close

  std::atomic<bool> open_{false};
  std::string dir_;                 // the first directory (the store's own: index.bin lives there)
  std::vector<std::string> dirs_;   // every directory, records striped by key; empty without the file tier
  // the I/O workers (set_io): the pools are created by set_io and live until shutdown_io; the counters are under mu_
  KvIoConfig io_;
  std::unique_ptr<KvIoPool> wpool_, rpool_;
  KvStagePool wstage_, rstage_;
  uint64_t wq_records_ = 0, wq_bytes_ = 0;  // demotions in flight, the staging they hold (under mu_)
  uint64_t rq_inflight_ = 0;                 // read-aheads being read (under mu_)
  std::condition_variable idle_cv_;          // signalled when a demotion or a read-ahead settles (drain())
  // the RAM backend (open_ram): the arena's slots, the free ones, the slots pinned by a write / a read in flight, the counters
  bool ram_ = false;
  size_t chunk_ = 0;
  std::vector<unsigned char *> chunk_ptr_;
  std::vector<uint32_t> free_;
  uint64_t write_pinned_ = 0, read_pinned_ = 0;
  KvCpuTierStats cs_;
  uint64_t cap_ = 0;
  uint64_t seq_ = 0;
  uint64_t max_key_ = 0;  // the highest key written or found (next_key() hands out the next one)
  Stats st_;
  std::unordered_map<uint64_t, Entry> cat_;  // the live records (the directory is the truth; this is its index)
  // cat_, st_, seq_ and max_key_ behind one lock. dir_ / cap_ / open_ are set by open() / close() while no
  // writer runs over the store.
  mutable std::mutex mu_;
};

// ---- the spill settings from the environment (Model::spill_init; a host gate checks them) ------------------
//
// XEN_SPILL_BATCH=0 is the page-by-page path (a 4 MiB page bounce, every write on the engine thread). It is the
// kill switch for the batched copies, so it wins over XEN_SPILL_ASYNC=1: the writer is refused with a line saying so
// (an earlier version logged "page-by-page" and then ran the batched copies anyway, through 1,536 4 MiB staging chunks).
inline constexpr size_t kKvSpillPageBounce = 4u << 20;

inline size_t kv_spill_env_mib(const char *name, size_t def, size_t lo, size_t hi) {  // a MiB count, clamped; def when unset or unreadable
  const auto v = util::env_int(name);  // nullopt: unset or empty
  if (!v || *v <= 0) return def;       // (a text that is not a number reads 0: the default)
  return std::clamp<size_t>(static_cast<size_t>(*v), lo, hi);
}

struct KvSpillConfig {
  bool batch = true;            // batched device copies (XEN_SPILL_BATCH unset or not "0")
  bool async = false;           // the background writer (XEN_SPILL_ASYNC=1 with batch on)
  bool async_refused = false;   // XEN_SPILL_ASYNC=1 with XEN_SPILL_BATCH=0: no writer
  size_t bounce_bytes = 0;      // the bounce: XEN_SPILL_BOUNCE_MIB (64; 1..1024) batched, kKvSpillPageBounce page by page
  size_t chunk_bytes = 0;       // a staging chunk (the bounce's size, at least 1 MiB)
  size_t stage_chunks = 0;      // the staging chunks asked for: XEN_SPILL_STAGE_MIB (6144; 128..65536) / chunk, at least 2
};

inline KvSpillConfig kv_spill_config_from_env() {
  KvSpillConfig c;
  c.batch = util::env_unless_zero("XEN_SPILL_BATCH");
  c.bounce_bytes = c.batch ? kv_spill_env_mib("XEN_SPILL_BOUNCE_MIB", 64, 1, 1024) << 20 : kKvSpillPageBounce;
  const bool asked = util::env_flag("XEN_SPILL_ASYNC");
  c.async = asked && c.batch;
  c.async_refused = asked && !c.batch;
  if (c.async) {
    c.chunk_bytes = std::max<size_t>(c.bounce_bytes, 1u << 20);
    c.stage_chunks = std::max<size_t>(2, (kv_spill_env_mib("XEN_SPILL_STAGE_MIB", 6144, 128, 65536) << 20) / c.chunk_bytes);
  }
  return c;
}

// the staging chunks to keep when the pinned allocation stopped short of `want` (got of them): a quarter of
// them, and at least 8, go back as headroom for the rest of the process (the prefix cache allocates pinned host memory
// as it runs); fewer than 2 left = no writer. All of them when the allocation was whole.
inline size_t kv_spill_stage_keep(size_t got, size_t want) {
  if (got >= want) return got;
  const size_t give = std::max<size_t>(got / 4, 8);
  return got >= give + 2 ? got - give : 0;
}

// ---- a KV image's device copies, planned as runs (the 30-35 s pauses of a soak test) ----------------------------
//
// A slot's KV image is, for every card and every page buffer of that card, the bytes of logical pages [0, n) in logical
// order. The page-by-page path copied it one page at a time (one device memcpy and one queue wait per page and buffer: ~1.04 M waits for
// a 258K-token image on four cards, 27.6 s measured). The page table is shared by every buffer of every card, and pages a
// sequence reserved together are mostly consecutive physical pages, so the image is planned once as runs of consecutive
// physical pages and streamed through a large bounce buffer: each run's bytes are one copy (split where the bounce fills),
// and the queue is waited once per bounce. The byte order in the record is exactly the page-by-page order.

struct KvSpillRun {
  int32_t phys = 0;   // the run's first physical page
  int32_t count = 0;  // logical pages [first, first + count) are physical pages [phys, phys + count)
};

// Logical pages [0, n) of a slot (page(i) = its physical page i) as runs of consecutive physical pages, in logical order.
template <class PageFn>
std::vector<KvSpillRun> kv_spill_runs(int n, PageFn &&page) {
  std::vector<KvSpillRun> runs;
  for (int i = 0; i < n; ++i) {
    const int32_t p = static_cast<int32_t>(page(i));
    if (!runs.empty() && runs.back().phys + runs.back().count == p) {
      ++runs.back().count;
      continue;
    }
    runs.push_back({p, 1});
  }
  return runs;
}

// Walks one card's image: for every buffer b (per[b] = its bytes per page; 0 = no such buffer, skipped) and every run,
// the run's bytes go through a chunk of `cap` bytes. piece(b, src_off, chunk_off, n): bytes [src_off, src_off + n) of
// buffer b (src_off = page * per[b] + offset) map to bytes [chunk_off, chunk_off + n) of the chunk. flush(fill): the chunk
// holds `fill` bytes, every piece since the previous flush is in it (called when it is full and once at the end when
// anything is left). The concatenation of the flushed chunks is the page-by-page order of the page-by-page record.
template <class Piece, class Flush>
void kv_spill_walk(const std::vector<size_t> &per, const std::vector<KvSpillRun> &runs, size_t cap, Piece &&piece, Flush &&flush) {
  if (cap == 0) return;
  size_t fill = 0;
  for (size_t b = 0; b < per.size(); ++b) {
    const size_t pb = per[b];
    if (pb == 0) continue;
    for (const KvSpillRun &r : runs) {
      size_t src = static_cast<size_t>(r.phys) * pb, left = static_cast<size_t>(r.count) * pb;
      while (left > 0) {
        const size_t take = std::min(left, cap - fill);
        piece(b, src, fill, take);
        src += take;
        left -= take;
        fill += take;
        if (fill == cap) {
          flush(fill);
          fill = 0;
        }
      }
    }
  }
  if (fill > 0) flush(fill);
}

// ---- the background record writer (XEN_SPILL_ASYNC=1) ------------------------------------------------------
//
// With the writer, the engine thread only copies a record's bytes into pinned staging chunks and queues them; the
// writer thread does what the page-by-page path did on the engine thread while every user waited: write(), the CRC, fsync, rename, the
// directory fsync and the cap's unlinks (measured in a soak test: 27.6 s of copies + writes and ~6.7 s of fsync and
// commit for one 258K-token image, with no token for anyone). A record is pending from begin() until the writer
// committed or dropped it; a reader (a resume) waits for it first (wait()), so nothing reads a half-written record, and
// a drop cancels it (an earlier version waited for the whole write and fsync of a record it then deleted). Backpressure: when
// every chunk is queued, take() blocks until the writer has written one (the only disk time left on the engine thread).
//
// One producer (the engine thread) and one record open at a time: begin, put..., end (or abort). The chunks are the
// caller's (pinned host buffers the model allocated); stop() drains every queued record and joins, after which the
// caller frees them.
//
// two threads. The data thread writes a record's chunks (write() + CRC) and hands each chunk back as soon as it
// is written; at a record's end it hands the open file to the commit thread, which does the fsync, the rename, the
// directory fsync, the cap and every unlink. An earlier version did both on one thread, so a 5.8 GB record's ~6.7 s fsync held every
// staging chunk of the record queued behind it, and a burst of long evictions stalled the engine in take() again.
// A dropped record is cancelled, not waited for (drop()): its chunks are handed back unwritten, it never commits, and a
// record dropped after it committed leaves the catalog at once and has its file unlinked on the commit thread.
class KvSpillWriter {
 public:
  KvSpillWriter() = default;
  ~KvSpillWriter() { stop(); }
  KvSpillWriter(const KvSpillWriter &) = delete;
  KvSpillWriter &operator=(const KvSpillWriter &) = delete;

  // The threads over `store` (open) with `chunks` buffers of chunk_bytes each (at least 2). false: not started (or
  // already running).
  bool start(KvSpill &store, std::vector<void *> chunks, size_t chunk_bytes);
  void stop();  // drains (every queued record commits or goes), joins; idempotent
  bool running() const { return running_.load(std::memory_order_acquire); }
  size_t chunk_bytes() const { return chunk_bytes_; }
  size_t chunks() const { return nchunks_; }

  // The engine side of one record.
  bool begin(const KvSpill::Meta &m);                  // m.key becomes pending; false (nothing begun): key 0 or not running
  // begin() with admission, for an engine thread that must never wait: the record is taken only when `need_chunks` staging
  // chunks are free now (so every take() of it is answered at once) and fewer than the queue depth's records are pending;
  // otherwise nothing is begun, the drop is counted (Stats::dropped) and false returned: the record is not stored.
  bool begin(const KvSpill::Meta &m, size_t need_chunks);
  void set_queue_depth(size_t n) {  // records pending at most (0 = no bound)
    std::lock_guard<std::mutex> lk(mu_);
    depth_ = n;
  }
  size_t pending_records() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_.size();
  }
  size_t free_chunks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return free_.size();
  }
  // abort() of a record that did not fail cancels it, so its chunks still queued are not written.
  unsigned char *take(double *wait_ms = nullptr);      // a free chunk (blocks while every chunk is queued)
  void put(unsigned char *chunk, size_t bytes);        // the next `bytes` of the open record's payload, in order
  void give_back(unsigned char *chunk);                // a chunk taken and not put
  void end();                                          // the payload is whole: commit in the background
  void abort();                                        // the open record goes (its .tmp too)
  // Copies host bytes into the open record (a snapshot's pinned buffers; the PLE context). packed into one
  // rolling chunk, so a snapshot's five pieces take ceil(total / chunk) chunks, not one chunk (64 MiB) each.
  void put_bytes(const void *data, size_t bytes, double *wait_ms = nullptr);
  // the open record `key` already failed on the data thread (open or write: a full disk): the engine stops
  // copying it off the cards and aborts.
  // (per begin() for the open record, so a key written again after a failure is not taken for failed)
  bool failed(uint64_t key) const {
    if (key == 0) return false;
    if (key == open_key_) return failed_seq_.load(std::memory_order_acquire) == open_seq_;
    return failed_key_.load(std::memory_order_acquire) == key;
  }
  // the engine is done with record `key`: a pending record is cancelled (never committed; nothing waits), a
  // committed one leaves the catalog now and its file is unlinked on the commit thread. A miss is not an error.
  void drop(uint64_t key);

  bool pending(uint64_t key) const;
  void wait(uint64_t key) const;  // until key is not pending (committed or dropped: the store's has(key) tells which)
  void drain() const;             // until nothing is pending
  // The host gate's hook: while held, the commit thread starts nothing new (a whole record stays pending, so a drop can
  // be raced against it without timing). stop() overrides it. Not used by the server.
  void hold_commits(bool on);

  struct Stats {
    uint64_t records = 0, failed = 0, cancelled = 0, unlinks = 0, bytes = 0;
    uint64_t chunks = 0;  // staging chunks the data thread wrote
    uint64_t dropped = 0;  // records refused at begin(m, need) for want of staging or queue depth (backpressure)

    // write() + CRC summed over the writer threads (the file time, not the wall time); fsync + rename + dir fsync + cap
    double write_ms = 0, commit_ms = 0, max_commit_ms = 0;
  };
  Stats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
  }

 private:
  struct Op {
    enum Kind { kBegin, kData, kEnd, kAbort } kind = kData;
    KvSpill::Meta m;
    unsigned char *p = nullptr;
    size_t n = 0;
    uint64_t seq = 0;  // the begin() this op belongs to (kBegin / kEnd / kAbort)
  };
  // What the data thread hands the commit thread: a whole record to commit (ok), one to drop (!ok: a failure, a
  // cancel, an abort), or a file to unlink (a committed record the engine dropped).
  struct Commit {
    std::unique_ptr<KvSpill::Out> out;
    uint64_t key = 0, seq = 0, companion = 0;
    bool ok = false;
    double write_ms = 0;
    uint64_t bytes = 0;
    std::string unlink;
  };
  // One record on its way to the file: the data thread hands each staging chunk to the writer pool as a task (pwrite at the
  // chunk's payload offset, its CRC on the worker); when the record has ended and every task is back, its CRC is the
  // combination of the chunks' and it goes to the commit thread, in begin() order (a KV image never commits before its snapshot).
  struct Rec {
    std::unique_ptr<KvSpill::Out> out;
    uint64_t key = 0, seq = 0, companion = 0;
    bool open_ok = false;           // the file opened (data thread)
    uint64_t off = 0;               // the next payload offset (data thread)
    std::mutex mu;                  // everything below
    std::vector<std::tuple<uint64_t, uint64_t, uint32_t>> parts;  // (offset, length, crc) of each written chunk
    int outstanding = 0;
    bool ended = false, whole = false, bad = false, queued = false, done = false;
    double write_ms = 0;
  };
  void push(Op op);
  void push_commit(Commit c);
  void chunk_task(const std::shared_ptr<Rec> &r, unsigned char *p, size_t n, uint64_t off);
  void rec_ended(const std::shared_ptr<Rec> &r, bool whole);  // data thread: the record's last op arrived
  void rec_done(const std::shared_ptr<Rec> &r);                // the last task of an ended record is back: it may commit
  void flush_commits();                                        // hands finished records to the commit thread, in begin() order
  void flush_part();  // engine side: put_bytes' rolling chunk goes out
  void run_data();
  void run_commit();
  void settle(uint64_t key, uint64_t seq, bool committed, bool cancelled, double write_ms, double commit_ms, uint64_t bytes);
  // A record (key, the sequence of its begin()) the engine dropped; the caller holds mu_.
  bool cancelled_locked(uint64_t key, uint64_t seq) const {
    const auto it = cancel_upto_.find(key);
    return it != cancel_upto_.end() && seq <= it->second;
  }

  KvSpill *store_ = nullptr;
  std::thread data_th_, commit_th_;
  mutable std::mutex mu_;
  mutable std::condition_variable cv_op_, cv_free_, cv_done_, cv_commit_;
  std::deque<Op> ops_;
  std::deque<Commit> commits_;
  std::vector<unsigned char *> free_;
  std::unordered_map<uint64_t, size_t> pending_;  // key -> records of that key not settled yet (a count, not a set)
  // key -> the newest begin() sequence of that key the engine dropped: a record of the key begun after the drop is not
  // cancelled by it (a plain set of keys cancelled a re-begun key too)
  std::unordered_map<uint64_t, uint64_t> cancel_upto_;
  uint64_t begin_seq_ = 0;                        // begin()s so far (under mu_)
  uint64_t committing_key_ = 0, committing_seq_ = 0;  // the record in Out::finish on the commit thread (under mu_)
  std::atomic<bool> commit_abandon_{false};       // set by drop() for that record: it does not enter the catalog
  std::atomic<uint64_t> failed_key_{0};           // the last record the data thread could not write
  std::atomic<uint64_t> failed_seq_{0};           // and its begin() sequence
  uint64_t open_key_ = 0, open_seq_ = 0;          // engine side: the record between begin and end / abort (0: none)
  unsigned char *part_ = nullptr;                 // engine side: put_bytes' chunk being filled
  size_t part_fill_ = 0;
  bool stop_data_ = false, stop_commit_ = false, hold_ = false;
  std::atomic<bool> running_{false};
  size_t chunk_bytes_ = 0, nchunks_ = 0;
  size_t depth_ = 0;                       // records pending at most (0 = no bound)
  KvIoPool *pool_ = nullptr;               // the store's writer pool, or own_pool_ (one thread) when the store has none
  std::unique_ptr<KvIoPool> own_pool_;
  std::deque<std::shared_ptr<Rec>> order_;  // records in begin() order until handed to the commit thread (under mu_)
  Stats st_;
};

// What Tier-2 holds, as the batch engine sees it: a sequence the RAM tier gave up. The engine keeps the tokens behind
// the state (to match a new prompt against, exactly as its parked-slot entries do), the position a resume starts from,
// the YaRN tier, and the store keys of the two byte records: the slot's KV page image and its snapshot.
//
// A detached index rather than fields on the slot: the slot is gone by the time a record matters (its pages went to
// another request, its cache entry was cleared), and a record may be continued onto any slot the next turn lands on.
// Header-only by design: the batch engine (core, xenithium_serve) uses it without linking the byte store below.
class KvSpillIndex {
 public:
  struct Entry {
    std::vector<int32_t> hist;  // the tokens behind the state (the parked sequence's prompt and its reply)
    int64_t pos = 0;            // the position a new request continues from
    int tier = -1;              // the sequence's YaRN tier (a prefix is only reused in its own tier)
    uint64_t kv_key = 0;        // the slot's KV page image on disk (0: the slot kept its pages)
    int64_t kv_tokens = 0;      // the positions that image covers
    uint64_t snap_key = 0;      // the snapshot's bytes on disk (0: a live-state record with no snapshot)
    uint64_t bytes = 0;         // what it costs on disk
    uint64_t tick = 0;          // last use: the index's own bound drops the least recently used first
    int chain = 0;              // requests that had continued this sequence when it was written (kv store policy; memory only, not persisted)
    int64_t turn = -1;          // where its last request's own prompt ends (BatchEngine::SlotCache::turn; memory only, -1: not known)
    // The index's own name for the record, set by add() (and at load): unique while the index lives. A position in the
    // index is not a name: add() appends and its trim (the record bound) erases from the middle, so every record behind
    // the trimmed one moves down by one. Code that picks a record and uses it after something may have been added
    // (pc_find -> place's evictions -> pc_tier2_in) holds the id and asks find() again.
    uint64_t id = 0;
  };

  void set_max(size_t n) {
    max_ = n;
    trim();  // a smaller bound applies to what the index holds now
  }
  size_t size() const { return ent_.size(); }
  uint64_t bytes() const { return bytes_; }

  // A record the RAM tier gave up. Replaces a record of the same KV key (the same slot spilled again).
  // Returns the record's id (Entry::id).
  uint64_t add(Entry e) {
    for (auto &x : ent_)
      if (x.kv_key == e.kv_key && x.kv_key != 0) {
        bytes_ -= x.bytes;
        if (x.snap_key != 0 && x.snap_key != e.snap_key) trimmed_.emplace_back(0, x.snap_key);  // the replaced snapshot record
        x = std::move(e);
        x.tick = ++tick_;
        x.id = ++id_;  // another record now (other tokens, other bytes): a holder of the old id finds it gone
        bytes_ += x.bytes;
        const uint64_t id = x.id;
        trim();
        return id;
      }
    e.tick = ++tick_;
    e.id = ++id_;
    const uint64_t id = e.id;
    bytes_ += e.bytes;
    ent_.push_back(std::move(e));
    trim();
    return id;
  }

  // A use of the record named id (a request is about to continue from it): the bound's least-recently-used order.
  void touch(uint64_t id) {
    const int i = find(id);
    if (i >= 0) ent_[static_cast<size_t>(i)].tick = ++tick_;
  }

  // Where the record named id is now (-1: it left the index: used, erased, or trimmed by the record bound).
  int find(uint64_t id) const {
    if (id == 0) return -1;
    for (size_t i = 0; i < ent_.size(); ++i)
      if (ent_[i].id == id) return static_cast<int>(i);
    return -1;
  }

  // Whether a request with prompt T may continue from record e (match()'s rule for one record): its tier, e.pos >=
  // min_tokens, e.pos < |T| (one token is left, whose row gives the first output) and T's first e.pos tokens are the
  // tokens behind the state.
  static bool continues(const Entry &e, const std::vector<int32_t> &T, int tier, int64_t min_tokens) {
    if (tier >= 0 && e.tier != tier) return false;
    if (e.pos < min_tokens || e.pos >= static_cast<int64_t>(T.size()) || e.pos > static_cast<int64_t>(e.hist.size())) return false;
    return std::equal(T.begin(), T.begin() + static_cast<std::ptrdiff_t>(e.pos), e.hist.begin());
  }

  // The record to continue T from: one whose state stands at a position the prompt agrees with (its first e.pos tokens
  // are T's, e.pos >= min_tokens and e.pos < |T|: one token is left, whose row gives the first output). The longest
  // such record wins; a tie goes to the most recently used. -1 = none.
  // A record whose position the prompt diverges from is not usable at a shorter position: the state on disk is the one
  // at e.pos, not one at an earlier row of it.
  int match(const std::vector<int32_t> &T, int tier, int64_t min_tokens) const {
    int best = -1;
    int64_t best_r = 0;
    uint64_t best_tick = 0;
    for (size_t i = 0; i < ent_.size(); ++i) {
      const Entry &e = ent_[i];
      if (!continues(e, T, tier, min_tokens)) continue;  // another tier, too short, or the prompt diverges before e.pos
      if (best < 0 || e.pos > best_r || (e.pos == best_r && e.tick > best_tick)) best = static_cast<int>(i), best_r = e.pos, best_tick = e.tick;
    }
    return best;
  }

  // Already on disk: the same tokens behind the same position (an eviction of a slot whose record was written earlier).
  bool holds(const std::vector<int32_t> &hist, int64_t pos) const {
    for (const Entry &e : ent_)
      if (e.pos == pos && e.hist == hist) return true;
    return false;
  }

  // The index holds a record of this sequence's tokens at some position (an eviction's question: is its state in the tier).
  bool holds_any(const std::vector<int32_t> &hist) const {
    for (const Entry &e : ent_)
      if (e.hist == hist) return true;
    return false;
  }

  const Entry *get(int i) const { return i >= 0 && i < static_cast<int>(ent_.size()) ? &ent_[static_cast<size_t>(i)] : nullptr; }
  Entry *get(int i) { return i >= 0 && i < static_cast<int>(ent_.size()) ? &ent_[static_cast<size_t>(i)] : nullptr; }
  // A record is used up (its bytes are on a live slot now) or known bad: it goes.
  void erase(int i) {
    if (i < 0 || i >= static_cast<int>(ent_.size())) return;
    bytes_ -= ent_[static_cast<size_t>(i)].bytes;
    ent_.erase(ent_.begin() + static_cast<std::ptrdiff_t>(i));
  }
  void clear() {
    ent_.clear();
    trimmed_.clear();  // nothing stale handed back after a reset
    bytes_ = 0;
  }
  // the (kv_key, snap_key) of every entry the index's own bound dropped since the last call. Their records are
  // still in the store: the engine drops them (before, they stayed on disk until the byte cap evicted them, and with
  // --kv-spill-records 128 every save past the 128th left one such pair behind).
  std::vector<std::pair<uint64_t, uint64_t>> take_trimmed() { return std::exchange(trimmed_, {}); }

  template <class Pred>
  void prune(Pred &&keep) {
    size_t out = 0;
    uint64_t total = 0;
    for (size_t i = 0; i < ent_.size(); ++i) {
      if (keep(ent_[i])) {
        total += ent_[i].bytes;
        if (out != i) ent_[out] = std::move(ent_[i]);
        ++out;
      }
    }
    ent_.resize(out);
    bytes_ = total;
  }

  // The file's bytes without its trailing CRC: memory copies only (no I/O, no CRC), so the scheduler thread can take
  // them cheaply and hand them to KvSpillIndexFlusher. seal_index() adds the CRC (a byte-at-a-time loop: it runs on the
  // flusher thread) and write_index_file() writes it: tmp + fsync + rename + directory fsync.
  std::vector<uint8_t> serialize_index(uint64_t model_tag) const {
    std::vector<uint8_t> buf;
    size_t need = 32;
    for (const Entry &e : ent_) need += 72 + e.hist.size() * sizeof(int32_t);
    buf.reserve(need + 4);
    auto push = [&](const void *p, size_t n) {
      const auto *b = static_cast<const uint8_t *>(p);
      buf.insert(buf.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push(&v, sizeof(v)); };
    auto push_u64 = [&](uint64_t v) { push(&v, sizeof(v)); };
    auto push_i64 = [&](int64_t v) { push(&v, sizeof(v)); };
    auto push_i32 = [&](int32_t v) { push(&v, sizeof(v)); };

    const uint32_t magic = 0x58534958u;  // "XSIX"
    const uint32_t ver = 1;
    push_u32(magic);
    push_u32(ver);
    push_u64(model_tag);
    push_u64(static_cast<uint64_t>(ent_.size()));
    for (const Entry &e : ent_) {
      push_i64(e.pos);
      push_i32(static_cast<int32_t>(e.tier));
      push_u64(e.kv_key);
      push_i64(e.kv_tokens);
      push_u64(e.snap_key);
      push_u64(e.bytes);
      push_u64(e.tick);
      push_u64(static_cast<uint64_t>(e.hist.size()));
      if (!e.hist.empty()) push(e.hist.data(), e.hist.size() * sizeof(int32_t));
    }
    return buf;
  }

  static void seal_index(std::vector<uint8_t> &buf) {
    const uint32_t crc = crc32_ieee(buf.data(), buf.size());
    const auto *b = reinterpret_cast<const uint8_t *>(&crc);
    buf.insert(buf.end(), b, b + sizeof(crc));
  }

  // Test hook: write_index_tmp() calls that fsync outside the flusher thread (the synchronous save_index() below is
  // one, and KvSpillIndexFlusher::finish() at shutdown; a serving engine's count stays 0 until it stops).
  static std::atomic<uint64_t> &foreign_fsyncs() {
    static std::atomic<uint64_t> n{0};
    return n;
  }
  static bool &on_flusher_thread() {
    static thread_local bool v = false;
    return v;
  }
  // Test hook: a pause (ms) between the tmp file's write and its rename, to let a test overtake or kill a write.
  static std::atomic<int> &test_pause_before_rename_ms() {
    static std::atomic<int> n{0};
    return n;
  }

  // buf is a sealed file image. Never leaves a torn index at `path`: the old file stays until the whole new one is
  // on disk (rename is atomic), and the new one is fsynced before the rename and the directory after it. On failure
  // the old file is untouched, the tmp file is removed and *err (if given) names the step and the reason.
  static bool write_index_file(const std::string &path, const std::vector<uint8_t> &buf, std::string *err = nullptr) {
    if (path.empty()) {
      if (err) *err = "no index path";
      return false;
    }
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    return write_index_tmp(tmp, buf, err) && publish_index_tmp(tmp, path, err);
  }

  // The two halves of write_index_file(). write_index_tmp: open, write, fsync and close `tmp` (removed on failure).
  // O_EXCL | O_NOFOLLOW: never written through a planted file or symlink. A leftover at the name (an earlier run with
  // this pid) is unlinked (the link itself, never its target) and the create retried once.
  static bool write_index_tmp(const std::string &tmp, const std::vector<uint8_t> &buf, std::string *err = nullptr) {
    auto fail = [&](const char *step, int e) {
      if (err) *err = std::string(step) + " " + tmp + ": " + std::strerror(e);
      return false;
    };
    constexpr int kFlags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC;
    int fd = ::open(tmp.c_str(), kFlags, 0600);
    if (fd < 0 && errno == EEXIST && ::unlink(tmp.c_str()) == 0) fd = ::open(tmp.c_str(), kFlags, 0600);
    if (fd < 0) return fail("open", errno);
    size_t done = 0;
    const char *bad = nullptr;
    int bad_errno = 0;
    while (done < buf.size()) {
      const ssize_t w = ::write(fd, buf.data() + done, buf.size() - done);
      if (w < 0) {
        if (errno == EINTR) continue;
        bad = "write";
        bad_errno = errno;
        break;
      }
      done += static_cast<size_t>(w);
    }
    if (!on_flusher_thread()) foreign_fsyncs().fetch_add(1, std::memory_order_relaxed);
    if (!bad && ::fsync(fd) != 0) {
      bad = "fsync";
      bad_errno = errno;
    }
    if (::close(fd) != 0 && !bad) {
      bad = "close";
      bad_errno = errno;
    }
    if (const int ms = test_pause_before_rename_ms().load(std::memory_order_relaxed); ms > 0 && !bad)
      std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    if (bad) {
      ::unlink(tmp.c_str());
      return fail(bad, bad_errno);
    }
    return true;
  }

  // publish_index_tmp: rename `tmp` over `path` (atomic), then fsync the directory.
  static bool publish_index_tmp(const std::string &tmp, const std::string &path, std::string *err = nullptr) {
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
      if (err) *err = "rename " + tmp + " -> " + path + ": " + std::strerror(errno);
      ::unlink(tmp.c_str());
      return false;
    }
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? std::string(".") : (slash == 0 ? std::string("/") : path.substr(0, slash));
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
      (void)::fsync(dfd);
      ::close(dfd);
    }
    return true;
  }

  // Synchronous save: serialize + seal + write on the calling thread (tests and tools; the serving engine uses
  // KvSpillIndexFlusher instead).
  bool save_index(const std::string &path, uint64_t model_tag) const {
    if (path.empty()) return false;
    std::vector<uint8_t> buf = serialize_index(model_tag);
    seal_index(buf);
    return write_index_file(path, buf);
  }

  enum class LoadResult { kOk, kMissing, kCorrupt, kTagMismatch };

  LoadResult load_index_status(const std::string &path, uint64_t model_tag) {
    clear();
    if (path.empty()) return LoadResult::kMissing;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return LoadResult::kMissing;
    struct stat fsb;
    if (::fstat(fd, &fsb) != 0 || !S_ISREG(fsb.st_mode) || fsb.st_uid != ::geteuid()) {  // not an index this server wrote
      ::close(fd);
      return LoadResult::kCorrupt;
    }
    std::vector<uint8_t> buf;
    uint8_t chunk[65536];
    for (;;) {
      const ssize_t r = ::read(fd, chunk, sizeof(chunk));
      if (r == 0) break;
      if (r < 0) {
        if (errno == EINTR) continue;
        ::close(fd);
        return LoadResult::kCorrupt;
      }
      buf.insert(buf.end(), chunk, chunk + r);
      if (buf.size() > (size_t{256} << 20)) {
        ::close(fd);
        return LoadResult::kCorrupt;
      }
    }
    ::close(fd);
    if (buf.size() < 28) return LoadResult::kCorrupt;

    size_t off = 0;
    auto pull = [&](void *p, size_t n) -> bool {
      if (off + n > buf.size() - 4) return false;
      std::memcpy(p, buf.data() + off, n);
      off += n;
      return true;
    };
    uint32_t magic = 0, ver = 0;
    uint64_t tag = 0, count = 0;
    if (!pull(&magic, 4) || !pull(&ver, 4) || !pull(&tag, 8) || !pull(&count, 8)) return LoadResult::kCorrupt;
    if (magic != 0x58534958u || ver != 1) return LoadResult::kCorrupt;

    uint32_t want_crc = 0;
    std::memcpy(&want_crc, buf.data() + buf.size() - 4, 4);
    if (crc32_ieee(buf.data(), buf.size() - 4) != want_crc) return LoadResult::kCorrupt;
    if (tag != model_tag) return LoadResult::kTagMismatch;

    std::vector<Entry> loaded;
    uint64_t total_bytes = 0;
    uint64_t max_tick = 0;
    for (uint64_t i = 0; i < count; ++i) {
      Entry e;
      int32_t tier = -1;
      uint64_t hlen = 0;
      if (!pull(&e.pos, 8) || !pull(&tier, 4) || !pull(&e.kv_key, 8) || !pull(&e.kv_tokens, 8) ||
          !pull(&e.snap_key, 8) || !pull(&e.bytes, 8) || !pull(&e.tick, 8) || !pull(&hlen, 8))
        return LoadResult::kCorrupt;
      if (hlen > (size_t{32} << 20)) return LoadResult::kCorrupt;
      e.tier = tier;
      e.hist.resize(static_cast<size_t>(hlen));
      if (hlen > 0 && !pull(e.hist.data(), static_cast<size_t>(hlen) * sizeof(int32_t))) return LoadResult::kCorrupt;
      total_bytes += e.bytes;
      if (e.tick > max_tick) max_tick = e.tick;
      e.id = ++id_;  // ids are this index's own, not part of the file
      loaded.push_back(std::move(e));
    }
    if (off != buf.size() - 4) return LoadResult::kCorrupt;
    ent_ = std::move(loaded);
    bytes_ = total_bytes;
    tick_ = max_tick;
    trim();
    return LoadResult::kOk;
  }

  bool load_index(const std::string &path, uint64_t model_tag) {
    return load_index_status(path, model_tag) == LoadResult::kOk;
  }

 private:
  static uint32_t crc32_ieee(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xedb88320u & (~(c & 1u) + 1u));
    }
    return ~c;
  }
  void trim() {
    while (max_ > 0 && ent_.size() > max_) {
      size_t victim = 0;
      for (size_t i = 1; i < ent_.size(); ++i)
        if (ent_[i].tick < ent_[victim].tick) victim = i;
      bytes_ -= ent_[victim].bytes;
      trimmed_.emplace_back(ent_[victim].kv_key, ent_[victim].snap_key);
      ent_.erase(ent_.begin() + static_cast<std::ptrdiff_t>(victim));
    }
  }
  std::vector<std::pair<uint64_t, uint64_t>> trimmed_;
  std::vector<Entry> ent_;
  size_t max_ = 0;  // 0 = no bound of its own (the store's byte cap is the limit)
  uint64_t tick_ = 0;
  uint64_t id_ = 0;  // the last Entry::id given (never reused, clear() included)
  uint64_t bytes_ = 0;
};

// Writes index.bin on its own thread so the scheduler never waits for the disk: save() takes a serialized image (memory
// copies on the caller's thread), the thread adds the CRC and writes it (tmp + fsync + rename). Saves coalesce: only the
// newest image waits its turn, an older unwritten one is replaced (the file always holds a whole, consistent index, at
// most one write behind). flush(timeout) waits until everything saved so far is on disk, or the time is up. A failed
// write (a full disk, EIO, a quota) leaves the last whole index in place; it is logged (the first of a run of failures,
// then at most once a minute, and once when a write works again), counted in failures(), and flush() reports it.
// At shutdown finish() writes the final index on the caller's thread with no time cap; an image is renamed into place
// only if it is newer than the one there (a write still in flight on the thread is older, so it never lands over it).
// From b-line (nxtlvltech: 4d9607b2, c879faf8, d7b34aa1, 25ee2812).
class KvSpillIndexFlusher {
 public:
  KvSpillIndexFlusher() = default;
  KvSpillIndexFlusher(const KvSpillIndexFlusher &) = delete;
  KvSpillIndexFlusher &operator=(const KvSpillIndexFlusher &) = delete;
  ~KvSpillIndexFlusher() { stop(0.0); }

  void start(const std::string &path) {
    if (st_) return;
    st_ = std::make_shared<State>();
    st_->path = path;
    st_->fails = fails_;
    std::shared_ptr<State> st = st_;
    th_ = std::thread([st] { run(*st); });
  }

  bool started() const { return st_ != nullptr; }

  // Hand the newest index image (unsealed) over; returns at once.
  void save(std::vector<uint8_t> image) {
    if (!st_) return;
    std::lock_guard<std::mutex> lk(st_->mu);
    st_->pending = std::move(image);
    st_->has_pending = true;
    ++st_->requested;
    st_->cv.notify_all();
  }

  // Wait until every save() so far is on disk (true), or its write failed or timeout_s passed (false; *why says which).
  bool flush(double timeout_s, std::string *why = nullptr) {
    if (!st_) return true;
    std::unique_lock<std::mutex> lk(st_->mu);
    const uint64_t want = st_->requested;
    if (!st_->cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return st_->completed >= want; })) {
      if (why) *why = "not finished in " + std::to_string(timeout_s) + " s";
      return false;
    }
    if (st_->ok_upto >= want) return true;
    if (why) *why = "write failed: " + st_->last_error;
    return false;
  }

  // flush, then end the thread. After a timeout the thread is detached (it finishes its write on its own and exits;
  // its state is shared, so nothing dangles).
  void stop(double timeout_s) {
    if (!st_) return;
    const bool done = flush(timeout_s);
    {
      std::lock_guard<std::mutex> lk(st_->mu);
      st_->quit = true;
      if (!done) st_->has_pending = false;  // abandon what was not started
      st_->cv.notify_all();
    }
    if (th_.joinable()) {
      if (done) th_.join();
      else th_.detach();
    }
    st_.reset();
  }

  // Shutdown, after the scheduler has stopped: write `image` (unsealed) on the calling thread, with no time cap (no
  // request waits for it), then end the thread. Saves not yet started are dropped (this image is newer); one in flight on
  // the thread finishes in the background and is not renamed over this one. Returns whether the final index is on disk;
  // *err says why not.
  bool finish(std::vector<uint8_t> image, std::string *err = nullptr) {
    if (!st_) {
      if (err) *err = "the index writer was not started";
      return false;
    }
    uint64_t seq = 0;
    {
      std::lock_guard<std::mutex> lk(st_->mu);
      st_->pending.clear();
      st_->has_pending = false;
      seq = ++st_->requested;
    }
    KvSpillIndex::seal_index(image);
    std::string e;
    bool ok = false;
    if (st_->path.empty()) {
      e = "no index path";
    } else {
      const std::string tmp = st_->path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + ".final";
      ok = KvSpillIndex::write_index_tmp(tmp, image, &e);
      if (ok) {
        std::lock_guard<std::mutex> pk(st_->pub_mu);
        ok = KvSpillIndex::publish_index_tmp(tmp, st_->path, &e);  // seq is the newest: nothing is renamed over it after this
        if (ok) st_->published = seq;
      }
    }
    if (!ok) st_->fails->fetch_add(1, std::memory_order_relaxed);
    bool busy = false;
    {
      std::lock_guard<std::mutex> lk(st_->mu);
      if (ok) {
        ++st_->writes;
        st_->ok_upto = seq;
      } else {
        st_->last_error = e;
      }
      st_->completed = std::max(st_->completed, seq);
      st_->quit = true;
      busy = st_->busy;
      st_->cv.notify_all();
    }
    if (th_.joinable()) {
      if (busy) th_.detach();  // its older write ends on its own; the state is shared, nothing dangles
      else th_.join();
    }
    st_.reset();
    if (!ok && err) *err = e;
    return ok;
  }

  uint64_t writes() const {
    if (!st_) return 0;
    std::lock_guard<std::mutex> lk(st_->mu);
    return st_->writes;
  }

  // Index writes that failed since start() (kept after stop(); /metrics xenithium:kv_spill_index_write_failures_total).
  uint64_t failures() const { return fails_->load(std::memory_order_relaxed); }

 private:
  struct State {
    std::string path;
    mutable std::mutex mu;
    std::condition_variable cv;
    std::vector<uint8_t> pending;
    bool has_pending = false, quit = false;
    uint64_t requested = 0, completed = 0, writes = 0;
    uint64_t ok_upto = 0;  // the newest save whose image (or a newer one) is on disk
    bool busy = false;     // the thread is writing an image
    std::string last_error;
    std::mutex pub_mu;       // held across a rename into place
    uint64_t published = 0;  // under pub_mu: the save whose image is at `path` (only a newer one may replace it)
    std::shared_ptr<std::atomic<uint64_t>> fails;
    // the flusher thread's own: failures in a row, when it last logged one
    uint64_t streak = 0;
    std::chrono::steady_clock::time_point last_log{};
  };
  static void run(State &st) {
    KvSpillIndex::on_flusher_thread() = true;
    std::unique_lock<std::mutex> lk(st.mu);
    for (;;) {
      st.cv.wait(lk, [&] { return st.has_pending || st.quit; });
      if (!st.has_pending) {
        if (st.quit) return;
        continue;
      }
      std::vector<uint8_t> img = std::move(st.pending);
      st.has_pending = false;
      st.busy = true;
      const uint64_t upto = st.requested;
      lk.unlock();
      KvSpillIndex::seal_index(img);
      std::string err;
      bool ok = false, superseded = false;
      if (st.path.empty()) {
        err = "no index path";
      } else {
        const std::string tmp = st.path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
        const bool wrote = KvSpillIndex::write_index_tmp(tmp, img, &err);
        std::lock_guard<std::mutex> pk(st.pub_mu);
        if (upto <= st.published) {  // finish() already put a newer index there: this one no longer matters
          if (wrote) ::unlink(tmp.c_str());
          superseded = true;
        } else if (wrote) {
          ok = KvSpillIndex::publish_index_tmp(tmp, st.path, &err);
          if (ok) st.published = upto;
        }
      }
      if (!ok && !superseded) {
        const uint64_t n = st.fails->fetch_add(1, std::memory_order_relaxed) + 1;
        const auto now = std::chrono::steady_clock::now();
        if (st.streak++ == 0 || now - st.last_log >= std::chrono::seconds(60)) {
          std::fprintf(stderr,
                       "engine: KV offload index write failed (%s); %s keeps the last index written, if any "
                       "(%llu failed write(s) so far; the next save tries again)\n",
                       err.c_str(), st.path.c_str(), static_cast<unsigned long long>(n));
          st.last_log = now;
        }
      } else if (ok && st.streak > 0) {
        std::fprintf(stderr, "engine: KV offload index written again after %llu failed write(s) in a row\n",
                     static_cast<unsigned long long>(st.streak));
        st.streak = 0;
      }
      lk.lock();
      st.busy = false;
      if (ok) {
        ++st.writes;
        st.ok_upto = std::max(st.ok_upto, upto);
      } else if (!superseded) {
        st.last_error = err;
      }
      st.completed = std::max(st.completed, upto);
      st.cv.notify_all();
    }
  }
  std::shared_ptr<State> st_;
  std::shared_ptr<std::atomic<uint64_t>> fails_ = std::make_shared<std::atomic<uint64_t>>(0);
  std::thread th_;
};

}  // namespace xenithium::model
