// Xenithium · the GGUF IQ routed experts of GLM-5.3-Flash (spec 5.3): hot experts on the cards, cold experts in place.
//
// The experts stay in the GGUF shards, bit for bit. native/XIQ.json (written by xenithium-bake gguf-pack) gives, for each
// MoE slot m, the shard file, offset and bytes of its gate, up and down tensors. The store:
//   - maps every shard read-only and shared (the page cache is the cold store);
//   - picks the hot set (count / expert bytes, highest first; ties: lower m, then lower expert id) that fits the budget;
//   - reads each hot expert with O_DIRECT (many reads at once: the NVMe sleeps when it is idle), cuts it into one card
//     blob per card (spec 5.2: [gate rows][up rows][down rows]) in pinned staging, and copies the staging to VRAM;
//   - drops the hot experts' pages from the page cache (POSIX_FADV_DONTNEED), so only cold experts stay there;
//   - reads the cold experts' pages into the page cache at the end (MADV_POPULATE_READ), best rank first.
// An expert is hot on all cards or cold on all cards (TP). A kernel on a card never reads a cold expert: the CPU pool
// reads it through resolve(handle) or cold_view, which point into the map.
//
// Host mode (the constructor without a Fabric): no card is used. The hot card blobs go to host memory in place of
// VRAM, and card_blob returns a host pointer. For tests and tools on a computer without cards.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium {
class Fabric;
}

namespace xenithium::arch::common {

struct IqStoreConfig {
  int first_layer = 3, layers = 42, experts = 288, hidden = 4096, inter = 2048, cards = 2;
};

struct IqStoreOptions {
  std::string model_dir;                      // <OUT>: reads native/XIQ.json
  int64_t hot_bytes_per_card = -1;            // VRAM for card blobs on each card; -1 = all
  const std::vector<double> *rank = nullptr;  // route counts [layers][experts] (model/route_counts.hpp); null = even split
  int threads = 16;                           // reader threads of the gather and of the populate
  bool populate = true;                       // read the cold experts' pages into the page cache at load
  double lock_gib = 0;                        // > 0: mlock the cold experts (package G14). Not done yet: load throws
  bool hash = false;                          // keep a hash of each hot card blob (for verify())
};

struct IqStoreStats {
  double load_s = 0;                // wall time of load()
  double alloc_s = 0;               // VRAM (or host blob) and staging allocations
  double gather_s = 0;              // reads of the hot experts + cut into card blobs + copies to the cards
  double h2d_wait_s = 0;            // load thread: waits for the copy engine
  double populate_s = 0;            // MADV_POPULATE_READ of the cold experts
  uint64_t read_bytes = 0;          // bytes read from the drive for the hot experts (4 KiB aligned ranges)
  uint64_t h2d_bytes = 0;           // bytes to the cards, all cards (host mode: bytes to the host blobs)
  uint64_t mapped_bytes = 0;        // the shard maps (all shards, whole files)
  uint64_t cold_bytes = 0;          // the cold experts' bytes in the GGUF (all cards)
  uint64_t populated_bytes = 0;     // of cold_bytes: the bytes given to MADV_POPULATE_READ
  uint64_t locked_bytes = 0;        // mlock (always 0 now)
  int buffered_reads = 0;           // reads that O_DIRECT refused and that were done buffered
};

// The placement rule alone (no I/O). blob_bytes[m] = one card blob of slot m (IqBlobLayout::stride); experts per slot;
// budget = bytes of card blobs for each card (-1 = all). Returns hot flags [m][expert].
// rank given: sort (m, e) by rank[m][e] / (cards * blob_bytes[m]), highest first; ties: lower m, then lower e. Take
// experts in that order and stop at the first one that does not fit (so the hot set is always a prefix of the order).
// rank null: an even split. Round robin over m (m = 0, 1, ...), each slot takes its next lowest expert id; stop at the
// first one that does not fit.
std::vector<uint8_t> iq_hot_set(const std::vector<size_t> &blob_bytes, int experts, int cards, int64_t budget,
                                const std::vector<double> *rank);

// One blob of a staging batch: its destination allocation (an id, e.g. the slot m), dst and src address, bytes.
struct IqCopyBlob {
  int alloc;
  uint8_t *dst;
  const uint8_t *src;
  size_t bytes;
};
// One copy op (as l0::Queue::CopyOp).
struct IqCopy {
  uint8_t *dst;
  const uint8_t *src;
  size_t bytes;
};
// The copy ops of one batch (blobs in job order). Neighbour blobs merge into one run only when dst and src are both
// contiguous AND the two blobs have the same alloc. A Level Zero copy range must lie in one allocation: a range over two
// neighbouring allocations fails at append with ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY. Each run is cut into ops of at
// most chunk bytes.
std::vector<IqCopy> iq_copy_ops(const std::vector<IqCopyBlob> &blobs, size_t chunk);

class IqExpertStore {
 public:
  IqExpertStore(Fabric &, const IqStoreConfig &);
  explicit IqExpertStore(const IqStoreConfig &);  // host mode: host buffers in place of VRAM
  IqExpertStore(const IqExpertStore &) = delete;
  IqExpertStore &operator=(const IqExpertStore &) = delete;
  ~IqExpertStore();

  // Call once. Throws when XIQ.json does not match the config, or a shard's size or mtime differs from XIQ.json.
  void load(const IqStoreOptions &);
  const kernels::IqBlobLayout &layout(int m) const;  // m = MoE slot
  int hot_count(int m) const;
  int64_t hot_bytes(int card) const;  // bytes of the hot card blobs on this card now (sum of hot count x stride)
  int max_cold(int *m = nullptr) const;  // the largest cold count of one slot; *m = the first slot with it
  bool hot(int m, int expert) const;
  // Hot only: the device pointer (host mode: a host pointer). nullptr for a cold expert.
  const uint8_t *card_blob(int m, int expert, int card) const;
  // A view into the GGUF map (dn_stride = inter / 256 * iq_block_bytes(dn)). Valid for every expert; kernels on the
  // cards must not read it, the CPU pool reads it for cold experts.
  kernels::IqExpertView cold_view(int m, int expert, int card) const;
  static uint64_t handle(int m, int expert) { return 0x8000000000000000ull | (uint64_t(m) << 32) | uint32_t(expert); }
  // For the CPU pool: the cold_view of the expert in the handle. Throws on a bad handle.
  kernels::IqExpertView resolve(uint64_t handle, int card) const;
  // The live exchange, all cards together. hot = true: the expert's card blob on card c is at to[c] from now (the caller
  // wrote it there, for example with gather). hot = false: the expert is cold (to is not used; it may be null).
  // The hot counts follow. verify() refuses after a move.
  void relocate(int m, int expert, uint8_t *const *to, bool hot);
  // Writes the card blob of (m, expert, card) to host memory dst (layout(m).stride bytes; padding = 0), from the map.
  // For the exchange (a cold expert that becomes hot) and for tests.
  void gather(int m, int expert, int card, uint8_t *dst) const;
  // Needs hash = true at load. Reads every hot card blob back and compares its hash with the one taken at load; checks
  // each shard's size and mtime again (one mismatch for each changed shard). Returns the mismatches.
  int64_t verify(int threads = 16) const;
  const IqStoreStats &stats() const { return stats_; }
  bool host_mode() const { return fab_ == nullptr; }
  int cards() const { return cards_; }

 private:
  struct Part {  // one expert tensor of one slot in the GGUF
    int shard = -1;
    uint64_t offset = 0, bytes = 0;
  };
  struct Slot {
    kernels::IqBlobLayout lay;
    Part gate, up, down;
    uint64_t gu_expert = 0, dn_expert = 0;  // bytes of one expert in the gate (or up) tensor, in the down tensor
  };
  struct Shard {
    std::string path;
    uint64_t size = 0;
    int64_t mtime = 0;
    int fd = -1, fd_direct = -1;
    uint8_t *map = nullptr;
  };
  size_t key(int m, int e) const { return static_cast<size_t>(m) * cfg_.experts + e; }
  size_t loc_idx(int card, int m, int e) const { return (static_cast<size_t>(card) * cfg_.layers + m) * cfg_.experts + e; }
  void check(int m, int e, int card) const;
  void read_manifest(const std::string &path);
  void open_shards();
  void gather_hot(const IqStoreOptions &opt);
  void populate_cold(const IqStoreOptions &opt);
  void release_all();

  Fabric *fab_ = nullptr;
  IqStoreConfig cfg_;
  int cards_ = 0;
  bool loaded_ = false;
  std::vector<Slot> slots_;          // [m]
  std::vector<Shard> shards_;
  std::vector<int> hot_;             // [m] hot count
  std::vector<uint8_t> is_hot_;      // [m][expert]
  std::vector<int> slot_;            // [m][expert]: index in the slot's hot array (hot experts only)
  std::vector<uint8_t *> dev_;       // [card][m] hot blobs (VRAM, or host in host mode), may be null
  std::vector<uint8_t *> loc_;       // [card][m][expert] where the hot blob is now; null when cold
  std::vector<uint64_t> hash_;       // [m][expert][card], hot experts at load
  std::vector<double> order_key_;    // [m][expert] rank / expert bytes (for the populate order); empty = no rank
  bool moved_ = false;
  IqStoreStats stats_;
};

}  // namespace xenithium::arch::common
