// Xenithium · the expert store's stripes: the routed experts of a GGUF pack (GLM-5.3-Flash, DeepSeek-V4.1-Flash) copied,
// bit for bit, into one file on each of several drives, so the cold-expert reads of one step are issued to all of them at
// once.
//
//   --expert-store-config '{"dirs":["/ssd0/x","/ssd1/x","/ssd2/x"],"io_threads":12,"xen_weights":[1,0.9,0.7]}'
//
// The GGUF stays where it is and stays the source: the stripes are a durable copy of the experts' bytes in the order of
// the drives, built from it (xenithium-bake expert-stripe, or at load with build "auto"). Without `dirs` the store reads
// the GGUF in place, as before.
//
// A stripe file holds one record for each expert it was given: [gate][up][down], each part padded to 4 KiB, the record
// starting on a 4 KiB border. So one O_DIRECT read of the record's whole size takes the expert from one drive in one
// request, with no lead bytes (the GGUF's tensors start anywhere).
//
// Placement (iq_stripe_plan). Each expert goes to the drive that is least full against its weight: the experts of the
// best rank first (the route counts the pack was built with: the hot ones spread over the drives in proportion to the
// weights), under each drive's capacity. `xen_weights` is a drive's share of the read bandwidth (default 1 each);
// `xen_max_gib` caps the bytes a drive may take (default what its file system has free, less a reserve).
//
// Manifest. `xiqs-<build>.json` in every drive's directory names the stripe files (size, mtime, weight), the GGUF it was
// built from (XIQ.json's shard list: file, size, mtime) and the place of every expert (drive, offset). The store finds
// the files by name in the directories it is given, in any order, so a drive may be mounted elsewhere.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::arch::common {

// The bounds of a read's seconds in the store's histograms (one read = one expert from one drive, or one expert's three
// ranges of the GGUF): a fast drive's 20 MB expert takes about 3 ms.
inline constexpr double kIqReadBounds[] = {0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 1.0};
inline constexpr int kIqReadBuckets = static_cast<int>(sizeof(kIqReadBounds) / sizeof(kIqReadBounds[0]));

// --expert-store-config, the subset this engine applies.
struct IqStripeSpec {
  enum class Build { automatic, never, rebuild };
  std::vector<std::string> dirs;  // one directory per drive; non-empty turns the stripes on
  std::vector<double> weights;    // [dir] read bandwidth share (> 0); empty = all 1
  std::vector<double> max_gib;    // [dir] the most it may hold; 0 or empty = the file system's free space less a reserve
  int io_threads = 0;             // reader threads of the direct cache over all drives; 0 = 4 for each drive (XEN_DIRECT_READERS: for each drive)
  bool direct = true;             // O_DIRECT where the file system takes it; false: buffered reads
  Build build = Build::automatic; // automatic: build at load when no manifest fits; never: refuse; rebuild: build at every load
  int build_threads = 0;          // threads of the build for each drive; 0 = 8
  bool on() const { return !dirs.empty(); }
};

// Parses the JSON. Every key not applied here is refused with the list of those that are. Empty text: off.
bool parse_expert_store_config(std::string_view text, IqStripeSpec &out, std::string &err);

struct IqStripePlan {
  std::vector<int32_t> dir;         // [key] the drive of the expert's record
  std::vector<uint64_t> off;        // [key] the record's offset in that drive's file (4 KiB aligned)
  std::vector<uint64_t> dir_bytes;  // [dir] bytes placed
  std::vector<uint64_t> dir_experts;
};

// The placement rule alone (no I/O). record_bytes[key] (key = m x experts + e, each a multiple of 4 KiB); rank[key] or null
// (key order); weights[dir] > 0; capacity[dir] bytes. false: the records do not fit (err names the bytes).
bool iq_stripe_plan(const std::vector<uint64_t> &record_bytes, const std::vector<double> *rank, const std::vector<double> &weights,
                    const std::vector<uint64_t> &capacity, IqStripePlan &out, std::string &err);

struct IqStripeManifest {
  struct Source {
    std::string file;
    uint64_t size = 0;
    int64_t mtime = 0;
  };
  struct File {
    std::string name;  // the file's name in its directory
    uint64_t size = 0;
    int64_t mtime = 0;
    double weight = 1;
    uint64_t experts = 0;
  };
  std::string build_id;
  int64_t created = 0;  // unix seconds
  int hidden = 0, inter = 0, experts = 0, first_layer = 0, layers = 0;
  std::vector<Source> source;  // XIQ.json's shards at the build
  std::vector<File> files;     // [dir]
  std::vector<int32_t> dir;    // [key]
  std::vector<uint64_t> off;   // [key]
};

std::string iq_stripe_manifest_json(const IqStripeManifest &m);
bool iq_stripe_manifest_parse(std::string_view text, IqStripeManifest &out, std::string &err);

// A record's size: the three parts, each padded to 4 KiB.
inline uint64_t iq_stripe_pad(uint64_t n) { return (n + 4095) & ~uint64_t(4095); }
inline uint64_t iq_stripe_record_bytes(uint64_t gu_expert, uint64_t dn_expert) { return 2 * iq_stripe_pad(gu_expert) + iq_stripe_pad(dn_expert); }

// The names: the manifest `xiqs-<id>.json` and the stripe file `xiqs-<id>-<dir>.bin`.
std::string iq_stripe_manifest_name(const std::string &build_id);
std::string iq_stripe_file_name(const std::string &build_id, int dir);

}  // namespace xenithium::arch::common
