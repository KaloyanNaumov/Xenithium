// Xenithium · the prefix cache's optional disk tier: versioned checkpoints, one server per directory.
#pragma once

#include <cstddef>
#include <functional>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace xenithium::core {

class PrefixDiskCache {
 public:
  struct Entry {
    std::filesystem::path path;
    int64_t pos = 0;
    std::vector<int32_t> tokens;
    uint64_t bytes = 0;
    bool has_guard = false;
    int32_t guard = 0;
    int tier = 0;
  };

  PrefixDiskCache() = default;
  ~PrefixDiskCache();
  PrefixDiskCache(const PrefixDiskCache &) = delete;
  PrefixDiskCache &operator=(const PrefixDiskCache &) = delete;

  // Opens DIR, locks it (one server owns it), scans valid checkpoints for KEY, and applies the budget/age limits.
  void open(const std::string &dir, uint64_t cap_bytes, int64_t max_age_s, std::string key);
  [[nodiscard]] bool enabled() const { return lock_fd_ >= 0; }
  [[nodiscard]] std::string dir() const { return dir_.string(); }
  [[nodiscard]] const std::string &key() const { return key_; }
  [[nodiscard]] const std::vector<Entry> &entries() const { return entries_; }
  [[nodiscard]] uint64_t total_bytes() const;
  [[nodiscard]] bool fits(uint64_t payload_bytes, uint64_t token_count) const;

  // Longest checkpoint whose token history is a complete prefix of PROMPT (PROMPT must have a token after it).
  // A checkpoint with a guard token only matches when PROMPT's next token equals it; require_guard refuses legacy
  // checkpoints without one (models whose drafter state depends on that token).
  [[nodiscard]] const Entry *find(const std::vector<int32_t> &prompt, bool require_guard = false, int tier = 0) const;
  // Reads and verifies a checkpoint payload.
  [[nodiscard]] bool read(const Entry &e, std::vector<uint8_t> &payload) const;
  // Streams the verified payload from a read-only mapping, so a multi-GiB checkpoint does not need a heap copy.
  [[nodiscard]] bool read_stream(const Entry &e, const std::function<bool(const uint8_t *, size_t)> &use) const;
  // Writes an atomically replaced checkpoint. False when it cannot fit or the write fails.
  bool write(int64_t pos, const std::vector<int32_t> &tokens, const uint8_t *payload, size_t bytes,
             bool has_guard = false, int32_t guard = 0, int tier = 0);
  // Streams the payload through a writable mapping of the temporary file, then checksums and renames atomically.
  bool write_stream(int64_t pos, const std::vector<int32_t> &tokens, size_t bytes,
                    const std::function<bool(uint8_t *, size_t)> &fill,
                    bool has_guard = false, int32_t guard = 0, int tier = 0);
  void touch(const Entry &e) const;
  void remove(const Entry &e);  // an entry of entries(): the file and the entry (e is gone after it)
  // Removes entries past the age limit and then the least recently used until the byte cap holds.
  void maintain();
  // Seconds until the earliest live entry expires, or -1 when nothing expires.
  [[nodiscard]] double next_expiry_s() const;

 private:
  std::filesystem::path dir_;
  std::string key_;
  int lock_fd_ = -1;
  uint64_t cap_bytes_ = 0;
  int64_t max_age_s_ = 0;
  std::vector<Entry> entries_;
};

}  // namespace xenithium::core
