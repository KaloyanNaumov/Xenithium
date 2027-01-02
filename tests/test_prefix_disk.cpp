// Host gate for the prefix cache's optional disk tier (core/prefix_disk.cpp).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "xenithium/core/prefix_disk.hpp"

namespace fs = std::filesystem;
using xenithium::core::PrefixDiskCache;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("xen-prefix-disk-test-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::vector<int32_t> tokens = {10, 11, 12, 13};
  const std::vector<uint8_t> payload = {1, 2, 3, 4, 5, 6, 7, 8};
  {
    PrefixDiskCache cache;
    cache.open(dir.string(), 1ull << 20, 0, "model-a");
    expect(cache.enabled() && cache.entries().empty(), "open: empty directory, no checkpoints");
    expect(cache.write(3, {10, 11, 12}, payload.data(), payload.size()), "write: stores a checkpoint");
    const auto *hit = cache.find({10, 11, 12, 99});
    expect(hit && hit->pos == 3 && hit->tokens == std::vector<int32_t>({10, 11, 12}), "find: longest token-identical prefix");
    expect(cache.find({10, 11, 99, 4}) == nullptr, "find: a mismatching prefix is not used");
    expect(cache.find({10, 11, 12}) == nullptr, "find: a checkpoint equal to the whole prompt is not used");
    std::vector<uint8_t> got;
    expect(cache.read(*hit, got) && got == payload, "read: payload verifies");
    cache.touch(*hit);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    expect(cache.write(4, tokens, payload.data(), payload.size()), "write: stores a longer checkpoint");
    const auto *longest = cache.find({10, 11, 12, 13, 5});
    expect(longest && longest->pos == 4, "find: the longest matching checkpoint wins");
    bool locked = false;
    {
      PrefixDiskCache second;
      try {
        second.open(dir.string(), 1ull << 20, 0, "model-a");
      } catch (const std::runtime_error &) {
        locked = true;
      }
    }
    expect(locked, "open: a second server fails on an owned directory");
  }
  {
    PrefixDiskCache cache;
    cache.open(dir.string(), 1ull << 20, 0, "model-a");
    expect(cache.entries().size() == 2, "reopen: checkpoints load from disk");
    expect(cache.find({10, 11, 12, 13, 5}) != nullptr, "reopen: a prefix is found again");
    std::vector<uint8_t> got;
    expect(cache.read(*cache.find({10, 11, 12, 13, 5}), got) && got == payload, "reopen: payload reads back");
  }
  {
    // A checkpoint with a guard token only matches the prompt whose token at pos equals it, in the same tier.
    const fs::path guard_dir = dir / "guard";
    PrefixDiskCache cache;
    cache.open(guard_dir.string(), 1ull << 20, 0, "k");
    std::vector<uint8_t> p(8, 3);
    expect(cache.write(2, {1, 2}, p.data(), p.size(), true, 3, 1), "guard: write with guard and tier");
    expect(cache.find({1, 2, 3}, true, 1) != nullptr, "guard: matching tier and next token");
    expect(cache.find({1, 2, 9}, false, 1) == nullptr, "guard: mismatching next token is refused");
    expect(cache.find({1, 2, 3}, false, 0) == nullptr, "guard: another tier is refused");
    expect(cache.find({1, 2, 3}, false, 1) != nullptr, "guard: non-strict find still checks the guard token");
    std::vector<uint8_t> got;
    expect(cache.read(*cache.find({1, 2, 3}, true, 1), got) && got == p, "guard: payload reads back");
  }
  {
    // A tiny cap keeps one of two checkpoints; the most recently written survives.
    const fs::path cap_dir = dir / "cap";
    PrefixDiskCache cache;
    cache.open(cap_dir.string(), 160, 0, "k");
    std::vector<uint8_t> p(80, 7);
    expect(cache.write(1, {1}, p.data(), p.size()), "cap: first checkpoint fits");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    expect(cache.write(2, {2, 3}, p.data(), p.size()), "cap: second checkpoint evicts the older one");
    expect(cache.entries().size() == 1 && cache.entries().front().pos == 2, "cap: oldest entry was removed");
    expect(!cache.write(3, {4, 5, 6}, std::vector<uint8_t>(500, 1).data(), 500), "cap: a checkpoint larger than the cap is refused");
  }
  {
    // Streamed checkpoints map the file directly; the callback's data verifies and a false callback aborts.
    const fs::path stream_dir = dir / "stream";
    PrefixDiskCache cache;
    cache.open(stream_dir.string(), 1ull << 20, 0, "k");
    std::vector<uint8_t> p(4096);
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<uint8_t>(i * 37 + 5);
    expect(cache.write_stream(2, {1, 2}, p.size(), [&](uint8_t *dst, size_t n) { std::memcpy(dst, p.data(), n); return true; }),
           "stream: write through a mapping");
    std::vector<uint8_t> got;
    expect(cache.read_stream(*cache.find({1, 2, 3}, false, 0), [&](const uint8_t *src, size_t n) { got.assign(src, src + n); return true; }) &&
               got == p,
           "stream: read callback receives the exact payload");
    bool called = false;
    expect(!cache.read_stream(*cache.find({1, 2, 3}), [&](const uint8_t *, size_t) { called = true; return false; }) && called,
           "stream: a false callback fails the read");
  }
  {  // a cap of exactly one checkpoint keeps it, a byte less refuses it; auto never refuses the longest prompt's
    constexpr uint64_t kPayload = 4096, kTokens = 2;
    const std::string key = "k";
    const uint64_t one = PrefixDiskCache::file_bytes(key.size(), kPayload, kTokens);
    const std::vector<uint8_t> p(kPayload, 3);
    PrefixDiskCache exact, tight;
    exact.open((dir / "cap-exact").string(), one, 0, key);
    tight.open((dir / "cap-tight").string(), one - 1, 0, key);
    expect(exact.fits(kPayload, kTokens) && exact.write(kTokens, {1, 2}, p.data(), p.size()) && exact.total_bytes() == one, "cap: a checkpoint of exactly the cap is kept");
    expect(!tight.fits(kPayload, kTokens) && !tight.write(kTokens, {1, 2}, p.data(), p.size()) && tight.entries().empty(), "cap: one byte less refuses it");
    constexpr uint64_t kGib = 1ull << 30;
    expect(PrefixDiskCache::auto_cap_bytes(kGib) == 8 * kGib && PrefixDiskCache::auto_cap_bytes(23 * kGib) == 23 * kGib,
           "cap: auto is 8 GiB, or the longest prompt's checkpoint when that is larger");
  }
  {
    const fs::path age_dir = dir / "age";
    PrefixDiskCache cache;
    cache.open(age_dir.string(), 1ull << 20, 1, "k");
    std::vector<uint8_t> p(16, 1);
    expect(cache.write(1, {1}, p.data(), p.size()), "age: checkpoint written");
    const fs::path old_file = cache.entries().front().path;
    const auto old = fs::file_time_type::clock::now() - std::chrono::seconds(10);
    fs::last_write_time(old_file, old);
    expect(cache.find({1, 2}) == nullptr, "age: an expired checkpoint is not matched before cleanup");
    expect(cache.next_expiry_s() == 0.0, "age: next expiry is immediate for an expired file");
    cache.maintain();
    expect(cache.entries().empty() && !fs::exists(old_file), "age: a checkpoint past max age is removed");
  }
  {
    const fs::path touch_dir = dir / "touch";
    PrefixDiskCache cache;
    cache.open(touch_dir.string(), 1ull << 20, 2, "k");
    std::vector<uint8_t> p(16, 4);
    expect(cache.write(1, {1}, p.data(), p.size()), "touch: checkpoint written");
    const auto old = fs::file_time_type::clock::now() - std::chrono::seconds(10);
    fs::last_write_time(cache.entries().front().path, old);
    expect(cache.find({1, 2}) == nullptr, "touch: old checkpoint not matched");
    cache.touch(cache.entries().front());
    expect(cache.find({1, 2}) != nullptr, "touch: a successful restore refreshes max age");
    const double left = cache.next_expiry_s();
    expect(left > 1.0 && left <= 2.0, "touch: refreshed expiry is in the future");
  }
  fs::remove_all(dir);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
