// Host gate for RowCache: the byte-capped row cache in front of a RowReader. Over a temp shard file with a header: rows
// gathered through the cache equal the bytes the file holds (hits, misses, repeats, the ends); the counters count ids;
// the byte cap holds and CLOCK evicts the unreferenced rows first; and every refusal (below the floor, past the RAM
// available, meminfo unreadable, an id out of range) says why with the numbers.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/model/row_cache.hpp"
#include "xenithium/model/row_reader.hpp"
#include "xenithium/util/host_mem.hpp"

namespace {
namespace m = xenithium::model;
namespace fs = std::filesystem;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr size_t kRowBytes = 16;
constexpr int64_t kRows = 200000;
constexpr uint64_t kHeader = 61;
constexpr uint64_t kCapRows = m::RowCache::kMinRows;  // the smallest cache there is
constexpr uint64_t kCapBytes = kCapRows * kRowBytes;

uint8_t byte_at(uint64_t off) { return static_cast<uint8_t>((off * 131 + 17) & 0xff); }

xenithium::util::HostMem host(double total_gib, double available_gib) {
  constexpr double kGib = 1073741824.0;
  xenithium::util::HostMem h;
  h.total = static_cast<uint64_t>(total_gib * kGib), h.available = static_cast<uint64_t>(available_gib * kGib), h.used = h.total - h.available, h.ok = true;
  return h;
}

std::vector<uint8_t> expected(int64_t id) {
  std::vector<uint8_t> row(kRowBytes);
  for (size_t i = 0; i < kRowBytes; ++i) row[i] = byte_at(kHeader + static_cast<uint64_t>(id) * kRowBytes + i);
  return row;
}

size_t wrong(m::RowCache &c, m::RowReader &r, const std::vector<int64_t> &ids, size_t *read = nullptr) {
  std::vector<uint8_t> out(ids.size() * kRowBytes, 0xA5);
  const size_t got = c.gather(r, ids.data(), ids.size(), out.data());
  if (read) *read = got;
  size_t bad = 0;
  for (size_t i = 0; i < ids.size(); ++i)
    if (std::memcmp(out.data() + i * kRowBytes, expected(ids[i]).data(), kRowBytes) != 0) ++bad;
  return bad;
}

std::string refusal(int64_t table_rows, uint64_t cap_bytes, const xenithium::util::HostMem &h) {
  try {
    m::RowCache c(table_rows, kRowBytes, cap_bytes, 2.0, &h);
  } catch (const std::invalid_argument &e) {
    return e.what();
  }
  return "";
}
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("xen-rowcache-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const fs::path f = dir / "t.bin";
  {
    const uint64_t bytes = kHeader + static_cast<uint64_t>(kRows) * kRowBytes + 40;
    std::vector<uint8_t> b(bytes);
    for (uint64_t o = 0; o < bytes; ++o) b[o] = byte_at(o);
    std::ofstream(f, std::ios::binary).write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
  }
  m::RowReader reader({{f.string(), kHeader, kRows}}, kRowBytes, 4);
  const auto roomy = host(64, 40);

  {  // bytes, counters, repeats
    m::RowCache c(kRows, kRowBytes, kCapBytes, 2.0, &roomy);
    expect(c.capacity_rows() == kCapRows && c.stats().capacity_bytes == kCapBytes, "cache: the capacity is the bytes asked for, in rows");
    std::vector<int64_t> ids;
    for (int64_t i = 0; i < 5000; ++i) ids.push_back((i * 7919) % kRows);
    size_t read = 0;
    expect(wrong(c, reader, ids, &read) == 0, "cache: a cold gather returns the bytes the file holds");
    auto st = c.stats();
    expect(st.hits == 0 && st.misses == ids.size() && read == ids.size() && st.rows == ids.size() && st.bytes == ids.size() * kRowBytes,
           "cache: a cold gather is all misses, read once each, and held (" + std::to_string(st.misses) + " misses, " + std::to_string(st.rows) + " rows)");
    expect(wrong(c, reader, ids, &read) == 0 && read == 0, "cache: the same ids again are the same bytes and read nothing");
    st = c.stats();
    expect(st.hits == ids.size() && st.misses == ids.size() && st.evictions == 0, "cache: the second gather is all hits (" + std::to_string(st.hits) + ")");
    std::vector<int64_t> rep(700, 123456);  // a row asked for 700 times in one gather: one read, one slot
    expect(wrong(c, reader, rep, &read) == 0 && read == 1 && c.stats().rows == ids.size() + 1, "cache: a row repeated in a gather is read and held once");
    std::vector<int64_t> ends = {0, kRows - 1, 0, kRows - 1};
    expect(wrong(c, reader, ends) == 0, "cache: the first and the last row of the table");
    std::vector<int64_t> mixed = {ids[0], 42, ids[1], 43, 42};  // hits and misses in one gather
    expect(wrong(c, reader, mixed) == 0, "cache: hits and misses mixed in one gather keep their places");
  }
  {  // the cap holds and CLOCK keeps what was asked for again
    m::RowCache c(kRows, kRowBytes, kCapBytes, 2.0, &roomy);
    std::vector<int64_t> hot, fill;
    for (int64_t i = 0; i < 10000; ++i) hot.push_back(i);
    for (int64_t i = 10000; i < static_cast<int64_t>(kCapRows); ++i) fill.push_back(i);
    expect(wrong(c, reader, hot) == 0 && wrong(c, reader, fill) == 0 && c.stats().rows == kCapRows && c.stats().evictions == 0, "cache: filled to its capacity, nothing evicted");
    expect(wrong(c, reader, hot) == 0, "cache: the hot rows asked for again (their reference bits set)");
    std::vector<int64_t> stream;  // 30000 new rows push 30000 out
    for (int64_t i = 0; i < 30000; ++i) stream.push_back(static_cast<int64_t>(kCapRows) + i);
    expect(wrong(c, reader, stream) == 0, "cache: a stream of new rows past the capacity returns the bytes");
    auto st = c.stats();
    expect(st.rows == kCapRows && st.bytes == kCapBytes && st.evictions == 30000, "cache: the byte cap holds, one eviction per new row (" + std::to_string(st.evictions) + ")");
    const uint64_t before = st.hits;
    size_t read = 0;
    expect(wrong(c, reader, hot, &read) == 0 && read == 0 && c.stats().hits - before == hot.size(), "cache: the referenced rows survived the stream, the unreferenced ones went");
    std::vector<int64_t> gone(fill.begin(), fill.begin() + 1000);  // the first rows the hand took
    expect(wrong(c, reader, gone, &read) == 0 && read == gone.size(), "cache: an evicted row is read again from the file (" + std::to_string(read) + " rows)");
  }
  {  // a capacity past the table holds the table
    m::RowCache c(kRows, kRowBytes, static_cast<uint64_t>(kRows) * kRowBytes * 4, 2.0, &roomy);
    expect(c.capacity_rows() == static_cast<uint64_t>(kRows), "cache: a capacity past the table is cut to the table");
    std::vector<int64_t> all;
    for (int64_t i = 0; i < kRows; ++i) all.push_back(i);
    expect(wrong(c, reader, all) == 0 && c.stats().evictions == 0 && c.stats().rows == static_cast<uint64_t>(kRows), "cache: the whole table fits, no eviction");
  }
  {  // refusals, with the numbers
    const std::string floor = refusal(kRows, kCapBytes - kRowBytes, roomy);
    expect(floor.find("below the floor") != std::string::npos && floor.find("65536") != std::string::npos, "refusal: below the floor says the floor (" + floor + ")");
    const std::string fit = refusal(320001536, 8ull << 30, host(16, 5));  // 8 GiB of 16-byte rows on a host with 5 GiB free
    expect(fit.find("do not fit") != std::string::npos && fit.find("available of") != std::string::npos && fit.find("largest cache that fits") != std::string::npos,
           "refusal: past the RAM available names the RAM and the largest size that fits (" + fit + ")");
    const std::string none = refusal(320001536, kCapBytes, host(16, 1.2));  // the row map alone is 1.19 GiB
    expect(none.find("no cache fits") != std::string::npos, "refusal: nothing fits says so (" + none + ")");
    xenithium::util::HostMem unread;
    const std::string meminfo = refusal(kRows, kCapBytes, unread);
    expect(meminfo.find("meminfo") != std::string::npos, "refusal: unreadable meminfo says so (" + meminfo + ")");
    const std::string zero = refusal(kRows, 0, roomy);
    expect(zero.find("0 bytes") != std::string::npos, "refusal: a zero capacity is not a cache");
    // the fit is exact: the largest size named is accepted, and one row more is not
    const auto h = host(16, 5);
    const uint64_t room = static_cast<uint64_t>(3.0 * 1073741824.0);  // 5 GiB available less the 2 GiB kept
    const uint64_t most = m::RowCache::max_capacity_bytes(320001536, kRowBytes, room);
    expect(most / kRowBytes >= kCapRows && m::RowCache::footprint(320001536, kRowBytes, most / kRowBytes) <= room &&
               m::RowCache::footprint(320001536, kRowBytes, most / kRowBytes + 1) > room,
           "refusal: the largest size that fits is the exact bound of the footprint (" + std::to_string(most) + " bytes)");
    expect(refusal(320001536, most, h).empty() && !refusal(320001536, most + kRowBytes * 4, h).empty(), "refusal: that size is accepted, a little more is refused");
    std::vector<int64_t> bad = {kRows};
    m::RowCache c(kRows, kRowBytes, kCapBytes, 2.0, &roomy);
    std::vector<uint8_t> out(kRowBytes);
    std::string err;
    try {
      c.gather(reader, bad.data(), 1, out.data());
    } catch (const std::exception &e) {
      err = e.what();
    }
    expect(err.find("out of range") != std::string::npos, "cache: an id out of range throws (" + err + ")");
    std::vector<int64_t> ok = {5};
    expect(wrong(c, reader, ok) == 0, "cache: it works after a refused id");
  }
  fs::remove_all(dir);
  std::printf("row cache: %d failed\n", g_failures);
  return g_failures ? 1 : 0;
}
