// Host gate for RowReader's residency: the table held in memory by mapping its files (make_resident). Over temp shard
// files with a header and a gap between segments: the rows gathered from the mapping equal the rows read from the drive
// and the bytes written; every refusal (a table that does not fit, a lock limit below the table, a short file, no
// readable meminfo) says why and leaves the reader reading from the drive; an id out of range throws.
#include <sys/resource.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

constexpr size_t kRowBytes = 160;
constexpr int64_t kRowsA1 = 400, kRowsA2 = 200, kRowsB = 300;
constexpr uint64_t kHeaderA = 37, kGapA = 1000, kHeaderB = 5;

uint8_t byte_at(int file, uint64_t off) { return static_cast<uint8_t>((off * 31 + static_cast<uint64_t>(file) * 7 + 3) & 0xff); }

void write_file(const fs::path &p, int file, uint64_t bytes) {
  std::vector<uint8_t> b(bytes);
  for (uint64_t o = 0; o < bytes; ++o) b[o] = byte_at(file, o);
  std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

// The host as the test says it is (GiB): the reader judges the table's fit by these, not by the machine running the test.
xenithium::util::HostMem host(double total_gib, double used_gib) {
  constexpr double kGib = 1073741824.0;
  xenithium::util::HostMem h;
  h.total = static_cast<uint64_t>(total_gib * kGib), h.used = static_cast<uint64_t>(used_gib * kGib), h.available = h.total - h.used, h.ok = true;
  return h;
}

std::string gather_error(m::RowReader &r, int64_t id) {
  std::vector<uint8_t> out(kRowBytes);
  try {
    r.gather(&id, 1, out.data());
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}
}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("xen-rowreader-resident-" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const fs::path fa = dir / "a.bin", fb = dir / "b.bin";
  const uint64_t a2_off = kHeaderA + static_cast<uint64_t>(kRowsA1) * kRowBytes + kGapA;
  write_file(fa, 0, a2_off + static_cast<uint64_t>(kRowsA2) * kRowBytes + 64);
  write_file(fb, 1, kHeaderB + static_cast<uint64_t>(kRowsB) * kRowBytes);
  const std::vector<m::RowReader::Segment> segs = {{fa.string(), kHeaderA, kRowsA1}, {fa.string(), a2_off, kRowsA2}, {fb.string(), kHeaderB, kRowsB}};
  const int64_t rows = kRowsA1 + kRowsA2 + kRowsB;

  auto expected = [&](int64_t id) {  // the bytes the files hold for a row id
    std::vector<uint8_t> row(kRowBytes);
    int file = 0;
    uint64_t off = 0;
    if (id < kRowsA1) off = kHeaderA + static_cast<uint64_t>(id) * kRowBytes;
    else if (id < kRowsA1 + kRowsA2) off = a2_off + static_cast<uint64_t>(id - kRowsA1) * kRowBytes;
    else file = 1, off = kHeaderB + static_cast<uint64_t>(id - kRowsA1 - kRowsA2) * kRowBytes;
    for (size_t i = 0; i < kRowBytes; ++i) row[i] = byte_at(file, off + i);
    return row;
  };
  std::vector<int64_t> ids;  // every row once, then repeats and the ends, in a scrambled order
  for (int64_t i = 0; i < rows; ++i) ids.push_back((i * 7919) % rows);
  for (int k = 0; k < 40; ++k) ids.push_back(k % 2 ? rows - 1 : 0);
  auto wrong = [&](m::RowReader &r) {
    std::vector<uint8_t> out(ids.size() * kRowBytes, 0xA5);
    r.gather(ids.data(), ids.size(), out.data());
    size_t bad = 0;
    for (size_t i = 0; i < ids.size(); ++i)
      if (std::memcmp(out.data() + i * kRowBytes, expected(ids[i]).data(), kRowBytes) != 0) ++bad;
    return bad;
  };

  {  // the baseline and the mapping give the bytes the files hold
    m::RowReader drive(segs, kRowBytes, 4);
    expect(!drive.resident() && wrong(drive) == 0, "resident: from the drive every row is the bytes the files hold");
    m::RowReader r(segs, kRowBytes, 4);
    std::string why;
    const auto h = host(64, 4);
    expect(!r.make_resident(m::Residency::off, 2.0, &why, &h) && !r.resident(), "resident: off maps nothing");
    const bool ok = r.make_resident(m::Residency::map, 2.0, &why, &h);
    expect(ok && r.resident() && !r.locked() && why.empty(), "resident: map succeeds on a host with room (" + why + ")");
    expect(r.resident_bytes() >= static_cast<uint64_t>(rows) * kRowBytes && r.resident_bytes() < static_cast<uint64_t>(rows) * kRowBytes + 3 * 4096 + kGapA,
           "resident: the mapped range is the segments' range per file (" + std::to_string(r.resident_bytes()) + " bytes)");
    expect(wrong(r) == 0, "resident: every row gathered from the mapping is the bytes the files hold (a header, a gap, two files)");
    std::vector<int64_t> rep(512, 17);
    std::vector<uint8_t> rout(rep.size() * kRowBytes);
    const size_t many = r.gather_distinct(rep.data(), rep.size(), rout.data());
    expect(many == 1 && std::memcmp(rout.data() + 100 * kRowBytes, expected(17).data(), kRowBytes) == 0,
           "resident: gather_distinct reads a repeated row once from the mapping");
    r.start(ids.data(), 3, rout.data());
    r.finish();
    expect(std::memcmp(rout.data() + kRowBytes, expected(ids[1]).data(), kRowBytes) == 0, "resident: start / finish gather from the mapping");
    expect(gather_error(r, rows).find("out of range") != std::string::npos && gather_error(r, -1).find("out of range") != std::string::npos,
           "resident: an id out of range throws (" + gather_error(r, rows) + ")");
    expect(gather_error(r, 3).empty(), "resident: the reader works after a refused id");
  }
  {  // the table does not fit: a refusal that says why, and the drive path goes on
    m::RowReader r(segs, kRowBytes, 4);
    std::string why;
    const auto tiny = host(0.000004, 0.000001);  // 4 KiB of RAM
    expect(!r.make_resident(m::Residency::map, 0.0, &why, &tiny) && !r.resident() && why.find("does not fit") != std::string::npos,
           "resident: a table past the RAM left is refused with the numbers (" + why + ")");
    expect(wrong(r) == 0, "resident: after a refusal the rows are still read from the drive");
    const auto busy = host(64, 63.9);  // RAM in use by the rest
    why.clear();
    expect(!r.make_resident(m::Residency::map, 2.0, &why, &busy) && why.find("does not fit") != std::string::npos,
           "resident: RAM taken by others (not cache) counts against the table (" + why + ")");
    xenithium::util::HostMem none;  // meminfo unreadable
    why.clear();
    expect(!r.make_resident(m::Residency::map, 2.0, &why, &none) && why.find("meminfo") != std::string::npos,
           "resident: no readable meminfo is a refusal that says so (" + why + ")");
  }
  {  // a file shorter than its segments
    const fs::path fs_short = dir / "short.bin";
    write_file(fs_short, 2, 1000);
    m::RowReader r({{fs_short.string(), 0, 100}}, kRowBytes, 2);
    std::string why;
    const auto h = host(64, 1);
    expect(!r.make_resident(m::Residency::map, 2.0, &why, &h) && why.find("shorter") != std::string::npos,
           "resident: a file shorter than its rows is refused (" + why + ")");
  }
  {  // lock: the limit below the table refuses; a limit above it locks (or says that it could not)
    rlimit old{};
    ::getrlimit(RLIMIT_MEMLOCK, &old);
    rlimit low = old;
    low.rlim_cur = 4096;
    if (::setrlimit(RLIMIT_MEMLOCK, &low) == 0) {
      m::RowReader r(segs, kRowBytes, 4);
      std::string why;
      const auto h = host(64, 1);
      expect(!r.make_resident(m::Residency::lock, 2.0, &why, &h) && !r.resident() && why.find("RLIMIT_MEMLOCK") != std::string::npos,
             "resident: lock below RLIMIT_MEMLOCK is refused naming the limit (" + why + ")");
      ::setrlimit(RLIMIT_MEMLOCK, &old);
    } else {
      std::printf("[SKIP] resident: cannot lower RLIMIT_MEMLOCK here\n");
    }
    rlimit high = old;
    high.rlim_cur = high.rlim_max;  // as far as this process may go
    ::setrlimit(RLIMIT_MEMLOCK, &high);
    m::RowReader r(segs, kRowBytes, 4);
    std::string why;
    const auto h = host(64, 1);
    const bool ok = r.make_resident(m::Residency::lock, 2.0, &why, &h);
    if (!ok && why.find("RLIMIT_MEMLOCK") != std::string::npos) std::printf("[SKIP] resident: this process may not lock the table (%s)\n", why.c_str());
    else
      expect(ok && r.resident() && wrong(r) == 0,
             std::string("resident: lock leaves the table mapped and readable, ") + (r.locked() ? "locked" : "not locked (mlock refused here, said on stderr)"));
    ::setrlimit(RLIMIT_MEMLOCK, &old);
  }
  fs::remove_all(dir);
  std::printf("row reader residency: %d failed\n", g_failures);
  return g_failures ? 1 : 0;
}
