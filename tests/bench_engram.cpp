// Xenithium · read time of the DeepSeek-V4.1 n-gram table rows (brief ds/06, gate "48 rows in 1.0 ms median, 3 ms p99").
// Host only. Reads random rows of `per_layer_token_embd.weight` with arch::deepseek41::EngramTable (direct reads, row
// cache off, start to finish including the bf16 decode):
//   bench_engram DS_GGUF_SHARD1 [SECOND_READER_FILE]
// Cases: 48 rows with direct reads, idle gaps 0 / 5 / 10 / 50 ms, keep-awake on and off (XEN_PLE_WAKE_MS is read
// when the reader is made), with a second reader that takes ~1 GB/s from the same drive (128 KiB O_DIRECT reads of
// SECOND_READER_FILE), and 196,608 rows (a 4K prompt). Prints `Cached` of /proc/meminfo before and after.
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/model/gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace xenithium;
namespace ds = xenithium::arch::deepseek41;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int64_t kRows = 768'022'850;

int64_t cached_kib() {
  std::ifstream f("/proc/meminfo");
  std::string k;
  int64_t v;
  std::string unit;
  while (f >> k >> v >> unit)
    if (k == "Cached:") return v;
  return -1;
}

// Pages of the file in the page cache (mincore): the table's own share of `Cached`.
int64_t resident_pages(const std::string &path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  const off_t size = ::lseek(fd, 0, SEEK_END);
  void *m = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  const size_t pages = (static_cast<size_t>(size) + 4095) / 4096;
  std::vector<unsigned char> v(pages);
  int64_t n = -1;
  if (m != MAP_FAILED && ::mincore(m, static_cast<size_t>(size), v.data()) == 0) {
    n = 0;
    for (const unsigned char c : v) n += c & 1;
  }
  if (m != MAP_FAILED) ::munmap(m, static_cast<size_t>(size));
  return n;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Stats {
  double med, p99, max;
};
Stats stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 99 / 100)], v.back()};
}

// ~1 GB/s of 128 KiB O_DIRECT reads at random aligned offsets: 2 threads, each 4 MiB every 8 ms.
struct SecondReader {
  std::atomic<bool> stop{false};
  std::thread t[2];
  std::atomic<int64_t> bytes{0};
  explicit SecondReader(const std::string &path) {
    for (int k = 0; k < 2; ++k) t[k] = std::thread([this, path, k] {
      const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
      if (fd < 0) {
        std::perror("second reader open");
        return;
      }
      const off_t size = ::lseek(fd, 0, SEEK_END);
      void *buf = std::aligned_alloc(4096, 128 << 10);
      std::mt19937_64 rng(7 + k);
      auto next = Clock::now();
      while (!stop) {
        for (int r = 0; r < 32; ++r) {
          const off_t off = static_cast<off_t>(rng() % static_cast<uint64_t>(size / (128 << 10) - 1)) * (128 << 10);
          if (::pread(fd, buf, 128 << 10, off) > 0) bytes += 128 << 10;
        }
        next += std::chrono::milliseconds(8);
        std::this_thread::sleep_until(next);
      }
      std::free(buf);
      ::close(fd);
    });
  }
  ~SecondReader() {
    stop = true;
    for (auto &x : t) x.join();
  }
};

void run48(const char *label, ds::EngramTable &tab, int gap_ms, int iters, std::mt19937_64 &rng) {
  std::vector<int64_t> ids(ds::kEngramRowsPerToken);
  std::vector<uint16_t> out(ds::kEngramLayers * ds::kEngramDim);
  std::vector<double> t;
  for (int it = 0; it < iters; ++it) {
    for (auto &id : ids) id = static_cast<int64_t>(rng() % kRows);
    if (gap_ms) std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
    const auto t0 = Clock::now();
    tab.start(ids.data(), 1);
    tab.finish(out.data());
    t.push_back(ms_since(t0));
  }
  const Stats s = stats(t);
  std::printf("%-44s gap %2d ms  n %5d  median %.3f ms  p99 %.3f ms  max %.3f ms\n", label, gap_ms, iters, s.med, s.p99, s.max);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s DS_GGUF_SHARD1 [SECOND_READER_FILE]\n", argv[0]);
    return 2;
  }
  const model::GgufModel g = model::GgufModel::open(argv[1]);
  const std::string second = argc > 2 ? argv[2] : "";
  const ds::EngramTable::Options opt{true, 0, 20.0};
  const int iters = std::getenv("BENCH_ITERS") ? std::atoi(std::getenv("BENCH_ITERS")) : 2000;
  std::mt19937_64 rng(1);
  int64_t rows_total = 0;

  const std::string eng = g.shards().at(g.at("per_layer_token_embd.weight").shard).path;
  const int64_t c0 = cached_kib(), r0 = resident_pages(eng);
  std::printf("Cached before: %lld MiB, table pages in the page cache: %lld\n", static_cast<long long>(c0 / 1024), static_cast<long long>(r0));
  for (const char *wake : {"4", "0"}) {
    ::setenv("XEN_PLE_WAKE_MS", wake, 1);
    ds::EngramTable rr(g, opt);
    std::printf("-- direct, io_uring %d, keep-awake %s ms\n", rr.reader().uring(), wake);
    run48("48 rows warm-up", rr, 0, 200, rng);
    for (int gap : {0, 5, 10, 50}) run48("48 rows", rr, gap, gap == 50 ? iters / 4 : iters, rng);
    if (!second.empty()) {
      SecondReader sr(second);
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const auto t0 = Clock::now();
      const int64_t b0 = sr.bytes;
      for (int gap : {0, 10}) run48("48 rows, second reader", rr, gap, iters / 2, rng);
      std::printf("   second reader rate: %.2f GB/s\n", (sr.bytes - b0) / (ms_since(t0) * 1e6));
    }
    rows_total += rr.rows_read();
  }
  {
    ::setenv("XEN_PLE_WAKE_MS", "4", 1);
    ds::EngramTable rr(g, opt);
    std::vector<int64_t> ids(4096 * ds::kEngramRowsPerToken);
    std::vector<uint16_t> out(4096 * ds::kEngramLayers * ds::kEngramDim);
    for (auto &id : ids) id = static_cast<int64_t>(rng() % kRows);
    const auto t0 = Clock::now();
    rr.gather(ids.data(), 4096, out.data());
    std::printf("-- direct, 196,608 rows (4K prompt): %.1f ms\n", ms_since(t0));
    rows_total += rr.rows_read();
  }
  const int64_t c1 = cached_kib(), r1 = resident_pages(eng);
  std::printf("rows read: %lld\n", static_cast<long long>(rows_total));
  std::printf("Cached after: %lld MiB (delta %+lld MiB, all processes), table pages in the page cache: %lld (delta %+lld = %+.2f MiB)\n",
              static_cast<long long>(c1 / 1024), static_cast<long long>((c1 - c0) / 1024), static_cast<long long>(r1),
              static_cast<long long>(r1 - r0), (r1 - r0) * 4096.0 / (1 << 20));
  return 0;
}
