// The prefix-cache disk KV page pack/unpack kernels against their host references: exact bytes for several page counts,
// scrambled physical page ids, gaps in the dense page stride, buffers of different sizes, and untouched physical pages.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/kv_copy.hpp"

namespace k = xenithium::kernels;

namespace {
int g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
}  // namespace

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
  std::mt19937 rng(19);
  constexpr int kPhysPages = 19;
  for (const int n : {1, 2, 7, 17}) {
    for (const size_t gap : {size_t(0), size_t(16)}) {
      struct Spec {
        size_t bytes, off;
      };
      const Spec specs[] = {{16, 0}, {32, 16}, {48, 48 + gap}, {64, 96 + gap}};
      constexpr size_t kSpecs = sizeof(specs) / sizeof(specs[0]);
      size_t stride = 0;
      for (const auto &s : specs) stride = std::max(stride, s.off + s.bytes);
      stride = (stride + 15) / 16 * 16;

      std::vector<std::vector<uint8_t>> host(kSpecs);
      std::vector<uint8_t *> dev(kSpecs);
      std::vector<k::KvPackBuf> hbufs, dbufs;
      for (size_t b = 0; b < kSpecs; ++b) {
        host[b].resize(static_cast<size_t>(kPhysPages) * specs[b].bytes);
        for (auto &v : host[b]) v = static_cast<uint8_t>(rng());
        dev[b] = sycl::malloc_device<uint8_t>(host[b].size(), q);
        q.memcpy(dev[b], host[b].data(), host[b].size()).wait();
        hbufs.push_back({host[b].data(), specs[b].bytes, specs[b].off});
        dbufs.push_back({dev[b], specs[b].bytes, specs[b].off});
      }
      hbufs.push_back({nullptr, 0, 0});
      dbufs.push_back({nullptr, 0, 0});

      std::vector<int32_t> ids(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = (i * 5 + 3) % kPhysPages;
      int32_t *d_ids = sycl::malloc_device<int32_t>(static_cast<size_t>(n), q);
      q.memcpy(d_ids, ids.data(), static_cast<size_t>(n) * sizeof(int32_t)).wait();

      std::vector<uint8_t> ref(static_cast<size_t>(n) * stride, 0xA5);
      k::kv_pack_pages_ref(hbufs, ids.data(), n, ref.data(), stride);
      uint8_t *d_dense = sycl::malloc_device<uint8_t>(ref.size(), q);
      q.fill(d_dense, static_cast<uint8_t>(0xA5), ref.size()).wait();
      k::kv_pack_pages(q, dbufs, d_ids, n, d_dense, stride);
      q.wait();
      std::vector<uint8_t> got(ref.size());
      q.memcpy(got.data(), d_dense, got.size()).wait();
      expect(got == ref, "pack n=" + std::to_string(n) + " gap=" + std::to_string(gap) + ": exact bytes");

      const uint8_t poison = 0x3C;
      std::vector<std::vector<uint8_t>> want(kSpecs);
      std::vector<k::KvPackBuf> wbufs;
      for (size_t b = 0; b < kSpecs; ++b) {
        want[b].assign(static_cast<size_t>(kPhysPages) * specs[b].bytes, poison);
        wbufs.push_back({want[b].data(), specs[b].bytes, specs[b].off});
        q.fill(dev[b], poison, want[b].size()).wait();
      }
      wbufs.push_back({nullptr, 0, 0});
      k::kv_unpack_pages_ref(wbufs, ids.data(), n, ref.data(), stride);
      k::kv_unpack_pages(q, dbufs, d_ids, n, d_dense, stride);
      q.wait();
      bool exact = true, untouched = true;
      for (size_t b = 0; b < kSpecs; ++b) {
        std::vector<uint8_t> after(want[b].size());
        q.memcpy(after.data(), dev[b], after.size()).wait();
        exact &= after == want[b];
        for (int p = 0; p < kPhysPages; ++p)
          if (std::find(ids.begin(), ids.end(), p) == ids.end()) {
            const size_t at = static_cast<size_t>(p) * specs[b].bytes;
            untouched &= std::all_of(after.begin() + static_cast<std::ptrdiff_t>(at),
                                     after.begin() + static_cast<std::ptrdiff_t>(at + specs[b].bytes),
                                     [&](uint8_t v) { return v == poison; });
          }
      }
      expect(exact, "unpack n=" + std::to_string(n) + " gap=" + std::to_string(gap) + ": exact bytes");
      expect(untouched, "unpack n=" + std::to_string(n) + " gap=" + std::to_string(gap) + ": untouched physical pages");

      for (auto *d : dev) sycl::free(d, q);
      sycl::free(d_ids, q);
      sycl::free(d_dense, q);
    }
  }
  std::printf("%s: %d failure(s)\n", g_fail ? "FAILED" : "OK", g_fail);
  return g_fail ? 1 : 0;
}
