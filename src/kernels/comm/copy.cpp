// Xenithium · the device-to-device copy as a kernel (comm/copy.hpp).
#include "xenithium/kernels/comm/copy.hpp"

#include <cstdint>

namespace xenithium::kernels {

namespace {

constexpr size_t kWordBytes = sizeof(uint32_t);

[[nodiscard]] bool word_aligned(const void *p) { return reinterpret_cast<uintptr_t>(p) % kWordBytes == 0; }

}  // namespace

sycl::event copy_by_kernel(sycl::queue &q, void *dst, const void *src, size_t bytes, const std::vector<sycl::event> &deps) {
  if (bytes % kWordBytes == 0 && word_aligned(dst) && word_aligned(src)) {
    auto *d = static_cast<uint32_t *>(dst);
    const auto *s = static_cast<const uint32_t *>(src);
    return q.parallel_for(sycl::range<1>(bytes / kWordBytes), deps, [=](sycl::id<1> i) { d[i] = s[i]; });
  }
  auto *d = static_cast<uint8_t *>(dst);
  const auto *s = static_cast<const uint8_t *>(src);
  return q.parallel_for(sycl::range<1>(bytes), deps, [=](sycl::id<1> i) { d[i] = s[i]; });
}

}  // namespace xenithium::kernels
