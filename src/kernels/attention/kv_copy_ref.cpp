// Exact host references for the paged KV checkpoint pack/unpack kernels (kernels/attention/kv_copy.hpp).
#include "xenithium/kernels/attention/kv_copy_ref.hpp"

#include <cstring>

namespace xenithium::kernels {

void kv_pack_pages_ref(const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n, uint8_t *dense, size_t page_stride) {
  if (n <= 0) return;
  for (const KvPackBuf &b : bufs) {
    if (!b.base || b.page_bytes == 0) continue;
    const auto *base = static_cast<const uint8_t *>(b.base);
    for (int i = 0; i < n; ++i)
      std::memcpy(dense + static_cast<size_t>(i) * page_stride + b.offset,
                  base + static_cast<size_t>(page_ids[i]) * b.page_bytes, b.page_bytes);
  }
}

void kv_unpack_pages_ref(const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n, const uint8_t *dense, size_t page_stride) {
  if (n <= 0) return;
  for (const KvPackBuf &b : bufs) {
    if (!b.base || b.page_bytes == 0) continue;
    auto *base = static_cast<uint8_t *>(b.base);
    for (int i = 0; i < n; ++i)
      std::memcpy(base + static_cast<size_t>(page_ids[i]) * b.page_bytes,
                  dense + static_cast<size_t>(i) * page_stride + b.offset, b.page_bytes);
  }
}

}  // namespace xenithium::kernels
