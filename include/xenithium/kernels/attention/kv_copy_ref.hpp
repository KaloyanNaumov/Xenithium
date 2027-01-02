// Host-only pieces of the paged KV checkpoint copy: the pack/unpack buffer shape and their exact references.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xenithium::kernels {

// Each buffer's page has `page_bytes` bytes at `base`; the dense image has one block of `page_stride` bytes per page,
// with this buffer's bytes at `offset` inside each page block. page_ids gives the physical page of each logical page.
struct KvPackBuf {
  void *base = nullptr;
  size_t page_bytes = 0;
  size_t offset = 0;
};

void kv_pack_pages_ref(const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n, uint8_t *dense, size_t page_stride);
void kv_unpack_pages_ref(const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n, const uint8_t *dense, size_t page_stride);

}  // namespace xenithium::kernels
