// Xenithium · whole-page KV copies on one card (the prefix cache's fork).
//
// A paged KV buffer holds physical page p at base + p x page_bytes (the K / V codes of a layer, its per-token scales,
// the drafter's). A fork gives a new sequence the KV of another sequence's first positions: logical page i of the source
// (physical src[i]) is copied to the new sequence's physical page dst[i], for every buffer, in one launch per buffer.
// Plain byte copies (16 bytes per item); page_bytes a multiple of 16, every base 16-byte aligned. The pairs are device
// memory ([n] src then [n] dst). Exact by construction: the gate is byte equality of the copied pages (test-kernels).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "xenithium/kernels/attention/kv_copy_ref.hpp"

#include <sycl/sycl.hpp>

namespace xenithium::kernels {

struct KvPageBuf {
  void *base = nullptr;
  size_t page_bytes = 0;
};

// For each buffer: pages src[i] -> dst[i], i < n (src / dst device ints). Submits only (one launch per buffer).
sycl::event kv_copy_pages(sycl::queue &q, const std::vector<KvPageBuf> &bufs, const int32_t *src, const int32_t *dst, int n);

// The same between two pools of one page layout: page src[i] of `from` -> page dst[i] of `to`. Either pool may be pinned
// host memory (a parked sequence's pages moved out of VRAM and back).
struct KvPageMove {
  const void *from = nullptr;
  void *to = nullptr;
  size_t page_bytes = 0;
};
sycl::event kv_move_pages(sycl::queue &q, const std::vector<KvPageMove> &moves, const int32_t *src, const int32_t *dst, int n);

// Disk checkpoints: gather/scatter logical pages into/from a dense host image.
// page_ids (device ints [n]) gives the physical pages of the logical pages in the dense image.
sycl::event kv_pack_pages(sycl::queue &q, const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n,
                          uint8_t *dense, size_t page_stride);
sycl::event kv_unpack_pages(sycl::queue &q, const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n,
                            const uint8_t *dense, size_t page_stride);

}  // namespace xenithium::kernels
