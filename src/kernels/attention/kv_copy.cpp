#include "xenithium/kernels/attention/kv_copy.hpp"

#include <cstdint>
#include <stdexcept>

namespace xenithium::kernels {

class KvCopyPagesK;
class KvPackPagesK;
class KvUnpackPagesK;

sycl::event kv_copy_pages(sycl::queue &q, const std::vector<KvPageBuf> &bufs, const int32_t *src, const int32_t *dst, int n) {
  std::vector<KvPageMove> moves;
  moves.reserve(bufs.size());
  for (const KvPageBuf &b : bufs) moves.push_back({.from = b.base, .to = b.base, .page_bytes = b.page_bytes});
  return kv_move_pages(q, moves, src, dst, n);
}

sycl::event kv_move_pages(sycl::queue &q, const std::vector<KvPageMove> &moves, const int32_t *src, const int32_t *dst, int n) {
  sycl::event last;
  if (n <= 0) return last;
  for (const KvPageMove &m : moves) {
    if (!m.from || !m.to || m.page_bytes == 0) continue;
    if (m.page_bytes % 16 || reinterpret_cast<uintptr_t>(m.from) % 16 || reinterpret_cast<uintptr_t>(m.to) % 16)
      throw std::invalid_argument("kv_move_pages: page bytes and bases are 16-byte multiples");
    const size_t lanes = m.page_bytes / 16;  // 16-byte items per page
    const auto *from = static_cast<const sycl::uint4 *>(m.from);
    auto *to = static_cast<sycl::uint4 *>(m.to);
    const size_t total = lanes * static_cast<size_t>(n);
    constexpr size_t kWg = 256;
    last = q.parallel_for<KvCopyPagesK>(sycl::nd_range<1>((total + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) {
      const size_t g = it.get_global_id(0);
      if (g >= total) return;
      const size_t i = g / lanes, j = g % lanes;
      to[static_cast<size_t>(dst[i]) * lanes + j] = from[static_cast<size_t>(src[i]) * lanes + j];
    });
  }
  return last;
}

template <bool PACK>
sycl::event kv_pack_impl(sycl::queue &q, const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n,
                         uint8_t *dense, const uint8_t *src_dense, size_t page_stride) {
  sycl::event last;
  if (n <= 0) return last;
  if (page_stride % 16) throw std::invalid_argument("kv_pack_pages: page stride must be a multiple of 16 bytes");
  const uint8_t *aligned = PACK ? dense : src_dense;
  for (const KvPackBuf &b : bufs) {
    if (!b.base || b.page_bytes == 0) continue;
    if (b.page_bytes % 16 || b.offset % 16 || reinterpret_cast<uintptr_t>(b.base) % 16 ||
        !aligned || reinterpret_cast<uintptr_t>(aligned) % 16)
      throw std::invalid_argument("kv_pack_pages: page bytes, offsets and bases must be 16-byte multiples");
    const size_t lanes = b.page_bytes / 16, page_lanes = page_stride / 16;
    const size_t total = lanes * static_cast<size_t>(n);
    auto *base = static_cast<sycl::uint4 *>(b.base);
    auto *dst = reinterpret_cast<sycl::uint4 *>(dense);
    const auto *src = reinterpret_cast<const sycl::uint4 *>(src_dense);
    const size_t off = b.offset / 16;
    constexpr size_t kWg = 256;
    if constexpr (PACK) {
      last = q.parallel_for<KvPackPagesK>(sycl::nd_range<1>((total + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_id(0);
        if (g >= total) return;
        const size_t i = g / lanes, j = g % lanes;
        dst[i * page_lanes + off + j] = base[static_cast<size_t>(page_ids[i]) * lanes + j];
      });
    } else {
      last = q.parallel_for<KvUnpackPagesK>(sycl::nd_range<1>((total + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_id(0);
        if (g >= total) return;
        const size_t i = g / lanes, j = g % lanes;
        base[static_cast<size_t>(page_ids[i]) * lanes + j] = src[i * page_lanes + off + j];
      });
    }
  }
  return last;
}

sycl::event kv_pack_pages(sycl::queue &q, const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n,
                          uint8_t *dense, size_t page_stride) {
  return kv_pack_impl<true>(q, bufs, page_ids, n, dense, nullptr, page_stride);
}

sycl::event kv_unpack_pages(sycl::queue &q, const std::vector<KvPackBuf> &bufs, const int32_t *page_ids, int n,
                            const uint8_t *dense, size_t page_stride) {
  return kv_pack_impl<false>(q, bufs, page_ids, n, nullptr, dense, page_stride);
}

}  // namespace xenithium::kernels
