#pragma once

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::i2dev {

namespace esimd = sycl::ext::intel::esimd;

// The producer and consumer can run on different Xe cores within one kernel. Bypass both L1 caches.
template <int N>
inline void publish_row(float *dest, esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::block_store<float, N>(dest, v, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                          esimd::cache_hint_L2<esimd::cache_hint::write_back>});
}

template <int N>
inline esimd::simd<float, N> read_row(const float *src) SYCL_ESIMD_FUNCTION {
  return esimd::block_load<float, N>(src, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                            esimd::cache_hint_L2<esimd::cache_hint::cached>});
}

// Each group announces completion once. Only the final group reads the whole published row.
// The queue is in order, so the next kernel cannot reuse count until this kernel has reset it.
inline bool last_group(int item, int groups, uint32_t *count, uint32_t slm_flag) SYCL_ESIMD_FUNCTION {
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
  esimd::barrier();
  if (item == 0) {
    const esimd::simd<uint32_t, 1> offset(0);
    const auto old = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(count, offset, esimd::simd_mask<1>(1));
    const bool last = old[0] == static_cast<uint32_t>(groups - 1);
    if (last) esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(count, offset, esimd::simd<uint32_t, 1>(0), esimd::simd_mask<1>(1));
    esimd::slm_scalar_store<uint32_t>(slm_flag, last);
  }
  esimd::barrier();
  const bool last = esimd::slm_scalar_load<uint32_t>(slm_flag) != 0;
  if (last) esimd::barrier();  // every item has read the flag before the epilogue reuses SLM
  if (last) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
  return last;
}

}  // namespace xenithium::kernels::i2dev
