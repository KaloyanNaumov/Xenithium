// Xenithium · a device-to-device copy as a kernel, for a copy the next kernel on the same in-order queue depends on.
//
// Why not q.memcpy: on the B60 (Level Zero v2 adapter, copy offload) a device-to-device memcpy on an in-order queue was
// seen overtaken by the next kernel, which then read the destination stale or overwrote the source before the copy read
// it. A kernel keeps the queue's order on every adapter. Host <-> device copies stay q.memcpy.
#pragma once

#include <cstddef>
#include <vector>

#include <sycl/sycl.hpp>

namespace xenithium::kernels {

// bytes from src to dst (device memory, not overlapping): 4-byte words when bytes and both pointers allow, else single
// bytes (the same bytes either way). deps: events the kernel waits for explicitly, for a copy right before it on the
// queue (the same hazard may run that one late).
sycl::event copy_by_kernel(sycl::queue &q, void *dst, const void *src, size_t bytes, const std::vector<sycl::event> &deps = {});

}  // namespace xenithium::kernels
