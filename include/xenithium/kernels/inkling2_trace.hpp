#pragma once

#include <cstdint>
#include <cstdio>
#include <sycl/sycl.hpp>

namespace xenithium::kernels {

// Host-side scope for one forward call. Only submissions on the traced thread are synchronized.
struct I2KernelTrace {
  inline static thread_local I2KernelTrace *current = nullptr;
  I2KernelTrace *previous = current;
  int rows, visit = -1;
  int64_t pos;
  I2KernelTrace(bool enabled, int t, int64_t p) : rows(t), pos(p) { current = enabled ? this : nullptr; }
  ~I2KernelTrace() { current = previous; }
};

inline sycl::queue &i2_trace_queue(sycl::queue &q, const char *stage) {
  if (const auto *t = I2KernelTrace::current) {
    q.wait_and_throw();
    std::printf("inkling2 pos=%lld T=%d visit=%d %s\n", static_cast<long long>(t->pos), t->rows, t->visit, stage);
    std::fflush(stdout);
  }
  return q;
}

}  // namespace xenithium::kernels
