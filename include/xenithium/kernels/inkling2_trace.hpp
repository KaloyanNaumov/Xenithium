#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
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

// GPU time of each eager submission (--profile). Before each named submission the in-order queue gets a barrier.
// The queue has enable_profiling, so a barrier's end timestamp is the end of all earlier work: the time between two
// barriers is the GPU time of the submission between them, with its launch gap. A graph replay is one submission.
struct I2Profile {
  inline static thread_local I2Profile *current = nullptr;
  const char *stage = "";
  struct Mark {
    sycl::event done;
    std::string label;  // empty: the time to the next mark is host time between calls, not counted
  };
  std::vector<Mark> marks;
  struct Total {
    double ns = 0;
    long calls = 0;
  };
  std::map<std::string, Total> totals;  // "stage | kernel"
  void mark(sycl::queue &q, const char *kernel) {
    marks.push_back({q.ext_oneapi_submit_barrier(), kernel ? std::string(stage) + " | " + kernel : std::string()});
  }
  // After the queue drained: turn the marks into totals.
  void collect() {
    for (size_t i = 0; i + 1 < marks.size(); ++i) {
      if (marks[i].label.empty()) continue;
      const auto a = marks[i].done.get_profiling_info<sycl::info::event_profiling::command_end>();
      const auto b = marks[i + 1].done.get_profiling_info<sycl::info::event_profiling::command_end>();
      Total &t = totals[marks[i].label];
      t.ns += static_cast<double>(b - a);
      ++t.calls;
    }
    marks.clear();
  }
};

inline void i2_profile_stage(const char *stage) {
  if (auto *p = I2Profile::current) p->stage = stage;
}

inline sycl::queue &i2_trace_queue(sycl::queue &q, const char *stage) {
  if (auto *p = I2Profile::current) p->mark(q, stage);
  if (const auto *t = I2KernelTrace::current) {
    q.wait_and_throw();
    std::printf("inkling2 pos=%lld T=%d visit=%d %s\n", static_cast<long long>(t->pos), t->rows, t->visit, stage);
    std::fflush(stdout);
  }
  return q;
}

}  // namespace xenithium::kernels
