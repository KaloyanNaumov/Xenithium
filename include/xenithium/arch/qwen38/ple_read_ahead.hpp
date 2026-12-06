// Xenithium · qwen38 PLE read-ahead: the n-gram table rows of a prompt call read on their own reader and thread while
// the cards compute (PleTable::read_ahead), so a prompt chunk's ~65,536 random row reads stop running in series with
// its layers. Changes no byte: a take copies what the table holds, and a miss leaves the caller to read as before.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "xenithium/model/row_reader.hpp"

namespace xenithium::arch::qwen38 {

class PleReadAhead {
 public:
  // The table's segments and row size, and the reader threads of the read-ahead's own reader (made with its worker on
  // the first queue: a server that never prefills opens nothing).
  PleReadAhead(std::vector<model::RowReader::Segment> segs, size_t row_bytes, int threads);
  ~PleReadAhead();
  PleReadAhead(const PleReadAhead &) = delete;
  PleReadAhead &operator=(const PleReadAhead &) = delete;

  // Queues a read of rows `ids`. first: ahead of the reads already queued (a call's own rows, needed before the hint
  // for its next call). The oldest reads not yet started give way past kQueuedMax.
  void queue(std::span<const int64_t> ids, bool first);
  // Copies the rows `ids` into codes when a queued read's ids begin with exactly those (waiting for it to finish), and
  // drops it and every read queued before it; false (nothing copied) when none matches or its read failed.
  [[nodiscard]] bool take(std::span<const int64_t> ids, uint8_t *codes);
  // A queued read (running or not) begins with exactly `ids`: take would find it.
  [[nodiscard]] bool queued(std::span<const int64_t> ids) const;

  struct Stats {
    uint64_t queued = 0, taken = 0, missed = 0, dropped = 0;
    double wait_ms = 0;  // take's waits for a read still running
  };
  [[nodiscard]] Stats stats() const;

  // Reads kept queued: a call's own rows and the next call's (each a chunk's rows: 4,096 x 16 heads x 160 bytes =
  // 10.5 MB of FP8 rows).
  static constexpr size_t kQueuedMax = 2;

 private:
  struct Job {
    std::vector<int64_t> ids;
    std::vector<uint8_t> codes;
    bool done = false, failed = false;
  };
  void work();
  // the queued job whose ids begin with `ids` (its index), or the queue's size
  size_t find(std::span<const int64_t> ids) const;

  std::vector<model::RowReader::Segment> segs_;
  size_t row_bytes_ = 0;
  int threads_ = 0;
  std::unique_ptr<model::RowReader> reader_;
  std::thread worker_;
  mutable std::mutex mu_;
  std::condition_variable work_cv_, done_cv_;
  std::deque<std::shared_ptr<Job>> queue_;  // queued and running reads, oldest first
  std::shared_ptr<Job> running_;
  bool stop_ = false;
  Stats stats_;
};

}  // namespace xenithium::arch::qwen38
