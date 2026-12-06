#include "xenithium/arch/qwen38/ple_read_ahead.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>

namespace xenithium::arch::qwen38 {

PleReadAhead::PleReadAhead(std::vector<model::RowReader::Segment> segs, size_t row_bytes, int threads)
    : segs_(std::move(segs)), row_bytes_(row_bytes), threads_(threads) {}

PleReadAhead::~PleReadAhead() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  work_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void PleReadAhead::queue(std::span<const int64_t> ids, bool first) {
  if (ids.empty()) return;
  auto job = std::make_shared<Job>();
  job->ids.assign(ids.begin(), ids.end());
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!worker_.joinable()) {
      reader_ = std::make_unique<model::RowReader>(segs_, row_bytes_, threads_);
      worker_ = std::thread([this] { work(); });
    }
    // the oldest reads not yet started give way (a prompt that was cancelled, or calls cut shorter than a chunk)
    while (queue_.size() >= kQueuedMax && queue_.front() != running_) {
      queue_.pop_front();
      ++stats_.dropped;
    }
    if (first) queue_.push_front(std::move(job));
    else queue_.push_back(std::move(job));
    ++stats_.queued;
  }
  work_cv_.notify_all();
}

void PleReadAhead::work() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      auto next = [&] { return std::find_if(queue_.begin(), queue_.end(), [](const auto &j) { return !j->done; }); };
      work_cv_.wait(lk, [&] { return stop_ || next() != queue_.end(); });
      if (stop_) return;
      job = *next();
      running_ = job;
    }
    std::vector<uint8_t> codes(job->ids.size() * row_bytes_);
    bool failed = false;
    try {
      reader_->gather_distinct(job->ids.data(), job->ids.size(), codes.data());
    } catch (...) {
      failed = true;  // the call's own read reads them (and reports the error)
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      job->codes = std::move(codes);
      job->failed = failed;
      job->done = true;
      running_.reset();
    }
    done_cv_.notify_all();
  }
}

size_t PleReadAhead::find(std::span<const int64_t> ids) const {
  for (size_t j = 0; j < queue_.size(); ++j) {
    const Job &a = *queue_[j];
    if (a.ids.size() >= ids.size() && std::equal(ids.begin(), ids.end(), a.ids.begin())) return j;
  }
  return queue_.size();
}

bool PleReadAhead::take(std::span<const int64_t> ids, uint8_t *codes) {
  std::unique_lock<std::mutex> lk(mu_);
  if (queue_.empty()) return false;  // (nothing was hinted: not a miss)
  const size_t at = find(ids);
  if (at == queue_.size()) {
    ++stats_.missed;
    return false;
  }
  const std::shared_ptr<Job> job = queue_[at];
  const auto t0 = std::chrono::steady_clock::now();
  done_cv_.wait(lk, [&] { return job->done; });
  stats_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  // this read and the ones queued before it are spent (a running read is never dropped: it is done here)
  queue_.erase(queue_.begin(), queue_.begin() + static_cast<std::ptrdiff_t>(at) + 1);
  if (job->failed) {
    ++stats_.missed;
    return false;
  }
  std::memcpy(codes, job->codes.data(), ids.size() * row_bytes_);
  ++stats_.taken;
  return true;
}

bool PleReadAhead::queued(std::span<const int64_t> ids) const {
  std::lock_guard<std::mutex> lk(mu_);
  return find(ids) != queue_.size();
}

PleReadAhead::Stats PleReadAhead::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

}  // namespace xenithium::arch::qwen38
