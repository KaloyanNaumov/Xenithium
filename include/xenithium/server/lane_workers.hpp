// Xenithium · a worker thread per lane, each running its lane's jobs first in, first out. A job still queued when the
// lanes' wait has passed is run as expired at that moment, by one thread that serves only those, so jobs queued behind
// a slow one are answered on time (by whoever posted them) instead of piling up. The threads start with the first job.
#pragma once

#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xenithium::server {

template <typename Job>
  requires std::movable<Job> && std::default_initializable<Job>
class LaneWorkers {
 public:
  using Run = std::function<void(Job job, bool expired)>;  // on a lane's thread or the expiry thread, no lock held

  LaneWorkers(size_t lanes, std::chrono::milliseconds max_wait, Run run) : lanes_(lanes), max_wait_(max_wait), run_(std::move(run)) {}
  ~LaneWorkers() { static_cast<void>(stop()); }  // jobs still queued are dropped: a caller that must answer them calls stop()
  LaneWorkers(const LaneWorkers &) = delete;
  LaneWorkers &operator=(const LaneWorkers &) = delete;

  // Queues `job` on `lane`. After stop() the job is kept for no one: post only while the workers serve.
  void post(size_t lane, Job job) {
    if (lane >= lanes_.size()) throw std::out_of_range("LaneWorkers: lane " + std::to_string(lane) + " of " + std::to_string(lanes_.size()));
    Lane &l = lanes_[lane];
    {
      std::lock_guard<std::mutex> lk(mu_);
      l.jobs.push_back({.job = std::move(job), .posted = Clock::now()});
      if (!l.thread.joinable()) l.thread = std::thread([this, &l] { serve(l); });
      if (!expiry_thread_.joinable()) expiry_thread_ = std::thread([this] { expire(); });
    }
    l.ready.notify_one();
    expiry_due_.notify_one();
  }

  // Lets each running job finish, joins the threads and returns the jobs no thread took, lane by lane.
  [[nodiscard]] std::vector<Job> stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stopping_ = true;
    }
    for (Lane &l : lanes_) l.ready.notify_all();
    expiry_due_.notify_all();
    if (expiry_thread_.joinable()) expiry_thread_.join();
    std::vector<Job> left;
    for (Lane &l : lanes_) {
      if (l.thread.joinable()) l.thread.join();
      for (Queued &q : l.jobs) left.push_back(std::move(q.job));
      l.jobs.clear();
    }
    return left;
  }

 private:
  using Clock = std::chrono::steady_clock;
  struct Queued {
    Job job;
    Clock::time_point posted;
  };
  struct Lane {
    std::deque<Queued> jobs;  // under mu_; oldest first
    std::condition_variable ready;
    std::thread thread;
  };

  void serve(Lane &l) {
    for (;;) {
      Queued q;
      {
        std::unique_lock<std::mutex> lk(mu_);
        l.ready.wait(lk, [&] { return stopping_ || !l.jobs.empty(); });
        if (stopping_) return;
        q = std::move(l.jobs.front());
        l.jobs.pop_front();
      }
      run_(std::move(q.job), Clock::now() >= q.posted + max_wait_);  // taken just as it expired: the same answer
    }
  }

  // The expiry thread: sleeps until the oldest queued job's wait is over, then runs every job whose wait is over as
  // expired. Each lane is first in, first out with one wait, so a lane's oldest job is the first of it to expire.
  void expire() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stopping_) {
      std::optional<Clock::time_point> due;
      for (const Lane &l : lanes_)
        if (!l.jobs.empty() && (!due || l.jobs.front().posted + max_wait_ < *due)) due = l.jobs.front().posted + max_wait_;
      if (!due) {
        expiry_due_.wait(lk);
        continue;
      }
      if (Clock::now() < *due) {
        expiry_due_.wait_until(lk, *due);
        continue;
      }
      std::vector<Job> expired;
      const auto now = Clock::now();
      for (Lane &l : lanes_)
        while (!l.jobs.empty() && now >= l.jobs.front().posted + max_wait_) {
          expired.push_back(std::move(l.jobs.front().job));
          l.jobs.pop_front();
        }
      lk.unlock();
      for (Job &j : expired) run_(std::move(j), true);
      lk.lock();
    }
  }

  std::vector<Lane> lanes_;  // sized once: each thread holds a reference to its lane
  const std::chrono::milliseconds max_wait_;
  const Run run_;
  std::mutex mu_;
  std::condition_variable expiry_due_;  // a job was queued, or stop()
  std::thread expiry_thread_;
  bool stopping_ = false;  // under mu_
};

}  // namespace xenithium::server
