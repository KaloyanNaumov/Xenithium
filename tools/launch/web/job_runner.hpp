// Xenithium · a console job (a benchmark run, a lab experiment): one at a time on its own thread, holding the server's
// lease. Its progress goes to every browser as one event per change (`bench` or `lab`: {<id>, state, phase, done,
// total, eta_s}); a cancel takes effect at the job's next measured step, since a
// request in flight is never cut (its reply would be counted as an error).
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

#include "events.hpp"
#include "logbook.hpp"
#include "server_control.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

enum class JobState { queued, running, done, failed, cancelled };
[[nodiscard]] std::string_view name_of(JobState s);

// Thrown inside a job at a step's end once a cancel was asked. The bench library records what a scenario throws as a
// failed scenario and returns; the job's own check after the step throws it again.
class JobCancelled : public std::runtime_error {
 public:
  JobCancelled() : std::runtime_error("the job was cancelled") {}
};

class JobRunner;

// What a job's body reports through and asks about.
class Job {
 public:
  [[nodiscard]] bool cancel_asked() const { return stop_.stop_requested(); }
  // Throws JobCancelled once a cancel was asked: the body calls it between its steps.
  void stop_if_cancelled() const;
  // The phase now and the units of work done of all; the time left follows from the pace so far.
  void report(std::string_view phase, int done, int total);
  // A line in the console's log (source bench).
  void log(LogLevel level, std::string_view text) const;

 private:
  friend class JobRunner;
  Job(JobRunner &runner, std::stop_token stop) : runner_(runner), stop_(std::move(stop)) {}
  JobRunner &runner_;
  std::stop_token stop_;
};

// A job's units of work over its phases, as its progress events count them. Each phase promises units; a measuring
// step's end (a bench Session's progress line ending in " done": a pass, a stream count, a depth) is one of them. A
// phase that ends early (depths past the context are skipped) still counts its promised units.
class PhaseMeter {
 public:
  PhaseMeter(Job &job, int total_units) : job_(job), total_(total_units) {}
  // Ends the last phase at its promised units and starts `phase`.
  void begin(std::string phase, int units);
  void unit_done();
  // A bench Session's progress callback: the line to the log, a step's end counted, the job's cancel thrown at it.
  [[nodiscard]] std::function<void(std::string_view)> session_progress();

 private:
  Job &job_;
  int total_;
  int done_before_phase_ = 0;
  int phase_units_ = 0;
  int in_phase_ = 0;
  std::string phase_{};
};

class JobRunner {
 public:
  using Body = std::function<void(Job &, const ServerControl::Lease &)>;

  // `event` is the stream's event name ("bench", "lab"), `id_key` the job's id member ("run_id", "experiment_id").
  JobRunner(EventHub &hub, LogBook &log, std::string event, std::string id_key);
  ~JobRunner();  // a running job is asked to stop and waited for
  JobRunner(const JobRunner &) = delete;
  JobRunner &operator=(const JobRunner &) = delete;

  // Runs `body` on the job thread with the server's lease. The job ends `done` when the body returns, `cancelled` on
  // JobCancelled, `failed` on any other exception (its text goes to the log). The lease is released before the last
  // event, so a browser that reacts to it may launch at once.
  void start(json::Value id, ServerControl::Lease lease, Body body);
  // Asks the job with this id to stop; false when no such job runs.
  bool cancel(const json::Value &id);
  // The running job's last event; nullopt when none runs (what a new stream is told).
  [[nodiscard]] std::optional<json::Value> current() const;

 private:
  friend class Job;
  void publish(JobState state, std::string_view phase, int done, int total);
  void run(std::stop_token stop, ServerControl::Lease lease, const Body &body);

  EventHub &hub_;
  LogBook &log_;
  const std::string event_;
  const std::string id_key_;
  mutable std::mutex mu_;
  json::Value id_{};  // the running job's; null when none runs
  std::stop_source stop_{};  // the running job's cancel
  std::optional<json::Value> last_{};
  std::chrono::steady_clock::time_point started_{};
  std::jthread thread_{};  // last: destroyed (joined) first, while the members above still exist
};

}  // namespace xenithium::launch::web
