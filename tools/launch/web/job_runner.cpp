// Xenithium · a console job on its own thread (job_runner.hpp).
#include "job_runner.hpp"

#include <algorithm>

#include "json_out.hpp"

namespace xenithium::launch::web {

std::string_view name_of(JobState s) {
  switch (s) {
    case JobState::queued: return "queued";
    case JobState::running: return "running";
    case JobState::done: return "done";
    case JobState::failed: return "failed";
    case JobState::cancelled: return "cancelled";
  }
  return "failed";
}

void Job::stop_if_cancelled() const {
  if (cancel_asked()) throw JobCancelled();
}

void Job::report(std::string_view phase, int done, int total) { runner_.publish(JobState::running, phase, done, total); }

void Job::log(LogLevel level, std::string_view text) const { runner_.log_.add(level, LogSource::bench, text); }

void PhaseMeter::begin(std::string phase, int units) {
  done_before_phase_ += phase_units_;
  phase_units_ = units;
  in_phase_ = 0;
  phase_ = std::move(phase);
  job_.log(LogLevel::info, phase_);
  job_.report(phase_, done_before_phase_, total_);
}

void PhaseMeter::unit_done() {
  in_phase_ = std::min(in_phase_ + 1, phase_units_);
  job_.report(phase_, done_before_phase_ + in_phase_, total_);
}

std::function<void(std::string_view)> PhaseMeter::session_progress() {
  return [this](std::string_view line) {
    job_.log(LogLevel::info, line);
    if (line.ends_with(" done")) unit_done();
    job_.stop_if_cancelled();
  };
}

JobRunner::JobRunner(EventHub &hub, LogBook &log, std::string event, std::string id_key)
    : hub_(hub), log_(log), event_(std::move(event)), id_key_(std::move(id_key)) {}

JobRunner::~JobRunner() {
  std::lock_guard<std::mutex> g(mu_);
  stop_.request_stop();  // thread_, destroyed first, then joins the job
}

void JobRunner::start(json::Value id, ServerControl::Lease lease, Body body) {
  if (thread_.joinable()) thread_.join();  // the last job's thread: its lease is gone, so it has ended or ends now
  std::stop_token token;
  {
    std::lock_guard<std::mutex> g(mu_);
    id_ = std::move(id);
    stop_ = std::stop_source();
    token = stop_.get_token();
    started_ = std::chrono::steady_clock::now();
  }
  publish(JobState::queued, "", 0, 0);
  thread_ = std::jthread([this, token, lease = std::move(lease), body = std::move(body)]() mutable { run(token, std::move(lease), body); });
}

void JobRunner::run(std::stop_token stop, ServerControl::Lease lease, const Body &body) {
  std::optional<ServerControl::Lease> held;
  held.emplace(std::move(lease));
  Job job(*this, std::move(stop));
  JobState end = JobState::done;
  try {
    body(job, *held);
  } catch (const JobCancelled &) {
    end = JobState::cancelled;
  } catch (const std::exception &e) {
    end = JobState::failed;
    log_.add(LogLevel::error, LogSource::bench, event_ + " failed: " + e.what());
  }
  held.reset();
  int done = 0;
  int total = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (last_) {
      done = static_cast<int>(int_at(*last_, "done").value_or(0));
      total = static_cast<int>(int_at(*last_, "total").value_or(0));
    }
  }
  publish(end, "", end == JobState::done ? total : done, total);
  std::lock_guard<std::mutex> g(mu_);
  id_ = jnull();
  last_.reset();
}

bool JobRunner::cancel(const json::Value &id) {
  std::lock_guard<std::mutex> g(mu_);
  if (id_.is_null() || json::dump(id_) != json::dump(id)) return false;
  stop_.request_stop();
  return true;
}

std::optional<json::Value> JobRunner::current() const {
  std::lock_guard<std::mutex> g(mu_);
  return last_;
}

void JobRunner::publish(JobState state, std::string_view phase, int done, int total) {
  json::Value event;
  {
    std::lock_guard<std::mutex> g(mu_);
    std::optional<int64_t> eta_s;
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    if (state == JobState::done) eta_s = 0;
    else if (state == JobState::running && done > 0 && total >= done) eta_s = static_cast<int64_t>(elapsed_s * (total - done) / done);
    event = jobj({{id_key_, id_},
                  {"state", jstr(name_of(state))},
                  {"phase", jstr(phase)},
                  {"done", jint(done)},
                  {"total", jint(total)},
                  {"eta_s", jint_or_null(eta_s)}});
    last_ = event;
  }
  hub_.publish(event_, event);
}

}  // namespace xenithium::launch::web
