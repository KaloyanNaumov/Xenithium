// Xenithium · the server a console job measures, under the job's lease. serve() makes the wanted model serve with the
// wanted settings over its saved ones, relaunching only when it must (a benchmark of the current settings runs on the
// server as it is); restore() puts back what was there before: the model that served, with its saved settings, or a
// stopped server when it was stopped. A job never leaves its settings behind on a server that keeps running.
#pragma once

#include <chrono>
#include <optional>
#include <string>

#include "activity.hpp"
#include "job_runner.hpp"
#include "server_control.hpp"

namespace xenithium::launch::web {

class JobServer {
 public:
  // The drain a relaunch allows running replies (a restart's default drain).
  static constexpr int kDrainTimeoutS = 120;
  // How long a launch may take to serve: a large checkpoint from a slow disk loads in minutes; this bounds a start
  // that never serves.
  static constexpr std::chrono::seconds kLaunchTimeout{std::chrono::minutes(30)};

  JobServer(ServerControl &server, const ServerControl::Lease &lease);

  // nullopt once r.model_id serves with r.overrides over its saved settings; else why not (the launch's reason).
  [[nodiscard]] std::optional<std::string> serve(const LaunchRequest &r);
  // Whether serve() stopped the server it found (restore() then relaunches what served).
  [[nodiscard]] bool relaunched() const { return relaunched_; }
  // Puts the server back as it was before the first serve(); nullopt when it is (or nothing was changed), else why not.
  [[nodiscard]] std::optional<std::string> restore();

 private:
  ServerControl &server_;
  const ServerControl::Lease &lease_;
  std::optional<std::string> model_before_{};
  bool running_before_ = false;  // loading, warming or serving when the job began
  bool relaunched_ = false;
};

// The server reserved for a job: the lease, or ApiError 409 `busy` naming what holds it (a benchmark, a lab
// experiment, a launch, a restart).
[[nodiscard]] ServerControl::Lease reserve_for_job(ServerControl &server, std::string what);

// Puts the server back when a job's body ends, however it ends (done, failed, cancelled). A restore that fails goes to
// the log and the activity: the operator then launches the server from Serve.
class ServerRestorer {
 public:
  // `what` names the job in those lines ("benchmark run 12").
  ServerRestorer(JobServer &server, Job &job, ActivityLog &activity, std::string what)
      : server_(server), job_(job), activity_(activity), what_(std::move(what)) {}
  ~ServerRestorer();
  ServerRestorer(const ServerRestorer &) = delete;
  ServerRestorer &operator=(const ServerRestorer &) = delete;

 private:
  JobServer &server_;
  Job &job_;
  ActivityLog &activity_;
  std::string what_;
};

}  // namespace xenithium::launch::web
