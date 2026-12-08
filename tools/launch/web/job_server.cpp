// Xenithium · the server a console job measures (job_server.hpp).
#include "job_server.hpp"

#include "api_error.hpp"

namespace xenithium::launch::web {

JobServer::JobServer(ServerControl &server, const ServerControl::Lease &lease) : server_(server), lease_(lease) {
  const ServerState state = server_.state();
  model_before_ = server_.model_id();
  running_before_ = state != ServerState::stopped && state != ServerState::stopping;
}

std::optional<std::string> JobServer::serve(const LaunchRequest &r) {
  const bool serves_as_asked = !relaunched_ && r.overrides.empty() && server_.state() == ServerState::serving && server_.model_id() == r.model_id;
  if (serves_as_asked) return std::nullopt;
  relaunched_ = true;
  (void)server_.stop_and_wait(lease_, kDrainTimeoutS);
  return server_.launch_and_wait(lease_, r, kLaunchTimeout);
}

std::optional<std::string> JobServer::restore() {
  if (!relaunched_) return std::nullopt;
  (void)server_.stop_and_wait(lease_, kDrainTimeoutS);
  relaunched_ = false;
  if (!running_before_ || !model_before_) return std::nullopt;
  return server_.launch_and_wait(lease_, {.model_id = *model_before_, .preset_name = {}, .overrides = {}}, kLaunchTimeout);
}

ServerControl::Lease reserve_for_job(ServerControl &server, std::string what) {
  std::optional<ServerControl::Lease> lease = server.try_reserve(std::move(what));
  if (lease) return std::move(*lease);
  // busy_reason names a job bare ("benchmark") and the server's own work with its article ("a launch").
  std::string holder = server.busy_reason().value_or("job");
  if (!holder.starts_with("a ")) holder = "a " + holder;
  throw ApiError(status::kConflict, "busy", "The server is busy with " + holder + ". Wait for it or cancel it.");
}

ServerRestorer::~ServerRestorer() {
  if (!server_.relaunched()) return;
  std::optional<std::string> failed;
  job_.log(LogLevel::info, "putting the server back as it was before the " + what_);
  try {
    failed = server_.restore();
  } catch (const std::exception &e) {
    failed = e.what();
  }
  if (!failed) return;
  job_.log(LogLevel::error, "the server was not put back after the " + what_ + ": " + *failed);
  activity_.note(ActivityLevel::warn, "The server was not put back after the " + what_ + ". Launch it from Serve.");
}

}  // namespace xenithium::launch::web
