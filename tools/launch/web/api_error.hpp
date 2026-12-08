// Xenithium · the web console's error answer: {"error": {"code", "message", "details"}} with its HTTP status. Any
// service or route throws it; the router turns it into the answer.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace xenithium::launch::web {

// HTTP statuses the console answers with.
namespace status {
constexpr int kOk = 200;
constexpr int kCreated = 201;
constexpr int kAccepted = 202;
constexpr int kNoContent = 204;
constexpr int kNotModified = 304;
constexpr int kBadRequest = 400;
constexpr int kUnauthorized = 401;
constexpr int kForbidden = 403;
constexpr int kNotFound = 404;
constexpr int kMethodNotAllowed = 405;
constexpr int kConflict = 409;
constexpr int kMisdirected = 421;
constexpr int kUnprocessable = 422;
constexpr int kTooManyRequests = 429;
constexpr int kInternal = 500;
constexpr int kBadGateway = 502;
constexpr int kUnavailable = 503;
}  // namespace status

// `message` follows the copy rules: what happened, then what to do. `details` holds a log line or a plan's reason.
class ApiError : public std::runtime_error {
 public:
  ApiError(int http_status, std::string code, const std::string &message, std::optional<std::string> details = std::nullopt)
      : std::runtime_error(message), status_(http_status), code_(std::move(code)), details_(std::move(details)) {}
  [[nodiscard]] int http_status() const { return status_; }
  [[nodiscard]] const std::string &code() const { return code_; }
  [[nodiscard]] const std::optional<std::string> &details() const { return details_; }

 private:
  int status_;
  std::string code_;
  std::optional<std::string> details_;
};

}  // namespace xenithium::launch::web
