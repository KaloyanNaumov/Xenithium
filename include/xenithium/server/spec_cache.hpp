// Xenithium · the server's compiled output constraints (structured output) by their source, compiled once per key on the
// prepare threads. At most one grammar a client wrote compiles at a time: the others wait a bounded time, then are
// told to retry, and the other prepare threads keep serving.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

class SpecCache {
 public:
  using Spec = std::shared_ptr<const core::ConstraintSpec>;
  using Compile = std::function<Spec(std::string &err)>;  // null + err when the source does not compile
  enum class Lane : uint8_t {
    open,    // compiles at once
    single,  // a client's grammar: one at a time, a bounded wait
  };
  // Thrown by a compile that could not judge its source: the result is `busy` and nothing is kept.
  struct Retry : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  struct Result {
    Spec spec;         // null: err says why
    std::string err;
    bool busy = false;  // the wait ran out (Lane::single) or a Retry: the same request may work later
  };

  explicit SpecCache(std::chrono::milliseconds max_wait = std::chrono::seconds(2)) : max_wait_(max_wait) {}
  // The spec of `key`: cached (a failure too, but not one of memory), or compiled here without the lock held. A key that
  // compiles on another thread is waited for.
  Result get(const std::string &key, Lane lane, const Compile &compile);

 private:
  static constexpr size_t kMaxEntries = 64;  // of each map; a full one starts over

  const std::chrono::milliseconds max_wait_;
  std::mutex mu_;
  std::condition_variable done_;  // a compile ended
  std::unordered_map<std::string, Spec> specs_;
  std::unordered_map<std::string, std::string> failed_;  // key -> its error
  std::unordered_set<std::string> compiling_;
  bool single_running_ = false;
};

}  // namespace xenithium::server
