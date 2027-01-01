// Xenithium · the server's compiled output constraints (structured output) by their source, compiled once per key. A
// grammar a client wrote compiles one at a time per lane: the prepare threads leave it to that lane's worker
// (Wait::defer), so it never holds one of them; a grammar that waits for its lane longer than max_wait() is told to
// retry.
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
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
    limits,  // as single, beside it: a schema only the limits of its numbers send to xgrammar never waits for a slow pattern
  };
  static constexpr size_t kLanes = static_cast<size_t>(Lane::limits) + 1;
  // How get() treats a key of a bounded lane (not Lane::open) that is not cached. Lane::open always compiles at once.
  enum class Wait : uint8_t {
    bounded,  // waits up to max_wait() for the key and the lane, then compiles here
    defer,    // compiles nothing: Result::deferred names the lane whose worker should
    expired,  // the caller already waited max_wait() (a worker's queue): busy, as when a bounded wait runs out
  };
  // Thrown by a compile that could not judge its source: the result is `busy` and nothing is kept.
  struct Retry : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  struct Result {
    Spec spec;         // null: err says why, or deferred is set
    std::string err;
    bool busy = false;  // the wait ran out (not Lane::open) or a Retry: the same request may work later
    bool undecided = false;  // busy by a Retry: the compile could not judge its source (no wait ran out)
    std::optional<Lane> deferred{};  // Wait::defer: not compiled here; get it again on this lane's worker
  };

  explicit SpecCache(std::chrono::milliseconds max_wait = std::chrono::seconds(2)) : max_wait_(max_wait) {}
  // The spec of `key`: cached (a failure too, but not one of memory), or compiled here without the lock held. A key that
  // compiles on another thread is waited for (Lane::open, Wait::bounded).
  Result get(const std::string &key, Lane lane, const Compile &compile, Wait wait = Wait::bounded);
  // How long a client's grammar may wait for its lane before it is told to retry.
  [[nodiscard]] std::chrono::milliseconds max_wait() const { return max_wait_; }

 private:
  static constexpr size_t kMaxEntries = 64;  // of each map; a full one starts over

  const std::chrono::milliseconds max_wait_;
  std::mutex mu_;
  std::condition_variable done_;  // a compile ended
  std::unordered_map<std::string, Spec> specs_;
  std::unordered_map<std::string, std::string> failed_;  // key -> its error
  std::unordered_set<std::string> compiling_;
  std::array<bool, kLanes> running_{};  // by lane (Lane::open never waits: unused)
};

}  // namespace xenithium::server
