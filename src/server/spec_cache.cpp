#include "xenithium/server/spec_cache.hpp"

#include <exception>
#include <new>
#include <utility>

namespace xenithium::server {

SpecCache::Result SpecCache::get(const std::string &key, Lane lane, const Compile &compile, Wait wait) {
  const bool bounded = lane != Lane::open;
  bool &running = running_[static_cast<size_t>(lane)];
  const auto until = std::chrono::steady_clock::now() + max_wait_;
  std::unique_lock<std::mutex> lk(mu_);
  const auto lane_busy = [] { return Result{.spec = nullptr, .err = "another grammar is still compiling; retry later", .busy = true}; };
  for (;;) {
    if (const auto it = specs_.find(key); it != specs_.end()) return {.spec = it->second, .err = {}};
    if (const auto it = failed_.find(key); it != failed_.end()) return {.spec = nullptr, .err = it->second};
    if (bounded && wait == Wait::defer) return {.spec = nullptr, .err = {}, .deferred = lane};
    if (bounded && wait == Wait::expired) return lane_busy();
    if (!compiling_.contains(key) && !(bounded && running)) break;
    if (!bounded) {
      done_.wait(lk);
    } else if (std::chrono::steady_clock::now() >= until) {
      return lane_busy();
    } else {
      done_.wait_until(lk, until);
    }
  }
  compiling_.insert(key);
  if (bounded) running = true;
  lk.unlock();

  Result r;
  bool out_of_memory = false;  // may pass: compiled again next time
  try {
    r.spec = compile(r.err);
  } catch (const std::bad_alloc &) {
    out_of_memory = true;
    r.err = "out of memory";
  } catch (const Retry &e) {
    r.busy = r.undecided = true;
    r.err = e.what();
  } catch (const std::exception &e) {
    r.err = e.what();
  } catch (...) {
    r.err = "the grammar could not be compiled";
  }
  out_of_memory |= !r.spec && r.err.find("bad_alloc") != std::string::npos;  // a compiler that reports it as text

  lk.lock();
  compiling_.erase(key);
  if (bounded) running = false;
  if (r.spec) {
    if (specs_.size() >= kMaxEntries) specs_.clear();
    specs_.emplace(key, r.spec);
  } else if (!out_of_memory && !r.busy) {
    if (failed_.size() >= kMaxEntries) failed_.clear();
    failed_.emplace(key, r.err);
  }
  lk.unlock();
  done_.notify_all();
  return r;
}

}  // namespace xenithium::server
