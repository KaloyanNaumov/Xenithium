// Xenithium · the bounded wait of a clean stop: the server waits for the cards' queues to become idle before it frees
// the model's memory, but not for ever (a hung card must not hold a stopping server).
#pragma once

#include <chrono>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>

namespace xenithium::serve {

enum class StopWait { idle, late, failed };

// Runs `drain` on its own thread and waits at most `limit` for its return.
//   idle   it returned in time: nothing is left on a card, the caller may free.
//   failed it threw (*why = its message): work may be left on a card, the caller must not free.
//   late   it has not returned: the thread is left running (detached) and the caller must exit the process without
//          freeing what `drain` reads.
inline StopWait wait_idle(std::function<void()> drain, std::chrono::milliseconds limit, std::string *why = nullptr) {
  auto done = std::make_shared<std::promise<void>>();
  std::future<void> f = done->get_future();
  std::thread waiter([done, drain = std::move(drain)] {
    try {
      drain();
      done->set_value();
    } catch (...) {
      done->set_exception(std::current_exception());
    }
  });
  if (f.wait_for(limit) != std::future_status::ready) {
    waiter.detach();
    return StopWait::late;
  }
  waiter.join();
  try {
    f.get();
  } catch (const std::exception &e) {
    if (why) *why = e.what();
    return StopWait::failed;
  } catch (...) {
    if (why) *why = "unknown exception";
    return StopWait::failed;
  }
  return StopWait::idle;
}

}  // namespace xenithium::serve
