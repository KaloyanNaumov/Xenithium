// Xenithium · the console's live stream, GET /api/events: one hub every browser stream subscribes to. A service
// publishes an event once (server, alert, activity, log, settings, bench, lab, power) and every open stream gets it.
// The engine's own events (the event stream: tick, state, alert, request) come in through publish_engine():
// browsers get them as engine.<name>, and a module that needs them (the power split by loop_s, the history) listens
// with on_engine_event().
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// One browser's stream: the frames published since it subscribed, taken by its connection's thread.
class Subscriber {
 public:
  // Frames queued past this mean the reader does not keep up (a stalled tab): it is dropped, not waited for, so one
  // slow browser never holds up the others. Ticks arrive twice a second: this is minutes of backlog.
  static constexpr size_t kMaxQueuedFrames = 2000;

  // The frames queued so far, waiting up to `wait` for the first one; empty = none came.
  [[nodiscard]] std::vector<std::string> take(std::chrono::milliseconds wait);
  [[nodiscard]] bool dropped() const;
  // Adds a frame (the hub, or a stream's first snapshot). Past kMaxQueuedFrames the subscriber is dropped.
  void push(std::string frame);
  // Ends the stream: the connection stops after what is queued (sign-out, the console stopping).
  void close();

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> frames_;
  bool dropped_ = false;
};

class EventHub {
 public:
  using EngineListener = std::function<void(std::string_view name, std::string_view json_text)>;

  // Removes its listener when destroyed; it must not outlive the hub.
  class Subscription {
   public:
    Subscription() = default;
    Subscription(EventHub *hub, uint64_t id) : hub_(hub), id_(id) {}
    Subscription(Subscription &&o) noexcept : hub_(o.hub_), id_(o.id_) { o.hub_ = nullptr; }
    Subscription &operator=(Subscription &&o) noexcept;
    Subscription(const Subscription &) = delete;
    Subscription &operator=(const Subscription &) = delete;
    ~Subscription();

   private:
    EventHub *hub_ = nullptr;
    uint64_t id_ = 0;
  };

  [[nodiscard]] std::shared_ptr<Subscriber> subscribe();
  void unsubscribe(const std::shared_ptr<Subscriber> &s);
  // Every stream gets `event` with `json_text` as its data.
  void publish(std::string_view event, std::string_view json_text);
  void publish(std::string_view event, const json::Value &data);
  // An engine event: to the browsers as engine.<name>, and to every listener (on the caller's thread: keep them short).
  void publish_engine(std::string_view name, std::string_view json_text);
  [[nodiscard]] Subscription on_engine_event(EngineListener listener);
  // Ends every stream (the console stopping, or every session ended).
  void close_all();
  [[nodiscard]] size_t subscriber_count() const;

 private:
  void remove_listener(uint64_t id);

  mutable std::mutex mu_;
  std::vector<std::shared_ptr<Subscriber>> subscribers_;
  std::map<uint64_t, std::shared_ptr<EngineListener>> listeners_;
  uint64_t next_listener_ = 1;
};

}  // namespace xenithium::launch::web
