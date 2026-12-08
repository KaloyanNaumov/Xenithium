// Xenithium · the backend's one connection to the engine's event stream (GET /xenithium/v1/events): every event it
// sends goes to the hub (browsers get engine.<name>, modules their listeners), engine.reset says when the connection
// starts and ends, and the ticks are kept thinned for GET /api/history. One connection for every browser: the engine's
// cost does not grow with open tabs, and the backend needs the ticks anyway (the power split by loop_s).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "engine_client.hpp"
#include "events.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// The last 15 minutes of ticks, one point per 5 s: the app's own merge of the ticks between two redraws
// (dashboard/console/src/lib/state/history.ts mergeTicks): rates averaged, loop seconds summed, the rest the last one's.
class TickHistory {
 public:
  static constexpr int64_t kWindowMs = 15 * 60 * 1000;
  static constexpr int64_t kPointMs = 5000;

  void add_tick(const json::Value &tick);
  void clear();
  // Points with t_ms >= since_ms, oldest first; the bucket still filling is the last one.
  [[nodiscard]] std::vector<json::Value> points(int64_t since_ms) const;

 private:
  struct Bucket {
    int64_t index = 0;  // t_ms / kPointMs
    int64_t t_ms = 0;  // the last tick's
    int ticks = 0;
    double gen_tok_s_sum = 0;
    int stepped = 0;
    double step_p50_sum = 0;
    std::optional<double> decode_floor_ms{};
    int64_t running = 0;
    double loop_s[4] = {0, 0, 0, 0};  // prefill, restore, decode, idle
  };
  [[nodiscard]] static json::Value point_of(const Bucket &b);

  mutable std::mutex mu_;
  std::deque<Bucket> buckets_;
};

class EngineRelay {
 public:
  // The interval the backend asks the engine for (engine-endpoints.md, the event stream: 250..5000, default 500).
  static constexpr int kTickIntervalMs = 500;

  EngineRelay(EngineClient &engine, EventHub &hub);
  ~EngineRelay();
  EngineRelay(const EngineRelay &) = delete;
  EngineRelay &operator=(const EngineRelay &) = delete;

  void start();
  void stop();

  [[nodiscard]] bool connected() const { return connected_; }
  // The engine's alerts that are active now, as it sent them: a browser that opens its stream later gets them after
  // engine.reset (the engine sends them only when its own stream starts).
  [[nodiscard]] std::vector<std::string> active_alerts() const;
  [[nodiscard]] const TickHistory &history() const { return history_; }

 private:
  // How a follow() ended: the stream was refused (it waited already), the engine ended it (after kStreamMinLife or
  // before), or the server it followed stopped or was replaced.
  enum class StreamEnd { refused, ended, ended_early, server_changed };
  // A stream the engine ends sooner than this is retried after kRetry, not at once.
  static constexpr std::chrono::milliseconds kStreamMinLife{2000};

  void run();
  [[nodiscard]] StreamEnd follow(const EngineEndpoint &e);
  void wait_before_retry(std::chrono::milliseconds wait) const;
  void on_event(std::string_view name, std::string_view data);
  void set_connected(bool on);

  EngineClient &engine_;
  EventHub &hub_;
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::thread thread_;
  TickHistory history_;
  int history_pid_ = 0;  // the server process the history belongs to
  mutable std::mutex alerts_mu_;
  std::map<std::string, std::string> alerts_;  // id -> the alert's JSON text
};

}  // namespace xenithium::launch::web
