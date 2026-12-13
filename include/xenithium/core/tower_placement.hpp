// Xenithium · where the vision tower lives while the engine serves (--vision-tower dynamic; vLLM's `tower.set` policies).
//
// `card`    the tower is on the cards from the load and stays (the engine as it was).
// `dynamic` the tower's weights wait in pinned host memory; the cards hold nothing of it until an image needs it. A prompt with an
//           image not encoded yet makes the engine promote the tower: the KV pool gives up the tower's bytes (plus
//           `card_reserve_mib`) through the resize machinery (memory/kv_resize.hpp), the weights go up from the host copy, and the
//           prompt's encode runs; the prompt waits for all of it and never fails for it. `demote_idle_s` after the last use the
//           tower's card copy is freed and the KV pool grows back into the room (`fit`).
// `host`    (vLLM: the CPU encodes) is not here: an encode of one 1 MP image takes seconds on the host's AVX2 cores
//           (artifacts/VT-vision-tower-placement.md), the cards take a second or less.
//
// Everything below runs on the engine thread, between steps, like the KV resize it relies on; only view() is read from other
// threads. The class holds the policy and the state machine; the memory and the weights are the port's (core::BatchEngine
// implements it over the StepModel and its KV pool; tests implement it over counters).
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace xenithium::core {

struct TowerOptions {
  std::string policy = "dynamic";  // dynamic | card
  double demote_idle_s = 1800.0;   // idle time on the cards before the tower goes back to host memory (vLLM's default)
  int card_reserve_mib = 128;      // room asked of the KV pool on top of the tower's bytes (activation room)
};

// What the readers see (stats, runtime control, metrics). `present` false: the engine has no dynamic tower.
struct TowerView {
  bool present = false;
  std::string policy = "dynamic", place = "host", phase = "steady";  // place: host | card; phase: steady | uploading | releasing
  double demote_idle_s = 1800.0;
  int card_reserve_mib = 128;
  uint64_t bytes_per_card = 0;  // what the tower takes on each card (weights + scratch)
  uint64_t host_bytes = 0;      // its pinned host copy
  uint64_t promotions = 0, demotions = 0, failed_promotions = 0;
  double last_room_ms = 0, last_upload_ms = 0, last_release_ms = 0;  // the last promotion's KV shrink and upload, the last demotion's release and KV grow
  double idle_s = 0;            // seconds since the tower was last needed (on the cards)
  std::string last_error;       // why the last promotion failed ("" after a good one)
};

class TowerPort {
 public:
  virtual ~TowerPort() = default;
  virtual uint64_t bytes_per_card() = 0;
  virtual uint64_t host_bytes() { return 0; }
  // An encode under way or waiting: the tower is not released.
  virtual bool busy() = 0;
  // Every card has `bytes` free: the KV pool shrinks as far as that takes. "" = done, else why not (the pool is as it was or as far as it got).
  virtual std::string make_room(uint64_t bytes) = 0;
  // The weights and scratch onto the cards. "" = done, else why not (nothing stays on the cards).
  virtual std::string upload() = 0;
  // The tower's card memory back.
  virtual void release() = 0;
  // The KV pool grows into the memory the tower gave back.
  virtual void take_back() = 0;
};

class TowerPlacement {
 public:
  // starts_on_card: the tower is on the cards at construction (policy card at start); else in host memory.
  TowerPlacement(TowerPort &port, TowerOptions opts, std::function<double()> clock_s, bool starts_on_card = false);

  struct Set {
    std::string policy;  // "" = unchanged
    double demote_idle_s = -1;  // < 0 = unchanged
    int card_reserve_mib = -1;  // < 0 = unchanged
  };
  struct Outcome {
    bool ok = false;
    std::string reason;
    std::map<std::string, std::pair<std::string, std::string>> changes;  // setting or state -> {before, after}
  };

  // A prompt needs the tower now. True: it is on the cards (promoted here if it was not). False: it could not be promoted yet (the KV
  // pool could not give the room, or the upload failed; the next try is kRetryS later); the caller keeps the prompt waiting.
  bool ensure();
  // Between steps: policy `card` brings the tower up; policy `dynamic` sends an idle one back.
  void advance();
  // Seconds until advance() has something to do by the clock (idle demote, the retry), < 0 = nothing timed.
  [[nodiscard]] double wait_s() const;
  // The tower was in use (an encode part ran).
  void note_use();

  Outcome set(const Set &s);
  Outcome promote();  // tower.promote: refused when it is on the cards
  Outcome demote();   // tower.demote: refused when it is not, under policy card, or with an encode under way

  [[nodiscard]] TowerView view() const;  // any thread
  [[nodiscard]] bool on_card() const;    // engine thread

  static constexpr double kRetryS = 1.0;  // between two promotion attempts after a failure

 private:
  bool promote_now(const std::string &why);
  void demote_now(const std::string &why);
  void publish_locked();

  TowerPort &port_;
  std::function<double()> clock_;
  mutable std::mutex mu_;
  TowerOptions opts_;
  TowerView v_;
  bool on_card_ = false;
  double last_use_ = 0, hold_until_ = 0;
};

}  // namespace xenithium::core
