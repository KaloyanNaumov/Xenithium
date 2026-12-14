// Host-only gate: the vision tower's placement (--vision-tower dynamic), without a card (cell VT).
//   core::TowerPlacement over a port of counters and a scripted clock: the tower starts in host memory, an image prompt promotes it
//     (the KV pool gives the bytes and the reserve, the weights go up), the idle time sends it back and the KV pool returns the VRAM,
//     a busy tower is not released, a refused promotion holds off one second and tries again, a failed upload gives the room back,
//     policy card brings the tower up and keeps it, the setters validate, policy host (the CPU encodes: the cards hold nothing, the encode needs no promotion, switching live in both directions, in-flight work finishing where it began), a request that arrives while an upload is
//     under way sees the phase and gets the tower;
//   core::BatchEngine over a stub model with a real page pool and a VRAM ledger: an image prompt waits for the tower and is served
//     (never failed), text-only prompts never touch it, the running streams' output is the same as without it, a promotion that
//     finds the KV pool held by running requests waits and then goes through, the idle release hands the VRAM back to the pool
//     (the pool is the size it was), tower.promote / tower.demote / tower.set over Engine::tower_op, a fixed pool with room, a
//     request while an upload is under way.
// No GPU, no checkpoint, no network.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/tower_placement.hpp"
#include "xenithium/memory/kv_resize.hpp"
#include "xenithium/model/kv_pages.hpp"

namespace core = xenithium::core;
namespace mem = xenithium::memory;
using xenithium::model::KvPages;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr int64_t kMiB = 1048576;

// ---- the placement over counters ------------------------------------------------------------------------------------------

struct FakePort final : core::TowerPort {
  // the card's ledger: the KV pool takes pages of `page` bytes, the tower `tower` bytes while it is up, `fixed` is everything else
  int64_t total = 1000 * kMiB, fixed = 0, page = 10 * kMiB, tower = 100 * kMiB, pages = 0, held = 0;
  bool up = false, is_busy = false, fail_upload = false;
  bool host_on = false;  // the CPU encode switched on
  int host_threads = 0, host_calls = 0;
  std::string host_refuse;  // non-empty: set_host_encode(true) refuses with it
  uint64_t host_weight = 0;
  int room_calls = 0, upload_calls = 0, release_calls = 0, back_calls = 0;
  std::atomic<bool> gate{false};  // an upload waits for it while arm_gate is set
  std::atomic<bool> arm_gate{false}, in_upload{false};
  FakePort() { fixed = total - 80 * page; pages = 80; }  // the KV pool took everything: free 0
  int64_t free() const { return total - fixed - pages * page - (up ? tower : 0); }
  uint64_t bytes_per_card() override { return static_cast<uint64_t>(tower); }
  uint64_t host_bytes() override { return static_cast<uint64_t>(tower); }
  bool busy() override { return is_busy; }
  std::string make_room(uint64_t need) override {
    ++room_calls;
    const int64_t want_pages = (static_cast<int64_t>(need) - free() + page - 1) / page;
    if (want_pages <= 0) return {};
    const int64_t floor = std::max<int64_t>(held, 1);
    const int64_t give = std::min(want_pages, pages - floor);
    pages -= std::max<int64_t>(give, 0);
    if (free() < static_cast<int64_t>(need)) return "the KV pool holds " + std::to_string(pages) + " pages, " + std::to_string(floor) + " of them in use";
    return {};
  }
  std::string upload() override {
    ++upload_calls;
    if (arm_gate.load()) {
      in_upload = true;
      while (!gate.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (fail_upload) return "injected: out of device memory";
    if (free() < tower) return "out of device memory";
    up = true;
    return {};
  }
  void release() override {
    ++release_calls;
    up = false;
  }
  void take_back() override {
    ++back_calls;
    pages += free() / page;
  }
  std::string set_host_encode(bool on, int threads) override {
    ++host_calls;
    if (on && !host_refuse.empty()) return host_refuse;
    host_on = on;
    if (on) host_threads = threads, host_weight = 1800;
    else host_weight = 0;
    return {};
  }
  uint64_t host_weight_bytes() override { return host_weight; }
};

void test_placement_host() {
  FakePort port;
  double now = 100;
  auto clock = [&] { return now; };
  const int64_t pages0 = port.pages;
  core::TowerPlacement tp(port, core::TowerOptions{.demote_idle_s = 60, .card_reserve_mib = 20}, clock);
  // a port that cannot encode on the CPU refuses the policy and nothing changes
  port.host_refuse = "oneDNN has no CPU engine in this process";
  core::TowerPlacement::Outcome o = tp.set({.policy = "host"});
  expect(!o.ok && o.reason == "policy host refused: oneDNN has no CPU engine in this process" && tp.view().policy == "dynamic" && !port.host_on && o.changes.empty(),
         "host: refused with the port's reason, the policy and the CPU switch unchanged");
  port.host_refuse.clear();
  o = tp.set({.policy = "host", .host_threads = 0});
  expect(!o.ok && o.reason.find("host_threads") != std::string::npos && !port.host_on, "host: host_threads 0 is refused (1 to 4096)");

  // on the cards (a promotion under dynamic), then the switch: the tower goes back when nothing runs on it
  expect(tp.ensure() && tp.on_card() && port.up, "host: dynamic: an image prompt promotes");
  port.is_busy = true;
  o = tp.set({.policy = "host", .host_threads = 6});
  core::TowerView v = tp.view();
  expect(o.ok && o.changes.at("policy").second == "host" && o.changes.at("host_threads").second == "6" && port.host_on && port.host_threads == 6 && v.encode == "host" && v.host_threads == 6,
         "host: tower.set policy host accepted live (6 threads), the encode now says host");
  tp.advance();
  expect(tp.on_card() && port.release_calls == 0, "host: an encode still under way on the cards: the cards' copy stays");
  expect(tp.wait_s() > 0 && tp.wait_s() <= core::TowerPlacement::kRetryS, "host: and a retry is timed");
  port.is_busy = false;
  now += 2;
  tp.advance();
  expect(!tp.on_card() && !port.up && port.release_calls == 1 && port.pages == pages0 && port.free() == 0,
         "host: once nothing runs on it the cards' copy is released and the KV pool is whole again (the VRAM went back)");
  expect(tp.view().place == "host" && tp.view().demotions == 1 && tp.wait_s() < 0, "host: place host, nothing timed");
  // an image prompt under policy host: no promotion, no room asked, no upload
  const int room0 = port.room_calls, up0 = port.upload_calls;
  now += 1000;
  expect(tp.ensure() && !tp.on_card() && port.room_calls == room0 && port.upload_calls == up0, "host: ensure() is true at once: no KV room, no upload, the tower stays off the cards");
  tp.advance();
  expect(!port.up && port.room_calls == room0, "host: advance() never promotes (idle time or not)");
  o = tp.promote();
  expect(!o.ok && o.reason.find("policy host") != std::string::npos && !port.up, "host: tower.promote under policy host is refused");
  o = tp.demote();
  expect(!o.ok, "host: tower.demote has nothing to move (already off the cards)");
  // threads
  o = tp.set({.host_threads = 12});
  expect(o.ok && o.changes.size() == 1 && o.changes.at("host_threads").second == "12" && port.host_threads == 12 && tp.view().policy == "host", "host: host_threads set live");
  // back to card: the CPU encode off, the cards' copy comes up
  o = tp.set({.policy = "card"});
  expect(o.ok && !port.host_on && tp.view().encode == "card", "host: policy card switches the CPU encode off");
  tp.advance();
  expect(tp.on_card() && port.up, "host: and brings the tower to the cards");
  // to host again, from the cards, and from dynamic to host with the tower off the cards
  o = tp.set({.policy = "host"});
  tp.advance();
  expect(o.ok && !tp.on_card() && port.pages == pages0, "host: card -> host: released at once (nothing under way), the pool whole");
  o = tp.set({.policy = "dynamic"});
  expect(o.ok && !port.host_on && !tp.on_card(), "host: host -> dynamic: stays off the cards until an image prompt");
  expect(tp.ensure() && tp.on_card(), "host: and the next image prompt promotes");
  tp.set({.policy = "host"});
  tp.advance();

  // started with policy host
  FakePort port2;
  core::TowerPlacement tp2(port2, core::TowerOptions{.policy = "host", .host_threads = 5}, clock);
  expect(port2.host_on && port2.host_threads == 5 && tp2.view().policy == "host" && tp2.view().encode == "host" && tp2.view().host_weight_bytes == 1800 && !tp2.on_card(),
         "host: a start with policy host switches the CPU encode on (5 threads), the tower off the cards");
  FakePort port3;
  port3.host_refuse = "no pinned host copy";
  core::TowerPlacement tp3(port3, core::TowerOptions{.policy = "host"}, clock);
  expect(tp3.view().policy == "dynamic" && tp3.view().encode == "card" && tp3.view().last_error == "no pinned host copy" && !port3.host_on,
         "host: a start with policy host that the model cannot do falls back to dynamic, the reason in last_error");
}

void test_placement() {
  FakePort port;
  double now = 100;
  auto clock = [&] { return now; };
  core::TowerPlacement tp(port, core::TowerOptions{.demote_idle_s = 60, .card_reserve_mib = 20}, clock);
  core::TowerView v = tp.view();
  expect(v.present && v.place == "host" && v.policy == "dynamic" && v.phase == "steady" && v.bytes_per_card == static_cast<uint64_t>(100 * kMiB) && !tp.on_card(),
         "placement: starts in host memory, policy dynamic, 100 MiB a card");
  expect(tp.wait_s() < 0, "placement: in host memory nothing is timed");
  tp.advance();
  expect(!port.up && port.room_calls == 0, "placement: advance() under policy dynamic does not promote by itself");

  // a prompt needs it: the KV pool gives 100 + 20 MiB (12 pages), the weights go up
  const int64_t pages0 = port.pages;
  expect(tp.ensure() && tp.on_card() && port.up && port.pages == pages0 - 12 && port.free() == 20 * kMiB,
         "placement: ensure() promotes: the pool gave 12 pages (120 MiB), the tower is up, the reserve (20 MiB) stays free");
  v = tp.view();
  expect(v.place == "card" && v.promotions == 1 && v.failed_promotions == 0 && v.last_error.empty() && port.room_calls == 1 && port.upload_calls == 1,
         "placement: one promotion counted, one room request, one upload");
  expect(tp.ensure() && port.room_calls == 1 && port.upload_calls == 1, "placement: ensure() on the cards is free (no second room, no second upload)");
  expect(tp.wait_s() > 59.9 && tp.wait_s() <= 60.0, "placement: on the cards the next timed event is the idle release (60 s)");

  // the idle time
  now += 59;
  tp.advance();
  expect(tp.on_card() && port.release_calls == 0, "placement: 59 s idle: still on the cards");
  tp.note_use();
  now += 59;
  tp.advance();
  expect(tp.on_card(), "placement: a use resets the idle time (59 s after it: still up)");
  now += 2;
  port.is_busy = true;
  tp.advance();
  expect(tp.on_card() && port.release_calls == 0, "placement: 61 s idle but an encode under way: not released");
  port.is_busy = false;
  tp.advance();
  expect(!tp.on_card() && !port.up && port.release_calls == 1 && port.back_calls == 1, "placement: idle past 60 s and nothing under way: released, the KV pool asked to take the room back");
  expect(port.pages == pages0 && port.free() == 0, "placement: the KV pool is the size it was (80 pages), the card's free memory is 0 again: the VRAM went back to KV");
  v = tp.view();
  expect(v.place == "host" && v.demotions == 1 && v.promotions == 1, "placement: one demotion counted");

  // a refused promotion holds off for a second
  port.held = 75;  // the running requests hold 75 of 80 pages: the pool can give 5
  expect(!tp.ensure() && !tp.on_card() && port.room_calls == 2 && port.upload_calls == 1, "placement: the KV pool cannot give the room: ensure() is false, no upload");
  v = tp.view();
  expect(v.failed_promotions == 1 && v.last_error.find("in use") != std::string::npos, "placement: the refusal is counted and its reason kept (" + v.last_error + ")");
  expect(port.pages == pages0 && port.free() == 0, "placement: the 5 pages the pool did give went back to it (the refusal leaves the pool whole)");
  expect(!tp.ensure() && port.room_calls == 2, "placement: the next ensure() inside the hold-off asks nothing");
  now += 0.5;
  expect(!tp.ensure() && port.room_calls == 2, "placement: 0.5 s later still held off");
  port.held = 0;
  now += 0.6;
  expect(tp.ensure() && port.up && port.room_calls == 3, "placement: after the hold-off, with the pool free again, the promotion goes through");
  v = tp.view();
  expect(v.last_error.empty() && v.promotions == 2, "placement: the error is cleared by the good promotion");
  tp.demote();
  expect(port.pages == pages0 && !port.up, "placement: tower.demote by hand releases and the pool is the size it was");

  // an upload that fails gives the room back
  port.fail_upload = true;
  const int back0 = port.back_calls;
  now += 5;
  expect(!tp.ensure() && !port.up && port.back_calls == back0 + 1 && port.pages == pages0, "placement: a failed upload leaves the tower off the cards and gives the room back to the pool");
  port.fail_upload = false;
  now += 2;
  expect(tp.ensure() && port.up, "placement: and the next try works");
  tp.demote();

  // the setters
  core::TowerPlacement::Outcome o = tp.set({.policy = "host"});
  expect(o.ok && port.host_on && tp.view().policy == "host", "placement: policy host is accepted when the model can encode on the CPU");
  tp.set({.policy = "dynamic"});
  expect(!port.host_on && tp.view().policy == "dynamic", "placement: and the CPU encode is switched off again with it");
  o = tp.set({.policy = "wherever"});
  expect(!o.ok && o.reason.find("one of [dynamic, card, host]") != std::string::npos, "placement: an unknown policy is refused");
  o = tp.set({.policy = "dynamic", .demote_idle_s = 30, .card_reserve_mib = 40});
  expect(o.ok && o.changes.size() == 2 && o.changes.at("demote_idle_s").second == "30" && o.changes.at("card_reserve_mib").second == "40" && tp.view().demote_idle_s == 30,
         "placement: demote_idle_s and card_reserve_mib are set, the changes listed (the policy was already dynamic: not listed)");
  expect(tp.ensure() && port.free() == 40 * kMiB, "placement: the new reserve (40 MiB) is what the next promotion leaves free");
  o = tp.promote();
  expect(!o.ok && o.reason.find("on the accelerators") != std::string::npos, "placement: tower.promote on the cards is refused");
  o = tp.set({.policy = "card"});
  expect(o.ok && o.changes.at("policy").second == "card", "placement: policy card");
  now += 1000;
  tp.advance();
  expect(tp.on_card() && tp.wait_s() < 0, "placement: policy card keeps it on the cards however long it is idle, nothing timed");
  o = tp.demote();
  expect(!o.ok && o.reason.find("policy card") != std::string::npos, "placement: tower.demote under policy card is refused: set the policy instead");
  o = tp.set({.policy = "dynamic"});
  now += 10;
  tp.advance();
  expect(o.ok && tp.on_card(), "placement: back to dynamic: the idle time counts from the change (10 s: still up)");
  now += 25;
  tp.advance();
  expect(!tp.on_card(), "placement: 35 s after the change (idle 30 s) it goes back");
  o = tp.demote();
  expect(!o.ok && o.reason.find("host memory") != std::string::npos, "placement: tower.demote in host memory is refused");
  tp.set({.policy = "card"});
  tp.advance();
  expect(tp.on_card() && tp.view().promotions >= 3, "placement: policy card from host memory brings it up at once (advance)");
  tp.set({.policy = "dynamic"});
  tp.demote();

  // a request that arrives while an upload is under way
  port.arm_gate = true;
  port.gate = false;
  port.in_upload = false;
  bool got = false;
  now += 100;
  std::thread a([&] { got = tp.ensure(); });
  while (!port.in_upload) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  v = tp.view();
  expect(v.phase == "uploading" && v.place == "host", "placement: during the upload readers see phase uploading, place host");
  port.gate = true;
  a.join();
  v = tp.view();
  expect(got && v.phase == "steady" && v.place == "card" && port.up, "placement: the waiting prompt gets the tower when the upload ends");
}

// ---- the engine over a stub model with a real page pool and a VRAM ledger -------------------------------------------------

constexpr int32_t kEos = 0;
constexpr int kVocab = 64;
constexpr int64_t kPage = 64;  // tokens

class ImageModel final : public core::StepModel {
 public:
  // pool_pages: the pool at the start (it holds all the cards' VRAM: free 0), resizable: an extensible pool; room: extra free VRAM at the start
  ImageModel(int pool_pages, bool resizable = true, int64_t room = 0)
      : kvp_(4, 16, pool_pages, true), hist_(4), resizable_(resizable) {
    fixed_ = 0;
    total_ = fixed_ + static_cast<int64_t>(pool_pages) * page_bytes + room;
  }
  int slots() const override { return 4; }
  int64_t capacity() const override { return 1024; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 4; }
  int prefill_chunk() const override { return 64; }
  void begin(int s) override {
    hist_.at(static_cast<size_t>(s)).clear();
    kvp_.release(s);
  }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    for (int i = 0; i < n; ++i)
      if (t[i] >= kVocab && !encoded_.count(t[i])) ++errors;  // a call over an image not encoded
    auto &h = hist_.at(static_cast<size_t>(s));
    h.insert(h.end(), t, t + n);
    pf_slot_ = s;
  }
  int32_t prefill_pick() override { return static_cast<int32_t>(10 + hist_.at(static_cast<size_t>(pf_slot_)).size() % 40); }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(static_cast<size_t>(kVocab), 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(sl[i]));
      h.push_back(t[i]);
      picks_.push_back(static_cast<int32_t>(10 + h.size() % 40));
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  // the pool and its resize, as qwen38's: shrink only free pages, grow within the VRAM the ledger has free
  int64_t kv_pool_tokens() const override { return kvp_.pool_tokens(); }
  int64_t kv_free_tokens() const override { return kvp_.free_tokens(); }
  bool kv_reserve(int s, int64_t tokens) override { return kvp_.reserve(s, tokens); }
  void kv_release(int s) override { kvp_.release(s); }
  int64_t kv_held_tokens(int s) const override { return static_cast<int64_t>(kvp_.held_pages(s)) * kPage; }
  int kv_page_tokens() const override { return static_cast<int>(kPage); }
  bool kv_resizable() const override { return resizable_; }
  mem::KvResizeState kv_resize_state() override {
    mem::KvResizeState s;
    s.pool = kvp_.pool_pages(), s.high_water = kvp_.high_water(), s.least = kvp_.slot_pages(), s.most = 4 * kvp_.slot_pages();
    s.fit = std::min<int64_t>(s.most, s.pool + std::max<int64_t>(vram_free_bytes(), 0) / page_bytes);
    return s;
  }
  KvResizeDone kv_resize_to(int64_t pages) override {
    const int cur = kvp_.pool_pages();
    KvResizeDone d;
    if (pages > cur) d.ok = (pages - cur) * page_bytes <= vram_free_bytes() && kvp_.grow(static_cast<int>(pages));
    else d.ok = kvp_.shrink(static_cast<int>(pages)), d.released_bytes = d.ok ? (cur - pages) * page_bytes : 0;
    if (!d.ok) d.reason = "the page pool refused";
    d.committed_bytes = static_cast<int64_t>(kvp_.pool_pages()) * page_bytes;
    return d;
  }
  int kv_slot_high_pages(int s) const override { return kvp_.slot_high(s); }
  int64_t kv_committed_bytes() const override { return static_cast<int64_t>(kvp_.pool_pages()) * page_bytes; }
  int64_t vram_free_bytes() override { return total_ - fixed_ - static_cast<int64_t>(kvp_.pool_pages()) * page_bytes - (on_card_ ? tower_bytes : 0); }
  int64_t kv_page_bytes() const override { return page_bytes; }

  // images: an id >= kVocab names a fake image of `img_units` units of `img_unit_us`; encoding needs the tower on the cards
  bool prefill_inputs_begin(int, const int32_t *t, int n) override {
    todo_.clear();
    for (int j = 0; j < n; ++j)
      if (t[j] >= kVocab && !encoded_.count(t[j]) && std::find(todo_.begin(), todo_.end(), t[j]) == todo_.end()) todo_.push_back(t[j]);
    if (todo_.empty()) return false;
    if (in_pend_) ++errors;
    in_pend_ = true;
    pend_host_ = host_on_;  // where this encode runs is chosen when it begins
    left_ = img_units * static_cast<int>(todo_.size());
    return true;
  }
  bool prefill_inputs_advance(double budget_ms) override {
    if (!in_pend_) return ++errors, true;
    if (!pend_host_ && !on_card_) ++errors;  // a card encode with the tower off the cards: what the engine must never do
    ++parts;
    const int units = budget_ms <= 0 ? left_ : std::clamp(static_cast<int>(budget_ms * 1000 / std::max(img_unit_us, 1)), 1, left_);
    std::this_thread::sleep_for(std::chrono::microseconds(img_unit_us * units));
    left_ -= units;
    if (left_ > 0) return false;
    encoded_.insert(todo_.begin(), todo_.end());
    todo_.clear();
    in_pend_ = false;
    ++encodes;
    ++(pend_host_ ? host_encodes : card_encodes);
    return true;
  }
  void prefill_inputs_abort() override {
    in_pend_ = false;
    todo_.clear();
  }
  bool prefill_inputs_need_tower(const int32_t *t, int n) override {
    for (int j = 0; j < n; ++j)
      if (t[j] >= kVocab && !encoded_.count(t[j])) return true;
    return false;
  }
  TowerFacts tower_facts() const override {
    return {true, on_card_, static_cast<uint64_t>(tower_bytes), static_cast<uint64_t>(tower_bytes), host_on_ ? uint64_t{1800} : uint64_t{0}};
  }
  std::string tower_set_host_encode(bool on, int threads) override {
    if (on && !host_refuse.empty()) return host_refuse;
    host_on_ = on;
    if (on) host_threads = threads;
    return {};
  }
  bool tower_busy() const override { return in_pend_; }
  std::string tower_upload() override {
    if (on_card_) ++errors;
    if (upload_gate_armed) {
      upload_in = true;
      while (!upload_gate) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (vram_free_bytes() < tower_bytes) return "out of device memory: " + std::to_string(vram_free_bytes() / kMiB) + " MiB free";
    on_card_ = true;
    ++uploads;
    return {};
  }
  void tower_release() override {
    if (!on_card_ || in_pend_) ++errors;  // released with an encode under way (a card encode begun before the switch must finish first)
    on_card_ = false;
    ++releases;
  }

  KvPages kvp_;
  static constexpr int64_t page_bytes = 16 * kMiB, tower_bytes = 160 * kMiB;
  std::atomic<bool> on_card_{false};
  std::atomic<int> errors{0}, uploads{0}, releases{0}, parts{0}, encodes{0}, host_encodes{0}, card_encodes{0};
  std::atomic<bool> host_on_{false};
  std::atomic<int> host_threads{0};
  std::string host_refuse;
  int step_ms = 2, img_units = 4, img_unit_us = 1000;
  std::atomic<bool> upload_gate_armed{false}, upload_gate{false}, upload_in{false};

 private:
  std::vector<std::vector<int32_t>> hist_;
  bool resizable_;
  int64_t total_ = 0, fixed_ = 0;
  int pf_slot_ = 0;
  std::vector<int32_t> picks_;
  std::set<int32_t> encoded_;
  std::vector<int32_t> todo_;
  std::atomic<bool> in_pend_{false};
  bool pend_host_ = false;
  int left_ = 0;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, core::Finish> fin;
  std::map<uint64_t, std::vector<int32_t>> out;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      for (int k = 0; k < e[i].n; ++k) out[e[i].id].push_back(e[i].tokens[k]);
      if (e[i].finish != core::Finish::none) fin[e[i].id] = e[i].finish;
    }
    cv.notify_all();
  }
  bool wait(const std::vector<uint64_t> &ids, double s = 30) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] {
      for (uint64_t id : ids)
        if (!fin.count(id)) return false;
      return true;
    });
  }
};

std::vector<int32_t> text_prompt(int len) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 20 + (k * 7) % 30;
  return p;
}

// a prompt with one image (ids kVocab + base .. + 4) in the middle
std::vector<int32_t> image_prompt(int len, int base) {
  std::vector<int32_t> p = text_prompt(len);
  for (int k = 0; k < 4; ++k) p[static_cast<size_t>(len / 2 + k)] = kVocab + base + k;
  return p;
}

core::SamplingParams greedy(int max_tokens) {
  core::SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = max_tokens;
  return p;
}

core::BatchConfig bcfg(double idle_s = 1800) {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.tower_demote_idle_s = idle_s;
  return bc;
}

bool wait_for(const std::function<bool()> &f, double s = 10) {
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < s) {
    if (f()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return f();
}

void test_engine() {
  // 4 slots x 1024 tokens (16 pages a slot); the pool starts at 56 pages and holds every byte the card has free
  ImageModel m(56);
  core::BatchEngine e(m, bcfg(0.4));
  Collect sink;
  expect(e.stats().tower.present && e.stats().tower.place == "host" && !m.on_card_, "engine: the tower starts in host memory (stats say so)");
  e.start(&sink);

  // text prompts never touch the tower
  e.submit(1, text_prompt(300), greedy(20));
  expect(sink.wait({1}) && sink.out[1].size() == 20 && e.stats().tower.promotions == 0 && !m.on_card_ && m.uploads == 0 && e.stats().kv_pool_tokens == 56 * kPage,
         "engine: a text-only prompt is served with the tower off the cards: no promotion, the pool at its 56 pages");
  const std::vector<int32_t> solo = sink.out[1];

  // an image prompt: the pool gives 288 MiB (160 + the 128 reserve) = 18 pages, the tower goes up, the image is encoded, the prompt is served
  e.submit(2, image_prompt(300, 0), greedy(20));
  expect(sink.wait({2}) && sink.fin[2] == core::Finish::length && sink.out[2].size() == 20, "engine: an image prompt is served (20 tokens)");
  core::Stats st = e.stats();
  expect(st.tower.promotions == 1 && st.tower.place == "card" && m.uploads == 1 && m.encodes == 1 && m.errors == 0,
         "engine: one promotion, one upload, one encode, and the model saw no encode with the tower off the cards");
  expect(st.kv_pool_tokens == (56 - 18) * kPage && m.vram_free_bytes() == 128 * kMiB,
         "engine: the KV pool gave 18 pages (56 -> 38), the card has the 128 MiB reserve free (" + std::to_string(st.kv_pool_tokens / kPage) + " pages)");
  expect(st.tower.last_room_ms >= 0 && st.tower.last_upload_ms >= 0 && st.tower.idle_s >= 0, "engine: the stats carry the last promotion's room and upload times");

  // a second image on the cards costs no promotion
  e.submit(3, image_prompt(300, 8), greedy(10));
  expect(sink.wait({3}) && e.stats().tower.promotions == 1 && m.uploads == 1 && m.encodes == 2, "engine: a second image prompt with the tower up: no new promotion");

  // the idle time (0.4 s): the tower goes back and the pool grows into the room
  expect(wait_for([&] { return e.stats().tower.place == "host"; }, 6), "engine: after 0.4 s without an image the tower goes back to host memory");
  st = e.stats();
  expect(st.tower.demotions == 1 && !m.on_card_ && m.releases == 1 && st.kv_pool_tokens == 56 * kPage && m.vram_free_bytes() == 0,
         "engine: the KV pool returned to 56 pages: the VRAM the tower gave back is the pool's again (free 0)");

  // an image prompt again: the same cycle
  e.submit(4, image_prompt(300, 16), greedy(20));
  expect(sink.wait({4}) && e.stats().tower.promotions == 2 && m.errors == 0, "engine: the next image prompt promotes again");
  expect(sink.out[4] == sink.out[2], "engine: its output equals the first image prompt's (same history, same tokens)");
  expect(sink.out[1].size() == solo.size(), "engine: the text-only output is unchanged");

  // tower.demote and tower.promote by hand (the idle time out of the way first)
  core::Engine::TowerAsk hold;
  hold.op = core::Engine::TowerAsk::Op::set;
  hold.demote_idle_s = 3600;
  expect(e.tower_op(hold).ok, "engine: tower.set demote_idle_s 3600");
  core::Engine::TowerAsk ask;
  ask.op = core::Engine::TowerAsk::Op::demote;
  core::Engine::TowerResult r = e.tower_op(ask);
  expect(r.ok && r.changes.count("place") && !m.on_card_ && e.stats().kv_pool_tokens == 56 * kPage, "engine: tower.demote moves it off the cards now and the pool is back at 56 pages");
  r = e.tower_op(ask);
  expect(!r.ok && r.reason.find("host memory") != std::string::npos, "engine: tower.demote twice: refused");
  ask.op = core::Engine::TowerAsk::Op::promote;
  r = e.tower_op(ask);
  expect(r.ok && m.on_card_ && e.stats().kv_pool_tokens == 38 * kPage, "engine: tower.promote brings it up now (pool 38 pages)");
  r = e.tower_op(ask);
  expect(!r.ok && r.reason.find("on the accelerators") != std::string::npos, "engine: tower.promote twice: refused");

  // tower.set: a model that cannot encode on the CPU refuses host with its reason; policy card keeps it
  core::Engine::TowerAsk set;
  set.op = core::Engine::TowerAsk::Op::set;
  set.policy = "host";
  m.host_refuse = "oneDNN has no CPU engine in this process";
  r = e.tower_op(set);
  expect(!r.ok && r.reason == "policy host refused: oneDNN has no CPU engine in this process" && e.stats().tower.policy == "dynamic", "engine: tower.set policy host is refused with the model's reason");
  m.host_refuse.clear();
  set.policy = "card";
  r = e.tower_op(set);
  expect(r.ok && r.changes.count("policy") && e.stats().tower.policy == "card", "engine: tower.set policy card");
  std::this_thread::sleep_for(std::chrono::milliseconds(800));
  expect(m.on_card_ && e.stats().tower.demotions == 2, "engine: under policy card the tower stays on the cards past the idle time (0.4 s)");
  set.policy = "dynamic";
  set.demote_idle_s = 0.2;
  r = e.tower_op(set);
  expect(r.ok && r.changes.count("demote_idle_s") && wait_for([&] { return !m.on_card_; }, 6) && wait_for([&] { return e.stats().kv_pool_tokens == 56 * kPage; }, 2),
         "engine: policy dynamic with demote_idle_s 0.2: it goes back and the pool is whole again");
  e.stop();
  expect(m.errors == 0, "engine: no model error over the whole run (" + std::to_string(m.errors.load()) + ")");
}

// policy host over the engine: the CPU encodes, the cards hold nothing, the switches are live and in-flight work finishes where it began
void test_engine_host() {
  ImageModel m(56);
  core::BatchConfig bc = bcfg(3600);
  bc.tower_policy = "host";
  bc.tower_host_threads = 3;
  core::BatchEngine e(m, bc);
  Collect sink;
  core::Stats st = e.stats();
  expect(st.tower.present && st.tower.policy == "host" && st.tower.encode == "host" && st.tower.place == "host" && st.tower.host_threads == 3 && m.host_on_ && m.host_threads == 3 && !m.on_card_,
         "engine host: a start with policy host: the CPU encode on with 3 threads, the tower off the cards");
  e.start(&sink);
  e.submit(1, text_prompt(300), greedy(20));
  expect(sink.wait({1}) && m.uploads == 0 && e.stats().kv_pool_tokens == 56 * kPage, "engine host: a text prompt: nothing moves");

  // an image prompt: no promotion, no shrink of the KV pool, no upload; the encode runs on the CPU
  e.submit(2, image_prompt(300, 0), greedy(20));
  expect(sink.wait({2}) && sink.out[2].size() == 20, "engine host: an image prompt is served");
  st = e.stats();
  expect(m.host_encodes == 1 && m.card_encodes == 0 && m.uploads == 0 && st.tower.promotions == 0 && st.kv_pool_tokens == 56 * kPage && m.errors == 0,
         "engine host: encoded on the CPU, no upload, no promotion, the KV pool still 56 pages (the tower's VRAM was never taken)");
  expect(st.tower.host_weight_bytes == 1800, "engine host: the stats carry the CPU encode's weight bytes");

  // switch to the cards live: the next image promotes (the pool gives its 18 pages) and is encoded there
  core::Engine::TowerAsk set;
  set.op = core::Engine::TowerAsk::Op::set;
  set.policy = "card";
  core::Engine::TowerResult r = e.tower_op(set);
  expect(r.ok && !m.host_on_ && wait_for([&] { return m.on_card_.load(); }, 5), "engine host: tower.set policy card: the CPU encode off, the tower comes to the cards");
  e.submit(3, image_prompt(300, 8), greedy(10));
  expect(sink.wait({3}) && m.card_encodes == 1 && m.host_encodes == 1 && m.errors == 0, "engine host: the next image is encoded on the cards");
  expect(e.stats().kv_pool_tokens == (56 - 18) * kPage, "engine host: with the tower on the cards the KV pool gave its 18 pages");

  // and back to host while idle: the cards' copy goes back, the pool is whole
  set.policy = "host";
  r = e.tower_op(set);
  expect(r.ok && r.changes.count("policy") && m.host_on_, "engine host: tower.set policy host from the cards");
  expect(wait_for([&] { return !m.on_card_; }, 6) && wait_for([&] { return e.stats().kv_pool_tokens == 56 * kPage; }, 3) && m.vram_free_bytes() == 0,
         "engine host: the cards' copy is released and the KV pool is back at 56 pages (free 0)");
  e.submit(4, image_prompt(300, 16), greedy(10));
  expect(sink.wait({4}) && m.host_encodes == 2 && m.uploads == 1 && m.errors == 0, "engine host: the next image is encoded on the CPU again, no second upload");
  expect(e.stats().tower.promotions == 1 && e.stats().tower.demotions == 1, "engine host: one promotion and one demotion over the whole run");
  // tower.promote is refused under host
  core::Engine::TowerAsk pr;
  pr.op = core::Engine::TowerAsk::Op::promote;
  r = e.tower_op(pr);
  expect(!r.ok && r.reason.find("policy host") != std::string::npos && !m.on_card_, "engine host: tower.promote under policy host is refused");
  // threads live
  set = {};
  set.op = core::Engine::TowerAsk::Op::set;
  set.host_threads = 7;
  r = e.tower_op(set);
  expect(r.ok && m.host_threads == 7 && e.stats().tower.host_threads == 7, "engine host: tower.set host_threads 7");
  e.stop();
  expect(m.errors == 0, "engine host: no model error over the whole run (" + std::to_string(m.errors.load()) + ")");
}

// an encode begun on the cards finishes on the cards when the policy is switched to host in the middle of it
void test_engine_host_inflight() {
  ImageModel m(56);
  m.img_units = 60;  // a long encode: about 60 ms of parts
  core::BatchEngine e(m, bcfg(3600));
  Collect sink;
  e.start(&sink);
  e.submit(1, image_prompt(300, 0), greedy(10));
  expect(wait_for([&] { return m.on_card_ && m.parts > 0; }, 5), "inflight: the image prompt promoted the tower and its encode is under way on the cards");
  core::Engine::TowerAsk set;
  set.op = core::Engine::TowerAsk::Op::set;
  set.policy = "host";
  const core::Engine::TowerResult r = e.tower_op(set);
  expect(r.ok && m.host_on_, "inflight: tower.set policy host while it runs: accepted");
  expect(sink.wait({1}) && m.card_encodes == 1 && m.host_encodes == 0 && m.errors == 0, "inflight: the encode finished on the cards, the prompt is served");
  expect(wait_for([&] { return !m.on_card_; }, 6) && wait_for([&] { return e.stats().kv_pool_tokens == 56 * kPage; }, 3) && m.errors == 0,
         "inflight: after it ended the cards' copy was released (never during it) and the pool is whole");
  e.submit(2, image_prompt(300, 8), greedy(10));
  expect(sink.wait({2}) && m.host_encodes == 1 && m.uploads == 1 && m.errors == 0, "inflight: the next image encodes on the CPU");
  e.stop();
}

void test_engine_held() {
  // a pool of 40 pages; three streams hold 30 of them (10 pages each): the pool can give 10 pages, the tower needs 18
  ImageModel m(40);
  m.step_ms = 10;
  core::BatchEngine e(m, bcfg());
  Collect sink;
  e.start(&sink);
  for (uint64_t id = 1; id <= 3; ++id) e.submit(id, text_prompt(600), greedy(40));
  expect(wait_for([&] { return e.stats().running == 3 && e.stats().kv_used_tokens >= 3 * 600; }), "held: the three streams hold their pages");
  e.submit(4, image_prompt(200, 0), greedy(10));
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  core::Stats st = e.stats();
  expect(!sink.fin.count(4) && !m.on_card_ && st.tower.failed_promotions >= 1 && st.tower.last_error.find("KV pool") != std::string::npos,
         "held: the streams hold the pool; the image prompt waits (not failed), the refusal is counted: " + st.tower.last_error);
  expect(sink.wait({1, 2, 3}) && sink.out[1].size() == 40 && sink.out[2].size() == 40 && sink.out[3].size() == 40, "held: the three streams ran to their 40 tokens beside the waiting prompt");
  expect(sink.wait({4}, 20) && sink.fin[4] == core::Finish::length && sink.out[4].size() == 10, "held: once the streams end the room is there and the image prompt is served");
  st = e.stats();
  expect(st.tower.promotions == 1 && m.errors == 0 && st.preemptions == 0, "held: one promotion in the end, no encode with the tower off, no preemption");
  e.stop();
}

void test_engine_stream_beside() {
  // a stream decodes while an image prompt promotes the tower: the stream's tokens equal its solo run
  std::vector<int32_t> alone;
  {
    ImageModel m(56);
    core::BatchEngine e(m, bcfg());
    Collect sink;
    e.start(&sink);
    e.submit(1, text_prompt(200), greedy(80));
    sink.wait({1});
    alone = sink.out[1];
    e.stop();
  }
  ImageModel m(56);
  m.step_ms = 4;
  core::BatchEngine e(m, bcfg());
  Collect sink;
  e.start(&sink);
  e.submit(1, text_prompt(200), greedy(80));
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  e.submit(2, image_prompt(300, 0), greedy(20));
  expect(sink.wait({1, 2}) && sink.out[1] == alone && sink.out[2].size() == 20 && m.errors == 0 && e.stats().tower.promotions == 1,
         "beside: a stream decoding while an image prompt promotes the tower produces the tokens it does alone; the image prompt is served");
  e.stop();
}

void test_engine_upload_gate() {
  // an image prompt that arrives while a tower.promote's upload is under way: phase uploading, then one tower, served, one promotion
  ImageModel m(56);
  m.upload_gate_armed = true;
  core::BatchEngine e(m, bcfg());
  Collect sink;
  e.start(&sink);
  core::Engine::TowerResult pr;
  std::thread a([&] {
    core::Engine::TowerAsk ask;
    ask.op = core::Engine::TowerAsk::Op::promote;
    pr = e.tower_op(ask);
  });
  expect(wait_for([&] { return m.upload_in.load(); }), "upload: the engine thread is inside the upload");
  expect(e.stats().tower.phase == "uploading" && e.stats().tower.place == "host", "upload: readers see phase uploading");
  e.submit(1, image_prompt(300, 0), greedy(10));
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  expect(!sink.fin.count(1), "upload: the image prompt submitted meanwhile has not been answered (it waits)");
  m.upload_gate = true;
  a.join();
  expect(pr.ok && sink.wait({1}) && sink.fin[1] == core::Finish::length && sink.out[1].size() == 10, "upload: the promotion ends, then the waiting image prompt is served");
  expect(e.stats().tower.promotions == 1 && m.uploads == 1 && m.errors == 0, "upload: one promotion, one upload, no model error");
  e.stop();
}

void test_engine_fixed() {
  // a fixed pool (not extensible) with the room free: the tower goes up without a resize; and with no room it waits and says why
  {
    ImageModel m(40, false, 400 * kMiB);
    core::BatchEngine e(m, bcfg(0.3));
    Collect sink;
    e.start(&sink);
    e.submit(1, image_prompt(200, 0), greedy(10));
    expect(sink.wait({1}) && m.on_card_ && e.stats().kv_pool_tokens == 40 * kPage && e.stats().kv_resize_shrinks == 0 && m.errors == 0,
           "fixed: a pool that cannot resize and 400 MiB free: the tower goes up beside it, the pool untouched");
    expect(wait_for([&] { return !m.on_card_; }, 6) && e.stats().kv_pool_tokens == 40 * kPage, "fixed: the idle release frees the tower; nothing to grow");
    e.stop();
  }
  {
    ImageModel m(40, false, 100 * kMiB);
    core::BatchEngine e(m, bcfg());
    Collect sink;
    e.start(&sink);
    e.submit(1, image_prompt(200, 0), greedy(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const core::Stats st = e.stats();
    expect(!sink.fin.count(1) && st.tower.failed_promotions >= 1 && st.tower.last_error.find("KV pool is fixed") != std::string::npos,
           "fixed: 100 MiB free and a fixed pool: the image prompt waits and the reason says so (" + st.tower.last_error + ")");
    e.stop();
  }
}

}  // namespace

int main() {
  test_placement();
  test_placement_host();
  test_engine();
  test_engine_host();
  test_engine_host_inflight();
  test_engine_held();
  test_engine_stream_beside();
  test_engine_upload_gate();
  test_engine_fixed();
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "all passed", g_failures);
  return g_failures ? 1 : 0;
}
