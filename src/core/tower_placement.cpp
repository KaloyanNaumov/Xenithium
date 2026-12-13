// The vision tower's placement state machine (core/tower_placement.hpp).
#include "xenithium/core/tower_placement.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace xenithium::core {

namespace {

double ms_since(const std::function<double()> &clock, double t0) { return (clock() - t0) * 1e3; }

std::string num(double v) {
  char b[48];
  std::snprintf(b, sizeof b, "%g", v);
  return b;
}

}  // namespace

TowerPlacement::TowerPlacement(TowerPort &port, TowerOptions opts, std::function<double()> clock_s, bool starts_on_card)
    : port_(port), clock_(std::move(clock_s)), opts_(std::move(opts)), on_card_(starts_on_card) {
  v_.present = true;
  v_.policy = opts_.policy;
  v_.demote_idle_s = opts_.demote_idle_s;
  v_.card_reserve_mib = opts_.card_reserve_mib;
  v_.bytes_per_card = port_.bytes_per_card();
  v_.host_bytes = port_.host_bytes();
  v_.place = on_card_ ? "card" : "host";
  last_use_ = clock_();
}

void TowerPlacement::publish_locked() {
  v_.place = on_card_ ? "card" : "host";
  v_.policy = opts_.policy;
  v_.demote_idle_s = opts_.demote_idle_s;
  v_.card_reserve_mib = opts_.card_reserve_mib;
}

TowerView TowerPlacement::view() const {
  std::lock_guard<std::mutex> lk(mu_);
  TowerView v = v_;
  v.idle_s = on_card_ ? std::max(0.0, clock_() - last_use_) : 0.0;
  return v;
}

bool TowerPlacement::on_card() const {
  std::lock_guard<std::mutex> lk(mu_);
  return on_card_;
}

void TowerPlacement::note_use() {
  std::lock_guard<std::mutex> lk(mu_);
  last_use_ = clock_();
}

// Room, upload, state: the engine thread does all of it between steps, so the prompt that asked waits for it and every other
// stream waits too (one upload per idle spell). `phase` is visible to readers meanwhile.
bool TowerPlacement::promote_now(const std::string &why) {
  uint64_t need = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    v_.phase = "uploading";
    need = port_.bytes_per_card() + static_cast<uint64_t>(std::max(0, opts_.card_reserve_mib)) * 1048576ull;
  }
  const double t0 = clock_();
  std::string err = port_.make_room(need);
  const double room_ms = ms_since(clock_, t0);
  double up_ms = 0;
  if (err.empty()) {
    const double t1 = clock_();
    err = port_.upload();
    up_ms = ms_since(clock_, t1);
  }
  if (!err.empty()) port_.take_back();  // the room taken (whole or as far as it got) goes back to the KV pool
  std::lock_guard<std::mutex> lk(mu_);
  v_.phase = "steady";
  v_.last_room_ms = room_ms;
  if (!err.empty()) {
    ++v_.failed_promotions;
    v_.last_error = err;
    hold_until_ = clock_() + kRetryS;
    std::fprintf(stderr, "tower: promotion refused (%s): %s; the next try in %.0f s\n", why.c_str(), err.c_str(), kRetryS);
    return false;
  }
  v_.last_upload_ms = up_ms;
  v_.last_error.clear();
  ++v_.promotions;
  on_card_ = true;
  last_use_ = clock_();
  publish_locked();
  std::fprintf(stderr, "tower: host -> card (%s): %.1f MiB per card, KV room %.0f ms, upload %.0f ms\n", why.c_str(), static_cast<double>(v_.bytes_per_card) / 1048576.0,
               room_ms, up_ms);
  return true;
}

void TowerPlacement::demote_now(const std::string &why) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    v_.phase = "releasing";
  }
  const double t0 = clock_();
  port_.release();
  port_.take_back();
  const double ms = ms_since(clock_, t0);
  std::lock_guard<std::mutex> lk(mu_);
  v_.phase = "steady";
  v_.last_release_ms = ms;
  ++v_.demotions;
  on_card_ = false;
  publish_locked();
  std::fprintf(stderr, "tower: card -> host (%s): %.1f MiB per card given back to the KV pool, %.0f ms\n", why.c_str(),
               static_cast<double>(v_.bytes_per_card) / 1048576.0, ms);
}

bool TowerPlacement::ensure() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    last_use_ = clock_();
    if (on_card_) return true;
    if (clock_() < hold_until_) return false;
  }
  return promote_now("an image prompt needs it");
}

void TowerPlacement::advance() {
  bool up = false, down = false;
  double idle = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const double now = clock_();
    if (!on_card_ && opts_.policy == "card" && now >= hold_until_) up = true;
    if (on_card_ && opts_.policy == "dynamic" && now - last_use_ >= opts_.demote_idle_s) down = true, idle = now - last_use_;
  }
  if (up) promote_now("policy card");
  else if (down && !port_.busy()) demote_now("no image for " + num(std::round(idle)) + " s");
}

double TowerPlacement::wait_s() const {
  std::lock_guard<std::mutex> lk(mu_);
  const double now = clock_();
  if (!on_card_ && opts_.policy == "card") return std::max(0.0, hold_until_ - now);
  if (on_card_ && opts_.policy == "dynamic") return std::max(0.0, last_use_ + opts_.demote_idle_s - now);
  return -1;
}

TowerPlacement::Outcome TowerPlacement::set(const Set &s) {
  Outcome o;
  std::lock_guard<std::mutex> lk(mu_);
  std::string policy = s.policy.empty() ? opts_.policy : s.policy;
  if (policy == "host") {
    o.reason = "policy host is not in this engine: the tower has no CPU encode path (an image takes seconds on the host's cores against about a second on the cards); "
               "dynamic frees the cards' copy while no image arrives";
    return o;
  }
  if (policy != "dynamic" && policy != "card") {
    o.reason = "policy must be one of [dynamic, card], got '" + policy + "'";
    return o;
  }
  if (s.demote_idle_s >= 0 && !std::isfinite(s.demote_idle_s)) {
    o.reason = "demote_idle_s must be a number >= 0";
    return o;
  }
  const double idle = s.demote_idle_s >= 0 ? s.demote_idle_s : opts_.demote_idle_s;
  const int reserve = s.card_reserve_mib >= 0 ? s.card_reserve_mib : opts_.card_reserve_mib;
  if (policy != opts_.policy) o.changes["policy"] = {opts_.policy, policy};
  if (idle != opts_.demote_idle_s) o.changes["demote_idle_s"] = {num(opts_.demote_idle_s), num(idle)};
  if (reserve != opts_.card_reserve_mib) o.changes["card_reserve_mib"] = {std::to_string(opts_.card_reserve_mib), std::to_string(reserve)};
  opts_.policy = policy, opts_.demote_idle_s = idle, opts_.card_reserve_mib = reserve;
  if (!o.changes.empty()) last_use_ = clock_();  // a new idle time counts from now, not from a use long past
  publish_locked();
  o.ok = true;
  return o;
}

TowerPlacement::Outcome TowerPlacement::promote() {
  Outcome o;
  if (on_card()) {
    o.reason = "the tower is on the accelerators";
    return o;
  }
  if (!promote_now("asked over the runtime control surface")) {
    std::lock_guard<std::mutex> lk(mu_);
    o.reason = "the promotion was refused: " + v_.last_error;
    return o;
  }
  o.ok = true;
  o.changes["place"] = {"host", "card"};
  return o;
}

TowerPlacement::Outcome TowerPlacement::demote() {
  Outcome o;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!on_card_) {
      o.reason = "the tower is in host memory, not on the accelerators";
      return o;
    }
    if (opts_.policy == "card") {
      o.reason = "the tower has policy card; set the policy instead";
      return o;
    }
  }
  if (port_.busy()) {
    o.reason = "an image encode is under way; wait until it settles";
    return o;
  }
  demote_now("asked over the runtime control surface");
  o.ok = true;
  o.changes["place"] = {"card", "host"};
  return o;
}

}  // namespace xenithium::core
