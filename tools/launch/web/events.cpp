// Xenithium · the console's live stream (events.hpp).
#include "events.hpp"

#include <algorithm>

#include "sse.hpp"

namespace xenithium::launch::web {

std::vector<std::string> Subscriber::take(std::chrono::milliseconds wait) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait_for(lk, wait, [this] { return !frames_.empty() || dropped_; });
  std::vector<std::string> out(std::make_move_iterator(frames_.begin()), std::make_move_iterator(frames_.end()));
  frames_.clear();
  return out;
}

bool Subscriber::dropped() const {
  std::lock_guard<std::mutex> g(mu_);
  return dropped_;
}

void Subscriber::push(std::string frame) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (dropped_) return;
    if (frames_.size() >= kMaxQueuedFrames) {
      frames_.clear();
      dropped_ = true;
    } else {
      frames_.push_back(std::move(frame));
    }
  }
  cv_.notify_one();
}

void Subscriber::close() {
  {
    std::lock_guard<std::mutex> g(mu_);
    dropped_ = true;
  }
  cv_.notify_one();
}

EventHub::Subscription &EventHub::Subscription::operator=(Subscription &&o) noexcept {
  if (this != &o) {
    if (hub_) hub_->remove_listener(id_);
    hub_ = o.hub_;
    id_ = o.id_;
    o.hub_ = nullptr;
  }
  return *this;
}

EventHub::Subscription::~Subscription() {
  if (hub_) hub_->remove_listener(id_);
}

std::shared_ptr<Subscriber> EventHub::subscribe() {
  auto s = std::make_shared<Subscriber>();
  std::lock_guard<std::mutex> g(mu_);
  subscribers_.push_back(s);
  return s;
}

void EventHub::unsubscribe(const std::shared_ptr<Subscriber> &s) {
  std::lock_guard<std::mutex> g(mu_);
  std::erase(subscribers_, s);
}

void EventHub::publish(std::string_view event, std::string_view json_text) {
  const std::string frame = sse_frame(event, json_text);
  std::lock_guard<std::mutex> g(mu_);
  std::erase_if(subscribers_, [](const std::shared_ptr<Subscriber> &s) { return s->dropped(); });
  for (const auto &s : subscribers_) s->push(frame);
}

void EventHub::publish(std::string_view event, const json::Value &data) { publish(event, json::dump(data)); }

void EventHub::publish_engine(std::string_view name, std::string_view json_text) {
  publish("engine." + std::string(name), json_text);
  std::vector<std::shared_ptr<EngineListener>> listeners;
  {
    std::lock_guard<std::mutex> g(mu_);
    for (const auto &[id, l] : listeners_) listeners.push_back(l);
  }
  for (const auto &l : listeners) (*l)(name, json_text);  // outside the lock: a listener may publish
}

EventHub::Subscription EventHub::on_engine_event(EngineListener listener) {
  std::lock_guard<std::mutex> g(mu_);
  const uint64_t id = next_listener_++;
  listeners_[id] = std::make_shared<EngineListener>(std::move(listener));
  return Subscription(this, id);
}

void EventHub::remove_listener(uint64_t id) {
  std::lock_guard<std::mutex> g(mu_);
  listeners_.erase(id);
}

void EventHub::close_all() {
  std::lock_guard<std::mutex> g(mu_);
  for (const auto &s : subscribers_) s->close();
  subscribers_.clear();
}

size_t EventHub::subscriber_count() const {
  std::lock_guard<std::mutex> g(mu_);
  return subscribers_.size();
}

}  // namespace xenithium::launch::web
