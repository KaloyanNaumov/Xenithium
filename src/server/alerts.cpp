// Xenithium · the events stream's alerts (alerts.hpp).
#include "xenithium/server/alerts.hpp"

#include <algorithm>

namespace xenithium::server {

namespace {

Alert counter_alert(std::string_view id, std::string_view code, std::string_view setting) {
  return {.id = id, .code = code, .level = "warn", .text = {}, .setting = setting, .active = false, .t_ms = 0};
}

}  // namespace

json::Value alert_body(const Alert &a) {
  json::Value v = json::Value::object();
  v.set("schema", json::Value::string("xenithium.alert/1"));
  v.set("t_ms", json::Value::integer(a.t_ms));
  v.set("id", json::Value::string(a.id));
  v.set("active", json::Value::boolean(a.active));
  v.set("level", json::Value::string(a.level));
  v.set("code", json::Value::string(a.code));
  v.set("text", json::Value::string(a.text));
  v.set("setting", a.setting ? json::Value::string(*a.setting) : json::Value());
  return v;
}

void Alerts::look(CounterAlert &a, uint64_t value, std::string text, clock::time_point now, int64_t now_ms, std::vector<Alert> &changed) {
  const uint64_t added = value - std::min(value, a.seen);
  a.seen = value;
  if (added > 0) {
    const bool was_raised = a.last_rise.has_value();
    a.last_rise = now;
    a.alert.text = std::move(text);
    if (!was_raised) {
      a.alert.active = true;
      a.alert.t_ms = now_ms;
      changed.push_back(a.alert);
    }
  } else if (a.last_rise && now - *a.last_rise >= kQuiet) {
    a.last_rise.reset();
    a.alert.active = false;
    a.alert.t_ms = now_ms;
    changed.push_back(a.alert);
  }
}

std::vector<Alert> Alerts::update(const AlertInputs &in, clock::time_point now, int64_t now_ms) {
  std::vector<Alert> changed;
  if (!primed_) {  // counters from before the first look are history, not news
    preempted_ = {.seen = in.preemptions, .last_rise = {}, .alert = counter_alert("kv-preempt", "kv_preempted", "XEN_KV_POOL_TOKENS")};
    queue_full_ = {.seen = in.rejected, .last_rise = {}, .alert = counter_alert("queue-full", "queue_full", "XEN_MAX_QUEUE")};
    deadline_ = {.seen = in.expired, .last_rise = {}, .alert = counter_alert("queue-deadline", "queue_deadline", "XEN_QUEUE_TIMEOUT")};
    primed_ = true;
  }
  look(preempted_, in.preemptions,
       "The KV pool ran out of room and running requests were paused to recompute later. Raise the KV pool or lower the max context or the slots.",
       now, now_ms, changed);
  look(queue_full_, in.rejected, "The queue was full and new requests got HTTP 429. Raise the queue limit or the slots, or send fewer requests at once.", now,
       now_ms, changed);
  look(deadline_, in.expired, "Requests waited longer than the queue timeout and got HTTP 503. Raise the queue timeout or the slots.", now, now_ms, changed);
  if (in.host_ram_low && !ram_) {
    ram_ = Alert{.id = "host-ram",
                 .code = "host_ram_low",
                 .level = "error",
                 .text = "Host RAM is almost gone; at zero the kernel ends the server. Stop other programs, or lower what the server keeps in host RAM.",
                 .setting = std::nullopt,
                 .active = true,
                 .t_ms = now_ms};
    changed.push_back(*ram_);
  } else if (!in.host_ram_low && ram_) {
    ram_->active = false;
    ram_->t_ms = now_ms;
    changed.push_back(*ram_);
    ram_.reset();
  }
  return changed;
}

std::vector<Alert> Alerts::active() const {
  std::vector<Alert> out;
  for (const CounterAlert *a : {&preempted_, &queue_full_, &deadline_})
    if (a->last_rise) out.push_back(a->alert);
  if (ram_) out.push_back(*ram_);
  return out;
}

}  // namespace xenithium::server
