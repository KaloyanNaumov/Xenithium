// Xenithium · KvOffload (core/kv_offload.hpp): the store behind the prefix cache.
#include "xenithium/core/kv_offload.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <utility>

namespace xenithium::core {

namespace {

constexpr std::chrono::milliseconds kChangeWait{5};  // the longest wait_change waits: requests that arrive meanwhile wait that long

int64_t common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
  const size_t n = std::min(a.size(), b.size());
  return std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n), b.begin()).first - a.begin();
}

}  // namespace

KvOffload::KvOffload(std::span<const std::span<uint8_t>> memory, bool strict) : strict_(strict) {
  for (const std::span<uint8_t> region : memory)
    for (size_t at = 0; at + model::kKvBlockBytes <= region.size(); at += model::kKvBlockBytes) free_.push_back(region.data() + at);
  stats_.ram_bytes = free_.size() * model::kKvBlockBytes;
  copier_ = std::jthread([this](const std::stop_token &stop) { run(stop); });
}

KvOffload::~KvOffload() = default;

void KvOffload::run(const std::stop_token &stop) {
  std::unique_lock lk(mu_);
  while (cv_.wait(lk, stop, [&] { return !queue_.empty(); })) {
    Entry &e = *queue_.front();
    queue_.pop_front();
    lk.unlock();
    Copy end = Copy::done;
    try {
      e.copy->run([this] {
        const std::lock_guard step(mu_);
        ++steps_;
        cv_.notify_all();
      });
    } catch (const std::exception &err) {
      end = Copy::failed;
      std::fprintf(stderr, "engine: KV offload: a sequence of %lld tokens was not saved: %s\n", static_cast<long long>(e.seq.image.tokens), err.what());
    }
    lk.lock();
    e.state = end;
    ++steps_;
    cv_.notify_all();
  }
}

void KvOffload::remove(std::map<uint64_t, Entry>::iterator it) {
  const std::vector<uint8_t *> &blocks = it->second.seq.image.blocks;
  free_.insert(free_.end(), blocks.begin(), blocks.end());
  entries_.erase(it);
}

// Blocks for e's image, the least recently used entries giving theirs up. Nothing is given up for an image that gets
// none: what can be freed is counted first.
bool KvOffload::take_blocks(Entry &e) {
  const size_t need = (static_cast<size_t>(e.seq.image.bytes) + model::kKvBlockBytes - 1) / model::kKvBlockBytes;
  const auto can_go = [&](const auto &kv) { return !kv.second.copy && kv.first != found_; };
  size_t can = free_.size();
  for (const auto &kv : entries_)
    if (can_go(kv)) can += kv.second.seq.image.blocks.size();
  if (can < need) return false;
  while (free_.size() < need) {
    auto oldest = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it)
      if (can_go(*it) && (oldest == entries_.end() || it->second.used < oldest->second.used)) oldest = it;
    remove(oldest);
  }
  e.seq.image.blocks.assign(free_.end() - static_cast<std::ptrdiff_t>(need), free_.end());
  free_.resize(free_.size() - need);
  return true;
}

uint64_t KvOffload::admit(Sequence s) {
  Entry e;
  const int64_t last = s.image.states.back();
  for (auto &[id, o] : entries_) {
    if (o.seq.tier != s.tier) continue;
    const int64_t common = common_prefix(s.tokens, o.seq.tokens);
    if (common >= last + (strict_ ? 1 : 0) && std::ranges::find(o.seq.image.states, last) != o.seq.image.states.end()) {
      o.used = ++tick_;
      return 0;
    }
    if (common >= o.seq.image.states.back()) e.replaces.push_back(id);
  }
  e.seq = std::move(s);
  e.used = ++tick_;
  if (!take_blocks(e)) {
    ++stats_.saves_dropped;
    return 0;
  }
  entries_.emplace(next_id_, std::move(e));
  return next_id_++;
}

void KvOffload::save(uint64_t id, std::unique_ptr<model::KvExport> copy) {
  Entry &e = entries_.at(id);
  e.copy = std::move(copy);
  const std::lock_guard lk(mu_);
  queue_.push_back(&e);
  cv_.notify_all();
}

KvOffload::Hit KvOffload::find(std::span<const int32_t> prompt, int tier, const std::function<bool(int64_t)> &usable) {
  Hit best;
  for (const auto &[id, e] : entries_) {
    const std::vector<int64_t> &states = e.seq.image.states;
    if (e.seq.tier != tier || states.back() <= best.pos) continue;
    const int64_t common = common_prefix(prompt, e.seq.tokens);
    for (size_t k = states.size(); k-- > 0 && states[k] > best.pos;)
      if ((strict_ ? states[k] < common : states[k] <= common) && usable(states[k])) best = {.id = id, .pos = states[k], .state = static_cast<int>(k)};
  }
  found_ = best.id;
  if (best.id) entries_.at(best.id).used = ++tick_;
  return best;
}

void KvOffload::reclaim() {
  std::vector<uint64_t> gone;
  {
    const std::lock_guard lk(mu_);
    seen_ = steps_;
    for (auto &[id, e] : entries_) {
      if (!e.copy) continue;
      e.copy->reclaim();
      if (e.state == Copy::running) continue;
      e.copy.reset();
      ++(e.state == Copy::done ? stats_.saves : stats_.saves_dropped);
      if (e.state == Copy::failed) {  // half written: it goes, a request that waits for it reads its prompt
        gone.push_back(id);
        if (id == found_) found_ = 0;
      } else gone.insert(gone.end(), e.replaces.begin(), e.replaces.end());
    }
  }
  for (const uint64_t id : gone)
    if (const auto it = entries_.find(id); it != entries_.end() && !it->second.copy && id != found_) remove(it);
}

int64_t KvOffload::held_tokens() const {
  int64_t n = 0;
  for (const auto &[id, e] : entries_)
    if (e.copy) n += e.copy->held_tokens();
  return n;
}

bool KvOffload::wait_pages() {
  const int64_t held = held_tokens();
  reclaim();
  while (held > 0 && held_tokens() == held) {
    {
      std::unique_lock lk(mu_);
      cv_.wait(lk, [&] { return steps_ != seen_; });
    }
    reclaim();
  }
  return held > 0;
}

void KvOffload::wait_change() {
  std::unique_lock lk(mu_);
  cv_.wait_for(lk, kChangeWait, [&] { return steps_ != seen_; });
}

KvOffloadStats KvOffload::stats() const {
  KvOffloadStats s = stats_;
  s.ram_used_bytes = s.ram_bytes - free_.size() * model::kKvBlockBytes;
  return s;
}

}  // namespace xenithium::core
