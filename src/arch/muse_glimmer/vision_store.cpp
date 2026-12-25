// Muse Glimmer image rows: virtual token ids, a pool on every card, leases and prompt preparation. Mirrors the
// interface the qwen35 runtime consumes from arch::VisionStore (pool / cards / prepare / image token / pad token)
// without touching the Qwen store. Images encode in parts ahead of the prefill
// (encode_ahead / encode_advance), between the other streams' steps; prepare() encodes what is left.
#include "xenithium/arch/muse_glimmer/vision_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "xenithium/model/vision.hpp"

namespace xenithium::arch::muse_glimmer {

MuseVisionStore::Lease::~Lease() {
  if (store && key) store->release(key);
}

MuseVisionStore::MuseVisionStore(Fabric &fab, std::unique_ptr<MuseVisionTower> tower, const MuseVisionConfig &vc,
                                 int64_t vocab, int64_t rows)
    : fab_(fab), tower_(std::move(tower)), vc_(vc), vocab_(vocab), rows_(rows) {
  if (rows <= 0) throw std::invalid_argument("muse vision store: no image rows");
  if (tower_->out_dim() != kMuseVisionProjectionOut)
    throw std::runtime_error("muse vision store: projection width " + std::to_string(tower_->out_dim()) + " != " +
                             std::to_string(kMuseVisionProjectionOut));
  const size_t bytes = pool_bytes(vc_, rows_, tower_->out_dim());
  for (size_t c = 0; c < fab_.size(); ++c) {
    void *p = fab_.alloc(c, bytes);
    if (!p) throw std::runtime_error("muse vision store: out of device memory on card " + std::to_string(c));
    pool_.push_back(p);
  }
  next_base_ = vocab;
}

MuseVisionStore::~MuseVisionStore() {
  for (size_t c = 0; c < pool_.size(); ++c) fab_.compute(c).wait();
  for (void *p : pool_) fab_.release(p);
}

int64_t MuseVisionStore::alloc_rows(int tokens) const {
  std::vector<std::pair<int64_t, int>> used;
  for (const auto &kv : by_key_) used.push_back({kv.second.row, kv.second.tokens});
  std::sort(used.begin(), used.end());
  int64_t at = 0;
  for (const auto &u : used) {
    if (u.first - at >= tokens) return at;
    at = std::max(at, u.first + u.second);
  }
  return rows_ - at >= tokens ? at : -1;
}

void MuseVisionStore::release(uint64_t key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = by_key_.find(key);
  if (it != by_key_.end() && it->second.refs > 0) --it->second.refs;
}

std::vector<void *> MuseVisionStore::rows_of(int64_t row) const {
  std::vector<void *> out;
  const size_t stride = static_cast<size_t>(kMuseVisionProjectionOut) * 2;
  for (void *p : pool_) out.push_back(static_cast<char *>(p) + static_cast<size_t>(row) * stride);
  return out;
}

std::shared_ptr<MuseVisionStore::Lease> MuseVisionStore::add(MuseVisionInput &&in, std::string &err) {
  const int per = in.gh * in.gw;
  if (in.frames <= 0 || per <= 0 || (in.gh % vc_.merge) || (in.gw % vc_.merge)) {
    err = "muse vision: invalid image grid";
    return nullptr;
  }
  const int tokens = per * in.frames / (vc_.merge * vc_.merge), patches = per * in.frames;
  if (patches > tower_->max_patches() || tokens > rows_) {
    err = "the image needs " + std::to_string(patches) + " patches, more than the server's image rows";
    return nullptr;
  }
  const uint64_t key = std::max<uint64_t>(model::content_hash(in.patches, in.gh, in.gw, in.video), 1);  // 0 = no image
  std::lock_guard<std::mutex> lk(mu_);
  auto it = by_key_.find(key);
  if (it == by_key_.end()) {
    int64_t row = alloc_rows(tokens);
    while (row < 0) {  // evict the least recently used image no request holds
      auto victim = by_key_.end();
      for (auto e = by_key_.begin(); e != by_key_.end(); ++e)
        if (e->second.refs == 0 && (victim == by_key_.end() || e->second.used < victim->second.used)) victim = e;
      if (victim == by_key_.end()) {
        err = "no room for the image in the vision pool now (retry)";
        return nullptr;
      }
      by_base_.erase(victim->second.base);
      by_key_.erase(victim);
      row = alloc_rows(tokens);
    }
    if (next_base_ + tokens > INT32_MAX) {
      err = "the server ran out of image token ids (restart it)";
      return nullptr;
    }
    Entry e;
    e.base = next_base_, e.row = row, e.tokens = tokens, e.video = in.video;
    e.input = std::make_unique<MuseVisionInput>(std::move(in));
    next_base_ += tokens;
    by_base_[e.base] = key;
    it = by_key_.emplace(key, std::move(e)).first;
  }
  Entry &e = it->second;
  ++e.refs;
  e.used = ++tick_;
  return std::shared_ptr<Lease>(new Lease{.base = e.base, .tokens = e.tokens, .store = this, .key = key});
}

uint64_t MuseVisionStore::key_of(int64_t id) const {
  auto it = by_base_.upper_bound(id);
  if (id < vocab_ || it == by_base_.begin()) return 0;
  --it;
  return id < it->first + by_key_.at(it->second).tokens ? it->second : 0;
}

int32_t MuseVisionStore::pad_token(int64_t id) const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint64_t key = key_of(id);
  return key && by_key_.at(key).video ? vc_.video_token : vc_.image_token;
}

void MuseVisionStore::collect_unencoded(const int32_t *tokens, int m) {
  std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < m; ++i) {
    if (tokens[i] < vocab_) continue;
    const uint64_t key = key_of(tokens[i]);
    if (!key || key == in_tower_ || std::ranges::find(queue_, key) != queue_.end()) continue;
    Entry &e = by_key_.at(key);
    if (e.encoded) continue;
    ++e.refs;  // held while it encodes outside the lock
    queue_.push_back(key);
  }
}

bool MuseVisionStore::encode_ahead(const int32_t *tokens, int m) {
  collect_unencoded(tokens, m);
  return in_tower_ || !queue_.empty();
}

bool MuseVisionStore::encode_advance(double budget_ms) {
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    if (!in_tower_) {
      if (queue_.empty()) return true;
      const MuseVisionInput *in;
      int64_t row;
      {
        std::lock_guard<std::mutex> lk(mu_);
        const Entry &e = by_key_.at(queue_.front());
        in = e.input.get(), row = e.row;  // the reference keeps the entry, its input stays until encoded
      }
      tower_->encode_begin(*in, rows_of(row));
      in_tower_ = queue_.front();
      queue_.erase(queue_.begin());
    }
    const double left_ms = budget_ms <= 0 ? 0 : budget_ms - std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (budget_ms > 0 && left_ms <= 0) return false;
    if (!tower_->encode_advance(left_ms)) return false;
    std::lock_guard<std::mutex> lk(mu_);
    Entry &e = by_key_.at(in_tower_);
    e.encoded = true;
    e.input.reset();
    --e.refs;
    in_tower_ = 0;
  }
}

void MuseVisionStore::encode_drop() {
  tower_->encode_drop();
  std::lock_guard<std::mutex> lk(mu_);
  if (in_tower_) --by_key_.at(in_tower_).refs;
  for (const uint64_t key : queue_) --by_key_.at(key).refs;
  in_tower_ = 0;
  queue_.clear();
}

void MuseVisionStore::prepare(const int32_t *tokens, int m, int32_t *out) {
  collect_unencoded(tokens, m);
  if (!encode_advance(0)) throw std::logic_error("muse vision store: an encode run whole stopped early");
  std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < m; ++i) {
    const int64_t id = tokens[i];
    if (id < vocab_) {
      out[i] = static_cast<int32_t>(id);
      continue;
    }
    const uint64_t key = key_of(id);
    const Entry *e = key ? &by_key_.at(key) : nullptr;
    out[i] = e && e->encoded ? static_cast<int32_t>(vocab_ + e->row + (id - e->base)) : vc_.image_token;
  }
}

}  // namespace xenithium::arch::muse_glimmer
