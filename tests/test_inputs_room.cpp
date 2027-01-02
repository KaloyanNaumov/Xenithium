// Work a prompt's inputs need in memory shared with the KV pool (StepModel::prefill_inputs_room, --vision-tower dynamic): who
// waits, who leaves, and that every reply stays the one of an encoder with memory of its own. Over a small paged model.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <set>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/kv_pages.hpp"

namespace {
namespace core = xenithium::core;
namespace model = xenithium::model;
using Tokens = std::vector<int32_t>;

int g_checks = 0, g_failures = 0;
void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

Tokens tokens_from(int seed, size_t n) {
  std::mt19937 rng(static_cast<unsigned>(seed));
  Tokens t(n);
  for (int32_t &x : t) x = 1 + static_cast<int32_t>(rng() % 900);
  return t;
}

// Token ids from kVocab up are images, one row each. A pick hashes every KV row of its sequence, read through the page table.
// With `place` pages, encoding an image overwrites the pool from page `place` up, so a sequence that holds a page there then, or
// an encode without the place, shows in a reply or in `bad`.
class PagedModel final : public core::StepModel {
 public:
  static constexpr int kPage = model::KvPages::kPageTokens, kVocab = 1000, kSlotPages = 64, kPool = 64;
  using Clock = std::chrono::steady_clock;
  PagedModel(int slots, int place) : pos_(static_cast<size_t>(slots)), pages_(slots, kSlotPages, kPool, true), rows_(size_t{kPool} * kPage), place_(place) {}
  std::atomic<int> step_us{0}, encode_ms{0}, taken{0}, left{0}, encoded{0};
  std::atomic<bool> bad{false}, in{false};
  double stay_s = 3600;
  int host_pages = 0;  // pages of a host pool for parked sequences (0: none)

  int slots() const override { return static_cast<int>(pos_.size()); }
  int64_t capacity() const override { return kSlotPages * kPage; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 8; }
  int prefill_chunk() const override { return 256; }
  void begin(int s) override { at(s) = 0, pages_.release(s), host_.erase(s); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    for (int i = 0; i < n; ++i) {
      if (t[i] >= kVocab && !done_.count(t[i])) bad = true;
      feed(s, t[i]);
    }
    last_ = {s};
  }
  int32_t prefill_pick() override { return pick(last_.at(0)); }
  void prefill_logits(std::vector<float> &) override {}
  void step(const std::vector<int> &slots, const int32_t *t) override {
    if (const int us = step_us) std::this_thread::sleep_for(std::chrono::microseconds(us));
    for (size_t i = 0; i < slots.size(); ++i) feed(slots[i], t[i]);
    last_ = slots;
    tend();
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[i] = pick(last_.at(static_cast<size_t>(i)));
  }
  void logits(int, std::vector<float> &) override {}

  int64_t kv_pool_tokens() const override { return pages_.pool_tokens(); }
  int64_t kv_free_tokens() const override { return pages_.free_tokens(); }
  bool kv_reserve(int s, int64_t n) override {
    if (pages_.reserve(s, n)) return true;
    if (!in || pages_.free_below(place_) >= pages_.pages_short(s, n)) return false;
    leave();
    return pages_.reserve(s, n);
  }
  void kv_release(int s) override { pages_.release(s), host_.erase(s); }
  void kv_trim(int s, int64_t n) override { pages_.trim(s, n); }
  int64_t kv_held_tokens(int s) const override { return static_cast<int64_t>(pages_.held_pages(s)) * kPage; }

  int64_t kv_host_tokens() const override { return int64_t{host_pages} * kPage; }
  int64_t kv_host_free_tokens() const override {
    int64_t used = 0;
    for (const auto &[s, rows] : host_) used += static_cast<int64_t>(rows.size());
    return kv_host_tokens() - used;
  }
  int64_t kv_host_held_tokens(int s) const override { return host_.count(s) ? static_cast<int64_t>(host_.at(s).size()) : 0; }
  bool kv_move_out(int s, int64_t n) override {
    const int64_t whole = (n + kPage - 1) / kPage * kPage;
    if (whole > kv_host_free_tokens()) return false;
    for (int64_t p = 0; p < whole; ++p) host_[s].push_back(row(s, p));
    pages_.release(s);
    return true;
  }
  void kv_move_in(int s, int64_t n) override {
    for (int64_t p = 0; p < n; ++p) row(s, p) = host_.at(s).at(static_cast<size_t>(p));
    host_.erase(s);
  }

  bool prefill_inputs_begin(int, const int32_t *t, int n) override { return want(t, n), !queue_.empty(); }
  bool prefill_inputs_advance(double budget_ms) override {
    while (!queue_.empty()) {
      if (place_ && !in) bad = true;
      if (const int ms = encode_ms) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      if (place_)
        for (size_t i = static_cast<size_t>(place_) * kPage; i < rows_.size(); ++i) rows_[i] = -7;
      done_.insert(queue_.front()), queue_.erase(queue_.begin()), ++encoded;
      if (budget_ms > 0) break;
    }
    return queue_.empty();
  }
  void prefill_inputs_abort() override { queue_.clear(); }
  bool prefill_inputs_room(const int32_t *t, int n) override {
    if (!place_ || std::none_of(t, t + n, [&](int32_t x) { return x >= kVocab && !done_.count(x); })) return true;
    if (!in) {
      if (pages_.high_water() > place_) return false;
      pages_.set_limit(place_), in = true, ++taken;
    }
    used_ = Clock::now();
    promised_.insert(promised_.end(), t, t + n);
    return true;
  }
  bool kv_blocks_inputs(int s) const override { return pages_.holds_from(s, place_); }
  int idle_work(int) override { return tend(); }
  double idle_work_in_s() const override { return in ? std::max(0.0, stay_s - std::chrono::duration<double>(Clock::now() - used_).count()) : -1; }

  int snap_capacity() const override { return 16; }
  int snap_align() const override { return kPage; }
  int snap_save(int s) override {
    for (size_t i = 0; i < snaps_.size(); ++i)
      if (snaps_[i] < 0) return snaps_[i] = at(s), static_cast<int>(i);
    return -1;
  }
  void snap_restore(int s, int id) override { at(s) = snaps_.at(static_cast<size_t>(id)); }
  void snap_fork(int dst, int src, int id) override {
    for (int64_t p = 0; p < snaps_.at(static_cast<size_t>(id)); ++p) row(dst, p) = row(src, p);
    snap_restore(dst, id);
  }
  void snap_free(int id) override { snaps_.at(static_cast<size_t>(id)) = -1; }

 private:
  void want(const int32_t *t, int n) {
    for (int i = 0; i < n; ++i)
      if (t[i] >= kVocab && !done_.count(t[i]) && std::find(queue_.begin(), queue_.end(), t[i]) == queue_.end()) queue_.push_back(t[i]);
  }
  void leave() {
    want(promised_.data(), static_cast<int>(promised_.size()));
    (void)prefill_inputs_advance(0);
    promised_.clear();
    in = false, ++left;
    pages_.set_limit(kPool);
  }
  int tend() {
    if (!in || std::chrono::duration<double>(Clock::now() - used_).count() < stay_s) return 0;
    return leave(), 1;
  }
  int64_t &at(int s) { return pos_.at(static_cast<size_t>(s)); }
  int32_t &row(int s, int64_t p) {
    if (p / kPage >= pages_.held_pages(s)) throw std::logic_error("a row past the slot's pages");
    return rows_.at(static_cast<size_t>(pages_.page(s, static_cast<int>(p / kPage))) * kPage + static_cast<size_t>(p % kPage));
  }
  void feed(int s, int32_t t) { row(s, at(s)) = t, ++at(s); }
  int32_t pick(int s) {
    uint64_t h = 1;
    for (int64_t p = 0; p < at(s); ++p) h = (h ^ static_cast<uint64_t>(row(s, p))) * 1099511628211ull;
    return static_cast<int32_t>((h >> 20) % (kVocab - 1)) + 1;
  }

  std::vector<int64_t> pos_, snaps_ = std::vector<int64_t>(16, -1);
  model::KvPages pages_;
  std::vector<int32_t> rows_;
  int place_;
  std::set<int32_t> done_;
  std::vector<int32_t> queue_, promised_;
  Clock::time_point used_{};
  std::vector<int> last_;
  std::map<int, std::vector<int32_t>> host_;
};

struct Replies final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Tokens> tokens;
  std::map<uint64_t, core::Finish> ends;
  void on_events(const core::Event *e, size_t n) override {
    const std::lock_guard lk(mu);
    for (size_t i = 0; i < n; ++i) {
      tokens[e[i].id].insert(tokens[e[i].id].end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].finish != core::Finish::none) ends[e[i].id] = e[i].finish;
    }
    cv.notify_all();
  }
  bool wait(size_t n) {
    std::unique_lock lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(60), [&] { return ends.size() >= n; });
  }
  size_t made(uint64_t id) {
    const std::lock_guard lk(mu);
    return tokens[id].size();
  }
  bool ended(uint64_t id) {
    const std::lock_guard lk(mu);
    return ends.count(id) > 0;
  }
};

bool until(const std::function<bool()> &ok) {
  for (int i = 0; i < 20000 && !ok(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  return ok();
}

struct Server {
  explicit Server(PagedModel &m) : engine(m, config()) { engine.start(&replies); }
  static core::BatchConfig config() {
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 64;
    return bc;
  }
  // images: how many of them stand in the prompt (each its own)
  void submit(uint64_t id, size_t prompt, int max_tokens, int images = 0) {
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = max_tokens;
    Tokens t = tokens_from(static_cast<int>(id), prompt);
    for (int i = 0; i < images; ++i) t[10 + static_cast<size_t>(i) * 2] = PagedModel::kVocab + static_cast<int32_t>(id) * 100 + i;
    engine.submit(id, t, p);
  }
  Replies replies;
  core::BatchEngine engine;
};

constexpr int kPlace = 40;  // of 64 pages

void test_parked_and_idle() {
  PagedModel m(4, kPlace);
  m.stay_s = 0.1;
  Server s(m);
  s.submit(1, 1400, 8), s.replies.wait(1);  // 23 pages
  s.submit(2, 1400, 8), s.replies.wait(2);  // 23 more: into the place
  s.submit(3, 300, 8, 2), s.replies.wait(3);
  expect(m.encoded == 2 && m.taken == 1 && s.engine.stats().kv_used_tokens < 30 * PagedModel::kPage && !m.bad, "for an image a cached conversation in the encoder's place leaves, the one below it stays");
  expect(until([&] { return m.left == 1 && !m.in; }), "an idle engine lets it go when its time is over");
}

void test_parked_to_host() {  // with a host pool the conversation in the place waits there, it is not dropped
  PagedModel m(4, kPlace);
  m.host_pages = 64;
  Server s(m);
  s.submit(1, 1400, 8), s.replies.wait(1);
  s.submit(2, 1400, 8), s.replies.wait(2);
  s.submit(3, 300, 8, 2), s.replies.wait(3);
  const core::Stats st = s.engine.stats();
  expect(m.encoded == 2 && st.kv_host_moves_out == 1 && st.kv_host_used_tokens > 0 && st.kv_host_drops == 0 && !m.bad,
         "a cached conversation that leaves for an image goes to host memory (" + std::to_string(st.kv_host_moves_out) + " moved out)");
}

void test_running_blocks() {
  PagedModel m(4, kPlace);
  m.step_us = 100;
  Server s(m);
  s.submit(1, 2700, 600);  // 43 pages and growing: into the place
  until([&] { return s.replies.made(1) > 20; });
  s.submit(2, 200, 20, 1);
  until([&] { return s.replies.made(1) > 200; });
  const bool waited = m.encoded == 0 && !s.replies.ended(1);
  expect(s.replies.wait(2) && waited && m.encoded == 1 && !m.bad, "an image waits while a running request holds pages in the place, and is read after it");
  expect(s.replies.tokens[1].size() == 600 && s.replies.ends[1] == core::Finish::length, "the running request is not cut");
}

// Text and images together on a pool they do not fit into.
std::map<uint64_t, Tokens> serve(PagedModel &m, uint64_t &preempted) {
  Server s(m);
  for (uint64_t id = 1; id <= 12; ++id) {
    s.submit(id, 150 + 90 * id, id % 4 == 0 ? 900 : 250, id % 3 == 0 ? 3 : 0);
    if (id % 3 == 1) until([&] { return s.replies.made(id) > 5; });
  }
  expect(s.replies.wait(12), "every request ends");
  preempted = s.engine.stats().preemptions;
  return s.replies.tokens;
}

void test_replies() {
  uint64_t p0 = 0, p1 = 0;
  PagedModel own(4, 0), lent(4, kPlace);
  own.step_us = lent.step_us = 20;
  lent.encode_ms = own.encode_ms = 1;
  lent.stay_s = 0.02;
  const auto want = serve(own, p0), got = serve(lent, p1);
  expect(got == want && !lent.bad, "every reply is the one of an encoder with its own memory (" + std::to_string(lent.taken) + " times in, " + std::to_string(lent.left) + " out, " + std::to_string(p1) + " preemptions)");
}

void test_gives_way() {  // the encoder is in; a request needs its pages before the images promised to another are encoded
  PagedModel m(3, kPlace);
  m.encode_ms = 20;
  m.step_us = 50;
  Server s(m);
  s.submit(1, 300, 5, 1), s.replies.wait(1);
  s.submit(2, 2300, 900, 2);  // 36 pages, then past the place while the encoder is still there
  s.submit(3, 1000, 50, 2);
  expect(s.replies.wait(3) && m.left >= 1 && m.encoded == 5 && !m.bad && s.replies.tokens[2].size() == 900, "a growing request gets the encoder's pages, and no image is lost");
  s.submit(4, 400, 30, 4);
  s.engine.cancel(4);
  s.submit(5, 400, 30, 2);
  expect(s.replies.wait(5) && !m.bad && s.replies.tokens[5].size() == 30, "a cancelled image request leaves the next one right");
}

}  // namespace

int main() {
  test_parked_and_idle();
  test_parked_to_host();
  test_running_blocks();
  test_replies();
  test_gives_way();
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
