// The KV pool made smaller and larger while the batch engine serves (ControlValues::kv_pool_tokens), over a small paged model.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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

// A pick hashes every KV row of its sequence, read through the page table. Pages put to other use (kv_pool_work) are
// overwritten, so a page lost, kept or handed out wrongly changes a reply.
class PagedModel final : public core::StepModel {
 public:
  static constexpr int kPage = model::KvPages::kPageTokens, kVocab = 1000, kFloorPages = 8, kSlotPages = 64;
  PagedModel(int slots, int pool_pages) : pos_(static_cast<size_t>(slots)), pages_(slots, kSlotPages, pool_pages, true), rows_(static_cast<size_t>(pool_pages) * kPage), used_from_(pool_pages) {}
  std::atomic<int> step_us{0}, used_pages{0}, between{0};  // used_pages: put to other use now; between: steps inside a prompt call
  std::atomic<bool> bad{false};
  static constexpr int kLayerUs = 1000;  // of a split call; longer than a step, so the engine runs it in parts
  int host_pages = 0;  // > 0: a pool in host memory (kv_move_out)
  bool split = false;  // prompt calls run in four parts, decode steps between them

  int slots() const override { return static_cast<int>(pos_.size()); }
  int64_t capacity() const override { return kSlotPages * kPage; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 8; }
  int prefill_chunk() const override { return 256; }
  void begin(int s) override { at(s) = 0, kv_release(s); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    if (split) std::this_thread::sleep_for(std::chrono::microseconds(4 * kLayerUs));
    for (int i = 0; i < n; ++i) feed(s, t[i]);
    last_ = {s};
  }
  int prefill_layers() const override { return split ? 4 : 0; }
  bool prefill_long_parts() const override { return split; }
  void prefill_begin(int s, const int32_t *t, int n, int32_t) override { call_ = {.slot = s, .tokens = Tokens(t, t + n)}; }
  bool prefill_advance(int layers) override {
    for (; layers > 0 && call_.part < 4; --layers, ++call_.part) {
      std::this_thread::sleep_for(std::chrono::microseconds(kLayerUs));
      for (size_t i = call_.tokens.size() * call_.part / 4; i < call_.tokens.size() * (call_.part + 1) / 4; ++i) feed(call_.slot, call_.tokens[i]);
    }
    last_ = {call_.slot};
    return call_.part == 4;
  }
  void prefill_abort() override { call_ = {}; }
  int32_t prefill_pick() override { return pick(last_.at(0)); }
  void prefill_logits(std::vector<float> &) override {}
  void step(const std::vector<int> &slots, const int32_t *t) override {
    if (const int us = step_us) std::this_thread::sleep_for(std::chrono::microseconds(us));
    between += call_.part > 0 && call_.part < 4;
    for (size_t i = 0; i < slots.size(); ++i) feed(slots[i], t[i]);
    last_ = slots;
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[i] = pick(last_.at(static_cast<size_t>(i)));
  }
  void logits(int, std::vector<float> &) override {}

  int64_t kv_pool_tokens() const override { return static_cast<int64_t>(std::max(pages_.cap(), pages_.high_water())) * kPage; }
  int64_t kv_free_tokens() const override { return pages_.free_tokens(); }
  bool kv_reserve(int s, int64_t n) override {
    if (!pages_.reserve(s, n)) return false;
    for (int i = 0; i < pages_.held_pages(s); ++i) used_from_ = std::max(used_from_, pages_.page(s, i) + 1);  // given back first
    count();
    return true;
  }
  void kv_release(int s) override { pages_.release(s), host_[static_cast<size_t>(s)].clear(); }
  void kv_trim(int s, int64_t n) override { pages_.trim(s, n); }
  int64_t kv_held_tokens(int s) const override { return static_cast<int64_t>(pages_.held_pages(s)) * kPage; }

  int64_t kv_host_tokens() const override { return static_cast<int64_t>(host_pages) * kPage; }
  int64_t kv_host_free_tokens() const override {
    int64_t held = 0;
    for (int s = 0; s < slots(); ++s) held += kv_host_held_tokens(s);
    return kv_host_tokens() - held;
  }
  int64_t kv_host_held_tokens(int s) const override { return static_cast<int64_t>(model::KvPages::pages_for(std::ssize(host_[static_cast<size_t>(s)]))) * kPage; }
  bool kv_move_out(int s, int64_t n) override {
    if (static_cast<int64_t>(model::KvPages::pages_for(n)) * kPage > kv_host_free_tokens()) return false;
    Tokens rows;
    for (int64_t p = 0; p < n; ++p) rows.push_back(row(s, p));
    pages_.release(s);
    host_[static_cast<size_t>(s)] = std::move(rows);
    return true;
  }
  void kv_move_in(int s, int64_t n) override {
    const Tokens rows = std::exchange(host_[static_cast<size_t>(s)], {});
    for (int64_t p = 0; p < n; ++p) row(s, p) = rows.at(static_cast<size_t>(p));
  }

  std::string kv_pool_fixed() const override { return {}; }
  int64_t kv_pool_floor() const override { return kFloorPages * kPage; }
  void kv_pool_resize(int64_t tokens) override { pages_.set_cap(model::KvPages::pages_for(tokens)); }
  bool kv_past_pool(int s) const override { return pages_.holds_past_cap(s); }
  int kv_pool_work(int budget) override {
    const int held = pages_.high_water(), edge = std::max(pages_.cap(), held);
    for (; budget > 0 && used_from_ > edge; --budget) {
      --used_from_;
      for (int i = 0; i < kPage; ++i) rows_[static_cast<size_t>(used_from_) * kPage + static_cast<size_t>(i)] = -7;
    }
    count();
    return std::max(0, used_from_ - edge) + held - std::min(held, pages_.cap());
  }

  int snap_capacity() const override { return 16; }
  int snap_align() const override { return kPage; }
  int snap_save(int s) override {
    for (size_t i = 0; i < snaps_.size(); ++i)
      if (snaps_[i] < 0) return snaps_[i] = at(s), static_cast<int>(i);
    return -1;
  }
  void snap_restore(int s, int id) override { at(s) = snaps_.at(static_cast<size_t>(id)); }
  void snap_fork(int dst, int src, int id) override {
    const Tokens &host = host_[static_cast<size_t>(src)];
    for (int64_t p = 0; p < snaps_.at(static_cast<size_t>(id)); ++p) row(dst, p) = host.empty() ? row(src, p) : host.at(static_cast<size_t>(p));
    snap_restore(dst, id);
  }
  void snap_free(int id) override { snaps_.at(static_cast<size_t>(id)) = -1; }

 private:
  void count() { used_pages = pages_.pool_pages() - used_from_; }
  int64_t &at(int s) { return pos_.at(static_cast<size_t>(s)); }
  int32_t &row(int s, int64_t p) {
    if (p / kPage >= pages_.held_pages(s)) throw std::logic_error("a row past the slot's pages");
    const int page = pages_.page(s, static_cast<int>(p / kPage));
    if (page >= used_from_) bad = true;
    return rows_.at(static_cast<size_t>(page) * kPage + static_cast<size_t>(p % kPage));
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
  int used_from_;  // pages from here up are in other use
  std::vector<int> last_;
  std::vector<Tokens> host_ = std::vector<Tokens>(pos_.size());  // per slot: its rows in host memory
  struct {
    int slot = 0;
    Tokens tokens{};
    size_t part = 0;
  } call_;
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
    bc.prefill_part_ms = 0.001;  // (PagedModel::split: a part per loop)
    return bc;
  }
  void submit(uint64_t id, size_t prompt, int max_tokens) { submit(id, tokens_from(static_cast<int>(id), prompt), max_tokens); }
  void submit(uint64_t id, const Tokens &prompt, int max_tokens) {
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = max_tokens;
    engine.submit(id, prompt, p);
  }
  void size(int pages) {
    core::ControlValues v = engine.controls()->asked;
    v.kv_pool_tokens = static_cast<int64_t>(pages) * PagedModel::kPage;
    engine.control(v);
  }
  bool applied() const { const auto c = engine.controls(); return c->applied_revision == c->revision; }
  int64_t pool() const { return engine.stats().kv_pool_tokens / PagedModel::kPage; }
  Replies replies;
  core::BatchEngine engine;
};

constexpr int kPool = 64;  // pages

void test_idle() {
  PagedModel m(4, kPool);
  Server s(m);
  const auto c = s.engine.controls();
  expect(c->kv_pool_fixed.empty() && c->start.kv_pool_tokens == kPool * PagedModel::kPage && c->kv_pool_floor == PagedModel::kFloorPages * PagedModel::kPage, "the controls name the start's size and the floor");
  s.submit(1, 1500, 8);
  s.submit(2, 1500, 8);
  s.replies.wait(2);  // two parked conversations of 24 pages
  s.size(30);
  expect(until([&] { return s.applied(); }) && s.pool() == 30 && m.used_pages == kPool - 30, "an idle engine makes the pool smaller at once, and its pages are put to use");
  expect(s.engine.stats().kv_used_tokens == 24 * PagedModel::kPage, "a parked conversation past the size leaves, one below it stays");
  s.size(kPool);
  expect(until([&] { return s.applied(); }) && s.pool() == kPool, "and larger again");
}

// With a host pool nothing is lost: the conversation past the size waits there, and its next turn reads its new text only.
void test_host_idle() {
  const Tokens first = tokens_from(2, 1500), next = tokens_from(9, 100);
  const auto turns = [&](bool resize, core::Stats &st) {
    PagedModel m(4, kPool);
    m.host_pages = 128;
    Server s(m);
    s.submit(1, 1500, 8);
    s.submit(2, first, 8);
    s.replies.wait(2);
    if (resize) s.size(30), until([&] { return s.applied(); });
    st = s.engine.stats();
    Tokens second = first;
    second.insert(second.end(), s.replies.tokens[2].begin(), s.replies.tokens[2].end());
    second.insert(second.end(), next.begin(), next.end());
    const uint64_t hits = st.prefix_hits;
    s.submit(3, second, 20);
    s.replies.wait(3);
    st.prefix_hits = s.engine.stats().prefix_hits - hits;
    expect(!m.bad, "no page in other use is read or written");
    return s.replies.tokens;
  };
  core::Stats kept, moved;
  const auto want = turns(false, kept), got = turns(true, moved);
  expect(moved.kv_host_moves_out == 1 && moved.kv_host_drops == 0 && moved.kv_used_tokens == 24 * PagedModel::kPage && kept.kv_host_moves_out == 0,
         "a host pool takes the parked conversation past the size");
  expect(got == want && moved.prefix_hits == kept.prefix_hits && moved.prefix_hits >= 1280, "and its next turn continues it (" + std::to_string(moved.prefix_hits) + " tokens not read again)");
}

// A request paused in host memory that has outgrown a still smaller pool, its prompt has not: the pool grows for it too.
void test_host_paused() {
  const auto serve = [](bool resize, uint64_t &paused) {
    PagedModel m(4, kPool);
    m.host_pages = resize ? 128 : 0;
    m.step_us = resize ? 300 : 0;
    Server s(m);
    if (resize) s.size(20), until([&] { return s.applied(); });
    for (uint64_t id = 1; id <= 3; ++id) s.submit(id, 20, 400);
    until([&] { return s.replies.made(3) > 0; });
    s.submit(4, 400, 400);  // the youngest
    if (resize) until([&] { return s.engine.stats().preemptions_paused > 0; }), s.size(PagedModel::kFloorPages);
    expect(s.replies.wait(4) && !m.bad, "every request ends, the paused one too");
    if (resize) expect(until([&] { return s.applied(); }) && s.pool() == PagedModel::kFloorPages, "the pool has its size afterwards");
    paused = s.engine.stats().preemptions_paused;
    return s.replies.tokens;
  };
  uint64_t none = 0, paused = 0;
  const auto want = serve(false, none), got = serve(true, paused);
  expect(got == want && none == 0 && paused > 0, "its reply is the one of a pool that keeps its size (" + std::to_string(paused) + " pauses)");
}

// Six requests that need more than the pool together, and one longer than the small size, in every order of events.
std::map<uint64_t, Tokens> serve(PagedModel &m, bool resize, uint64_t &preempted) {
  Server s(m);
  for (uint64_t id = 1; id <= 6; ++id) s.submit(id, 300 + 50 * id, 400);
  if (resize) {
    for (const int pages : {32, PagedModel::kFloorPages, 20, kPool, 24}) {
      const size_t before = s.replies.made(1) + s.replies.made(2) + s.replies.made(3) + s.replies.made(4) + s.replies.made(5) + s.replies.made(6);
      s.size(pages);
      until([&] { return s.replies.made(1) + s.replies.made(2) + s.replies.made(3) + s.replies.made(4) + s.replies.made(5) + s.replies.made(6) > before + 60 || s.replies.ends.size() >= 6; });
    }
  }
  s.submit(7, 2600, 200);  // 44 pages: longer than the small pool
  s.submit(8, 200, 50);
  expect(s.replies.wait(8), "every request ends");
  if (resize) expect(until([&] { return s.applied(); }) && s.pool() == 24 && m.used_pages >= kPool - 24, "the pool has its size again after a request longer than it");
  bool whole = true;
  for (const auto &[id, f] : s.replies.ends) whole &= f == core::Finish::length && s.replies.tokens[id].size() == (id == 7 ? 200u : id == 8 ? 50u : 400u);
  expect(whole, "every reply has all its tokens: none is cut for the pool's size");
  const core::Stats st = s.engine.stats();
  preempted = st.preemptions;
  if (resize) expect((st.preemptions_paused > 0) == (m.host_pages > 0) && (m.between > 0) == m.split, "a request that gives way waits in host memory where there is some (" + std::to_string(st.preemptions_paused) + "; " + std::to_string(m.between) + " steps inside prompt calls)");
  return s.replies.tokens;
}

void test_replies() {
  PagedModel fixed(4, kPool);
  uint64_t p0 = 0;
  const auto want = serve(fixed, false, p0);
  for (const bool host : {false, true})
    for (const bool split : {false, true}) {
      uint64_t p1 = 0;
      PagedModel moving(4, kPool);
      moving.step_us = 50, moving.host_pages = host ? 128 : 0, moving.split = split;
      const auto got = serve(moving, true, p1);
      const std::string with = std::string(host ? ", a host pool" : "") + (split ? ", prompt calls in parts" : "");
      expect(got == want, "every reply is the one of a pool that keeps its size" + with + " (" + std::to_string(p1) + " preemptions, " + std::to_string(p0) + " without resizing)");
      expect(!moving.bad && !fixed.bad, "no sequence reads or writes a page in other use" + with);
    }
}

void test_held() {  // a running request holds pages past the size: it goes on, and the change is in effect once they are free
  PagedModel m(2, kPool);
  m.step_us = 100;
  Server s(m);
  s.submit(1, 2400, 500);
  until([&] { return s.replies.made(1) > 20; });
  s.size(16);
  until([&] { return s.replies.made(1) > 120; });
  const bool early = s.applied();
  const int64_t during = s.pool();
  const bool running = !s.replies.ended(1);
  s.replies.wait(1);
  expect(running && !early && during > 16, "beside a request that needs more than the size, the change is not in effect yet");
  expect(until([&] { return s.applied(); }) && s.pool() == 16 && m.used_pages == kPool - 16 && s.replies.ends[1] == core::Finish::length && !m.bad, "once it ended it is, and the request was not cut");
}

}  // namespace

int main() {
  test_idle();
  test_host_idle();
  test_host_paused();
  test_replies();
  test_held();
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
