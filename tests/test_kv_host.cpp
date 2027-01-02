// Xenithium · gate: conversations in host memory outlive their slots, and the copies there run beside the steps.
//
// A fake model over real page bookkeeping (model/kv_pages.hpp, model/kv_host_pages.hpp): a position's row holds its token, and a
// pick hashes the slot's state with every row read through the page table, so a page lost, mixed up or taken while a copy still
// reads it changes the reply. Its copies move a few pages per look and read the pages then, not when they were asked for. Every
// reply is compared with the one of a run without a cache. No GPU, no checkpoint, no network.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/kv_host_pages.hpp"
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
  std::fflush(stdout);
}

Tokens tokens_from(int seed, size_t n) {
  Tokens t(n);
  for (size_t i = 0; i < n; ++i) t[i] = static_cast<int32_t>((static_cast<size_t>(seed) * 7919 + i * 31 + i * i) % 900 + 1);
  return t;
}
Tokens operator+(Tokens a, const Tokens &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// ---- the page books ----

void test_books() {
  model::KvPages p(2, 8, 10, true);
  p.reserve(0, 4 * 64);
  const std::vector<int32_t> held{p.page(0, 0), p.page(0, 1), p.page(0, 2)};
  p.hold(held);
  p.release(0);
  expect(p.free_tokens() == 7 * 64 && p.high_water() == 3, "pages: held ones stay allocated after their slot let go of them");
  expect(p.reserve(1, 7 * 64) && !p.reserve(1, 8 * 64), "pages: another slot is given none of them");
  p.unhold(std::span(held).first(1));
  expect(p.reserve(1, 8 * 64) && p.page(1, 7) == held[0], "pages: one let go is free again");
  p.unhold(std::span(held).subspan(1));
  p.release(1);
  expect(p.free_tokens() == 10 * 64, "pages: the pool is whole at the end");

  model::KvHostPages h(2, 8);
  const auto got = h.grow(1, 5);
  const std::vector<int32_t> first(got.begin(), got.begin() + 3);
  h.keep(1, 3);
  h.hand_over(1, 6);
  expect(h.held_pages(1) == 0 && h.held_pages(6) == 3 && h.free_pages() == 5 && std::ranges::equal(h.pages_of(6), first), "host pages: a sequence goes on under a number past the slots");
  h.hand_over(6, 0);
  h.drop(6), h.drop(40);
  expect(h.held_pages(0) == 3 && h.held_pages(40) == 0, "host pages: and back onto a slot");
  h.drop(0);
  expect(h.free_pages() == 8, "host pages: the pool is whole at the end");
}

// ---- the model ----

class PagedModel final : public core::StepModel {
 public:
  static constexpr int kPage = model::KvPages::kPageTokens, kVocab = 1000, kSlotPages = 32, kBatchPages = 4;
  struct Shape {
    int slots = 2, pool_pages = 40, host_pages = 0, snaps = 64;
    bool strict = false;
  };
  explicit PagedModel(Shape s)
      : shape_(s), seqs_(static_cast<size_t>(s.slots)), snaps_(static_cast<size_t>(s.snaps)), pages_(s.slots, kSlotPages, s.pool_pages, true), rows_(static_cast<size_t>(s.pool_pages) * kPage, -1) {
    if (s.host_pages > 0) host_ = model::KvHostPages(s.slots, s.host_pages), host_rows_.assign(static_cast<size_t>(s.host_pages) * kPage, -1);
  }
  std::atomic<int> looks_per_batch{1};     // a batch is done at this many looks (kv_host_progress without waiting)
  std::atomic<bool> copies_fail{false};    // after their first batch
  std::atomic<int> copies{0}, lost{0}, misuse{0}, host_calls{0}, steps_beside_copies{0}, waits{0};
  std::atomic<int64_t> prefilled{0};
  std::function<void(int slot)> on_prefill;  // (the step thread's)
  std::function<void()> on_step;

  int slots() const override { return shape_.slots; }
  int64_t capacity() const override { return kSlotPages * kPage; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 8; }
  int prefill_chunk() const override { return 256; }
  void begin(int s) override { seq(s) = {}, kv_release(s); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    if (on_prefill) on_prefill(s);
    for (int i = 0; i < n; ++i) feed(s, t[i]);
    last_ = {s};
    prefilled += n;
  }
  int32_t prefill_pick() override { return pick(last_.at(0)); }
  void prefill_logits(std::vector<float> &) override {}
  void step(const std::vector<int> &slots, const int32_t *t) override {
    if (on_step) on_step();
    steps_beside_copies += !copying_.empty();
    for (size_t i = 0; i < slots.size(); ++i) feed(slots[i], t[i]);
    last_ = slots;
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[i] = pick(last_.at(static_cast<size_t>(i)));
  }
  void logits(int, std::vector<float> &) override {}

  int64_t kv_pool_tokens() const override { return pages_.pool_tokens(); }
  int64_t kv_free_tokens() const override { return pages_.free_tokens(); }
  bool kv_reserve(int s, int64_t n) override { return pages_.reserve(s, n); }
  void kv_release(int s) override {
    if (s < slots()) pages_.release(s);
    while (kv_host_copying(s)) kv_host_progress(true);
    std::erase(lost_, s);
    host_.drop(s);
  }
  void kv_trim(int s, int64_t n) override { pages_.trim(s, n); }
  int64_t kv_held_tokens(int s) const override { return static_cast<int64_t>(pages_.held_pages(s)) * kPage; }

  int snap_capacity() const override { return shape_.snaps; }
  int snap_align() const override { return kPage; }
  bool prefix_strict() const override { return shape_.strict; }
  int snap_save(int s) override {
    for (size_t i = 0; i < snaps_.size(); ++i)
      if (!snaps_[i].used) return snaps_[i] = {seq(s), true}, static_cast<int>(i);
    return -1;
  }
  void snap_restore(int s, int id) override { seq(s) = snaps_.at(static_cast<size_t>(id)).seq; }
  void snap_fork(int dst, int src, int id) override {
    misuse += kv_host_copying(src);
    const int64_t n = snaps_.at(static_cast<size_t>(id)).seq.pos;
    for (int64_t p = 0; p < n; ++p) row(dst, p) = host_.held_pages(src) > 0 ? host_row(src, p) : row(src, p);
    snap_restore(dst, id);
  }
  void snap_free(int id) override { snaps_.at(static_cast<size_t>(id)).used = false; }

  // a checkpoint: the state, then the rows
  std::string snap_disk_key() const override { return "paged"; }
  size_t snap_disk_bytes(int, int64_t pos) const override { return sizeof(Seq) + static_cast<size_t>(pos) * sizeof(int32_t); }
  bool snap_disk_export(int s, int id, int64_t pos, uint8_t *dst, size_t) override {
    misuse += kv_host_copying(s);
    std::memcpy(dst, &snaps_.at(static_cast<size_t>(id)).seq, sizeof(Seq));
    for (int64_t p = 0; p < pos; ++p) {
      const int32_t t = host_.held_pages(s) > 0 ? host_row(s, p) : row(s, p);
      std::memcpy(dst + sizeof(Seq) + static_cast<size_t>(p) * sizeof t, &t, sizeof t);
    }
    return true;
  }
  bool snap_disk_import(int s, int64_t pos, const uint8_t *src, size_t) override {
    std::memcpy(&seq(s), src, sizeof(Seq));
    for (int64_t p = 0; p < pos; ++p) std::memcpy(&row(s, p), src + sizeof(Seq) + static_cast<size_t>(p) * sizeof(int32_t), sizeof(int32_t));
    return true;
  }

  int64_t kv_host_tokens() const override { return static_cast<int64_t>(host_.pages()) * kPage; }
  int64_t kv_host_free_tokens() const override { return static_cast<int64_t>(host_.free_pages()) * kPage; }
  int64_t kv_host_held_tokens(int s) const override { return static_cast<int64_t>(host_.held_pages(s)) * kPage; }
  bool kv_move_out(int s, int64_t tokens) override {
    ++host_calls;
    const int n = model::KvPages::pages_for(tokens);
    if (host_.held_pages(s) > 0 || pages_.held_pages(s) < n) ++misuse;
    if (n > host_.free_pages()) return false;
    Copy c{.owner = s, .from = {}, .to = {}};
    for (int i = 0; i < n; ++i) c.from.push_back(pages_.page(s, i));
    const auto to = host_.grow(s, n);
    c.to.assign(to.begin(), to.end());
    pages_.hold(c.from);
    pages_.release(s);
    copying_.push_back(std::move(c));
    ++copies;
    return true;
  }
  void kv_move_in(int s, int64_t tokens) override {
    ++host_calls;
    misuse += kv_host_copying(s);
    for (int64_t p = 0; p < tokens; ++p) row(s, p) = host_row(s, p);
    host_.drop(s);
  }
  bool kv_host_hand_over(int from, int to, int64_t tokens) override {
    ++host_calls;
    if (!kv_host_copying(from)) host_.keep(from, model::KvPages::pages_for(tokens));
    host_.hand_over(from, to);
    for (Copy &c : copying_)
      if (c.owner == from) c.owner = to;
    return true;
  }
  int64_t kv_leaving_tokens() const override {
    size_t n = 0;
    for (const Copy &c : copying_) n += c.from.size() - c.read;
    return static_cast<int64_t>(n) * kPage;
  }
  bool kv_host_copying(int s) const override {
    return std::ranges::any_of(copying_, [&](const Copy &c) { return c.owner == s; });
  }
  bool kv_host_progress(bool wait) override {
    if (copying_.empty()) return false;
    waits += wait;
    if (!wait && ++looks_ < looks_per_batch) return false;
    looks_ = 0;
    Copy &c = copying_.front();
    if (copies_fail && c.read > 0) {
      pages_.unhold(std::span(c.from).subspan(c.read));
      host_.drop(c.owner);
      lost_.push_back(c.owner);
      ++lost;
      copying_.pop_front();
      return true;
    }
    const size_t upto = std::min(c.from.size(), c.read + kBatchPages);
    for (size_t i = c.read; i < upto; ++i) std::copy_n(rows_.begin() + c.from[i] * kPage, kPage, host_rows_.begin() + c.to[i] * kPage);
    pages_.unhold(std::span(c.from).subspan(c.read, upto - c.read));
    c.read = upto;
    if (upto == c.from.size()) copying_.pop_front();
    return true;
  }
  int kv_host_take_lost() override {
    if (lost_.empty()) return -1;
    const int s = lost_.back();
    lost_.pop_back();
    return s;
  }
  // (after the engine is gone) nothing is left behind
  bool empty() {
    for (int s = 0; s < slots(); ++s) kv_release(s);
    return pages_.free_tokens() == pages_.pool_tokens() && host_.free_pages() == host_.pages() && std::ranges::none_of(snaps_, &Snap::used);
  }

 private:
  struct Seq {
    uint64_t hash = 1;
    int64_t pos = 0;
  };
  struct Snap {
    Seq seq;
    bool used = false;
  };
  struct Copy {
    int owner = -1;
    std::vector<int32_t> from, to;
    size_t read = 0;
  };
  Seq &seq(int s) { return seqs_.at(static_cast<size_t>(s)); }
  int32_t &row(int s, int64_t p) {
    if (p / kPage >= pages_.held_pages(s)) throw std::logic_error("a row past the slot's pages");
    return rows_.at(static_cast<size_t>(pages_.page(s, static_cast<int>(p / kPage))) * kPage + static_cast<size_t>(p % kPage));
  }
  int32_t host_row(int s, int64_t p) const { return host_rows_.at(static_cast<size_t>(host_.pages_of(s)[static_cast<size_t>(p / kPage)]) * kPage + static_cast<size_t>(p % kPage)); }
  void feed(int s, int32_t t) {
    Seq &q = seq(s);
    row(s, q.pos++) = t;
    q.hash = (q.hash ^ static_cast<uint64_t>(t)) * 1099511628211ull;
  }
  int32_t pick(int s) {
    uint64_t h = seq(s).hash;
    for (int64_t p = 0; p < seq(s).pos; ++p) h = (h ^ static_cast<uint64_t>(row(s, p))) * 1099511628211ull;
    return static_cast<int32_t>((h >> 20) % (kVocab - 1)) + 1;
  }

  Shape shape_;
  std::vector<Seq> seqs_;
  std::vector<Snap> snaps_;
  model::KvPages pages_;
  model::KvHostPages host_;
  std::vector<int32_t> rows_, host_rows_;
  std::deque<Copy> copying_;
  std::vector<int> lost_, last_;
  int looks_ = 0;
};

// ---- the engine over it ----

struct Replies final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Tokens> tokens;
  size_t done = 0;
  void on_events(const core::Event *e, size_t n) override {
    const std::lock_guard lk(mu);
    for (size_t i = 0; i < n; ++i) {
      tokens[e[i].id].insert(tokens[e[i].id].end(), e[i].tokens, e[i].tokens + e[i].n);
      done += e[i].finish != core::Finish::none;
    }
    cv.notify_all();
  }
  template <class F>
  bool wait(F &&until) {
    std::unique_lock lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(60), until);
  }
};

struct Chats {
  explicit Chats(PagedModel &m, bool cache = true, const std::string &disk = {}) : engine(m, config(cache, disk)) { engine.start(&replies); }
  static core::BatchConfig config(bool cache, const std::string &disk) {
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefix_cache = cache;
    bc.prefix_min_tokens = 64;
    bc.prefix_mark_min = 0;
    bc.prefix_mark_last = bc.prefix_slot_reserve = true;
    bc.prefix_disk_dir = disk;
    return bc;
  }
  uint64_t submit(const Tokens &prompt, int max_tokens = 24) {
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = max_tokens;
    p.prefix_mark = static_cast<int32_t>(prompt.size()) - 8;
    engine.submit(++asked, prompt, p);
    return asked;
  }
  bool all_done() {
    return replies.wait([&] { return replies.done >= asked; });
  }
  bool started(uint64_t id) {
    return replies.wait([&] { return replies.tokens.contains(id) && !replies.tokens[id].empty(); });
  }
  Tokens ask(const Tokens &prompt, int max_tokens = 24) {
    const uint64_t id = submit(prompt, max_tokens);
    if (!all_done()) expect(false, "a request did not end");
    const std::lock_guard lk(replies.mu);
    return replies.tokens[id];
  }
  // the prompt tokens this turn did not read
  std::pair<Tokens, int64_t> ask_cached(const Tokens &prompt) {
    const uint64_t before = engine.stats().prefix_hits;
    const Tokens reply = ask(prompt);
    return {reply, static_cast<int64_t>(engine.stats().prefix_hits - before)};
  }
  Replies replies;
  core::BatchEngine engine;
  uint64_t asked = 0;
};

// The reply of a request alone, without a cache.
Tokens cold(const Tokens &prompt, int max_tokens = 24) {
  PagedModel m({.slots = 1, .pool_pages = PagedModel::kSlotPages});
  return Chats(m, false).ask(prompt, max_tokens);
}
int64_t aligned(size_t n) { return static_cast<int64_t>(n) / 64 * 64; }

struct Talk {
  Tokens said;  // the prompt and its reply so far
  Talk(Chats &c, int seed, size_t n) : said(tokens_from(seed, n)) { said = said + c.ask(said); }
  // the next turn: whether its reply is the cold one, and the tokens it did not read
  std::pair<bool, int64_t> next(Chats &c, int seed) {
    const Tokens prompt = said + tokens_from(seed, 90);
    const auto [reply, cached] = c.ask_cached(prompt);
    said = prompt + reply;
    return {reply == cold(prompt), cached};
  }
};

void test_outlives_its_slot() {
  for (const bool strict : {false, true}) {
    const std::string tag = strict ? "outlives its slot (drafter's rule): " : "outlives its slot: ";
    PagedModel m({.slots = 2, .pool_pages = 40, .host_pages = 200, .strict = strict});
    {
      Chats c(m);
      std::vector<Talk> talks;
      for (int i = 0; i < 5; ++i) talks.emplace_back(c, 10 + i, 700 + 40 * static_cast<size_t>(i));
      const core::Stats st = c.engine.stats();
      expect(st.kv_host_detached == 3 && st.kv_host_drops == 0, tag + "five conversations over two slots, " + std::to_string(st.kv_host_detached) + " of them without one");
      bool same = true, continued = true;
      for (int turn = 0; turn < 2; ++turn)
        for (int i = 0; i < 5; ++i) {
          const size_t before = talks[static_cast<size_t>(i)].said.size() - 24;  // the last prompt
          const auto [ok, cached] = talks[static_cast<size_t>(i)].next(c, 50 + 10 * turn + i);
          same &= ok, continued &= cached >= aligned(before) - 64;
        }
      expect(same, tag + "every reply is the cold run's");
      expect(continued, tag + "every next turn reads what is new only");
      expect(c.engine.stats().kv_host_moves_in >= 10, tag + "they came back from host memory");
    }
    expect(m.misuse == 0 && m.empty(), tag + "nothing is left behind");
  }
}

void test_shared_head_and_overwrite() {
  {  // another chat with the same head forks from a conversation without a slot, which stays there
    PagedModel m({.slots = 2, .pool_pages = 64, .host_pages = 200});
    Chats c(m);
    Talk a(c, 1, 1000);
    Talk b(c, 2, 500), d(c, 3, 500);
    const Tokens branch = Tokens(a.said.begin(), a.said.begin() + 300) + tokens_from(9, 200);
    const auto [reply, cached] = c.ask_cached(branch);
    const auto [ok, back] = a.next(c, 20);
    expect(reply == cold(branch) && cached == 256 && ok && back >= 896, "shared head: a fork of " + std::to_string(cached) + " tokens from it, then its own turn continues " + std::to_string(back));
  }
  {  // one slot: a prompt that continues a little of the parked conversation would write over the rest of it
    PagedModel m({.slots = 1, .pool_pages = 32, .host_pages = 200});
    Chats c(m);
    Talk a(c, 1, 1000);
    const Tokens branch = Tokens(a.said.begin(), a.said.begin() + 300) + tokens_from(9, 200);
    const auto [reply, cached] = c.ask_cached(branch);
    const auto [ok, back] = a.next(c, 20);
    expect(reply == cold(branch) && cached == 256 && ok && back >= 896, "one slot: a fork of " + std::to_string(cached) + " tokens, and the conversation it came from continues " + std::to_string(back));
    expect(m.misuse == 0, "one slot: no model misuse");
  }
}

void test_eviction_order() {
  {  // the host pool is full: the least recently used conversation goes
    PagedModel m({.slots = 1, .pool_pages = 32, .host_pages = 30});  // two of 10 to 12 pages, and no third
    Chats c(m);
    Talk a(c, 1, 640), b(c, 2, 640);
    expect(a.next(c, 20).second > 0, "eviction order: with room the first conversation is there");
    Talk d(c, 3, 640), e(c, 4, 640);  // a, then d leave; b is the oldest
    const auto [ok_a, cached_a] = a.next(c, 21);
    const auto [ok_b, cached_b] = b.next(c, 22);
    expect(ok_a && ok_b && cached_a >= 640 && cached_b == 0 && c.engine.stats().kv_host_drops > 0,
           "eviction order: full, the least recently used goes (" + std::to_string(cached_b) + " tokens) and the one used since stays (" + std::to_string(cached_a) + ")");
  }
  {  // the snapshot store is full: every conversation is thinned to its newest state, then the oldest goes as a whole
    PagedModel m({.slots = 1, .pool_pages = 32, .host_pages = 400, .snaps = 8});
    Chats c(m);
    std::vector<Talk> talks;
    for (int i = 0; i < 12; ++i) talks.emplace_back(c, 30 + i, 640);
    const core::Stats st = c.engine.stats();
    const auto [ok_new, newest] = talks[10].next(c, 41);
    const auto [ok_old, oldest] = talks[0].next(c, 40);
    expect(ok_old && ok_new && oldest == 0 && newest >= 576 && st.kv_host_detached >= 3 && st.kv_host_detached < 8 && st.prefix_snapshots <= 8 && st.kv_host_drops > 0,
           "eviction order: a store of eight snapshots keeps " + std::to_string(st.kv_host_detached) + " conversations without a slot, the newest ones (" + std::to_string(newest) + " and " + std::to_string(oldest) + " tokens)");
    expect(c.engine.stats().kv_host_used_tokens <= 8 * 13 * 64, "eviction order: a conversation without a state holds no host pages");
  }
}

void test_beside_steps() {
  PagedModel m({.slots = 3, .pool_pages = 40, .host_pages = 200});
  Chats c(m);
  Talk a(c, 1, 900), b(c, 2, 700);
  m.looks_per_batch = 3;
  const uint64_t stream = c.submit(tokens_from(3, 100), 400);
  expect(c.started(stream), "beside the steps: a reply is running");
  const int waits = m.waits;
  const Tokens prompt = tokens_from(4, 900);
  const uint64_t id = c.submit(prompt);  // its pages are a's and b's
  const bool came = c.started(id);
  const int beside = m.steps_beside_copies, waited = m.waits - waits;
  expect(came && beside >= 6 && waited == 0, "beside the steps: the reply goes on for " + std::to_string(beside) + " steps while a request waits for pages (" + std::to_string(waited) + " waits)");
  expect(c.all_done() && c.replies.tokens[stream] == cold(tokens_from(3, 100), 400) && c.replies.tokens[id] == cold(prompt), "beside the steps: both replies are the cold ones");
  expect(a.next(c, 20).first && b.next(c, 21).first && m.misuse == 0, "beside the steps: and so are the next turns");
}

// Conversations leave one after the other while one wants back, and while a new one wants their pages.
void test_bounded_wait() {
  for (const bool back : {true, false}) {
    const std::string tag = back ? "bounded wait, a conversation returns: " : "bounded wait, a new prompt: ";
    PagedModel m({.slots = 2, .pool_pages = 34, .host_pages = 400});
    Chats c(m);
    const uint64_t stream = c.submit(tokens_from(3, 64), 900);  // grows over the whole run: one slot is left to the others
    expect(c.started(stream), tag + "a reply is running");
    m.looks_per_batch = 2;
    std::vector<Tokens> said;
    for (int i = 0; i < 4; ++i) {
      const Tokens p = tokens_from(60 + i, 600);
      const uint64_t id = c.submit(p);
      expect(c.replies.wait([&] { return c.replies.tokens[id].size() == 24; }), tag + "conversation " + std::to_string(i) + " ends");
      said.push_back(p + c.replies.tokens[id]);
    }
    const Tokens prompt = back ? said[2] + tokens_from(80, 90) : tokens_from(81, 700);
    std::atomic<int> copies_then{-1};
    const size_t want = prompt.size();
    const int64_t read_before = m.prefilled;
    const int copies_before = m.copies;
    m.on_prefill = [&](int) {  // the next prompt call is its own: nothing else was asked before it
      if (copies_then < 0) copies_then = m.copies - copies_before;
    };
    const uint64_t id = c.submit(prompt);
    for (int i = 0; i < 5; ++i) c.submit(tokens_from(90 + i, 600));
    expect(c.started(id), tag + "it gets in");
    expect(copies_then >= 0 && copies_then <= 2, tag + "after " + std::to_string(copies_then) + " copies that began since it asked");
    expect(c.all_done() && c.replies.tokens[id] == cold(prompt) && c.replies.tokens[stream] == cold(tokens_from(3, 64), 900), tag + "the replies are the cold ones");
    expect(m.prefilled - read_before < static_cast<int64_t>(want + 5 * 600 + 64) && m.misuse == 0, tag + "nothing is read twice");
  }
}

void test_cancel_and_failure() {
  {  // requests cancelled while the copies they wait for, or their own, run
    PagedModel m({.slots = 3, .pool_pages = 34, .host_pages = 400});
    {
      Chats c(m);
      m.looks_per_batch = 20;
      Talk a(c, 1, 800);
      std::vector<uint64_t> ids;
      for (int i = 0; i < 5; ++i) ids.push_back(c.submit(tokens_from(20 + i, 500), 900));  // three grow past the pool: pauses
      ids.push_back(c.submit(a.said + tokens_from(30, 90)));
      expect(c.replies.wait([&] { return c.engine.stats().preemptions_paused > 0; }), "cancel: a request is paused");
      for (const uint64_t id : ids) c.engine.cancel(id);
      expect(c.all_done(), "cancel: every request ends");
      m.looks_per_batch = 1;
      const Tokens p = tokens_from(40, 900);
      expect(c.ask(p) == cold(p) && a.next(c, 41).first, "cancel: the next ones get the cold replies");
    }
    expect(m.misuse == 0 && m.empty(), "cancel: nothing is left behind");
  }
  {  // copies that fail half way: what they carried is read again, a paused request too
    const auto burst = [](PagedModel &m, bool cache) {
      Chats c(m, cache);
      std::vector<Tokens> out;
      for (int round = 0; round < 2; ++round) {
        for (int i = 0; i < 6; ++i) c.submit(tokens_from(30 + i, 500 + static_cast<size_t>(round) * 120), 300);
        expect(c.all_done(), "a burst past the pool ends");
      }
      return std::pair(c.replies.tokens, c.engine.stats());
    };
    PagedModel alone({.slots = 1, .pool_pages = 32});
    const auto want = burst(alone, false).first;
    for (const bool fail : {false, true}) {
      PagedModel m({.slots = 4, .pool_pages = 40, .host_pages = 400});
      m.copies_fail = fail;
      m.looks_per_batch = 2;
      const auto [got, st] = burst(m, true);
      expect(got == want && st.preemptions_paused > 0 && m.misuse == 0 && (m.lost > 0) == fail && m.empty(),
             std::string(fail ? "failed copies: " : "burst: ") + std::to_string(st.preemptions_paused) + " requests paused, " + std::to_string(m.lost) + " copies lost, every reply is the cold one");
      if (fail) expect(st.kv_host_drops >= static_cast<uint64_t>(m.lost), "failed copies: they are counted as dropped");
    }
  }
}

// A request that ends in the loop whose step needs its pages: they are copied, not given up. A reply of 1,152 prompt tokens
// needs its next page, in a pool the two fill, at its 64th step; the other request comes 1 to 16 steps before and ends in one of them.
void test_finished_gives_pages() {
  constexpr int kRuns = 16;
  int kept = 0, same = 0;
  for (int extra = 0; extra < kRuns; ++extra) {
    PagedModel m({.slots = 2, .pool_pages = 32, .host_pages = 200});
    Chats c(m);
    const Tokens first = tokens_from(1, 1152), second = tokens_from(2, 800);
    m.on_step = [&, steps = 0]() mutable {
      if (++steps == 48 + extra) c.submit(second, 1);
    };
    c.submit(first, 100);
    expect(c.replies.wait([&] { return c.replies.done >= 2; }), "finished: both requests end");
    const Tokens next = second + c.replies.tokens[c.replies.tokens[1].size() == 1 ? 1 : 2] + tokens_from(5, 90);
    const auto [got, cached] = c.ask_cached(next);
    kept += cached >= 700, same += got == cold(next);
  }
  expect(kept == kRuns && same == kRuns, "finished: its next turn continues in " + std::to_string(kept) + " of " + std::to_string(kRuns) + " runs, the cold reply in " + std::to_string(same));
}

// A checkpoint that waits for an idle moment follows its conversation out of its slot.
void test_disk_follows() {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("xen-test-kv-host-" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  const Tokens a = tokens_from(1, 640), b = tokens_from(2, 640);
  PagedModel m({.slots = 1, .pool_pages = 32, .host_pages = 200}), after({.slots = 1, .pool_pages = 32, .host_pages = 200});
  {
    Chats c(m, true, dir.string());
    c.submit(a), c.submit(b);  // no idle moment before b has a's slot
    expect(c.all_done(), "disk: both requests end");
  }
  Chats c(after, true, dir.string());
  const Tokens next = a + cold(a) + tokens_from(7, 90);
  const auto [reply, cached] = c.ask_cached(next);
  expect(c.engine.stats().prefix_disk_restores == 1 && cached >= 576 && reply == cold(next) && m.misuse == 0,
         "disk: after a restart the conversation that had lost its slot continues " + std::to_string(cached) + " tokens");
  c.engine.stop();
  std::filesystem::remove_all(dir);
}

void test_off() {
  PagedModel m({.slots = 2, .pool_pages = 40});
  Chats c(m);
  std::vector<Talk> talks;
  for (int i = 0; i < 4; ++i) talks.emplace_back(c, 10 + i, 700);
  const auto [ok, cached] = talks[0].next(c, 50);
  const core::Stats st = c.engine.stats();
  expect(ok && cached == 0 && m.host_calls == 0 && m.copies == 0 && st.kv_host_detached == 0 && st.kv_host_tokens == 0, "off: a conversation ends with its slot, the model is asked for no move");
}

}  // namespace

int main() {
  test_books();
  test_outlives_its_slot();
  test_shared_head_and_overwrite();
  test_eviction_order();
  test_beside_steps();
  test_bounded_wait();
  test_cancel_and_failure();
  test_finished_gives_pages();
  test_disk_follows();
  test_off();
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
