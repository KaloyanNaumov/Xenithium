// Xenithium · KV offload without a card: the page holds, the image's layout, the store's rules, and the batch engine over a fake paged model whose every pick depends on every KV row it should have.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/kv_offload.hpp"
#include "xenithium/model/kv_image.hpp"
#include "xenithium/model/kv_pages.hpp"

namespace {
namespace core = xenithium::core;
namespace model = xenithium::model;
using model::kKvBlockBytes;
using Tokens = std::vector<int32_t>;

int g_checks = 0, g_failures = 0;
void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
}

// Host memory as a model pins it: two regions, so blocks are not all neighbours.
struct Memory {
  explicit Memory(size_t blocks) : bytes(blocks * kKvBlockBytes) {
    const size_t first = blocks / 2 * kKvBlockBytes;
    regions = {std::span(bytes).first(first), std::span(bytes).subspan(first)};
  }
  std::vector<uint8_t> bytes;
  std::vector<std::span<uint8_t>> regions;
};

Tokens tokens_from(int seed, size_t n) {
  Tokens t(n);
  for (size_t i = 0; i < n; ++i) t[i] = static_cast<int32_t>((static_cast<size_t>(seed) * 7919 + i * 31 + i * i) % 900 + 1);
  return t;
}

// ---- pages and layout ----

void test_page_holds() {
  model::KvPages p(2, 8, 10, true);
  p.reserve(0, 4 * 64);
  const auto held = p.hold(0, 3);
  p.release(0);
  expect(p.free_tokens() == 7 * 64, "held pages stay allocated after the slot let go of them");
  p.reserve(1, 7 * 64);
  bool apart = true;
  for (int i = 0; i < 7; ++i) apart &= std::ranges::find(held, p.page(1, i)) == held.end();
  expect(apart && !p.reserve(1, 8 * 64), "another slot is given none of them");
  p.unhold(std::span(held).first(1));
  expect(p.reserve(1, 8 * 64) && p.page(1, 7) == held[0], "a page handed back is free again");
  p.unhold(std::span(held).subspan(1));
  p.release(1);
  expect(p.free_tokens() == 10 * 64, "the pool is whole at the end");
}

void test_layout() {
  // two cards whose page sizes put page and block borders at different places
  constexpr int kPool = 64, kPages = 40, kStates = 2;
  constexpr size_t kState = 192;
  const std::vector<std::vector<size_t>> sizes{{70016, 128, 30016}, {50048, 64}};
  std::vector<std::vector<std::vector<uint8_t>>> dev;
  std::vector<std::vector<model::PagedBuffer>> bufs;
  for (const auto &card : sizes) {
    auto &d = dev.emplace_back();
    auto &b = bufs.emplace_back();
    for (const size_t n : card) {
      d.emplace_back(n * kPool);
      for (size_t i = 0; i < d.back().size(); ++i) d.back()[i] = static_cast<uint8_t>((i * 131 + n + (i >> 9)) & 0xff);
      b.push_back({d.back().data(), n});
    }
  }
  const auto before = dev;
  const model::KvImageLayout layout(bufs, kState);
  std::vector<int32_t> from, to;
  for (int i = 0; i < kPages; ++i) from.push_back(i < 20 ? 5 + i : 63 - i), to.push_back((i * 7 + 3) % kPool);
  model::KvImage im{.tokens = kPages * 64, .states = {64, kPages * 64}, .bytes = layout.bytes(kPages, kStates), .blocks = {}};
  Memory mem((im.bytes + kKvBlockBytes - 1) / kKvBlockBytes + 1);
  for (size_t i = (im.bytes + kKvBlockBytes - 1) / kKvBlockBytes; i-- > 0;) im.blocks.push_back(mem.bytes.data() + i * kKvBlockBytes);  // (backwards)
  size_t copies = 0;
  for (int c = 0; c < layout.cards(); ++c)
    for (const auto [lo, hi] : {std::pair{0, 13}, {13, kPages}})
      for (const auto &k : layout.copies(im, kPages, c, from, lo, hi)) std::memcpy(k.host, k.dev, k.bytes), ++copies;
  expect(copies < 5 * kPages, "neighbouring pages travel together (" + std::to_string(copies) + " copies for " + std::to_string(5 * kPages) + " page pieces)");
  constexpr int kBack = 29;  // a state in the middle needs the pages below it only
  for (int c = 0; c < layout.cards(); ++c)
    for (const auto &k : layout.copies(im, kPages, c, to, 0, kBack)) std::memcpy(k.dev, k.host, k.bytes);
  bool same = true;
  for (size_t c = 0; c < sizes.size(); ++c)
    for (size_t b = 0; b < sizes[c].size(); ++b)
      for (int i = 0; i < kBack; ++i) {
        const size_t n = sizes[c][b];
        same &= std::memcmp(dev[c][b].data() + static_cast<size_t>(to[static_cast<size_t>(i)]) * n, before[c][b].data() + static_cast<size_t>(from[static_cast<size_t>(i)]) * n, n) == 0;
      }
  expect(same, "every page of every buffer comes back bit for bit, into other physical pages");
}

// ---- the store ----

// A copy that fills its image with one value; it waits for `go` when given one.
class FillExport final : public model::KvExport {
 public:
  FillExport(const model::KvImage &to, uint8_t v, std::atomic<bool> *go = nullptr, bool fail = false) : to_(to), v_(v), go_(go), fail_(fail) {}
  void run(const std::function<void()> &on_progress) override {
    while (go_ && !*go_) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (fail_) throw std::runtime_error("a copy that fails (the test's)");
    model::KvImageLayout::walk(to_, 0, to_.bytes, [&](uint8_t *p, size_t, size_t n) { std::memset(p, v_, n); });
    read_ = true;
    on_progress();
  }
  void reclaim() override {
    if (read_) held_ = 0;
  }
  int64_t held_tokens() const override { return held_; }

 private:
  const model::KvImage &to_;
  uint8_t v_;
  std::atomic<bool> *go_;
  bool fail_;
  std::atomic<bool> read_{false};
  int64_t held_ = 64;
};

core::KvOffload::Sequence sequence(const Tokens &t, size_t blocks) {
  const auto n = static_cast<int64_t>(t.size()) - 1;
  return {.tokens = t, .tier = 0, .image = {.tokens = n, .states = {n}, .bytes = blocks * kKvBlockBytes - 100, .blocks = {}}};
}
uint64_t start_copy(core::KvOffload &k, const Tokens &t, size_t blocks, uint8_t fill, std::atomic<bool> *go = nullptr, bool fail = false) {
  const uint64_t id = k.admit(sequence(t, blocks));
  if (id) k.save(id, std::make_unique<FillExport>(k.image(id), fill, go, fail));
  return id;
}
uint64_t keep(core::KvOffload &k, const Tokens &t, size_t blocks, uint8_t fill = 1) {  // admitted and copied
  const uint64_t id = start_copy(k, t, blocks, fill);
  while (id && k.copying(id)) k.wait_change(), k.reclaim();
  return id;
}

void test_store() {
  Memory mem(4);
  core::KvOffload k(mem.regions, true);
  const auto any = [](int64_t) { return true; };
  const auto has = [&](const Tokens &t) { return k.find(t, 0, any).id != 0; };
  const Tokens a = tokens_from(1, 65), b = tokens_from(2, 65), c = tokens_from(3, 65);
  const uint64_t ia = keep(k, a, 2, 7);
  expect(ia && keep(k, b, 2) && k.stats().saves == 2 && k.stats().ram_used_bytes == 4 * kKvBlockBytes, "store: two sequences fill it");
  Tokens next = a;
  next.push_back(5);
  expect(k.find(next, 1, any).id == 0 && k.find(next, 0, [](int64_t) { return false; }).id == 0, "store: not in another YaRN tier, nor at a position the engine refuses");
  const auto hit = k.find(next, 0, any);
  expect(hit.id == ia && hit.pos == 64 && hit.state == 0 && k.image(ia).blocks.at(1)[9] == 7, "store: the next turn finds its sequence");
  next[64] += 1;
  expect(!has(next), "store: with a drafter the token after the state must be the same too");
  expect(has(a) && keep(k, c, 2) && !has(b) && has(a) && has(c), "store: full, the least recently used sequence goes");
  expect(keep(k, tokens_from(4, 65), 5) == 0 && k.stats().saves_dropped == 1 && has(a) && has(c), "store: what cannot fit is dropped and pushes nothing out");
  expect(keep(k, a, 2) == 0 && k.stats().saves_dropped == 1, "store: what it holds already is not copied again");
  expect(has(a) && keep(k, tokens_from(5, 65), 4) == 0 && has(a), "store: the sequence just found makes no room");
}

void test_store_copies() {
  Memory mem(4);
  core::KvOffload k(mem.regions, false);
  const auto any = [](int64_t) { return true; };
  const Tokens a = tokens_from(1, 65);
  Tokens longer = a;
  for (int i = 0; i < 64; ++i) longer.push_back(i + 1);
  const uint64_t ia = keep(k, a, 1);
  std::atomic<bool> go{false};
  const uint64_t il = start_copy(k, longer, 1, 9, &go);
  expect(ia && k.copying(il) && k.held_tokens() == 64 && k.find(longer, 0, any).id == il && k.find(a, 0, any).id == ia, "store: a sequence under copy holds its pages and is found; its shorter self is still there");
  (void)k.find(tokens_from(9, 65), 0, any);
  go = true;
  expect(k.wait_pages() && k.held_tokens() == 0 && !k.wait_pages(), "store: its pages come back");
  while (k.copying(il)) k.wait_change(), k.reclaim();
  expect(k.stats().ram_used_bytes == kKvBlockBytes && k.find(longer, 0, any).id == il && k.find(a, 0, any).id == 0, "store: once whole it replaces its shorter self");
  const Tokens bad = tokens_from(6, 65);
  go = false;
  const uint64_t ib = start_copy(k, bad, 1, 9, &go, true);
  const bool waited_for = k.find(bad, 0, any).id == ib && k.copying(ib);
  go = true;
  while (k.stats().saves_dropped == 0) k.wait_change(), k.reclaim();
  expect(ib && waited_for && k.find(bad, 0, any).id == 0 && k.held_tokens() == 0 && k.stats().ram_used_bytes == kKvBlockBytes, "store: a copy that failed leaves nothing behind, also when a request waits for it");
}

// ---- the engine ----

// A recurrent model over paged KV: a position's row holds its token, and a pick hashes the slot's recurrent state with
// every row read through the page table, so a page lost, mixed up or overwritten under a copy changes the reply.
class PagedModel final : public core::StepModel {
 public:
  static constexpr int kPage = model::KvPages::kPageTokens, kVocab = 1000;
  PagedModel(int slots, int pool_pages, Memory *mem, bool strict)
      : seqs_(static_cast<size_t>(slots)), pages_(slots, kSlotPages, pool_pages, true), rows_(static_cast<size_t>(pool_pages) * kPage, -1), mem_(mem), strict_(strict) {
    layout_ = model::KvImageLayout({{{reinterpret_cast<uint8_t *>(rows_.data()), kPage * sizeof(int32_t)}}}, sizeof(uint64_t) * 2);
  }
  std::atomic<int> copy_ms{0};
  std::atomic<bool> copies_fail{false};  // half way through
  int exports = 0, imports = 0;
  int64_t prefilled = 0;

  int slots() const override { return static_cast<int>(seqs_.size()); }
  int64_t capacity() const override { return kSlotPages * kPage; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 8; }
  int prefill_chunk() const override { return 256; }
  void begin(int s) override { seq(s) = {}, pages_.release(s); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    for (int i = 0; i < n; ++i) feed(s, t[i]);
    last_ = {s};
    prefilled += n;
  }
  int32_t prefill_pick() override { return pick(last_.at(0)); }
  void prefill_logits(std::vector<float> &) override {}
  void step(const std::vector<int> &slots, const int32_t *t) override {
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
  void kv_release(int s) override { pages_.release(s); }
  void kv_trim(int s, int64_t n) override { pages_.trim(s, n); }
  int64_t kv_held_tokens(int s) const override { return static_cast<int64_t>(pages_.held_pages(s)) * kPage; }

  int snap_capacity() const override { return 16; }
  int snap_align() const override { return kPage; }
  bool prefix_strict() const override { return strict_; }
  int snap_save(int s) override {
    for (size_t i = 0; i < snaps_.size(); ++i)
      if (!snaps_[i].used) return snaps_[i] = {seq(s), true}, static_cast<int>(i);
    return -1;
  }
  void snap_restore(int s, int id) override { seq(s) = snaps_.at(static_cast<size_t>(id)).seq; }
  void snap_fork(int dst, int src, int id) override {
    for (int64_t p = 0; p < snaps_.at(static_cast<size_t>(id)).seq.pos; ++p) row(dst, p) = row(src, p);
    snap_restore(dst, id);
  }
  void snap_free(int id) override { snaps_.at(static_cast<size_t>(id)).used = false; }

  std::span<const std::span<uint8_t>> kv_offload_memory() const override {
    return mem_ ? std::span<const std::span<uint8_t>>(mem_->regions) : std::span<const std::span<uint8_t>>();
  }
  uint64_t kv_image_bytes(int64_t tokens, int states) const override { return layout_.bytes(model::KvPages::pages_for(tokens), states); }
  std::unique_ptr<model::KvExport> kv_export(int s, std::span<const int> snaps, const model::KvImage &to) override {
    ++exports;
    return std::make_unique<Export>(*this, s, snaps, to);
  }
  void kv_import(int s, const model::KvImage &from, int state) override {
    ++imports;
    const int n = model::KvPages::pages_for(from.states.at(static_cast<size_t>(state)));
    std::vector<int32_t> phys;
    for (int i = 0; i < n; ++i) phys.push_back(pages_.page(s, i));
    for (const auto &c : layout_.copies(from, model::KvPages::pages_for(from.tokens), 0, phys, 0, n)) std::memcpy(c.dev, c.host, c.bytes);
    std::memcpy(&seq(s), from.blocks.at(0) + static_cast<size_t>(state) * sizeof(Seq), sizeof(Seq));
  }

 private:
  static constexpr int kSlotPages = 32;
  struct Seq {
    uint64_t hash = 1;
    int64_t pos = 0;
  };
  struct Snap {
    Seq seq;
    bool used = false;
  };
  class Export final : public model::KvExport {
   public:
    Export(PagedModel &m, int s, std::span<const int> snaps, const model::KvImage &to) : m_(m), to_(to), pages_(m.pages_.hold(s, model::KvPages::pages_for(to.tokens))) {
      for (const int id : snaps) seqs_.push_back(m.snaps_.at(static_cast<size_t>(id)).seq);
    }
    ~Export() override { m_.pages_.unhold(pages_); }
    void run(const std::function<void()> &on_progress) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(m_.copy_ms.load()));  // what follows reads pages the slot gave up long ago
      std::memcpy(to_.blocks.at(0), seqs_.data(), seqs_.size() * sizeof(Seq));
      const int n = static_cast<int>(pages_.size()), upto = m_.copies_fail ? n / 2 : n;
      for (const auto &c : m_.layout_.copies(to_, n, 0, pages_, 0, upto)) std::memcpy(c.host, c.dev, c.bytes);
      if (upto < n) throw std::runtime_error("a copy that fails half way (the test's)");
      done_ = true;
      on_progress();
    }
    void reclaim() override {
      if (done_) m_.pages_.unhold(pages_), pages_.clear();
    }
    int64_t held_tokens() const override { return static_cast<int64_t>(pages_.size()) * kPage; }

   private:
    PagedModel &m_;
    const model::KvImage &to_;
    std::vector<int32_t> pages_;
    std::vector<Seq> seqs_;
    std::atomic<bool> done_{false};
  };

  Seq &seq(int s) { return seqs_.at(static_cast<size_t>(s)); }
  int32_t &row(int s, int64_t p) {
    if (p / kPage >= pages_.held_pages(s)) throw std::logic_error("a row past the slot's pages");
    return rows_.at(static_cast<size_t>(pages_.page(s, static_cast<int>(p / kPage))) * kPage + static_cast<size_t>(p % kPage));
  }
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

  std::vector<Seq> seqs_;
  std::vector<Snap> snaps_ = std::vector<Snap>(16);
  model::KvPages pages_;
  std::vector<int32_t> rows_;
  model::KvImageLayout layout_;
  Memory *mem_;
  bool strict_;
  std::vector<int> last_;
};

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
  bool wait(size_t n) {
    std::unique_lock lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(60), [&] { return done >= n; });
  }
};

struct Chat {
  explicit Chat(PagedModel &m) : engine(m, config()) { engine.start(&replies); }
  static core::BatchConfig config() {
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 64;
    bc.prefix_mark_last = bc.prefix_slot_reserve = true;
    return bc;
  }
  void submit(uint64_t id, const Tokens &prompt, int max_tokens = 24) {
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = max_tokens;
    p.prefix_mark = static_cast<int32_t>(prompt.size()) - 8;
    engine.submit(id, prompt, p);
    ++asked;
  }
  Tokens ask(uint64_t id, const Tokens &prompt) {
    submit(id, prompt);
    expect(replies.wait(asked), "engine: request " + std::to_string(id) + " ends");
    const std::lock_guard lk(replies.mu);
    return replies.tokens[id];
  }
  core::KvOffloadStats stats() const { return engine.stats().kv_offload.value_or(core::KvOffloadStats{}); }
  Replies replies;
  core::BatchEngine engine;
  size_t asked = 0;
};

// The prompt of a conversation's next turn: what was said, then a new message.
Tokens next_turn(Tokens prompt, const Tokens &reply, int seed) {
  prompt.insert(prompt.end(), reply.begin(), reply.end());
  const Tokens more = tokens_from(seed, 90);
  prompt.insert(prompt.end(), more.begin(), more.end());
  return prompt;
}

// Four conversations of two turns on a pool that holds about two of them.
std::map<uint64_t, Tokens> conversations(Chat &c) {
  std::map<uint64_t, Tokens> out;
  std::vector<Tokens> prompts;
  for (int i = 0; i < 4; ++i) {
    prompts.push_back(tokens_from(10 + i, 700 + 40 * static_cast<size_t>(i)));
    out[static_cast<uint64_t>(i + 1)] = c.ask(static_cast<uint64_t>(i + 1), prompts.back());
  }
  for (int i = 0; i < 4; ++i) {
    const auto id = static_cast<uint64_t>(i + 11);
    out[id] = c.ask(id, next_turn(prompts[static_cast<size_t>(i)], out[static_cast<uint64_t>(i + 1)], 50 + i));
  }
  return out;
}

void test_engine() {
  constexpr int kPool = 34;  // pages
  for (const bool strict : {false, true}) {
    const std::string tag = strict ? "engine (drafter's rule): " : "engine: ";
    PagedModel off(4, kPool, nullptr, strict);
    std::map<uint64_t, Tokens> cold;
    {
      Chat c(off);
      cold = conversations(c);
      expect(!c.engine.stats().kv_offload && off.exports == 0, tag + "off, the model is asked nothing and no stats are reported");
    }
    Memory mem(8);
    PagedModel on(4, kPool, &mem, strict);
    on.copy_ms = 5;
    Chat c(on);
    const auto got = conversations(c);
    const auto st = c.stats();
    expect(got == cold, tag + "every reply is the one without offload");
    expect(st.restores >= 3 && on.prefilled < off.prefilled, tag + "later turns continue from host RAM (" + std::to_string(st.restores) + " of 4; " +
               std::to_string(on.prefilled) + " tokens prefilled, " + std::to_string(off.prefilled) + " without)");
  }
  {  // a copy fails while the next turn waits for it
    const auto turns = [](PagedModel &m) {
      Chat c(m);
      const Tokens first = tokens_from(40, 700), reply = c.ask(1, first);
      (void)c.ask(2, tokens_from(41, 700));
      c.submit(3, tokens_from(42, 700));  // takes the first one's slot
      c.submit(4, next_turn(first, reply, 60));
      expect(c.replies.wait(4), "engine: a request whose copy fails ends");
      return std::pair(c.replies.tokens, c.stats());
    };
    Memory mem(8);
    PagedModel off(2, 64, nullptr, false), on(2, 64, &mem, false);
    on.copy_ms = 200;
    on.copies_fail = true;
    const auto cold = turns(off).first;
    const auto [got, st] = turns(on);
    expect(got == cold && st.saves_dropped > 0 && st.restores == 0 && on.imports == 0, "engine: a request that waited for a copy that failed reads its prompt, and its reply is the cold one");
  }
  {  // several at once, more than the pool holds: preemptions and evictions under copies
    const auto burst = [](PagedModel &m) {
      Chat c(m);
      for (int round = 0; round < 2; ++round)
        for (int i = 0; i < 6; ++i) c.submit(static_cast<uint64_t>(round * 10 + i + 1), tokens_from(30 + i, 500 + static_cast<size_t>(round) * 120), 300);
      expect(c.replies.wait(12), "engine: a burst past the pool ends");
      return std::pair(c.replies.tokens, c.engine.stats());
    };
    Memory mem(16);
    PagedModel off(4, kPool + 6, nullptr, false), on(4, kPool + 6, &mem, false);
    on.copy_ms = 3;
    const auto [cold, s0] = burst(off);
    const auto [got, s1] = burst(on);
    expect(got == cold && s1.preemptions > 0 && s1.kv_offload && s1.kv_offload->saves > 0,
           "engine: with preemptions (" + std::to_string(s1.preemptions) + ") and " + std::to_string(s1.kv_offload ? s1.kv_offload->saves : 0) + " saves the replies are the same");
    expect(s1.kv_used_tokens <= s1.kv_pool_tokens, "engine: the pool's books stay whole");
  }
}

}  // namespace

int main() {
  test_page_holds();
  test_layout();
  test_store();
  test_store_copies();
  test_engine();
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
