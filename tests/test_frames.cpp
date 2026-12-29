// Host gate of the batch engine's frame models (StepModel::frame_width > 0, speech): a CPU fake whose picks, logits
// and frame codes are a hash of the slot's whole fed history (so a slot / position / fed-token mix-up changes them).
// Checks: every event after a request's first carries the frame its fed token completed (code 0 = that token, the rest
// the model's for that history), a request's first event none; batched requests (9 on 4 slots, greedy and seeded
// sampled) equal each alone, frames included; frame_begin hands the model each request's sampling parameters; prompt
// ids past the vocabulary (the model's own prompt rows) are taken;
// the engine refuses a frame model with a drafter, a shared KV pool, the prefix cache or a media token by name.
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/core/batch_engine.hpp"

namespace core = xenithium::core;

namespace {

int g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  g_fail += !ok;
}

constexpr int kVocab = 64;
constexpr int kWidth = 4;
constexpr int32_t kEos = 0;

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xff51afd7ed558ccdull;
}

uint64_t hash_of(const std::vector<int32_t> &hist) {
  uint64_t h = 1469598103934665603ull;
  for (const int32_t t : hist) h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(t)));
  return h;
}

// The fake's frame for a history whose last token is the fed code 0.
std::vector<int32_t> frame_of(const std::vector<int32_t> &hist) {
  std::vector<int32_t> f = {hist.back()};
  uint64_t h = hash_of(hist);
  for (int c = 1; c < kWidth; ++c) f.push_back(static_cast<int32_t>((h = mix(h, static_cast<uint64_t>(c))) % 1000));
  return f;
}

class FrameFake final : public core::StepModel {
 public:
  explicit FrameFake(int slots) : hist_(static_cast<size_t>(slots)) {}
  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return 512; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 4; }
  int prefill_chunk() const override { return 8; }
  int frame_width() const override { return kWidth; }
  int depth = 0;
  int64_t pool = 0;
  int snaps = 0;
  int draft_depth(int) const override { return depth; }
  int64_t kv_pool_tokens() const override { return pool; }
  int snap_capacity() const override { return snaps; }

  void begin(int slot) override { hist_.at(static_cast<size_t>(slot)).clear(); }
  void frame_begin(int slot, const core::SamplingParams &p) override {
    (void)slot;
    begun_seeds.push_back(p.has_seed ? p.seed : 0);
  }
  std::vector<uint64_t> begun_seeds;  // one per request admitted, its seed (0 = none)
  void prefill(int slot, const int32_t *tokens, int n, int32_t) override {
    auto &h = hist_.at(static_cast<size_t>(slot));
    h.insert(h.end(), tokens, tokens + n);
    last_prefill_ = slot;
  }
  int32_t prefill_pick() override { return pick_of(hist_.at(static_cast<size_t>(last_prefill_))); }
  void prefill_logits(std::vector<float> &row) override { row = logits_of(hist_.at(static_cast<size_t>(last_prefill_))); }
  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    rows_.clear();
    for (size_t i = 0; i < slots.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(slots[i]));
      h.push_back(tokens[i]);
      rows_.push_back(h);
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int r = 0; r < rows; ++r) out[r] = pick_of(rows_.at(static_cast<size_t>(r)));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.clear();
    for (int r = 0; r < rows; ++r) {
      const std::vector<float> l = logits_of(rows_.at(static_cast<size_t>(r)));
      out.insert(out.end(), l.begin(), l.end());
    }
  }
  void step_frames(int rows, int32_t *out) override {
    for (int r = 0; r < rows; ++r) {
      const std::vector<int32_t> f = frame_of(rows_.at(static_cast<size_t>(r)));
      std::copy(f.begin(), f.end(), out + static_cast<size_t>(r) * kWidth);
    }
  }

 private:
  static int32_t pick_of(const std::vector<int32_t> &h) { return static_cast<int32_t>(hash_of(h) % kVocab); }
  static std::vector<float> logits_of(const std::vector<int32_t> &h) {
    std::vector<float> l(kVocab);
    uint64_t x = hash_of(h);
    for (int i = 0; i < kVocab; ++i) l[static_cast<size_t>(i)] = static_cast<float>((x = mix(x, static_cast<uint64_t>(i))) % 1000) / 100.f;
    return l;
  }
  std::vector<std::vector<int32_t>> hist_, rows_;
  int last_prefill_ = 0;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, std::vector<std::vector<int32_t>>> frames;  // per event, empty when it carried none
  size_t finished = 0;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      toks[e[i].id].insert(toks[e[i].id].end(), e[i].tokens, e[i].tokens + e[i].n);
      frames[e[i].id].push_back(e[i].frame);
      finished += e[i].finish != core::Finish::none;
    }
    cv.notify_all();
  }
  bool wait(size_t n) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(20), [&] { return finished >= n; });
  }
};

core::BatchConfig config() {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.prefix_cache = false;
  return bc;
}

// Prompt i: its own rows, ids past the vocabulary (a speech prompt's encoding) and in it.
std::vector<int32_t> prompt_of(int i) {
  std::vector<int32_t> p;
  for (int k = 0; k < 5 + i % 7; ++k) p.push_back(k % 2 ? kVocab + 1000 * i + k : 1 + (i * 13 + k) % (kVocab - 1));
  return p;
}

core::SamplingParams params_of(int i) {
  core::SamplingParams p;
  p.max_tokens = 40;
  if (i % 2) {  // seeded, sampled, with a penalty over the output
    p.temperature = 0.9f;
    p.top_k = 8;
    p.repetition_penalty = 1.05f;
    p.has_seed = true;
    p.seed = 1000 + static_cast<uint64_t>(i);
  } else {
    p.temperature = 0;
  }
  return p;
}

struct Run {
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, std::vector<std::vector<int32_t>>> frames;
  std::vector<uint64_t> begun_seeds;
};

Run run(int slots, const std::vector<int> &which) {
  FrameFake m(slots);
  core::BatchEngine e(m, config());
  Collect c;
  e.start(&c);
  for (const int i : which) e.submit(static_cast<uint64_t>(i), prompt_of(i), params_of(i));
  const bool done = c.wait(which.size());
  e.stop();
  if (!done) expect(false, "every request finished in time");
  return {c.toks, c.frames, m.begun_seeds};
}

// Each event's frame against its request's tokens and prompt: none on the first, then the fed token's.
bool frames_follow(int i, const std::vector<int32_t> &toks, const std::vector<std::vector<int32_t>> &frames, std::string &why) {
  if (frames.empty() || !frames[0].empty()) return why = "the first event carries a frame", false;
  std::vector<int32_t> hist = prompt_of(i);
  size_t t = 1;  // tokens: one per event here (plain steps)
  for (size_t ev = 1; ev < frames.size(); ++ev, ++t) {
    hist.push_back(toks.at(t - 1));
    if (frames[ev] != frame_of(hist)) return why = "event " + std::to_string(ev) + "'s frame is not its fed token's", false;
  }
  if (frames.size() != toks.size()) return why = std::to_string(frames.size()) + " events for " + std::to_string(toks.size()) + " tokens", false;
  return true;
}

void test_frames_batched() {
  std::vector<int> all;
  for (int i = 0; i < 9; ++i) all.push_back(i);
  const Run batched = run(4, all);
  int follow_bad = 0, alone_bad = 0, frames_seen = 0;
  for (const int i : all) {
    const auto id = static_cast<uint64_t>(i);
    std::string why;
    if (!frames_follow(i, batched.toks.at(id), batched.frames.at(id), why)) {
      ++follow_bad;
      std::printf("  request %d: %s\n", i, why.c_str());
    }
    frames_seen += static_cast<int>(batched.frames.at(id).size()) - 1;
    const Run alone = run(1, {i});
    alone_bad += alone.toks.at(id) != batched.toks.at(id) || alone.frames.at(id) != batched.frames.at(id);
  }
  expect(follow_bad == 0, "frames: every event after the first carries its fed token's frame (" + std::to_string(frames_seen) + " frames over 9 requests)");
  expect(alone_bad == 0, "frames: 9 requests on 4 slots (greedy and seeded sampled) == each alone, tokens and frames");
  std::vector<uint64_t> want_seeds, got_seeds = batched.begun_seeds;
  for (const int i : all) want_seeds.push_back(params_of(i).has_seed ? params_of(i).seed : 0);
  std::ranges::sort(want_seeds);
  std::ranges::sort(got_seeds);
  expect(got_seeds == want_seeds, "frames: frame_begin hands the model each request's sampling parameters once (" + std::to_string(got_seeds.size()) + " calls)");
}

void test_frames_refused() {
  auto refusal = [](auto &&set_up) {
    FrameFake m(2);
    core::BatchConfig bc = config();
    set_up(m, bc);
    try {
      core::BatchEngine e(m, bc);
    } catch (const std::invalid_argument &err) {
      return std::string(err.what());
    }
    return std::string("(accepted)");
  };
  const std::string drafts = refusal([](FrameFake &m, core::BatchConfig &) { m.depth = 3; });
  const std::string pool = refusal([](FrameFake &m, core::BatchConfig &) { m.pool = 4096; });
  const std::string cache = refusal([](FrameFake &m, core::BatchConfig &bc) { m.snaps = 4, bc.prefix_cache = true; });
  const std::string media = refusal([](FrameFake &, core::BatchConfig &bc) { bc.media_token = 5; });
  const std::string plain = refusal([](FrameFake &m, core::BatchConfig &bc) { m.snaps = 4, bc.prefix_cache = false; });
  expect(drafts.find("drafts (draft depth 3)") != std::string::npos, "frames: a drafting model is refused: " + drafts);
  expect(pool.find("shared KV pool") != std::string::npos, "frames: a shared KV pool is refused: " + pool);
  expect(cache.find("prefix cache") != std::string::npos, "frames: the prefix cache is refused: " + cache);
  expect(media.find("media token") != std::string::npos, "frames: a media token is refused: " + media);
  expect(plain == "(accepted)", "frames: snapshots with the prefix cache off are accepted");
}

}  // namespace

int main() {
  test_frames_batched();
  test_frames_refused();
  std::printf("%s\n", g_fail ? "FAILED" : "OK");
  return g_fail ? 1 : 0;
}
