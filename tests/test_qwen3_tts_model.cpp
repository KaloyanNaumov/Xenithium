// GPU gate of the Qwen3-TTS talker and code predictor on the card (arch qwen3_tts, SpeechModel) and of the arch's own
// card ops (device_ops.hpp).
//   ops: bias_round (with and without SiLU), gather_rows, frame_input and prompt_input against their host references,
//        bit for bit, on random inputs; pick_codes (the code predictor's picks on the card) against pick_code_ref;
//   model: the golden's three cases (tests/data/qwen3_tts_speech_golden.json: the reference's float32 greedy
//        generation) prefilled into three slots and stepped together, every frame teacher-forced on the reference's
//        codes. Each talker call's code-0 logits against the host reference's (SpeechRef, float32 activations: within
//        1e-6 of the reference) as KL(host || card), and the code predictor's of every pass; the card's greedy code 0
//        (the reference's rules) equal to the reference's in every frame; a greedy code 1-15 may differ only where the
//        host's own top-2 margin is small (the predictor's near-ties: bounds below); eos after the last frame;
//   batched == alone: the first case re-run alone in its slot gives the same logits, bit for bit;
//   engine: the batch engine through the adapter (SpeechStepModel, codes 1 .. picked on the card): 3 greedy requests
//        batched == each run directly on the model with host picks; a seeded sampled request beside two others == alone.
// Skipped without the checkpoint (XEN_TEST_MODEL_QWEN3_TTS overrides the folder).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/qwen3_tts/code_pick.hpp"
#include "xenithium/arch/qwen3_tts/device_ops.hpp"
#include "xenithium/arch/qwen3_tts/model.hpp"
#include "xenithium/arch/qwen3_tts/prompt.hpp"
#include "xenithium/arch/qwen3_tts/speech_ref.hpp"
#include "xenithium/arch/qwen3_tts/step_model.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace tts = xenithium::arch::qwen3_tts;
namespace json = xenithium::json;

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

std::vector<int32_t> ints(const json::Value &a) {
  std::vector<int32_t> out;
  for (const json::Value &v : a.arr) out.push_back(static_cast<int32_t>(v.num));
  return out;
}

// ---- the arch's card ops ----

uint16_t bf16_of(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

template <class T>
struct DeviceCopy {
  sycl::queue &q;
  T *p;
  DeviceCopy(sycl::queue &queue, const std::vector<T> &v) : q(queue), p(sycl::malloc_device<T>(std::max<size_t>(v.size(), 1), queue)) {
    q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  }
  DeviceCopy(sycl::queue &queue, size_t n) : q(queue), p(sycl::malloc_device<T>(std::max<size_t>(n, 1), queue)) {}
  ~DeviceCopy() { sycl::free(p, q); }
  DeviceCopy(const DeviceCopy &) = delete;
  DeviceCopy &operator=(const DeviceCopy &) = delete;
  std::vector<T> read(size_t n) const {
    std::vector<T> v(n);
    q.memcpy(v.data(), p, n * sizeof(T)).wait();
    return v;
  }
  template <class U>
  U *as() const {
    return reinterpret_cast<U *>(p);
  }
};

// pick_codes against pick_code_ref on random logits: every draw form (greedy, top-k, every id, top-p with and without
// top-k, a high temperature), two row widths (the codebook's 2,048 and 1,000, which pads the sort), logits rounded to
// bf16 so equal values (ties) are common; each row's draw at its own frame. The pick lands in its group's column only.
void test_pick_codes(sycl::queue &q, std::mt19937 &rng) {
  constexpr int kRows = 24, kGroups = 16, kGroup = 5, kRounds = 20;
  const std::vector<tts::CodeSampling> forms = {{.temperature = 0, .top_k = 0, .top_p = 1, .seed = 0},      {.temperature = 0.9f, .top_k = 50, .top_p = 1, .seed = 11},
                                                {.temperature = 0.9f, .top_k = 0, .top_p = 1, .seed = 12},  {.temperature = 1.f, .top_k = 0, .top_p = 0.8f, .seed = 13},
                                                {.temperature = 0.7f, .top_k = 50, .top_p = 0.9f, .seed = 14}, {.temperature = 4.f, .top_k = 3, .top_p = 1, .seed = 15}};
  std::normal_distribution<float> logit(0.f, 3.f);
  int picks = 0, differ = 0, sampled_moves = 0;
  bool columns_kept = true;
  for (const int n : {2048, 1000})
    for (int round = 0; round < kRounds; ++round) {
      std::vector<float> l(static_cast<size_t>(kRows) * n);
      for (float &v : l) {
        const uint16_t b = bf16_of(logit(rng));
        uint32_t w = static_cast<uint32_t>(b) << 16;
        std::memcpy(&v, &w, 4);
      }
      std::vector<tts::CodeDraw> draws;
      for (int r = 0; r < kRows; ++r) {
        tts::CodeDraw d = tts::code_draw(forms[static_cast<size_t>(r) % forms.size()]);
        d.draw = static_cast<uint64_t>(round * kRows + r) * kGroups;
        draws.push_back(d);
      }
      const std::vector<int32_t> marker(static_cast<size_t>(kRows) * kGroups, -7);
      DeviceCopy<float> dl(q, l);
      DeviceCopy<tts::CodeDraw> dd(q, draws);
      DeviceCopy<int32_t> dc(q, marker);
      tts::pick_codes(q, kRows, n, dl.p, dd.p, kGroup, dc.p, kGroups).wait();
      const std::vector<int32_t> got = dc.read(marker.size());
      for (int r = 0; r < kRows; ++r) {
        const std::span<const float> row(l.data() + static_cast<size_t>(r) * n, static_cast<size_t>(n));
        const int32_t want = tts::pick_code_ref(draws[static_cast<size_t>(r)], kGroup, row);
        differ += got[static_cast<size_t>(r) * kGroups + kGroup] != want;
        sampled_moves += draws[static_cast<size_t>(r)].inv_t > 0 && want != tts::argmax(row);
        ++picks;
        for (int g = 0; g < kGroups; ++g) columns_kept = columns_kept && (g == kGroup || got[static_cast<size_t>(r) * kGroups + g] == -7);
      }
    }
  expect(differ == 0 && columns_kept && sampled_moves > 0,
         "ops: pick_codes == host pick_code_ref in " + std::to_string(picks - differ) + " of " + std::to_string(picks) +
             " picks (6 draw forms, rows of 2,048 and 1,000 bf16 logits; " + std::to_string(sampled_moves) + " sampled picks off the argmax), other columns untouched");
}

void test_ops(sycl::queue &q) {
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> u(-3.f, 3.f);
  auto bf16_vec = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (uint16_t &x : v) x = bf16_of(u(rng));
    return v;
  };
  constexpr int kRows = 37, kN = 2048, kIds = 300, kGroups = 16;
  DeviceCopy<float> tab(q, static_cast<size_t>(xenithium::kernels::kSiluTabSize));
  xenithium::kernels::swiglu_table(q, tab.p).wait();
  const std::vector<float> silu = tab.read(static_cast<size_t>(xenithium::kernels::kSiluTabSize));
  {  // bias_round, plain and with SiLU
    std::vector<float> y(static_cast<size_t>(kRows) * kN);
    for (float &v : y) v = u(rng) * 40.f;
    const std::vector<uint16_t> bias = bf16_vec(kN);
    DeviceCopy<float> dy(q, y);
    DeviceCopy<uint16_t> db(q, bias), dout(q, y.size());
    bool same = true;
    for (const float *t : {static_cast<const float *>(nullptr), static_cast<const float *>(tab.p)}) {
      tts::bias_round(q, kRows, kN, dy.p, db.as<tts::tts_bf16>(), t, dout.as<tts::tts_bf16>()).wait();
      std::vector<uint16_t> want(y.size());
      tts::bias_round_ref(kRows, kN, y.data(), bias.data(), t ? silu.data() : nullptr, want.data());
      same = same && dout.read(y.size()) == want;
    }
    expect(same, "ops: bias_round (plain and SiLU) == host, bit for bit");
  }
  {  // frame_input and gather_rows (strided)
    std::vector<std::vector<uint16_t>> tables;
    std::vector<std::unique_ptr<DeviceCopy<uint16_t>>> dtables;
    tts::FrameTables ft;
    ft.groups = kGroups;
    std::vector<const uint16_t *> host_tables;
    for (int g = 0; g < kGroups; ++g) {
      tables.push_back(bf16_vec(static_cast<size_t>(kIds) * kN));
      dtables.push_back(std::make_unique<DeviceCopy<uint16_t>>(q, tables.back()));
      ft.table[g] = dtables.back()->as<tts::tts_bf16>();
      host_tables.push_back(tables.back().data());
    }
    std::vector<int32_t> codes(static_cast<size_t>(kRows) * kGroups);
    for (int32_t &c : codes) c = static_cast<int32_t>(rng() % kIds);
    const std::vector<uint16_t> pad = bf16_vec(kN);
    DeviceCopy<int32_t> dcodes(q, codes);
    DeviceCopy<uint16_t> dpad(q, pad), dout(q, static_cast<size_t>(kRows) * kN), dgather(q, static_cast<size_t>(2 * kRows) * kN);
    tts::frame_input(q, kRows, kN, ft, dcodes.p, dpad.as<tts::tts_bf16>(), dout.as<tts::tts_bf16>()).wait();
    std::vector<uint16_t> want(static_cast<size_t>(kRows) * kN);
    tts::frame_input_ref(kRows, kN, host_tables, codes.data(), pad.data(), want.data());
    expect(dout.read(want.size()) == want, "ops: frame_input (16 tables) == host, bit for bit");
    // gather: rows of table 3 by codes[r x 16 + 2] (a frame's column) at odd output rows
    DeviceCopy<int32_t> dids(q, codes);
    q.fill(dgather.p, uint16_t{0}, static_cast<size_t>(2 * kRows) * kN);
    tts::gather_rows(q, kRows, kN, ft.table[3], dids.p + 2, {.id_stride = kGroups, .out_stride = 2, .out_offset = 1}, dgather.as<tts::tts_bf16>()).wait();
    const std::vector<uint16_t> got = dgather.read(static_cast<size_t>(2 * kRows) * kN);
    bool ok = true;
    for (int r = 0; r < kRows && ok; ++r)
      ok = std::equal(got.begin() + static_cast<long>(2 * r + 1) * kN, got.begin() + static_cast<long>(2 * r + 2) * kN,
                      tables[3].begin() + static_cast<long>(codes[static_cast<size_t>(r) * kGroups + 2]) * kN) &&
           std::all_of(got.begin() + static_cast<long>(2 * r) * kN, got.begin() + static_cast<long>(2 * r + 1) * kN, [](uint16_t v) { return v == 0; });
    expect(ok, "ops: gather_rows (ids a frame's column, output stride 2, offset 1) copies the rows and leaves the others");
  }
  {  // prompt_input: text only, codec only, both
    const std::vector<uint16_t> text = bf16_vec(static_cast<size_t>(kRows) * kN), codec = bf16_vec(static_cast<size_t>(kIds) * kN);
    std::vector<int32_t> text_row(kRows), codec_id(kRows);
    for (int r = 0; r < kRows; ++r) {
      text_row[static_cast<size_t>(r)] = r % 3 == 1 ? -1 : r;
      codec_id[static_cast<size_t>(r)] = r % 3 == 0 ? -1 : static_cast<int32_t>(rng() % kIds);
    }
    DeviceCopy<uint16_t> dt(q, text), dc(q, codec), dout(q, static_cast<size_t>(kRows) * kN);
    DeviceCopy<int32_t> dtr(q, text_row), dci(q, codec_id);
    tts::prompt_input(q, kRows, kN, dt.as<tts::tts_bf16>(), dtr.p, dc.as<tts::tts_bf16>(), dci.p, dout.as<tts::tts_bf16>()).wait();
    std::vector<uint16_t> want(static_cast<size_t>(kRows) * kN);
    tts::prompt_input_ref(kRows, kN, text.data(), text_row.data(), codec.data(), codec_id.data(), want.data());
    expect(dout.read(want.size()) == want, "ops: prompt_input (text, codec, both) == host, bit for bit");
  }
  test_pick_codes(q, rng);
}

// ---- the model ----

// KL(p || q) of the softmaxes of two logit rows, in double.
double kl(std::span<const float> ref, std::span<const float> card) {
  auto log_softmax = [](std::span<const float> l) {
    const double top = *std::max_element(l.begin(), l.end());
    double sum = 0;
    for (const float v : l) sum += std::exp(v - top);
    const double lse = top + std::log(sum);
    std::vector<double> out(l.size());
    for (size_t i = 0; i < l.size(); ++i) out[i] = l[i] - lse;
    return out;
  };
  const std::vector<double> lp = log_softmax(ref), lq = log_softmax(card);
  double d = 0;
  for (size_t i = 0; i < lp.size(); ++i) d += std::exp(lp[i]) * (lp[i] - lq[i]);
  return d;
}

// Bounds of the card's bf16 runtime against the float32 host reference, teacher-forced, about 3x the values measured on
// the three cases: talker KL max 0.0049 / mean 0.00047 per case; code predictor KL max 0.054 / mean 0.0082. The code
// predictor's distributions are flat at the top (the host's top-2 margin is under 0.5 in 1,055 of its 1,875 passes),
// so bf16 activations flip near-ties (196 of 1,875 greedy picks, each within 0.50 of the host's best): a flip is
// allowed only there; code 0 matches in every frame.
constexpr double kMaxKl = 0.015, kMeanKl = 1.5e-3;
constexpr double kPredictorMaxKl = 0.15, kPredictorMeanKl = 0.025;

struct Case {
  std::string name;
  std::vector<tts::PromptRow> prompt;
  std::vector<std::vector<int32_t>> codes;  // the reference's frames
};

struct CaseResult {
  std::vector<std::vector<float>> logits;  // the card's code-0 logits per talker call
  double kl_max = 0, kl_sum = 0;
  double pred_kl_max = 0, pred_kl_sum = 0, mismatch_margin_max = 0;
  int calls = 0, pred_calls = 0, code0_mismatch = 0, other_mismatch = 0;
  int close_calls = 0;  // code predictor passes whose host top-2 margin is below kCloseMargin
  bool eos_last = false;
};

constexpr float kCloseMargin = 0.5f;  // logits: a pick bf16 activations may flip

// The host reference's logits of a case, teacher-forced on its codes: the talker's code-0 logits of every call and the
// code predictor's of every pass ([frame][group - 1]).
struct HostLogits {
  std::vector<std::vector<float>> talker;
  std::vector<std::vector<std::vector<float>>> predictor;
};
HostLogits host_logits(tts::SpeechRef &ref, const Case &c) {
  HostLogits out{.talker = {ref.prefill(c.prompt)}, .predictor = {}};
  for (const std::vector<int32_t> &frame : c.codes) {
    out.predictor.emplace_back();
    out.talker.push_back(ref.step(frame[0], [&](int group, std::span<const float> l) {
                              out.predictor.back().emplace_back(l.begin(), l.end());
                              return frame[static_cast<size_t>(group)];
                            }).next_logits);
  }
  return out;
}

// The cases in slots 0 .. n - 1, stepped together; `host` (empty = no KL) the host reference's logits per case.
std::vector<CaseResult> run_together(tts::SpeechModel &m, const std::vector<Case> &cases, const std::vector<HostLogits> &host, double penalty) {
  const tts::Config &cfg = m.config();
  const size_t n = cases.size();
  const int G = cfg.code_groups;
  std::vector<CaseResult> res(n);
  std::vector<float> card;
  for (size_t i = 0; i < n; ++i) {
    m.begin(static_cast<int>(i));
    m.prefill(static_cast<int>(i), cases[i].prompt);
    m.logits(card);
    res[i].logits.push_back(card);
  }
  const tts::Code0Rules rules{.repetition_penalty = penalty, .min_frames = 2};
  auto score = [&](size_t i, std::span<const float> logits, size_t frame) {
    CaseResult &r = res[i];
    if (!host.empty()) {
      const double d = kl(host[i].talker[frame], logits);
      r.kl_max = std::max(r.kl_max, d);
      r.kl_sum += d;
      ++r.calls;
    }
    std::vector<int32_t> generated;
    for (size_t f = 0; f < frame; ++f) generated.push_back(cases[i].codes[f][0]);
    const int32_t pick = tts::greedy_code0(cfg, logits, generated, rules);
    if (frame < cases[i].codes.size())
      r.code0_mismatch += pick != cases[i].codes[frame][0];
    else
      r.eos_last = pick == cfg.codec.eos;
  };
  for (size_t i = 0; i < n; ++i) score(i, res[i].logits[0], 0);
  for (size_t frame = 0;; ++frame) {
    std::vector<int> slots;
    std::vector<int32_t> code0;
    for (size_t i = 0; i < n; ++i)
      if (frame < cases[i].codes.size()) slots.push_back(static_cast<int>(i)), code0.push_back(cases[i].codes[frame][0]);
    if (slots.empty()) break;
    std::vector<int32_t> frames(slots.size() * static_cast<size_t>(G));
    m.step(slots, code0, [&](int group, int rows, std::span<const float> l, std::span<int32_t> out) {
      const size_t width = l.size() / static_cast<size_t>(rows);
      for (int r = 0; r < rows; ++r) {
        const size_t i = static_cast<size_t>(slots[static_cast<size_t>(r)]);
        const int32_t want = cases[i].codes[frame][static_cast<size_t>(group)];
        const std::span<const float> row = l.subspan(static_cast<size_t>(r) * width, width);
        const bool differs = tts::argmax(row) != want;
        res[i].other_mismatch += differs;
        if (!host.empty()) {
          const std::vector<float> &h = host[i].predictor[frame][static_cast<size_t>(group - 1)];
          const double d = kl(h, row);
          res[i].pred_kl_max = std::max(res[i].pred_kl_max, d);
          res[i].pred_kl_sum += d;
          ++res[i].pred_calls;
          std::vector<float> sorted(h);
          std::nth_element(sorted.begin(), sorted.begin() + 1, sorted.end(), std::greater<>());
          res[i].close_calls += sorted[0] - sorted[1] < kCloseMargin;
          if (differs)  // the host's margin between its pick and the card's
            res[i].mismatch_margin_max = std::max(res[i].mismatch_margin_max, static_cast<double>(sorted[0] - h[static_cast<size_t>(tts::argmax(row))]));
        }
        out[static_cast<size_t>(r)] = want;
      }
    }, frames);
    m.logits(card);
    const size_t width = card.size() / slots.size();
    for (size_t r = 0; r < slots.size(); ++r) {
      const size_t i = static_cast<size_t>(slots[r]);
      const std::span<const float> row(card.data() + r * width, width);
      res[i].logits.emplace_back(row.begin(), row.end());
      score(i, row, frame + 1);
    }
  }
  return res;
}

}  // namespace

// ---- the batch engine through the adapter ----

namespace {

namespace core = xenithium::core;

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<std::vector<int32_t>>> frames;
  size_t finished = 0;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      if (!e[i].frame.empty()) frames[e[i].id].push_back(e[i].frame);
      finished += e[i].finish != core::Finish::none;
    }
    cv.notify_all();
  }
};

constexpr int kMaxFrames = 400;  // a golden case speaks 36-45 frames; eos ends each well before

// The engine's frames per request (id = the case's index) for `which` cases submitted together with `p`.
std::map<uint64_t, std::vector<std::vector<int32_t>>> engine_frames(tts::SpeechModel &m, const std::vector<Case> &cases, const std::vector<size_t> &which,
                                                                   core::SamplingParams p) {
  tts::SpeechStepModel sm(m);
  core::BatchConfig bc;
  bc.eos_ids = {static_cast<int32_t>(m.config().codec.eos)};
  bc.log_interval_s = 0;
  bc.prefix_cache = false;
  core::BatchEngine e(sm, bc);
  Collect c;
  e.start(&c);
  p.max_tokens = kMaxFrames;
  for (const size_t i : which) {
    std::vector<int32_t> prompt;
    for (const tts::PromptRow &r : cases[i].prompt) prompt.push_back(tts::prompt_token(m.config(), r));
    e.submit(i, prompt, p);
  }
  {
    std::unique_lock<std::mutex> lk(c.mu);
    if (!c.cv.wait_for(lk, std::chrono::seconds(300), [&] { return c.finished >= which.size(); })) throw std::runtime_error("engine: requests unfinished after 300 s");
  }
  e.stop();
  return c.frames;
}

// The same request run directly on the model, greedy: code 0 by the reference's rules and the penalty, codes 1 .. argmax.
std::vector<std::vector<int32_t>> direct_greedy(tts::SpeechModel &m, const Case &c, double penalty) {
  const tts::Config &cfg = m.config();
  m.begin(0);
  m.prefill(0, c.prompt);
  std::vector<float> logits;
  m.logits(logits);
  std::vector<int32_t> generated;
  std::vector<std::vector<int32_t>> out;
  for (int f = 0; f < kMaxFrames; ++f) {
    const int32_t code0 = tts::greedy_code0(cfg, logits, generated, tts::Code0Rules{.repetition_penalty = penalty});
    if (code0 == cfg.codec.eos) break;
    std::vector<int32_t> frame(static_cast<size_t>(cfg.code_groups));
    m.step(std::vector<int>{0}, std::vector<int32_t>{code0}, [](int, int rows, std::span<const float> l, std::span<int32_t> codes) {
      const size_t width = l.size() / static_cast<size_t>(rows);
      for (int r = 0; r < rows; ++r) codes[static_cast<size_t>(r)] = tts::argmax(l.subspan(static_cast<size_t>(r) * width, width));
    }, frame);
    out.push_back(frame);
    generated.push_back(code0);
    m.logits(logits);
  }
  return out;
}

void test_engine(tts::SpeechModel &m, const std::vector<Case> &cases, double penalty) {
  const std::vector<size_t> all = {0, 1, 2};
  auto t0 = std::chrono::steady_clock::now();
  core::SamplingParams greedy;
  greedy.temperature = 0;
  greedy.repetition_penalty = static_cast<float>(penalty);
  const auto batched = engine_frames(m, cases, all, greedy);
  const double engine_s = seconds_since(t0);
  int same = 0;
  size_t frames = 0;
  std::string detail;
  for (const size_t i : all) {
    std::vector<std::vector<int32_t>> want = direct_greedy(m, cases[i], penalty);
    const std::vector<std::vector<int32_t>> got = batched.count(i) ? batched.at(i) : std::vector<std::vector<int32_t>>{};
    // at the token cap the engine's last token is never stepped: its request ends one frame short of the direct run
    if (want.size() == kMaxFrames && got.size() == kMaxFrames - 1) want.pop_back();
    size_t first_diff = 0;
    while (first_diff < std::min(got.size(), want.size()) && got[first_diff] == want[first_diff]) ++first_diff;
    detail += " " + cases[i].name + " " + std::to_string(got.size()) + "/" + std::to_string(want.size()) + " frames, first difference at " +
              (got == want ? std::string("none") : std::to_string(first_diff)) + ";";
    same += got == want;
    frames += want.size();
  }
  expect(same == 3, "engine: 3 greedy requests (penalty " + std::to_string(penalty).substr(0, 4) + ") batched on 3 slots == each run directly on the model, " +
                        std::to_string(frames) + " frames (" + std::to_string(engine_s).substr(0, 4) + " s):" + detail);
  core::SamplingParams sampled;
  sampled.temperature = 0.9f;
  sampled.top_k = 50;
  sampled.repetition_penalty = static_cast<float>(penalty);
  sampled.has_seed = true;
  sampled.seed = 1234;
  const auto s_batched = engine_frames(m, cases, all, sampled), s_alone = engine_frames(m, cases, {1}, sampled);
  expect(s_batched.at(1) == s_alone.at(1) && !s_alone.at(1).empty(),
         "engine: a seeded sampled request (temperature 0.9, top-k 50) gives the same " + std::to_string(s_alone.at(1).size()) + " frames beside two others as alone");
}

}  // namespace

int main() {
  const char *env = std::getenv("XEN_TEST_MODEL_QWEN3_TTS");
  const char *home = std::getenv("HOME");
  const std::string dir = env ? env : std::string(home ? home : "") + "/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign";
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric fab(loader, std::vector<size_t>{0});
    test_ops(fab.compute(0));
    if (!fs::exists(dir + "/config.json")) {
      std::printf("[SKIP] qwen3_tts model: %s not present\n", dir.c_str());
    } else {
      std::ifstream gf(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen3_tts_speech_golden.json");
      std::stringstream ss;
      ss << gf.rdbuf();
      json::Value g;
      std::string err;
      if (!json::parse(ss.str(), g, &err)) throw std::runtime_error("golden: " + err);
      auto t0 = std::chrono::steady_clock::now();
      tts::SpeechModel m(fab, dir, tts::ModelOptions{.slots = 3, .context = 1024});
      std::printf("card model loaded in %.1f s\n", seconds_since(t0));
      const tts::Config &cfg = m.config();
      std::vector<Case> cases;
      for (const json::Value &c : g.get_array("cases")->arr) {
        Case k{.name = *c.get_string("name"), .prompt = {}, .codes = {}};
        k.prompt = tts::voice_design_prompt(cfg, ints(*c.get_array("input_ids")), ints(*c.get_array("instruct_ids")), tts::language_id(cfg, *c.get_string("language")));
        for (const json::Value &f : c.get_array("codes")->arr) k.codes.push_back(ints(f));
        cases.push_back(std::move(k));
      }
      const double penalty = g.get_object("generate_kwargs")->get("repetition_penalty")->num;
      std::vector<HostLogits> host;
      {
        t0 = std::chrono::steady_clock::now();
        tts::SpeechRef ref(cfg, xenithium::model::Checkpoint::open(dir), static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
        for (const Case &c : cases) host.push_back(host_logits(ref, c));
        std::printf("host reference logits: %.1f s\n", seconds_since(t0));
      }
      t0 = std::chrono::steady_clock::now();
      const std::vector<CaseResult> together = run_together(m, cases, host, penalty);
      std::printf("teacher-forced card run: %.1f s\n", seconds_since(t0));
      for (size_t i = 0; i < cases.size(); ++i) {
        const CaseResult &r = together[i];
        char line[480];
        std::snprintf(line, sizeof line,
                      "%s: %d talker calls teacher-forced: KL(host || card) max %.3g mean %.3g; code predictor %d passes: KL max %.3g mean %.3g; greedy codes "
                      "differ: code 0 %d of %zu, codes 1-15 %d of %zu (host margin of the card's pick at most %.3g; host top-2 margin under %.1f in %d passes); "
                      "eos after the last %s",
                      cases[i].name.c_str(), r.calls, r.kl_max, r.kl_sum / std::max(1, r.calls), r.pred_calls, r.pred_kl_max, r.pred_kl_sum / std::max(1, r.pred_calls),
                      r.code0_mismatch, cases[i].codes.size(), r.other_mismatch, cases[i].codes.size() * static_cast<size_t>(cfg.code_groups - 1),
                      r.mismatch_margin_max, static_cast<double>(kCloseMargin), r.close_calls, r.eos_last ? "yes" : "no");
        expect(r.kl_max <= kMaxKl && r.kl_sum / std::max(1, r.calls) <= kMeanKl && r.pred_kl_max <= kPredictorMaxKl &&
                   r.pred_kl_sum / std::max(1, r.pred_calls) <= kPredictorMeanKl && r.code0_mismatch == 0 && r.mismatch_margin_max < kCloseMargin && r.eos_last,
               line);
      }
      // batched == alone: the first case by itself in slot 0
      const std::vector<CaseResult> alone = run_together(m, {cases[0]}, {}, penalty);
      expect(alone[0].logits == together[0].logits,
             cases[0].name + ": alone in its slot == stepped beside the other cases, " + std::to_string(alone[0].logits.size()) + " logit rows bit for bit");
      test_engine(m, cases, penalty);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_fail;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
