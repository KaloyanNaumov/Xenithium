// Host gate of the Qwen3-TTS frame's host pieces (no checkpoint): the prompt-row tokens (prompt_token / prompt_row
// round trip, refusals), the code-0 rules (refuse_code0) and the code predictor's sampler (CodeSampler: greedy, top-k 1,
// seeded determinism, the draw's frequencies with and without top-p).
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen3_tts/prompt.hpp"
#include "xenithium/arch/qwen3_tts/sampling.hpp"

namespace tts = xenithium::arch::qwen3_tts;

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

// The 1.7B checkpoint's vocabularies and control ids (config.json).
tts::Config config() {
  tts::Config c;
  c.talker.vocab = 3072;
  c.predictor.vocab = 2048;
  c.text_vocab = 151936;
  c.codec.eos = 2150;
  return c;
}

template <class F>
bool throws(F &&f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

void test_prompt_tokens() {
  const tts::Config c = config();
  const std::vector<tts::PromptRow> rows = {{.text = 0, .codec = std::nullopt},
                                            {.text = std::nullopt, .codec = 0},
                                            {.text = 151935, .codec = 3071},
                                            {.text = 151671, .codec = 2148},
                                            {.text = std::nullopt, .codec = 3071}};
  bool round = true, past = true;
  for (const tts::PromptRow &r : rows) {
    const int32_t t = tts::prompt_token(c, r);
    past = past && t >= c.talker.vocab;
    round = round && tts::prompt_row(c, t) == r;
  }
  expect(round && past, "prompt tokens: 5 rows (text only, codec only, both, the largest ids) past the vocabulary and back");
  expect(!tts::prompt_row(c, 2150) && !tts::prompt_row(c, static_cast<int32_t>(c.talker.vocab)), "prompt tokens: a code and the empty row's id are no rows");
  expect(throws([&] { (void)tts::prompt_token(c, {}); }) && throws([&] { (void)tts::prompt_token(c, {.text = 151936, .codec = std::nullopt}); }) &&
             throws([&] { (void)tts::prompt_token(c, {.text = std::nullopt, .codec = 3072}); }) && throws([&] { (void)tts::prompt_token(c, {.text = -1, .codec = 0}); }),
         "prompt tokens: an empty row and ids outside their vocabulary are refused");
}

void test_code0_rules() {
  const tts::Config c = config();
  constexpr float kRefused = -std::numeric_limits<float>::infinity();
  bool ok = true;
  for (const int64_t frames : {0, 1, 2, 30}) {
    std::vector<float> l(static_cast<size_t>(c.talker.vocab), 1.f);
    tts::refuse_code0(c, l, frames);
    for (int64_t i = 0; i < c.talker.vocab; ++i) {
      const bool refused = i >= c.predictor.vocab && (i != c.codec.eos || frames < tts::kMinFrames);
      ok = ok && (l[static_cast<size_t>(i)] == kRefused) == refused;
    }
  }
  expect(ok, "code 0 rules: every control id but eos refused; eos refused for the first 2 frames only");
}

// The share of each id over `draws` picks.
std::vector<double> shares(tts::CodeSampler &s, const std::vector<float> &l, int draws) {
  std::vector<double> n(l.size(), 0);
  for (int i = 0; i < draws; ++i) n[static_cast<size_t>(s.pick(l))] += 1.0 / draws;
  return n;
}

void test_sampler() {
  const std::vector<float> tie = {0.5f, 2.f, 2.f, -1.f};
  tts::CodeSampler greedy({.temperature = 0, .top_k = 0, .top_p = 1, .seed = 1});
  tts::CodeSampler top1({.temperature = 1.f, .top_k = 1, .top_p = 1, .seed = 1});
  expect(greedy.pick(tie) == 1 && top1.pick(tie) == 1, "sampler: temperature 0 and top-k 1 take the largest logit, the lower id among equals");

  const std::vector<float> l = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
  tts::CodeSampler a({.temperature = 0.9f, .top_k = 50, .top_p = 1, .seed = 42}), b({.temperature = 0.9f, .top_k = 50, .top_p = 1, .seed = 42});
  bool same = true;
  for (int i = 0; i < 1000; ++i) same = same && a.pick(l) == b.pick(l);
  expect(same, "sampler: the same seed draws the same 1,000 codes");

  constexpr int kDraws = 200000;
  constexpr double kShareTolerance = 0.006;  // ~4 standard deviations of a share at 200,000 draws
  tts::CodeSampler plain({.temperature = 1.f, .top_k = 0, .top_p = 1, .seed = 7}), nucleus({.temperature = 1.f, .top_k = 0, .top_p = 0.6f, .seed = 7});
  const std::vector<double> p = shares(plain, l, kDraws), q = shares(nucleus, l, kDraws);
  const bool plain_ok = std::fabs(p[0] - 0.5) < kShareTolerance && std::fabs(p[1] - 0.3) < kShareTolerance && std::fabs(p[2] - 0.2) < kShareTolerance;
  // top-p 0.6 keeps ids 0 and 1 (0.5 < 0.6 <= 0.8): 0.5 / 0.8 and 0.3 / 0.8
  const bool nucleus_ok = std::fabs(q[0] - 0.625) < kShareTolerance && std::fabs(q[1] - 0.375) < kShareTolerance && q[2] == 0;
  char line[200];
  std::snprintf(line, sizeof line, "sampler: shares %.3f / %.3f / %.3f of 0.5 / 0.3 / 0.2; top-p 0.6 %.3f / %.3f / %.3f of 0.625 / 0.375 / 0", p[0], p[1], p[2], q[0],
                q[1], q[2]);
  expect(plain_ok && nucleus_ok, line);
  expect(throws([] { tts::CodeSampler s({.temperature = 1.f, .top_k = 0, .top_p = 0, .seed = 0}); }) &&
             throws([] { tts::CodeSampler s({.temperature = 1.f, .top_k = -1, .top_p = 1, .seed = 0}); }),
         "sampler: top-p 0 and a negative top-k are refused");
}

}  // namespace

int main() {
  test_prompt_tokens();
  test_code0_rules();
  test_sampler();
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
