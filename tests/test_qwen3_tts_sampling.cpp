// Host gate of the Qwen3-TTS frame's host pieces (no checkpoint): the prompt-row tokens (prompt_token / prompt_row
// round trip, refusals), the code-0 rules (refuse_code0) and the host reference of the card's code pick (pick_code_ref:
// greedy, top-k 1, a draw as a function of seed, frame and group, the draw's frequencies with top-k, top-p and a
// temperature).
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

// The share of each id over `draws` picks of code 1, one frame's draws after another.
std::vector<double> shares(tts::CodeDraw d, const std::vector<float> &l, int draws, int groups) {
  std::vector<double> n(l.size(), 0);
  for (int i = 0; i < draws; ++i) {
    d.draw = static_cast<uint64_t>(i) * static_cast<uint64_t>(groups);
    n[static_cast<size_t>(tts::pick_code_ref(d, 1, l))] += 1.0 / draws;
  }
  return n;
}

void test_pick() {
  constexpr int kGroups = 16;
  const std::vector<float> tie = {0.5f, 2.f, 2.f, -1.f};
  const tts::CodeDraw greedy = tts::code_draw({.temperature = 0, .top_k = 0, .top_p = 1, .seed = 1});
  const tts::CodeDraw top1 = tts::code_draw({.temperature = 1.f, .top_k = 1, .top_p = 1, .seed = 1});
  expect(tts::pick_code_ref(greedy, 1, tie) == 1 && tts::pick_code_ref(top1, 1, tie) == 1,
         "pick: temperature 0 and top-k 1 take the largest logit, the lower id among equals");
  const std::vector<float> signed_zero = {-0.f, 0.f};
  expect(tts::pick_code_ref(greedy, 1, signed_zero) == 0, "pick: -0 and +0 are equal logits (the lower id)");

  const std::vector<float> l = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
  const tts::CodeDraw a = tts::code_draw({.temperature = 0.9f, .top_k = 50, .top_p = 1, .seed = 42});
  bool same = true, moves = false;
  for (int g = 1; g < kGroups; ++g) {
    same = same && tts::pick_code_ref(a, g, l) == tts::pick_code_ref(a, g, l);
    moves = moves || tts::pick_code_ref(a, g, l) != tts::pick_code_ref(a, 1, l);
  }
  expect(same && moves, "pick: a draw is a function of (seed, frame, group): the same code twice, other codes for other groups");

  constexpr int kDraws = 200000;
  constexpr double kShareTolerance = 0.006;  // ~4 standard deviations of a share at 200,000 draws
  const std::vector<double> p = shares(tts::code_draw({.temperature = 1.f, .top_k = 0, .top_p = 1, .seed = 7}), l, kDraws, kGroups);
  const std::vector<double> q = shares(tts::code_draw({.temperature = 1.f, .top_k = 0, .top_p = 0.6f, .seed = 7}), l, kDraws, kGroups);
  const std::vector<double> k2 = shares(tts::code_draw({.temperature = 1.f, .top_k = 2, .top_p = 1, .seed = 7}), l, kDraws, kGroups);
  const std::vector<double> t2 = shares(tts::code_draw({.temperature = 2.f, .top_k = 0, .top_p = 1, .seed = 7}), l, kDraws, kGroups);
  const auto near = [&](const std::vector<double> &s, std::initializer_list<double> want) {
    size_t i = 0;
    bool ok = true;
    for (const double w : want) ok = ok && std::fabs(s[i++] - w) < kShareTolerance;
    return ok;
  };
  // top-p 0.6 and top-k 2 keep ids 0 and 1 (0.5 < 0.6 <= 0.8): 0.5 / 0.8 and 0.3 / 0.8; temperature 2: weights sqrt(p)
  const double s0 = std::sqrt(0.5), s1 = std::sqrt(0.3), s2 = std::sqrt(0.2), st = s0 + s1 + s2;
  const bool ok = near(p, {0.5, 0.3, 0.2}) && near(q, {0.625, 0.375, 0}) && q[2] == 0 && near(k2, {0.625, 0.375, 0}) && k2[2] == 0 &&
                  near(t2, {s0 / st, s1 / st, s2 / st});
  char line[320];
  std::snprintf(line, sizeof line,
                "pick: shares %.3f / %.3f / %.3f of 0.5 / 0.3 / 0.2; top-p 0.6 %.3f / %.3f / %.3f and top-k 2 %.3f / %.3f / %.3f of 0.625 / 0.375 / 0; "
                "temperature 2 %.3f / %.3f / %.3f of %.3f / %.3f / %.3f",
                p[0], p[1], p[2], q[0], q[1], q[2], k2[0], k2[1], k2[2], t2[0], t2[1], t2[2], s0 / st, s1 / st, s2 / st);
  expect(ok, line);
  expect(throws([] { (void)tts::code_draw({.temperature = 1.f, .top_k = 0, .top_p = 0, .seed = 0}); }) &&
             throws([] { (void)tts::code_draw({.temperature = 1.f, .top_k = -1, .top_p = 1, .seed = 0}); }),
         "pick: top-p 0 and a negative top-k are refused");
}

}  // namespace

int main() {
  test_prompt_tokens();
  test_code0_rules();
  test_pick();
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
