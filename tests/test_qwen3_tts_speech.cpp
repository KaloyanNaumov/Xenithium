// Host gate of the Qwen3-TTS talker and code predictor reference (arch qwen3_tts, SpeechRef): the reference's greedy
// generation (tests/data/qwen3_tts_speech_golden.json, made by the reference package in float32 on the CPU) against
// ours on the real checkpoint. Per case the prompt is built from the reference's own ids (voice_design_prompt) and its
// first code-0 logits compared in full; then every frame teacher-forced on the reference's codes: our greedy code 0
// (greedy_code0 with the reference's rules) and our greedy codes 1-15 equal the reference's, and the 16 largest code-0
// logits of every talker call match. Skipped without the checkpoint (XEN_TEST_MODEL_QWEN3_TTS overrides the folder).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/prompt.hpp"
#include "xenithium/arch/qwen3_tts/speech_ref.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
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

// The reference's float32 logits against the double-sum host reference, as a share of the row's largest magnitude
// (measured: at most 9.1e-7 over the three cases' 128 talker calls).
constexpr double kLogitTolerance = 1e-5;

std::vector<int32_t> ints(const json::Value &a) {
  std::vector<int32_t> out;
  for (const json::Value &v : a.arr) out.push_back(static_cast<int32_t>(v.num));
  return out;
}

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

// max |ours - reference| over the reference's listed ids, and the largest reference magnitude among them.
struct Gap {
  double worst = 0, scale = 0;
};
Gap top_gap(const std::vector<float> &ours, const json::Value &top) {
  Gap g;
  const std::vector<int32_t> ids = ints(*top.get_array("ids"));
  const json::Value &values = *top.get_array("values");
  for (size_t i = 0; i < ids.size(); ++i) {
    g.worst = std::max(g.worst, std::fabs(static_cast<double>(ours[static_cast<size_t>(ids[i])]) - values.arr[i].num));
    g.scale = std::max(g.scale, std::fabs(values.arr[i].num));
  }
  return g;
}

// One case: the prompt, then every frame teacher-forced on the reference's codes.
void run_case(const tts::Config &cfg, tts::SpeechRef &ref, const json::Value &c, double penalty) {
  const std::string name = *c.get_string("name");
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<int32_t> speech = ints(*c.get_array("input_ids")), instruct = ints(*c.get_array("instruct_ids"));
  const std::vector<tts::PromptRow> prompt = tts::voice_design_prompt(cfg, speech, instruct, tts::language_id(cfg, *c.get_string("language")));
  std::vector<float> logits = ref.prefill(prompt);
  {
    double worst = 0, scale = 0;
    const json::Value &want = *c.get_array("first_logits");
    for (size_t i = 0; i < want.arr.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(logits[i]) - want.arr[i].num));
      scale = std::max(scale, std::fabs(want.arr[i].num));
    }
    char line[256];
    std::snprintf(line, sizeof line, "%s: prompt of %zu rows, first code-0 logits: max |ours - reference| %.3g = %.3g of the largest (%.3g s)", name.c_str(),
                  prompt.size(), worst, worst / scale, seconds_since(t0));
    expect(worst <= kLogitTolerance * scale, line);
  }

  const json::Value &codes = *c.get_array("codes"), &tops = *c.get_array("top_logits");
  const tts::Code0Rules rules{.repetition_penalty = penalty, .min_frames = 2};
  std::vector<int32_t> generated;
  int code_mismatches = 0;
  double worst_share = 0;
  for (size_t f = 0; f < codes.arr.size(); ++f) {
    const std::vector<int32_t> want = ints(codes.arr[f]);
    code_mismatches += tts::greedy_code0(cfg, logits, generated, rules) != want[0];
    const tts::SpeechRef::Frame frame = ref.step(want[0], [&](int group, std::span<const float> l) {
      code_mismatches += tts::argmax(l) != want[static_cast<size_t>(group)];
      return want[static_cast<size_t>(group)];
    });
    generated.push_back(want[0]);
    logits = frame.next_logits;
    const Gap g = top_gap(logits, tops.arr[f + 1]);
    worst_share = std::max(worst_share, g.worst / g.scale);
  }
  const bool ends = tts::greedy_code0(cfg, logits, generated, rules) == cfg.codec.eos;
  char line[256];
  std::snprintf(line, sizeof line, "%s: %zu frames teacher-forced: %d of %zu greedy codes differ; top code-0 logits within %.3g of the largest; eos after the last (%.1f s)",
                name.c_str(), codes.arr.size(), code_mismatches, codes.arr.size() * static_cast<size_t>(cfg.code_groups), worst_share, seconds_since(t0));
  expect(code_mismatches == 0 && worst_share <= kLogitTolerance && ends, line);
}

}  // namespace

int main() {
  const char *env = std::getenv("XEN_TEST_MODEL_QWEN3_TTS");
  const char *home = std::getenv("HOME");
  const std::string dir = env ? env : std::string(home ? home : "") + "/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign";
  if (!fs::exists(dir + "/config.json")) {
    std::printf("[SKIP] qwen3_tts speech: %s not present\n", dir.c_str());
    return 0;
  }
  std::ifstream gf(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen3_tts_speech_golden.json");
  std::stringstream ss;
  ss << gf.rdbuf();
  json::Value g;
  std::string err;
  if (!json::parse(ss.str(), g, &err)) {
    std::printf("[FAIL] golden: %s\n", err.c_str());
    return 1;
  }
  const tts::Config cfg = tts::Config::parse(xenithium::model::ModelConfig::load(dir));
  const auto t0 = std::chrono::steady_clock::now();
  tts::SpeechRef ref(cfg, xenithium::model::Checkpoint::open(dir), static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
  std::printf("speech reference loaded in %.1f s\n", seconds_since(t0));
  const double penalty = g.get_object("generate_kwargs")->get("repetition_penalty")->num;
  for (const json::Value &c : g.get_array("cases")->arr) run_case(cfg, ref, c, penalty);
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
