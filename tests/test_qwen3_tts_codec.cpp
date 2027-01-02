// Host gate of the Qwen3-TTS codec decoder's host reference (arch qwen3_tts, CodecDecoderRef): the reference's own
// decode of 89 frames (two utterances' codes back to back, past the transformer's 72-position window;
// tests/data/qwen3_tts_codec_golden.json: every stage's shape, RMS and strided values, made by the reference package
// in float32 on the CPU) against ours on the real speech tokenizer, stage by stage; the decode does not depend on the
// thread count. Skipped without the checkpoint (XEN_TEST_MODEL_QWEN3_TTS overrides the folder).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/codec_ref.hpp"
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

// The reference's float32 decode against the double-sum host reference: its own rounding stays well inside this
// share of the stage's RMS (measured: at most 3.7e-5, the last upsampling block's output; 1.0e-5 on the waveform).
constexpr double kStageTolerance = 1e-4;
constexpr int kThreads = 16;

struct Stage {
  std::vector<int64_t> shape;
  int channels = 0, time = 0;
  std::vector<float> values;
};

}  // namespace

int main() {
  const char *env = std::getenv("XEN_TEST_MODEL_QWEN3_TTS");
  const char *home = std::getenv("HOME");
  const std::string dir = env ? env : std::string(home ? home : "") + "/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign";
  if (!fs::exists(dir + "/config.json")) {
    std::printf("[SKIP] qwen3_tts codec: %s not present\n", dir.c_str());
    return 0;
  }
  std::ifstream gf(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen3_tts_codec_golden.json");
  std::stringstream ss;
  ss << gf.rdbuf();
  json::Value g;
  std::string err;
  if (!json::parse(ss.str(), g, &err)) {
    std::printf("[FAIL] golden: %s\n", err.c_str());
    return 1;
  }
  const int frames = static_cast<int>(g.get("frames")->num);
  std::vector<int32_t> codes;
  for (const json::Value &frame : g.get_array("codes")->arr)
    for (const json::Value &code : frame.arr) codes.push_back(static_cast<int32_t>(code.num));

  const tts::Config cfg = tts::Config::parse(xenithium::model::ModelConfig::load(dir));
  const tts::CodecDecoderRef codec(cfg.codec_decoder, xenithium::model::Checkpoint::open(cfg.codec_dir));
  std::map<std::string, Stage, std::less<>> ours;
  const std::vector<float> wav = codec.decode(codes, frames, kThreads, [&](std::string_view name, int channels, int time, std::span<const float> v) {
    ours[std::string(name)] = Stage{{channels, time}, channels, time, {v.begin(), v.end()}};
  });
  expect(wav.size() == static_cast<size_t>(frames) * cfg.codec_decoder.samples_per_frame,
         "codec: " + std::to_string(frames) + " frames give " + std::to_string(wav.size()) + " samples (1920 per frame)");

  for (const json::Value &st : g.get_array("stages")->arr) {
    const std::string name = *st.get_string("name");
    const auto it = ours.find(name);
    if (it == ours.end()) {
      expect(false, "codec stage " + name + ": produced");
      continue;
    }
    const Stage &o = it->second;
    const json::Value &shape = *st.get_array("shape");
    const bool shape_ok = shape.arr.size() == 2 && static_cast<int>(shape.arr[0].num) == o.channels && static_cast<int>(shape.arr[1].num) == o.time;
    const double rms = st.get("rms")->num;
    const size_t stride = static_cast<size_t>(st.get("stride")->num);
    double worst = 0;
    size_t at = 0;
    for (const json::Value &v : st.get_array("values")->arr) {
      if (at >= o.values.size()) break;
      worst = std::max(worst, std::fabs(static_cast<double>(o.values[at]) - v.num));
      at += stride;
    }
    char line[256];
    std::snprintf(line, sizeof line, "codec stage %-16s [%d x %d]: max |ours - reference| %.3g = %.3g of its RMS %.4g", name.c_str(), o.channels, o.time, worst,
                  rms > 0 ? worst / rms : 0.0, rms);
    expect(shape_ok && worst <= kStageTolerance * std::max(rms, 1e-12), line);
  }

  // The same decode on one thread gives the same bits (on the first frames: a whole one-thread decode takes a minute).
  constexpr int kThreadCheckFrames = 12;
  const std::span<const int32_t> head(codes.data(), static_cast<size_t>(kThreadCheckFrames) * cfg.codec_decoder.quantizers);
  expect(codec.decode(head, kThreadCheckFrames, 1) == codec.decode(head, kThreadCheckFrames, kThreads),
         "codec: one thread and 16 threads give the same samples");

  // The chunking's safety condition, measured on the network rather than derived: change one code of the first frame
  // and see how far into the waveform the change reaches. A chunk that keeps frames from `first` on must carry at
  // least that many frames of history, or its first samples are computed without inputs they depend on. The golden's
  // 89 frames cannot show the whole reach (the transformer's eight layers give ~580), so this proves the lower bound
  // and the arch's walk over the ops (codec_left_context) the rest.
  std::vector<int32_t> perturbed = codes;
  perturbed[0] = perturbed[0] == 7 ? 8 : 7;  // a different code in the same book
  const std::vector<float> other = codec.decode(perturbed, frames, kThreads);
  size_t last_diff = 0;
  for (size_t i = 0; i < wav.size(); ++i)
    if (std::memcmp(&wav[i], &other[i], sizeof(float)) != 0) last_diff = i;
  const int measured = static_cast<int>(last_diff / cfg.codec_decoder.samples_per_frame) + 1;  // frames a change reached
  const int given = tts::codec_left_context(cfg.codec_decoder);
  const auto &d = cfg.codec_decoder;
  const int layers_only = d.layers * (d.sliding_window - 1);  // the reach of the stacked windows alone
  const int generous = layers_only + (tts::kPreConvKernel - 1) + 2 * (tts::kConvNextKernel - 1) + 5 * (tts::kWaveConvKernel - 1) * 9 + 8;
  char line[256];
  std::snprintf(line, sizeof line,
                "codec: a frame-0 code changed samples up to frame %d (the decode's horizon), and the window alone needs "
                "%d; the arch gives %d frames of history (the convolutional part alone %d, under %d)",
                measured - 1, layers_only, given, tts::codec_deep_context(cfg.codec_decoder), generous);
  expect(measured <= given && layers_only <= given && given <= generous, line);

  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
