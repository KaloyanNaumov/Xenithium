// xenithium-probe qwen3tts --model DIR [--iters I]: the Qwen3-TTS talker + code predictor on card 0 (SpeechModel), ms
// per frame at 1 / 4 / 8 sequences, and where a frame's time goes: the code predictor's 15 passes (each ends with its
// logits on the host for the pick) and the talker's call. Greedy picks; a prompt of 48 rows per sequence, then 32
// warm-up frames and `iters` timed ones (positions up to ~48 + 32 + iters). Real time: a frame is 80 ms of audio.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "probe.hpp"
#include "xenithium/arch/qwen3_tts/model.hpp"
#include "xenithium/arch/qwen3_tts/speech_ref.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace {

namespace tts = xenithium::arch::qwen3_tts;

constexpr int kPromptRows = 48;
constexpr int kWarmFrames = 32;
constexpr double kFrameAudioMs = 80;  // 12.5 frames per second of audio
constexpr int kMaxSeqs = 8;

double ms_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

}  // namespace

int cmd_qwen3_tts(const std::string &model, int iters) {
  if (model.empty()) {
    std::fprintf(stderr, "qwen3tts: --model DIR (a Qwen3-TTS checkpoint)\n");
    return 2;
  }
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, std::vector<size_t>{0}, false);
  const int64_t context = kPromptRows + kWarmFrames + iters + 1;
  tts::SpeechModel m(fab, model, tts::ModelOptions{.slots = kMaxSeqs, .context = context});
  const tts::Config &c = m.config();
  std::vector<tts::PromptRow> prompt;
  for (int i = 0; i < kPromptRows; ++i) prompt.push_back({.text = static_cast<int32_t>(c.tts_pad), .codec = static_cast<int32_t>(c.codec.pad)});
  std::printf("qwen3tts: talker %d layers, code predictor %d layers x %d passes; greedy; ms per frame over %d frames after %d warm-up\n", c.talker.layers,
              c.predictor.layers, c.code_groups - 1, iters, kWarmFrames);
  std::printf("%4s | %9s %11s %11s | %9s %12s\n", "seqs", "frame ms", "predictor", "talker", "x realtime", "x aggregate");
  for (const int seqs : {1, 4, kMaxSeqs}) {
    std::vector<int> slots;
    for (int s = 0; s < seqs; ++s) {
      m.begin(s);
      m.prefill(s, prompt);
      slots.push_back(s);
    }
    std::vector<float> logits;
    std::vector<int32_t> code0(static_cast<size_t>(seqs)), frames(static_cast<size_t>(seqs * c.code_groups));
    double predictor_ms = 0;
    auto pass_t0 = std::chrono::steady_clock::now();
    const auto pick = [&](int group, int rows, std::span<const float> l, std::span<int32_t> codes) {
      const size_t width = l.size() / static_cast<size_t>(rows);
      for (int r = 0; r < rows; ++r) codes[static_cast<size_t>(r)] = tts::argmax(l.subspan(static_cast<size_t>(r) * width, width));
      if (group == c.code_groups - 1) predictor_ms += ms_since(pass_t0);  // the last pass's logits are on the host
    };
    auto frame = [&]() {
      m.logits(logits);
      const size_t V = static_cast<size_t>(c.talker.vocab);
      for (int s = 0; s < seqs; ++s)  // any codebook entry: the timing does not depend on it
        code0[static_cast<size_t>(s)] = tts::argmax(std::span<const float>(logits.data() + s * V, static_cast<size_t>(c.predictor.vocab)));
      pass_t0 = std::chrono::steady_clock::now();
      m.step(slots, code0, pick, frames);
    };
    for (int f = 0; f < kWarmFrames; ++f) frame();
    predictor_ms = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < iters; ++f) frame();
    const double per_frame = ms_since(t0) / iters, predictor = predictor_ms / iters;
    std::printf("%4d | %9.2f %11.2f %11.2f | %9.2f %12.1f\n", seqs, per_frame, predictor, per_frame - predictor, kFrameAudioMs / per_frame,
                seqs * kFrameAudioMs / per_frame);
  }
  return 0;
}
