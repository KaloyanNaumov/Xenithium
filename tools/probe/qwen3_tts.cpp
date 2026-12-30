// xenithium-probe qwen3tts --model DIR [--iters I]: the Qwen3-TTS talker + code predictor on card 0 (SpeechModel), ms
// per frame at 1 / 4 / 8 sequences in three forms of picking codes 1 ..: on the card greedy and sampled (temperature
// 0.9, top-k 50: the reference's defaults; the served form, no host round trip between the code predictor's 15
// passes), and on the host greedy (each pass's logits copied out for the pick: the gates' form). Each form runs its
// own sequences (a prompt of 48 rows each), and the forms take turns in blocks of kBlockFrames frames, so the card's
// clock drifts alike for all three: 32 warm-up frames, then `iters` timed ones per form (positions up to
// ~48 + 32 + iters). Code 0 is the greedy one. Real time: a frame is 80 ms of audio.
#include <algorithm>
#include <array>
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
constexpr int kBlockFrames = 8;  // frames a form runs before the next form's turn
constexpr double kFrameAudioMs = 80;  // 12.5 frames per second of audio
constexpr int kMaxSeqs = 8;
constexpr int kForms = 3;  // card greedy, card sampled, host greedy
constexpr tts::CodeSampling kReferenceSampling{.temperature = 0.9f, .top_k = 50, .top_p = 1, .seed = 1};  // generation_config.json

double ms_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

}  // namespace

int cmd_qwen3_tts(const std::string &model, int iters) {
  if (model.empty()) {
    std::fprintf(stderr, "qwen3tts: --model DIR (a Qwen3-TTS checkpoint)\n");
    return 2;
  }
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, std::vector<size_t>{0}, false);
  const int64_t context = kPromptRows + kWarmFrames + iters + kBlockFrames + 1;
  tts::SpeechModel m(fab, model, tts::ModelOptions{.slots = kForms * kMaxSeqs, .context = context});
  const tts::Config &c = m.config();
  std::vector<tts::PromptRow> prompt;
  for (int i = 0; i < kPromptRows; ++i) prompt.push_back({.text = static_cast<int32_t>(c.tts_pad), .codec = static_cast<int32_t>(c.codec.pad)});
  std::printf("qwen3tts: talker %d layers, code predictor %d layers x %d passes; ms per frame over %d frames after %d warm-up, forms in turns of %d\n",
              c.talker.layers, c.predictor.layers, c.code_groups - 1, iters, kWarmFrames, kBlockFrames);
  std::printf("%4s | %11s %12s %11s | %9s %12s\n", "seqs", "card greedy", "card sampled", "host greedy", "x realtime", "x aggregate");
  const tts::SpeechModel::CodePick host_argmax = [](int, int rows, std::span<const float> l, std::span<int32_t> codes) {
    const size_t width = l.size() / static_cast<size_t>(rows);
    for (int r = 0; r < rows; ++r) codes[static_cast<size_t>(r)] = tts::argmax(l.subspan(static_cast<size_t>(r) * width, width));
  };
  for (const int seqs : {1, 4, kMaxSeqs}) {
    std::array<std::vector<int>, kForms> slots;
    for (int form = 0; form < kForms; ++form)
      for (int s = 0; s < seqs; ++s) {
        const int slot = form * kMaxSeqs + s;
        m.begin(slot);
        m.prefill(slot, prompt);
        slots[static_cast<size_t>(form)].push_back(slot);
      }
    std::array<std::vector<float>, kForms> logits;
    for (int form = 0; form < kForms; ++form) m.logits(logits[static_cast<size_t>(form)]);  // the last prefill's: any codebook entry will do
    std::vector<int32_t> code0(static_cast<size_t>(seqs)), frames(static_cast<size_t>(seqs * c.code_groups));
    const std::vector<tts::CodeDraw> greedy(static_cast<size_t>(seqs));  // inv_t 0: the largest logit
    std::vector<tts::CodeDraw> sampled(static_cast<size_t>(seqs), tts::code_draw(kReferenceSampling));
    std::array<int, kForms> done{};
    std::array<double, kForms> ms{};
    // one frame of `form`: code 0 from its last logits (the timing does not depend on it), then the step
    auto frame = [&](int form) {
      const std::vector<float> &l = logits[static_cast<size_t>(form)];
      const size_t V = static_cast<size_t>(c.talker.vocab), rows = l.size() / V;
      for (int s = 0; s < seqs; ++s)
        code0[static_cast<size_t>(s)] = tts::argmax(std::span<const float>(l.data() + std::min<size_t>(static_cast<size_t>(s), rows - 1) * V, static_cast<size_t>(c.predictor.vocab)));
      const std::vector<int> &sl = slots[static_cast<size_t>(form)];
      if (form == 0) m.step(sl, code0, greedy, frames);
      if (form == 1) {
        for (tts::CodeDraw &d : sampled) d.draw = static_cast<uint64_t>(done[1]) * static_cast<uint64_t>(c.code_groups);
        m.step(sl, code0, sampled, frames);
      }
      if (form == 2) m.step(sl, code0, host_argmax, frames);
      m.logits(logits[static_cast<size_t>(form)]);
      ++done[static_cast<size_t>(form)];
    };
    for (int f = 0; f < kWarmFrames; ++f)
      for (int form = 0; form < kForms; ++form) frame(form);
    for (int block = 0; block < iters; block += kBlockFrames)
      for (int form = 0; form < kForms; ++form) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int f = block; f < std::min(iters, block + kBlockFrames); ++f) frame(form);
        ms[static_cast<size_t>(form)] += ms_since(t0);
      }
    for (double &v : ms) v /= iters;
    std::printf("%4d | %11.2f %12.2f %11.2f | %9.2f %12.1f\n", seqs, ms[0], ms[1], ms[2], kFrameAudioMs / ms[1], seqs * kFrameAudioMs / ms[1]);
  }
  return 0;
}
