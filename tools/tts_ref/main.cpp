// xenithium-tts-ref: speech from text on the host, through the Qwen3-TTS host references (the talker + code predictor
// of arch qwen3_tts, then its codec decoder): greedy codes, as the reference generates with do_sample and
// subtalker_dosample false. Slow (seconds per second of audio on a desktop CPU) and exact: the truth a card's run is
// compared with, and a way to hear what the checkpoint says without a card.
//   xenithium-tts-ref MODEL_DIR --text TEXT [--instruct TEXT] [--language NAME|auto] [--out FILE.wav]
//                     [--codes-out FILE.i32] [--max-frames N] [--threads N]
// --codes-out writes the frames' codes, int32 [frames][code groups]. Exit status: 0 = written, 1 = a failure on the
// way, 2 = usage.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/codec_ref.hpp"
#include "xenithium/arch/qwen3_tts/prompt.hpp"
#include "xenithium/arch/qwen3_tts/speech_ref.hpp"
#include "xenithium/core/engine.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/wav.hpp"

namespace tts = xenithium::arch::qwen3_tts;

namespace {

constexpr int kDefaultMaxFrames = 1500;  // two minutes of audio at 12.5 frames per second

struct Args {
  std::string model, text, instruct, language = "auto", out = "speech.wav", codes_out;
  int max_frames = kDefaultMaxFrames;
  int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
};

void usage() {
  std::fprintf(stderr,
               "usage: xenithium-tts-ref MODEL_DIR --text TEXT [--instruct TEXT] [--language NAME|auto] [--out FILE.wav]\n"
               "                         [--codes-out FILE.i32] [--max-frames N] [--threads N]\n");
}

std::optional<Args> parse_args(int argc, char **argv) {
  if (argc < 2 || argv[1][0] == '-') return std::nullopt;
  Args a;
  a.model = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) return std::nullopt;
    const std::string value = argv[++i];
    if (flag == "--text") a.text = value;
    else if (flag == "--instruct") a.instruct = value;
    else if (flag == "--language") a.language = value;
    else if (flag == "--out") a.out = value;
    else if (flag == "--codes-out") a.codes_out = value;
    else if (flag == "--max-frames") a.max_frames = std::stoi(value);
    else if (flag == "--threads") a.threads = std::stoi(value);
    else return std::nullopt;
  }
  if (a.text.empty() || a.max_frames <= 0 || a.threads <= 0) return std::nullopt;
  return a;
}

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

bool write_file(const std::string &path, const char *data, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(data, static_cast<std::streamsize>(bytes));
  return static_cast<bool>(f);
}

// Greedy frames until code 0 is eos or max_frames: [frames][code groups].
std::vector<int32_t> generate_codes(const tts::Config &cfg, tts::SpeechRef &ref, std::span<const tts::PromptRow> prompt, const tts::Code0Rules &rules, int max_frames) {
  std::vector<float> logits = ref.prefill(prompt);
  std::vector<int32_t> generated, codes;
  while (static_cast<int>(generated.size()) < max_frames) {
    const int32_t code0 = tts::greedy_code0(cfg, logits, generated, rules);
    if (code0 == cfg.codec.eos) break;
    tts::SpeechRef::Frame f = ref.step(code0, [](int, std::span<const float> l) { return tts::argmax(l); });
    generated.push_back(code0);
    codes.insert(codes.end(), f.codes.begin(), f.codes.end());
    logits = std::move(f.next_logits);
  }
  return codes;
}

int run(const Args &a) {
  const auto t0 = std::chrono::steady_clock::now();
  const tts::Config cfg = tts::Config::parse(xenithium::model::ModelConfig::load(a.model));
  xenithium::text::Tokenizer tok;
  std::string err;
  if (!tok.load(a.model, err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  xenithium::core::SamplingParams defaults;
  if (!xenithium::core::load_generation_defaults(a.model, defaults, err)) {
    std::fprintf(stderr, "generation_config.json: %s\n", err.c_str());
    return 1;
  }
  const std::vector<int32_t> speech = tok.encode(tts::speech_text(a.text));
  const std::vector<int32_t> instruct = a.instruct.empty() ? std::vector<int32_t>{} : tok.encode(tts::instruct_text(a.instruct));
  const std::vector<tts::PromptRow> prompt = tts::voice_design_prompt(cfg, speech, instruct, tts::language_id(cfg, a.language));

  tts::SpeechRef ref(cfg, xenithium::model::Checkpoint::open(a.model), a.threads);
  std::printf("loaded in %.1f s; prompt of %zu rows\n", seconds_since(t0), prompt.size());
  const auto t_gen = std::chrono::steady_clock::now();
  const tts::Code0Rules rules{.repetition_penalty = defaults.repetition_penalty, .min_frames = 2};
  const std::vector<int32_t> codes = generate_codes(cfg, ref, prompt, rules, a.max_frames);
  const int frames = static_cast<int>(codes.size()) / cfg.code_groups;
  std::printf("%d frames in %.1f s\n", frames, seconds_since(t_gen));
  if (frames == 0) {
    std::fprintf(stderr, "the model ended before the first frame\n");
    return 1;
  }
  if (!a.codes_out.empty() && !write_file(a.codes_out, reinterpret_cast<const char *>(codes.data()), codes.size() * sizeof(int32_t))) {
    std::fprintf(stderr, "cannot write %s\n", a.codes_out.c_str());
    return 1;
  }

  const auto t_dec = std::chrono::steady_clock::now();
  const tts::CodecDecoderRef codec(cfg.codec_decoder, xenithium::model::Checkpoint::open(cfg.codec_dir));
  const std::vector<float> wav = codec.decode(codes, frames, a.threads);
  const std::string file = xenithium::util::wav_pcm16(wav, cfg.codec_decoder.sample_rate);
  if (!write_file(a.out, file.data(), file.size())) {
    std::fprintf(stderr, "cannot write %s\n", a.out.c_str());
    return 1;
  }
  const double audio_s = static_cast<double>(wav.size()) / cfg.codec_decoder.sample_rate;
  std::printf("decoded in %.1f s: %s, %.2f s of audio at %d Hz (%.1f s in all)\n", seconds_since(t_dec), a.out.c_str(), audio_s, cfg.codec_decoder.sample_rate,
              seconds_since(t0));
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  const std::optional<Args> a = parse_args(argc, argv);
  if (!a) {
    usage();
    return 2;
  }
  try {
    return run(*a);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "xenithium-tts-ref: %s\n", e.what());
    return 1;
  }
}
