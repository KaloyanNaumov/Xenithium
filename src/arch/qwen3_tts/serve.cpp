// Xenithium · the qwen3_tts serving backend: Qwen3-TTS on one card. The talker and code predictor run on the batch
// engine (SpeechStepModel, the card's compute queue); the codec decoder runs beside them on a queue of its own, driven
// by the speech hook's thread (CodecSpeechHook), so the steps and the decodes of the utterances overlap.
#include "xenithium/arch/qwen3_tts/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/codec.hpp"
#include "xenithium/arch/qwen3_tts/model.hpp"
#include "xenithium/arch/qwen3_tts/speech_hook.hpp"
#include "xenithium/arch/qwen3_tts/step_model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

// Talker positions a request may need beyond its frames: its prompt rows (the API's 4,096-byte input is at most one
// row a byte, plus the instruction and the control rows) - the context's share the prompt takes.
constexpr int64_t kPromptRows = 4096;
// The warm-up's utterance: a short greedy request through the engine, then one run of the decoder.
constexpr int kWarmFrames = 8;
constexpr const char *kWarmText = "Hello.";
// No event times on the compute queue: nothing here reads them, and a profiled queue stamps every launch, which costs
// host time on each of a frame's ~1,200 launches (the code predictor's 15 passes sit between host round trips).
constexpr bool kQueueProfiling = false;

[[nodiscard]] double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// XEN_CODEC_CONV (the catalog takes only its two values) as the decoder's option.
[[nodiscard]] CodecOptions codec_options(const serve::Options &o) {
  return CodecOptions{.threads = o.threads, .conv = o.codec_conv == "bf16" ? CodecConvNumerics::bf16 : CodecConvNumerics::fp32};
}

class SpeechBackend final : public serve::Backend {
 public:
  SpeechBackend(const serve::Options &o, const model::ModelConfig &cfg)
      : config_(Config::parse(cfg)),
        loader_(l0::Loader::open()),
        ranks_(serve::cards_for(loader_, 1, o.cards, "qwen3_tts", true)),
        fab_(loader_, ranks_, kQueueProfiling),
        codec_queue_(fab_.card_context(0), fab_.device(0), Fabric::queue_props(false)) {
    const auto t0 = std::chrono::steady_clock::now();
    model_ = std::make_unique<SpeechModel>(fab_, cfg.dir(), model_options(o, config_));
    adapter_ = std::make_unique<SpeechStepModel>(*model_);
    const double model_s = seconds_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    codec_ = std::make_unique<CodecDecoder>(fab_, codec_queue_, config_.codec_dir, config_.codec_decoder, codec_options(o));
    std::fprintf(stderr, "server: qwen3_tts loaded in %.1fs (talker + code predictor %.1fs, codec decoder %.1fs, %s convs), card %zu, slots=%d, ctx=%lld\n",
                 seconds_since(t0), model_s, seconds_since(t1), o.codec_conv.c_str(), ranks_.front(), model_->options().slots,
                 static_cast<long long>(model_->options().context));
  }

  core::StepModel &step_model() override { return *adapter_; }
  int64_t vocab() const override { return config_.talker.vocab; }
  double prefill_part_ms() const override { return 0; }
  void drain() override {
    fab_.drain();
    codec_queue_.wait();
  }
  server::SpeechHook *speech() override { return hook_.get(); }
  std::vector<int32_t> eos_ids() const override { return {static_cast<int32_t>(config_.codec.eos)}; }
  std::vector<server::Device> devices() const override { return serve::devices_of(loader_, fab_); }
  std::string drafter() const override { return "none"; }

  // The hook needs the tokenizer (the prompt's text track), which the server hands over here.
  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warmup) override {
    hook_ = std::make_unique<CodecSpeechHook>(config_, *codec_, tok);
    if (!warmup) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto prompt = hook_->prompt(server::SpeechRequest{.input = kWarmText});
    core::WarmRequest req{.prompt = std::get<std::vector<int32_t>>(prompt), .params = {}};
    req.params.temperature = 0.0f;
    req.params.max_tokens = kWarmFrames;
    engine.warm_up({{req}});
    const std::vector<int32_t> codes(static_cast<size_t>(kWarmFrames) * config_.codec_decoder.quantizers, 0);
    const std::vector<float> samples = codec_->decode(codes, kWarmFrames);
    std::fprintf(stderr, "server: qwen3_tts warm-up done in %.1fs (%zu samples decoded)\n", seconds_since(t0), samples.size());
  }

 private:
  static ModelOptions model_options(const serve::Options &o, const Config &c) {
    const int64_t frames = CodecOptions{}.max_positions;  // the decoder's longest utterance
    return ModelOptions{.slots = o.slots,
                        .context = std::min({o.context, static_cast<int64_t>(c.talker.max_positions), frames + kPromptRows}),
                        .threads = o.threads};
  }

  Config config_;
  l0::Loader loader_;
  std::vector<size_t> ranks_;
  Fabric fab_;
  sycl::queue codec_queue_;  // the decoder's own in-order queue on the card
  std::unique_ptr<SpeechModel> model_;
  std::unique_ptr<SpeechStepModel> adapter_;
  std::unique_ptr<CodecDecoder> codec_;
  std::unique_ptr<CodecSpeechHook> hook_;  // declared last: its thread stops before the decoder goes
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {
      .name = "qwen3_tts",
      .archs = {"qwen3_tts"},
      .open = [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> {
        return std::make_unique<SpeechBackend>(o, cfg);
      },
      .demand = nullptr,
      .lora_archs = {},
  };
}

}  // namespace xenithium::arch::qwen3_tts
