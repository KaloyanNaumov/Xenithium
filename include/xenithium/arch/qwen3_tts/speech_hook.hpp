// Xenithium · Qwen3-TTS's speech hook (server::SpeechHook): the voice-design prompt of a request, and the codec
// decoder turning an utterance's frames into samples while the talker goes on.
//
// The decoder runs on one thread of its own, in order over every utterance's work: frames gather per utterance and are
// decoded in runs that grow (kFirstRunFrames, doubling to kLastRunFrames), so a client hears the first audio after a
// short run while later runs pay the per-run launches and tail copies over more frames. Each run is
// CodecDecoder::decode_next on the utterance's own CodecStream, which carries the history between runs and gives the
// whole decode's samples bit for bit, so where the runs fall changes nothing a client hears.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <span>
#include <thread>
#include <variant>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"
#include "xenithium/arch/qwen3_tts/codec.hpp"
#include "xenithium/server/speech.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace xenithium::arch::qwen3_tts {

// An utterance's runs of frames: the first this long, each next one twice the last, up to the last size. Runs stop
// growing at 64 frames: a run's fixed cost is then spread thin, and runs of 128 cost no less a frame while holding the
// card twice as long beside the steps.
inline constexpr int kFirstRunFrames = 16, kLastRunFrames = 64;

class CodecSpeechHook final : public server::SpeechHook {
 public:
  // `codec` and `tok` outlive the hook. Starts the decoder's thread.
  CodecSpeechHook(const Config &c, CodecDecoder &codec, const text::Tokenizer &tok);
  ~CodecSpeechHook() override;
  CodecSpeechHook(const CodecSpeechHook &) = delete;
  CodecSpeechHook &operator=(const CodecSpeechHook &) = delete;

  [[nodiscard]] std::variant<std::vector<int32_t>, server::SpeechRefusal> prompt(const server::SpeechRequest &r) const override;
  [[nodiscard]] int sample_rate() const override;
  [[nodiscard]] int samples_per_frame() const override;
  [[nodiscard]] int max_frames() const override;
  void set_deliver(Deliver deliver) override;
  void open(uint64_t id) override;
  void push(uint64_t id, std::span<const int32_t> frame) override;
  void finish(uint64_t id) override;
  void drop(uint64_t id) override;

 private:
  struct Op {
    enum class Kind : uint8_t { open, push, finish, drop } kind = Kind::open;
    uint64_t id = 0;
    std::vector<int32_t> frame{};
  };
  struct Utterance {
    CodecStream stream;           // opened at the first run: an utterance waiting for its slot holds no state
    std::vector<int32_t> codes;   // [frames not decoded yet][code groups]
    int frames = 0, decoded = 0;
    int next_run = kFirstRunFrames;
  };

  void post(Op op);
  void loop();
  void run(const Op &op);
  // The frames of `u` not decoded yet, as one run of samples.
  [[nodiscard]] std::vector<float> decode_rest(Utterance &u);
  void give(Audio a);

  const Config &c_;
  CodecDecoder &codec_;
  const text::Tokenizer &tok_;
  std::mutex mu_;  // ops_ and stopping_
  std::condition_variable cv_;
  std::deque<Op> ops_;
  bool stopping_ = false;
  std::map<uint64_t, Utterance> live_;  // the decoder thread's own
  std::mutex deliver_mu_;               // held while the server's receiver runs (set_deliver waits for it)
  Deliver deliver_;
  std::thread thread_;  // last: started once everything above exists
};

}  // namespace xenithium::arch::qwen3_tts
