// Xenithium · speech output, the server's side: a model whose engine steps produce frames of audio codes
// (core::StepModel::frame_width > 0) answers POST /v1/audio/speech. The server parses the request (here), asks the
// model's SpeechHook for the prompt, runs it on the batch engine like any request, and hands the frames each event
// carries to the hook's decoder, which turns them into samples on its own thread and gives them back. The arch owns
// both the prompt (its own encoding of text and voice) and the decoder; the server owns HTTP.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::server {

// What the response body holds: a WAV file (16-bit PCM, sent whole once the utterance is decoded, its sizes exact),
// or the bare 16-bit little-endian samples (sent as they are decoded, in HTTP chunks).
enum class AudioFormat : uint8_t { wav, pcm };

// POST /v1/audio/speech, checked. The request's sampling fields are the extension the text routes take (the API itself
// has none); absent = the model's generation_config.json defaults.
struct SpeechRequest {
  std::string input{};         // the text to speak, 1 .. kMaxSpeechInputChars bytes
  std::string instructions{};  // the voice, described in words; empty = the model's own choice
  std::string language = "auto";
  AudioFormat format = AudioFormat::wav;
  std::optional<float> temperature{}, top_p{};
  std::optional<int32_t> top_k{};
  std::optional<uint64_t> seed{};
  // The longest audio to make (an extension): the utterance stops after the frames that fill it, as a text request
  // stops at max_tokens. Absent: the decoder's own limit (SpeechHook::max_frames).
  std::optional<double> max_duration_s{};
};

// The API's own limit on `input` (bytes of UTF-8).
inline constexpr size_t kMaxSpeechInputChars = 4096;
// The API's own limit on `max_duration` (seconds): an hour; a model's decoder limit is usually shorter.
inline constexpr double kMaxSpeechDurationSeconds = 3600;

// Why a request is refused with 400: the message and the field at fault.
struct SpeechRefusal {
  std::string message;
  std::string param;
};

// The request a body states, or why it is refused: a field of the wrong type, an empty or too long input, a format
// other than wav / pcm, a speed other than 1, stream_format "sse" (only "audio"), a max_duration outside (0, an hour].
// `voice` is taken and has no effect:
// the speech models served describe the voice in `instructions`, and the API's clients always send one.
[[nodiscard]] std::variant<SpeechRequest, SpeechRefusal> parse_speech_request(const json::Value &body);

// The frames that fill `seconds` of audio at `sample_rate` with `samples_per_frame` a frame: rounded up, so the audio
// is at least that long when the model speaks on, and at least one frame.
[[nodiscard]] int64_t frames_for_duration(double seconds, int sample_rate, int samples_per_frame);

// The model's side of speech output, implemented by its serving backend.
class SpeechHook {
 public:
  virtual ~SpeechHook() = default;

  // On a prepare thread: the engine prompt of a request (the model's own encoding), or why it is refused (a language the
  // model does not know).
  [[nodiscard]] virtual std::variant<std::vector<int32_t>, SpeechRefusal> prompt(const SpeechRequest &r) const = 0;
  [[nodiscard]] virtual int sample_rate() const = 0;
  // Samples one frame decodes to: a request's max_duration in frames is its samples over this.
  [[nodiscard]] virtual int samples_per_frame() const = 0;
  // The most frames one utterance may have (the decoder's own limit): the request's token budget, under the context.
  [[nodiscard]] virtual int max_frames() const = 0;

  // One utterance's decoded samples, as the hook's thread produces them: runs in order, `last` on the final one (after
  // finish), or `error` set and nothing more when the decode failed.
  struct Audio {
    uint64_t id = 0;
    std::vector<float> samples{};
    bool last = false;
    std::string error{};
  };
  using Deliver = std::function<void(Audio)>;
  // The server's receiver, set before the first open and cleared (an empty function) when the server goes; called on
  // the hook's thread. Setting it returns only once no call to the previous receiver is running.
  virtual void set_deliver(Deliver deliver) = 0;

  // An utterance's decoder, by the engine request id: opened before its first frame, fed each frame an event carries
  // (Event::frame: frame_width codes), finished when the engine ends the request (its last samples follow), or dropped
  // (the client left, the engine failed): nothing more is delivered for it. Called on the server's loop thread; none
  // may wait for the decode.
  virtual void open(uint64_t id) = 0;
  virtual void push(uint64_t id, std::span<const int32_t> frame) = 0;
  virtual void finish(uint64_t id) = 0;
  virtual void drop(uint64_t id) = 0;
};

}  // namespace xenithium::server
