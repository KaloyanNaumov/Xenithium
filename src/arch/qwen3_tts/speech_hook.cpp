// Xenithium · Qwen3-TTS's speech hook (speech_hook.hpp).
#include "xenithium/arch/qwen3_tts/speech_hook.hpp"

#include <algorithm>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "xenithium/arch/qwen3_tts/prompt.hpp"

namespace xenithium::arch::qwen3_tts {

CodecSpeechHook::CodecSpeechHook(const Config &c, CodecDecoder &codec, const text::Tokenizer &tok)
    : c_(c), codec_(codec), tok_(tok), thread_([this] { loop(); }) {}

CodecSpeechHook::~CodecSpeechHook() {
  {
    std::lock_guard lk(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
  thread_.join();
}

std::variant<std::vector<int32_t>, server::SpeechRefusal> CodecSpeechHook::prompt(const server::SpeechRequest &r) const {
  std::optional<int32_t> language;
  try {
    language = language_id(c_, r.language);
  } catch (const std::invalid_argument &e) {
    return server::SpeechRefusal{e.what(), "language"};
  }
  const std::vector<int32_t> speech = tok_.encode(speech_text(r.input));
  const std::vector<int32_t> instruct = r.instructions.empty() ? std::vector<int32_t>{} : tok_.encode(instruct_text(r.instructions));
  std::vector<int32_t> tokens;
  for (const PromptRow &row : voice_design_prompt(c_, speech, instruct, language)) tokens.push_back(prompt_token(c_, row));
  return tokens;
}

int CodecSpeechHook::sample_rate() const { return codec_.config().sample_rate; }
int CodecSpeechHook::samples_per_frame() const { return codec_.config().samples_per_frame; }
int CodecSpeechHook::max_frames() const { return codec_.options().max_positions; }

void CodecSpeechHook::set_deliver(Deliver deliver) {
  std::lock_guard lk(deliver_mu_);
  deliver_ = std::move(deliver);
}

void CodecSpeechHook::open(uint64_t id) { post({.kind = Op::Kind::open, .id = id}); }
void CodecSpeechHook::push(uint64_t id, std::span<const int32_t> frame) {
  post({.kind = Op::Kind::push, .id = id, .frame = std::vector<int32_t>(frame.begin(), frame.end())});
}
void CodecSpeechHook::finish(uint64_t id) { post({.kind = Op::Kind::finish, .id = id}); }
void CodecSpeechHook::drop(uint64_t id) { post({.kind = Op::Kind::drop, .id = id}); }

void CodecSpeechHook::post(Op op) {
  {
    std::lock_guard lk(mu_);
    ops_.push_back(std::move(op));
  }
  cv_.notify_one();
}

void CodecSpeechHook::loop() {
  while (true) {
    Op op;
    {
      std::unique_lock lk(mu_);
      cv_.wait(lk, [&] { return stopping_ || !ops_.empty(); });
      if (stopping_) return;
      op = std::move(ops_.front());
      ops_.pop_front();
    }
    try {
      run(op);
    } catch (const std::exception &e) {  // the utterance's decode failed: the server answers it, the others go on
      live_.erase(op.id);
      give({.id = op.id, .error = e.what()});
    }
  }
}

void CodecSpeechHook::run(const Op &op) {
  switch (op.kind) {
    case Op::Kind::open:
      live_[op.id] = Utterance{};
      return;
    case Op::Kind::drop:
      live_.erase(op.id);
      return;
    case Op::Kind::push: {
      const auto it = live_.find(op.id);
      if (it == live_.end()) return;  // dropped meanwhile
      Utterance &u = it->second;
      if (static_cast<int>(op.frame.size()) != c_.code_groups)
        throw std::invalid_argument("a frame of " + std::to_string(op.frame.size()) + " codes; the model's frames have " + std::to_string(c_.code_groups));
      if (u.frames >= max_frames())
        throw std::invalid_argument("an utterance past " + std::to_string(max_frames()) + " frames, the decoder's rope table");
      u.codes.insert(u.codes.end(), op.frame.begin(), op.frame.end());
      ++u.frames;
      if (u.frames - u.decoded < u.next_run) return;
      u.next_run = std::min(2 * u.next_run, kLastRunFrames);
      give({.id = op.id, .samples = decode_rest(u)});
      return;
    }
    case Op::Kind::finish: {
      const auto it = live_.find(op.id);
      if (it == live_.end()) return;
      std::vector<float> rest = decode_rest(it->second);
      live_.erase(it);
      give({.id = op.id, .samples = std::move(rest), .last = true});
      return;
    }
  }
}

std::vector<float> CodecSpeechHook::decode_rest(Utterance &u) {
  if (u.frames == u.decoded) return {};
  if (!u.stream.open()) u.stream = codec_.open_stream();
  std::vector<float> samples = codec_.decode_next(u.stream, u.codes, u.frames - u.decoded, codec_.options().chunk_frames);
  u.codes.clear();
  u.decoded = u.frames;
  return samples;
}

void CodecSpeechHook::give(Audio a) {
  std::lock_guard lk(deliver_mu_);
  if (deliver_) deliver_(std::move(a));
}

}  // namespace xenithium::arch::qwen3_tts
