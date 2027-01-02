// Xenithium · POST /v1/audio/speech's request (speech.hpp).
#include "xenithium/server/speech.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string_view>

namespace xenithium::server {

namespace {

constexpr double kMaxTemperature = 2.0;     // the text routes' range
constexpr double kMaxSeed = 9007199254740992.0;  // 2^53: the integers a JSON number carries exactly
constexpr double kMaxTopK = 1 << 20;

// A field that must be a string when present (null = absent): its text, nullopt when absent, or a refusal.
std::variant<std::optional<std::string>, SpeechRefusal> string_field(const json::Value &body, std::string_view key) {
  const json::Value *v = body.get(key);
  if (!v || v->is_null()) return std::optional<std::string>{};
  if (!v->is_string()) return SpeechRefusal{"'" + std::string(key) + "' must be a string", std::string(key)};
  return std::optional<std::string>{v->str};
}

// A number field in [lo, hi] (open at lo when lo_open): its value, nullopt when absent, or a refusal.
std::variant<std::optional<double>, SpeechRefusal> number_field(const json::Value &body, std::string_view key, double lo, double hi, bool lo_open = false,
                                                                bool integer = false) {
  const json::Value *v = body.get(key);
  if (!v || v->is_null()) return std::optional<double>{};
  const std::string name(key);
  if (!v->is_number() || (integer && v->num != std::floor(v->num)))
    return SpeechRefusal{"'" + name + "' must be " + (integer ? "an integer" : "a number"), name};
  if (v->num > hi || v->num < lo || (lo_open && v->num == lo)) {
    char range[96];
    std::snprintf(range, sizeof range, "%s%g, %g]", lo_open ? "(" : "[", lo, hi);
    return SpeechRefusal{"'" + name + "' must be in " + range, name};
  }
  return std::optional<double>{v->num};
}

}  // namespace

std::variant<SpeechRequest, SpeechRefusal> parse_speech_request(const json::Value &body) {
  SpeechRequest r;
  // input
  auto input = string_field(body, "input");
  if (auto *no = std::get_if<SpeechRefusal>(&input)) return *no;
  const std::optional<std::string> &text = std::get<std::optional<std::string>>(input);
  if (!text || text->empty()) return SpeechRefusal{"'input' must be a non-empty string: the text to speak", "input"};
  if (text->size() > kMaxSpeechInputChars)
    return SpeechRefusal{"'input' is " + std::to_string(text->size()) + " bytes; at most " + std::to_string(kMaxSpeechInputChars), "input"};
  r.input = *text;
  // the voice: instructions describe it; voice is taken and has no effect (see the header)
  for (const std::string_view key : {"instructions", "voice", "language", "response_format", "stream_format"}) {
    auto field = string_field(body, key);
    if (auto *no = std::get_if<SpeechRefusal>(&field)) return *no;
    const std::optional<std::string> &value = std::get<std::optional<std::string>>(field);
    if (!value) continue;
    if (key == "instructions") r.instructions = *value;
    if (key == "language" && !value->empty()) r.language = *value;
    if (key == "response_format") {
      if (*value == "wav") r.format = AudioFormat::wav;
      else if (*value == "pcm") r.format = AudioFormat::pcm;
      else return SpeechRefusal{"response_format '" + *value + "' is not served: wav or pcm (16-bit samples)", "response_format"};
    }
    if (key == "stream_format" && *value != "audio")
      return SpeechRefusal{"stream_format '" + *value + "' is not served: audio (the body is the audio; pcm streams it as decoded)", "stream_format"};
  }
  // the pace is the model's own
  auto speed = number_field(body, "speed", 0.25, 4.0);
  if (auto *no = std::get_if<SpeechRefusal>(&speed)) return *no;
  if (const auto &s = std::get<std::optional<double>>(speed); s && *s != 1.0)
    return SpeechRefusal{"'speed' " + json::python_float_repr(*s) + " is not served: 1 (the model speaks at its own pace)", "speed"};
  // sampling (extensions)
  auto temperature = number_field(body, "temperature", 0, kMaxTemperature);
  auto top_p = number_field(body, "top_p", 0, 1, true);
  auto top_k = number_field(body, "top_k", 0, kMaxTopK, false, true);
  auto seed = number_field(body, "seed", 0, kMaxSeed, false, true);
  auto max_duration = number_field(body, "max_duration", 0, kMaxSpeechDurationSeconds, true);
  for (auto *f : {&temperature, &top_p, &top_k, &seed, &max_duration})
    if (auto *no = std::get_if<SpeechRefusal>(f)) return *no;
  if (const auto &v = std::get<std::optional<double>>(temperature)) r.temperature = static_cast<float>(*v);
  if (const auto &v = std::get<std::optional<double>>(top_p)) r.top_p = static_cast<float>(*v);
  if (const auto &v = std::get<std::optional<double>>(top_k)) r.top_k = static_cast<int32_t>(*v);
  if (const auto &v = std::get<std::optional<double>>(seed)) r.seed = static_cast<uint64_t>(*v);
  r.max_duration_s = std::get<std::optional<double>>(max_duration);
  return r;
}

int64_t frames_for_duration(double seconds, int sample_rate, int samples_per_frame) {
  const double frames = std::ceil(seconds * sample_rate / samples_per_frame);
  return std::max<int64_t>(1, static_cast<int64_t>(frames));
}

}  // namespace xenithium::server
