// Xenithium · WAV / raw PCM encoding (wav.hpp).
#include "xenithium/util/wav.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xenithium::util {

namespace {

constexpr int kBitsPerSample = 16;
constexpr int kBytesPerSample = kBitsPerSample / 8;
constexpr float kFullScale = 32767.f;   // [-1, 1] -> [-32767, 32767]: symmetric, -32768 never produced
constexpr uint32_t kFmtChunkBytes = 16;  // the PCM fmt chunk
constexpr uint16_t kFormatPcm = 1;
constexpr uint32_t kHeaderBytesAfterSize = 36;  // the RIFF size counts everything after its own field but the data

void put16(std::string &out, uint16_t v) {
  out.push_back(static_cast<char>(v & 0xff));
  out.push_back(static_cast<char>(v >> 8));
}

void put32(std::string &out, uint32_t v) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((v >> shift) & 0xff));
}

}  // namespace

std::string pcm16(std::span<const float> samples) {
  std::string out;
  out.reserve(samples.size() * kBytesPerSample);
  for (const float s : samples) {
    const float x = std::isnan(s) ? 0.f : std::clamp(s, -1.f, 1.f);
    put16(out, static_cast<uint16_t>(static_cast<int16_t>(std::lrint(x * kFullScale))));
  }
  return out;
}

std::string wav_pcm16(std::span<const float> samples, int sample_rate, int channels) {
  if (sample_rate <= 0 || channels <= 0) throw std::invalid_argument("wav: sample rate " + std::to_string(sample_rate) + ", channels " + std::to_string(channels));
  const uint64_t data_bytes = samples.size() * kBytesPerSample;
  if (data_bytes > UINT32_MAX - kHeaderBytesAfterSize) throw std::invalid_argument("wav: " + std::to_string(samples.size()) + " samples do not fit a WAV file");
  std::string out = "RIFF";
  put32(out, static_cast<uint32_t>(kHeaderBytesAfterSize + data_bytes));
  out += "WAVEfmt ";
  put32(out, kFmtChunkBytes);
  put16(out, kFormatPcm);
  put16(out, static_cast<uint16_t>(channels));
  put32(out, static_cast<uint32_t>(sample_rate));
  put32(out, static_cast<uint32_t>(sample_rate * channels * kBytesPerSample));  // bytes per second
  put16(out, static_cast<uint16_t>(channels * kBytesPerSample));                // block align
  put16(out, kBitsPerSample);
  out += "data";
  put32(out, static_cast<uint32_t>(data_bytes));
  out += pcm16(samples);
  return out;
}

}  // namespace xenithium::util
