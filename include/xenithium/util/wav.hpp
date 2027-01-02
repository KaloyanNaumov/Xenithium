// Xenithium · a WAV file of 16-bit PCM samples: the audio a speech model returns.
#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace xenithium::util {

// The canonical 44-byte RIFF / WAVE header plus the samples: PCM, 16 bits, `channels` interleaved. Each sample
// in [-1, 1] (values outside are clamped) becomes round(x * 32767).
[[nodiscard]] std::string wav_pcm16(std::span<const float> samples, int sample_rate, int channels = 1);

// The samples alone, little-endian 16-bit (the `pcm` response format).
[[nodiscard]] std::string pcm16(std::span<const float> samples);

}  // namespace xenithium::util
