// Host gate of the WAV / PCM writer (util/wav.hpp): the 44-byte header's fields, the sample rounding and clamping.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "xenithium/util/wav.hpp"

namespace {

int g_fail = 0;

void expect(bool ok, const char *what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  g_fail += !ok;
}

uint32_t u32(const std::string &s, size_t at) {
  uint32_t v = 0;
  for (int i = 3; i >= 0; --i) v = v << 8 | static_cast<uint8_t>(s[at + static_cast<size_t>(i)]);
  return v;
}

uint16_t u16(const std::string &s, size_t at) { return static_cast<uint16_t>(static_cast<uint8_t>(s[at]) | static_cast<uint8_t>(s[at + 1]) << 8); }
int16_t sample(const std::string &s, size_t i) { return static_cast<int16_t>(u16(s, i * 2)); }

}  // namespace

int main() {
  const std::vector<float> x = {0.f, 1.f, -1.f, 2.f, -3.f, 0.5f, -0.25f, 1.f / 32767.f * 0.49f};
  const std::string wav = xenithium::util::wav_pcm16(x, 24000);
  expect(wav.size() == 44 + x.size() * 2, "the file is the 44-byte header plus 2 bytes per sample");
  expect(wav.compare(0, 4, "RIFF") == 0 && wav.compare(8, 8, "WAVEfmt ") == 0 && wav.compare(36, 4, "data") == 0, "RIFF, WAVE, fmt and data tags in place");
  expect(u32(wav, 4) == wav.size() - 8, "the RIFF size counts the bytes after its field");
  expect(u32(wav, 16) == 16 && u16(wav, 20) == 1 && u16(wav, 22) == 1, "a 16-byte PCM fmt chunk, one channel");
  expect(u32(wav, 24) == 24000 && u32(wav, 28) == 48000 && u16(wav, 32) == 2 && u16(wav, 34) == 16, "24 kHz, 48,000 bytes a second, 2-byte frames, 16 bits");
  expect(u32(wav, 40) == x.size() * 2, "the data size");

  const std::string pcm = xenithium::util::pcm16(x);
  expect(pcm == wav.substr(44), "pcm16 is the WAV's data");
  expect(sample(pcm, 0) == 0 && sample(pcm, 1) == 32767 && sample(pcm, 2) == -32767, "0, 1 and -1 map to 0 and the symmetric full scale");
  expect(sample(pcm, 3) == 32767 && sample(pcm, 4) == -32767, "values outside [-1, 1] are clamped");
  expect(sample(pcm, 5) == 16384 && sample(pcm, 6) == -8192 && sample(pcm, 7) == 0, "x 32767 rounded to the nearest step");
  std::printf("%s\n", g_fail ? "FAILED" : "OK");
  return g_fail ? 1 : 0;
}
