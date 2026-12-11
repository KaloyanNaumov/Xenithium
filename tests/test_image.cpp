// Gate for the image input (xenithium/util/image.hpp): base64 / data URLs, and the PNG / JPEG decoders against the
// golden decoded pixels (tests/data/vision/: each file's RGB after the EXIF / transparency rules). Every case must be
// pixel-exact.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/util/image.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/video.hpp"

namespace {
namespace u = xenithium::util;
namespace json = xenithium::json;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    ++g_checks;                                           \
    if (!(cond)) {                                        \
      ++g_failures;                                       \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                           \
      std::printf("\n");                                  \
    }                                                     \
  } while (0)

std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A minimal valid grayscale TIFF (4x2, 8-bit, uncompressed, one strip) in the requested byte order. The two orders
// differ only in the first two bytes of the magic — II*\0 (little) vs MM\0* (big) — and the magic carries a NUL, which
// is exactly what the const char* overload of string_view::compare could not tell apart. Built here rather than made by
// ffmpeg so both byte orders are covered without an encoder for each.
std::string make_tiff(bool big_endian) {
  std::string t;
  auto p16 = [&](uint16_t v) {
    t += char(big_endian ? (v >> 8) : (v & 0xFF));
    t += char(big_endian ? (v & 0xFF) : (v >> 8));
  };
  auto p32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) t += char((v >> (big_endian ? 24 - 8 * i : 8 * i)) & 0xFF);
  };
  // one directory entry: tag, type, count, then the value/offset field (inline when it fits in 4 bytes)
  auto entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
    p16(tag);
    p16(type);
    p32(count);
    if (type == 3) {  // SHORT: the value sits in the first 2 bytes of the field, the rest is zero padding
      p16(static_cast<uint16_t>(value));
      p16(0);
    } else {
      p32(value);
    }
  };
  const uint32_t ifd_offset = 8;
  const uint32_t data_offset = ifd_offset + 2 + 9 * 12 + 4;  // header + entry count + 9 entries + next-IFD offset
  t += big_endian ? 'M' : 'I';
  t += big_endian ? 'M' : 'I';
  p16(42);
  p32(ifd_offset);
  p16(9);
  entry(256, 4, 1, 4);           // ImageWidth
  entry(257, 4, 1, 2);           // ImageLength
  entry(258, 3, 1, 8);           // BitsPerSample
  entry(259, 3, 1, 1);           // Compression = none
  entry(262, 3, 1, 1);           // PhotometricInterpretation = BlackIsZero
  entry(273, 4, 1, data_offset); // StripOffsets
  entry(277, 3, 1, 1);           // SamplesPerPixel
  entry(278, 4, 1, 2);           // RowsPerStrip
  entry(279, 4, 1, 8);           // StripByteCounts = 4 * 2
  p32(0);                        // no next IFD
  for (int i = 0; i < 8; ++i) t += char(static_cast<uint8_t>(i * 30));
  return t;
}

void base64_cases() {
  std::string out, err;
  CHECK(u::base64_decode("aGVsbG8=", out) && out == "hello", "base64 hello");
  CHECK(u::base64_decode("aGVsbG8h", out) && out == "hello!", "base64 hello!");
  CHECK(u::base64_decode("aGk=", out) && out == "hi", "base64 hi");
  CHECK(u::base64_decode("", out) && out.empty(), "base64 empty");
  CHECK(!u::base64_decode("aGk", out), "base64 short quantum");
  CHECK(!u::base64_decode("aG=k", out), "base64 data after pad");
  CHECK(!u::base64_decode("aGk=\n", out), "base64 whitespace is invalid (strict)");
  for (int n = 0; n < 40; ++n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += static_cast<char>((i * 37 + n) & 255);
    CHECK(u::base64_decode(u::base64_encode(s), out) && out == s, "base64 round trip %d", n);
  }
  CHECK(u::parse_data_url("data:image/png;base64,aGk=", out, err) && out == "hi", "data url");
  CHECK(!u::parse_data_url("https://x/y.png", out, err) && err.find("data:") != std::string::npos, "http url refused");
  CHECK(!u::parse_data_url("data:image/png,abc", out, err), "non-base64 data url refused");
  u::Image im;
  CHECK(!u::decode_image(reinterpret_cast<const uint8_t *>("GIF89a...."), 10, im, err), "gif refused");
}

void golden_cases(const std::string &dir) {
  const std::string idx_text = read_all(dir + "/index.json");
  if (idx_text.empty()) {
    std::printf("[SKIP] no goldens in %s\n", dir.c_str());
    return;
  }
  json::Value idx;
  std::string err;
  CHECK(json::parse(idx_text, idx, &err), "index.json: %s", err.c_str());
  for (const auto &kv : idx.obj) {
    const std::string &name = kv.first;
    const std::string file = read_all(dir + "/" +  *kv.second.get_string("path"));
    const std::string want = read_all(dir + "/" + name + ".rgb");
    if (file.empty() || want.empty()) {
      std::printf("[SKIP] %s: missing files\n", name.c_str());
      continue;
    }
    u::Image im;
    std::string e;
    const bool ok = u::decode_image(reinterpret_cast<const uint8_t *>(file.data()), file.size(), im, e);
    CHECK(ok, "%s: decode failed: %s", name.c_str(), e.c_str());
    if (!ok) continue;
    const int w = static_cast<int>(kv.second.get("w")->num), h = static_cast<int>(kv.second.get("h")->num);
    CHECK(im.w == w && im.h == h, "%s: size %dx%d, want %dx%d", name.c_str(), im.w, im.h, w, h);
    if (im.w != w || im.h != h || want.size() != im.rgb.size()) continue;
    size_t diff = 0;
    int maxd = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const int d = std::abs(static_cast<int>(static_cast<uint8_t>(want[i])) - im.rgb[i]);
      if (d) ++diff, maxd = std::max(maxd, d);
    }
    std::printf("  %-20s %5dx%-5d differing samples %zu of %zu (max %d)\n", name.c_str(), w, h, diff, want.size(), maxd);
    CHECK(diff == 0, "%s: %zu samples differ from the reference (max %d)", name.c_str(), diff, maxd);
  }
}

}  // namespace

// Formats the native decoders do not read (GIF, BMP): the ffmpeg fallback decodes them. Skipped without ffmpeg.
void ffmpeg_image_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  ffmpeg image fallback: %s (skipped)\n", why.c_str());
    return;
  }
  for (const char *fmt : {"gif", "bmp"}) {
    const std::string path = (std::filesystem::temp_directory_path() / ("xen-img-" + std::to_string(::getpid()) + "." + fmt)).string();
    const std::string cmd = "'" + tools.ffmpeg + "' -nostdin -loglevel error -y -f lavfi -i testsrc2=size=24x24:rate=1 -frames:v 1 '" + path + "'";
    const int rc = std::system(cmd.c_str());
    const std::string bytes = read_all(path);
    std::filesystem::remove(path);
    if (rc != 0 || bytes.empty()) {
      std::printf("  %s: ffmpeg could not make one (exit %d, skipped)\n", fmt, rc);
      continue;
    }
    u::Image im;
    std::string err;
    CHECK(!u::decode_image(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), im, err), "%s: the native decoder refuses it", fmt);
    CHECK(u::decode_image_ffmpeg(bytes, tools, 60, im, err), "%s: the ffmpeg fallback decodes it (%s)", fmt, err.c_str());
    CHECK(im.w == 24 && im.h == 24, "%s: size %dx%d, want 24x24", fmt, im.w, im.h);
  }
  // The fallback must not let the uploaded bytes steer ffmpeg: a playlist (HLS, concat) is refused by the
  // magic sniff before a process starts, and an image whose bytes are really a playlist never reaches ffmpeg.
  {
    u::Image im;
    std::string err;
    const std::string playlist = "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\nhttp://example.com/seg.ts\n#EXT-X-ENDLIST\n";
    CHECK(!u::decode_image_ffmpeg(playlist, tools, 60, im, err), "an HLS playlist is refused before ffmpeg starts");
    CHECK(err.find("unsupported format") != std::string::npos, "the refusal names the format problem (%s)", err.c_str());
  }
}

// The magic sniff must force the tiff demuxer for a TIFF in either byte order. II*\0 (little) and MM\0* (big) differ
// only in the first two bytes and carry a NUL, which the const char* overload of compare could not match, so before the
// fix neither was recognised and the fallback refused a readable TIFF. Both must decode through the fallback.
void tiff_sniff_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  tiff sniff: %s (skipped)\n", why.c_str());
    return;
  }
  for (const bool be : {false, true}) {
    const char *order = be ? "big-endian" : "little-endian";
    const std::string bytes = make_tiff(be);
    u::Image im;
    std::string err;
    CHECK(u::decode_image_ffmpeg(bytes, tools, 60, im, err), "%s TIFF decodes through the fallback (%s)", order, err.c_str());
    CHECK(im.w == 4 && im.h == 2, "%s TIFF size %dx%d, want 4x2", order, im.w, im.h);
  }
}

int main(int argc, char **argv) {
  base64_cases();
  golden_cases(argc > 1 ? argv[1] : XENITHIUM_SOURCE_DIR "/tests/data/vision");
  ffmpeg_image_cases();
  tiff_sniff_cases();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
