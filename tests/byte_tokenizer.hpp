// A byte-level tokenizer for host tests that need a real vocabulary: a token per byte, so any text encodes and decodes.
#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "xenithium/util/json.hpp"

namespace byte_tokenizer {

namespace json = xenithium::json;

// The GPT-2 byte-level tokenizer.json of tests/test_server.cpp: 256 byte tokens and the specials, no merges.
inline std::string byte_char(int b) {
  static std::vector<int> map;
  if (map.empty()) {
    map.assign(256, 0);
    int n = 0;
    for (int c = 0; c < 256; ++c) {
      const bool direct = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255);
      map[c] = direct ? c : 256 + n++;
    }
  }
  const int cp = map[b];
  std::string s;
  if (cp < 0x80) s += static_cast<char>(cp);
  else {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}
inline const char *const kAdded[] = {"<|im_end|>", "<|endoftext|>", "<think>", "</think>"};
constexpr int kEos = 256, kThinkEnd = 259, kVocab = 256 + 4;

// The folder it is written to (the caller removes it).
inline std::string write_tokenizer_dir(const std::string &name) {
  const auto dir = std::filesystem::temp_directory_path() / ("xen-test-" + name + "-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::string v = "{";
  for (int b = 0; b < 256; ++b) {
    if (b) v += ",";
    json::write_string(byte_char(b), v);
    v += ":" + std::to_string(b);
  }
  v += "}";
  std::string added = "[";
  for (int i = 0; i < 4; ++i) {
    if (i) added += ",";
    added += "{\"id\":" + std::to_string(256 + i) + ",\"content\":";
    json::write_string(kAdded[i], added);
    added += std::string(",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":") + (i < 2 ? "true" : "false") + "}";
  }
  added += "]";
  const std::string re =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
  const std::string j = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":" + added +
                        ",\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"" + re +
                        "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]}"
                        ",\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}"
                        ",\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true}"
                        ",\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\","
                        "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":" + v + ",\"merges\":[]}}";
  std::ofstream(dir / "tokenizer.json") << j;
  return dir.string();
}

}  // namespace byte_tokenizer
