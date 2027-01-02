// Xenithium · a Qwen2Tokenizer checkpoint's slow files (vocab.json, merges.txt, tokenizer_config.json) as the
// tokenizer.json they describe. Private to src/text.
#pragma once

#include <string>
#include <string_view>

#include "xenithium/util/json.hpp"

namespace xenithium::text {

// Builds in `root` the tokenizer.json the fast tokenizer's converter makes of a Qwen2Tokenizer's files in `dir`: NFC,
// the pre-tokenizer Sequence[Split(split_pattern, Isolated), ByteLevel(no prefix space, no regex)], the ByteLevel
// decoder, a byte-level BPE over vocab.json and merges.txt, and tokenizer_config.json's added_tokens_decoder as its
// added tokens. False + err (naming the file) when a file is missing or malformed, or the config names another class.
[[nodiscard]] bool qwen2_files_as_tokenizer_json(const std::string &dir, std::string_view split_pattern, json::Value &root, std::string &err);

}  // namespace xenithium::text
