// Xenithium · keeping stray Chinese characters out of answers: the token ids that write Han characters, and whether a
// text asks for them.
//
// Han characters are Chinese hanzi, Japanese kanji and Korean hanja; kana, Hangul and CJK punctuation are not.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::text {

class Tokenizer;

[[nodiscard]] bool has_han(std::string_view utf8);

// Whether a token of these bytes writes a Han character: it holds one, or ends in the cut-off start of a character that
// can only be Han. A start that kana, full-width forms or emoji share is not (theirs would be lost), nor is a token of
// continuation bytes alone: a rare character without a token of its own can still be spelled from those.
[[nodiscard]] bool writes_han(std::string_view token_bytes);

// The ids below `vocab` (the model's logits row) that write Han: bit t of word t / 64. Special tokens are left out.
[[nodiscard]] std::vector<uint64_t> han_token_set(const Tokenizer &tok, int64_t vocab);

// Whether the text wants an answer with Han characters in it: it is written with them or in kana, or it names Chinese or
// Japanese or their characters. Broad on purpose: a question about China's language is then answered as without the mask.
[[nodiscard]] bool asks_for_han(std::string_view utf8);

// The text of the last message of role "user" (a string, or its text parts, one per line); empty = none.
[[nodiscard]] std::string last_user_text(const json::Value &messages);

}  // namespace xenithium::text
