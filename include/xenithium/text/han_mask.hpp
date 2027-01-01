// Xenithium · the Han mask: which vocabulary ids a request may not pick, and when a request gets the mask.
//
// Two host-pure halves (no device, no model; the kernel that applies the set is kernels::han_mask):
// 1. The set. build() walks the tokenizer's ids once at load and marks every id whose bytes carry a Han code point
//    (U+3400-4DBF, U+4E00-9FFF, U+F900-FAFF), plus the byte-level pieces that end in an incomplete 3-byte sequence that can
//    only finish as Han. The lone 0xE3 / 0xEF bytes and 0xE3 0x80-0x8F stay open: they spell kana (15 kana have no single
//    token) and CJK punctuation, so Han Ext-A and the compatibility ideographs without a full token stay reachable
//    through them (rare; the same hole as the vLLM line's vllm/v1/sample/b70_cjk.py). Special tokens and continuation-only
//    byte pieces (they spell Cyrillic and every other multi-byte script) are never masked.
// 2. The gate. Per request the mask is ON unless the request says `cjk_mask` itself (either way), or the server default is
//    "off", or the default is "auto" and the latest user turn, in the user's own words (blocks an agent client injects are
//    cut first: Hermes recalled memory, OpenClaw inbound context, reminder wrappers), carries Han or kana or asks in words
//    for Chinese or Japanese, or the request's own output format holds Han. Earlier user turns, system / developer turns and
//    tool rows never count: recalled memories, pasted logs and old questions carry Han the user is not asking for now, and
//    a persona that wants Chinese sends `cjk_mask: false`.
// The matcher of the ask is hand-coded over code points (std::regex is bytes: no Cyrillic \w, \b or case folding, no
// lookbehind); han_test pins it with the vLLM line's golden strings.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::text {
class Tokenizer;
}

namespace xenithium::text::han {

// ---- the set ---------------------------------------------------------------------------------------------------
[[nodiscard]] constexpr bool is_han(char32_t c) { return (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF); }
[[nodiscard]] bool has_han(std::string_view utf8);  // a Han code point in the text (invalid bytes are U+FFFD)

enum class Class : uint8_t { allowed, han, partial };
// One token's raw bytes (Tokenizer::decode_piece): `han` = valid UTF-8 with Han, or invalid with Han in its valid part;
// `partial` = invalid, ends in an incomplete 3-byte sequence (lead 0xE3-0xE9 or 0xEF) whose code points overlap Han and not kana.
[[nodiscard]] Class classify(std::string_view bytes);

struct Counts {
  uint64_t han = 0, partial = 0;  // masked ids by class
  uint64_t masked = 0;            // han + partial
  uint64_t ids = 0;               // ids the source holds
  uint64_t special = 0;           // ids left alone as special
  uint64_t beyond = 0;            // ids of the model's vocabulary past the source's (padding rows): never masked
  uint64_t prompt_ids = 0;        // ids the prompt scan flags (completions: a prompt token with Han or a possible Han lead)
};

// bits: the denied ids, bit t of word t / 64, `vocab` ids (the model's logits row: padding ids stay open).
// prompt_bits: the same layout; the ids whose text has Han or that are an invalid-UTF-8 piece holding a 0xE3-0xE9 / 0xEF byte
// (a character split over tokens may be Han): the prompt scan of an endpoint with no chat turns.
struct Mask {
  int64_t vocab = 0;
  std::vector<uint64_t> bits, prompt_bits;
  Counts counts;
  [[nodiscard]] bool denied(int32_t id) const { return test(bits, id); }
  [[nodiscard]] bool prompt_flagged(int32_t id) const { return test(prompt_bits, id); }
  [[nodiscard]] bool prompt_has_han(const int32_t *ids, size_t n) const;
  [[nodiscard]] bool empty() const { return counts.masked == 0; }

 private:
  [[nodiscard]] bool test(const std::vector<uint64_t> &w, int32_t id) const {
    return id >= 0 && id < vocab && ((w[static_cast<size_t>(id) >> 6] >> (id & 63)) & 1u) != 0;
  }
};

// The ids [0, ids) of a source: `piece` appends id's raw bytes to `out` (nothing for an id it does not know) and returns
// whether the id is special (never masked).
using PieceFn = std::function<bool(int32_t id, std::string &out)>;
[[nodiscard]] Mask build(int64_t ids, int64_t vocab, const PieceFn &piece);
// From the tokenizer (decode_piece with special tokens kept, is_special), over the model's `vocab` logits columns.
[[nodiscard]] Mask build(const Tokenizer &tok, int64_t vocab);

// ---- the gate --------------------------------------------------------------------------------------------------
enum class Mode : uint8_t { automatic, on, off };
[[nodiscard]] std::string_view mode_name(Mode m);
// "auto" | "on" | "off" (trimmed, any case); an empty text is auto; anything else sets ok = false and gives auto.
[[nodiscard]] Mode parse_mode(std::string_view text, bool &ok);

// A request's `cjk_mask` value: a bool, 0 / 1, or "1|true|on|yes" / "0|false|off|no" (trimmed, any case). false = neither.
[[nodiscard]] bool parse_flag(const json::Value &v, bool &out);

// The text of a user turn's `content` (a string, or parts: strings and objects with a string `text`, joined by "\n") with the
// client-injected blocks cut out.
[[nodiscard]] std::string user_own_text(const json::Value &content);
// The user's own text of the last message whose role is "user" ("" when none).
[[nodiscard]] std::string latest_user_text(const json::Value &messages);
// The text asks in words for an answer in Chinese (Bulgarian and English; a negation before the target cancels it).
[[nodiscard]] bool asked_for_chinese(std::string_view utf8);
// The same for Japanese, whose kanji are Han characters.
[[nodiscard]] bool asked_for_japanese(std::string_view utf8);
// The request's own output format (response_format, guided_json, guided_choice, structured_outputs) holds Han the answer
// has to repeat: enum / const strings, property names, choices. Under the mask such a value could not be written.
[[nodiscard]] bool format_has_han(const json::Value &request);
// Why "auto" turns the mask off for this chat: "auto-latest-user-han", "auto-asked-chinese", "auto-latest-user-kana" (the
// user writes Japanese), "auto-asked-japanese", or nullptr (mask on).
[[nodiscard]] const char *auto_rule(const json::Value &messages);
// The negation test of a target at code point q in a lower-cased text: one of "не", "not", "no", "never", "никога", "than",
// "вместо" (starting a word) and exactly one whitespace right before q. Exposed for the test.
[[nodiscard]] bool negated_before(std::u32string_view lower_text, size_t q);

struct Decision {
  bool mask = true;
  const char *rule = nullptr;  // why it is off (explicit, default-off, auto_rule's, "auto-format-han", "auto-prompt-han"); nullptr when on
};
// A chat request: `explicit_flag` (the request's own value) wins; else the server default `mode` (on / off; "default-off"
// names the rule when off); else the auto rule over `messages` (nullptr = no turns: on).
[[nodiscard]] Decision decide_chat(Mode mode, std::optional<bool> explicit_flag, const json::Value *messages);
// A request with no chat turns (completions): the explicit flag wins; on / off as the default says; auto = masked unless the
// prompt tokens carry Han (Mask::prompt_has_han).
[[nodiscard]] Decision decide_prompt(Mode mode, std::optional<bool> explicit_flag, bool prompt_has_han);

}  // namespace xenithium::text::han
