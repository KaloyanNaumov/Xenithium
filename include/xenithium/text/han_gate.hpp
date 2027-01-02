// Xenithium · when a request gets the Han mask (text/han_mask.hpp says which token ids that denies).
//
// Per request the mask is ON unless the request says `cjk_mask` itself (either way), or the server default is "off", or the
// default is "auto" and the latest user turn, in the user's own words (blocks an agent client injects are cut first:
// recalled memory, inbound context, reminder wrappers), carries Han or kana or asks in words for Chinese or Japanese, or the
// request's own output format holds Han. Earlier user turns, system / developer turns and tool rows never count: recalled
// memories, pasted logs and old questions carry Han the user is not asking for now, and a persona that wants Chinese sends
// `cjk_mask: false`.
// The matcher of the ask is hand-coded over code points (std::regex is bytes: no Cyrillic \w, \b or case folding, no
// lookbehind); han_gate_test pins it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "xenithium/util/json.hpp"

namespace xenithium::text::han {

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
// prompt's text holds Han (text::has_han).
[[nodiscard]] Decision decide_prompt(Mode mode, std::optional<bool> explicit_flag, bool prompt_has_han);

}  // namespace xenithium::text::han
