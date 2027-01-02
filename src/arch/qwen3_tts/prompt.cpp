// Xenithium · the Qwen3-TTS voice-design prompt (layout in prompt.hpp).
#include "xenithium/arch/qwen3_tts/prompt.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>

namespace xenithium::arch::qwen3_tts {

namespace {

std::string lower(std::string_view s) {
  std::string out(s);
  std::ranges::transform(out, out.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return out;
}

int32_t id32(int64_t id) { return static_cast<int32_t>(id); }

}  // namespace

std::string speech_text(std::string_view input) {
  return "<|im_start|>assistant\n" + std::string(input) + "<|im_end|>\n<|im_start|>assistant\n";
}

std::string instruct_text(std::string_view instruct) { return "<|im_start|>user\n" + std::string(instruct) + "<|im_end|>\n"; }

std::optional<int32_t> language_id(const Config &c, std::string_view language) {
  const std::string want = lower(language);
  if (want == "auto") return std::nullopt;
  std::string known = "auto";
  for (const auto &[name, id] : c.codec.languages) {
    if (lower(name) == want) return id32(id);
    known += ", " + name;
  }
  throw std::invalid_argument("language '" + std::string(language) + "' is not one this model speaks (" + known + ")");
}

std::vector<PromptRow> voice_design_prompt(const Config &c, std::span<const int32_t> speech_ids, std::span<const int32_t> instruct_ids,
                                           std::optional<int32_t> language) {
  if (speech_ids.size() <= static_cast<size_t>(kRoleIds + kClosingIds))
    throw std::invalid_argument("speech text of " + std::to_string(speech_ids.size()) + " ids holds no input (the role and closing ids alone are " +
                                std::to_string(kRoleIds + kClosingIds) + ")");
  std::vector<PromptRow> rows;
  for (const int32_t id : instruct_ids) rows.push_back({.text = id, .codec = std::nullopt});
  for (const int32_t id : speech_ids.first(kRoleIds)) rows.push_back({.text = id, .codec = std::nullopt});

  std::vector<int32_t> control;
  if (language)
    control = {id32(c.codec.think), id32(c.codec.think_bos), *language, id32(c.codec.think_eos)};
  else
    control = {id32(c.codec.nothink), id32(c.codec.think_bos), id32(c.codec.think_eos)};
  for (size_t i = 0; i < control.size(); ++i) rows.push_back({.text = id32(c.tts_pad), .codec = control[i]});
  rows.push_back({.text = id32(c.tts_bos), .codec = id32(c.codec.pad)});

  const std::span<const int32_t> body = speech_ids.subspan(kRoleIds, speech_ids.size() - kRoleIds - kClosingIds);
  for (const int32_t id : body) rows.push_back({.text = id, .codec = id32(c.codec.pad)});
  rows.push_back({.text = id32(c.tts_eos), .codec = id32(c.codec.pad)});
  rows.push_back({.text = id32(c.tts_pad), .codec = id32(c.codec.bos)});
  return rows;
}

int32_t prompt_token(const Config &c, const PromptRow &row) {
  if (!row.text && !row.codec) throw std::invalid_argument("a prompt row with neither a text nor a codec id");
  if (row.text && (*row.text < 0 || *row.text >= c.text_vocab))
    throw std::invalid_argument("prompt row: text id " + std::to_string(*row.text) + " outside the text vocabulary of " + std::to_string(c.text_vocab));
  if (row.codec && (*row.codec < 0 || *row.codec >= c.talker.vocab))
    throw std::invalid_argument("prompt row: codec id " + std::to_string(*row.codec) + " outside the codec vocabulary of " + std::to_string(c.talker.vocab));
  const int64_t text = row.text ? *row.text + 1 : 0, codec = row.codec ? *row.codec + 1 : 0;  // 0 = the track is absent
  const int64_t token = c.talker.vocab + text * (c.talker.vocab + 1) + codec;
  if (token > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("prompt row: token " + std::to_string(token) + " past int32 (text vocabulary too large)");
  return static_cast<int32_t>(token);
}

std::optional<PromptRow> prompt_row(const Config &c, int32_t token) {
  if (token < c.talker.vocab) return std::nullopt;
  const int64_t v = static_cast<int64_t>(token) - c.talker.vocab, text = v / (c.talker.vocab + 1), codec = v % (c.talker.vocab + 1);
  if (text > c.text_vocab || (text == 0 && codec == 0)) return std::nullopt;
  PromptRow row;
  if (text > 0) row.text = static_cast<int32_t>(text - 1);
  if (codec > 0) row.codec = static_cast<int32_t>(codec - 1);
  return row;
}

}  // namespace xenithium::arch::qwen3_tts
