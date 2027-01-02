// Xenithium · the Qwen3-TTS talker's prompt: dual-track rows, each the sum of an optional text-track input
// (text_projection(text_embedding[id])) and an optional codec-track input (codec_embedding[id]).
//
// A voice-design prompt (the reference's default, non-streaming: the whole text sits in the prompt):
//   instruct  text("<|im_start|>user\n{instruct}<|im_end|>\n")    text only; absent when the instruction is empty
//   role      text("<|im_start|>assistant\n")                     text only (the first 3 ids of the speech text)
//   control   tts_pad over each of codec [think, think_bos, language, think_eos] (language given) or
//             [nothink, think_bos, think_eos] (language auto), then tts_bos over codec pad
//   body      text(input) + tts_eos        over codec pad each
//   last      tts_pad                      over codec bos
// The speech text is "<|im_start|>assistant\n{input}<|im_end|>\n<|im_start|>assistant\n", tokenized whole; its last 5
// ids close the turn and open the next one and are not part of the body.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/arch/qwen3_tts/arch.hpp"

namespace xenithium::arch::qwen3_tts {

struct PromptRow {
  std::optional<int32_t> text;   // a text-vocabulary id
  std::optional<int32_t> codec;  // a talker codec-vocabulary id
  friend bool operator==(const PromptRow &, const PromptRow &) = default;
};

// The texts the tokenizer encodes for a voice-design prompt.
[[nodiscard]] std::string speech_text(std::string_view input);
[[nodiscard]] std::string instruct_text(std::string_view instruct);
// The speech text's ids after the role and before the closing ones (the body's text track).
inline constexpr int kRoleIds = 3, kClosingIds = 5;

// The codec id of a language name (case-insensitive, as config.json's codec_language_id spells it); nullopt for
// "auto" (the model picks); throws std::invalid_argument naming the language and the accepted ones otherwise.
[[nodiscard]] std::optional<int32_t> language_id(const Config &c, std::string_view language);

// speech_ids: the tokenized speech_text (more than kRoleIds + kClosingIds ids); instruct_ids: the tokenized
// instruct_text, empty for no instruction. Throws std::invalid_argument when speech_ids is too short.
[[nodiscard]] std::vector<PromptRow> voice_design_prompt(const Config &c, std::span<const int32_t> speech_ids, std::span<const int32_t> instruct_ids,
                                                         std::optional<int32_t> language);

// A prompt row as one token of the batch engine's prompt: an id past the talker's vocabulary (the engine leaves such ids
// out of the penalties), vocab + (text + 1) x (vocab + 1) + (codec + 1) with 0 for an absent track. prompt_token
// throws std::invalid_argument on a row with no track or an id outside its vocabulary; prompt_row is its inverse
// (nullopt for an id below the vocabulary or one prompt_token never makes).
[[nodiscard]] int32_t prompt_token(const Config &c, const PromptRow &row);
[[nodiscard]] std::optional<PromptRow> prompt_row(const Config &c, int32_t token);

}  // namespace xenithium::arch::qwen3_tts
