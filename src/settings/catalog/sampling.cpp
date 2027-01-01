// Xenithium · the catalog's "Sampling defaults" settings: the sampling of requests that send none.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kTemperatureChoices[] = {{"", "the checkpoint's"}, {"0", "greedy"}, {"0.3"}, {"0.6"}, {"0.7"}, {"1.0"}};
constexpr Choice kTopPChoices[] = {{"", "the checkpoint's"}, {"0.8"}, {"0.9"}, {"0.95"}, {"1", "off"}};
constexpr Choice kTopKChoices[] = {{"", "the checkpoint's"}, {"0", "off"}, {"20"}, {"40"}, {"100"}};
constexpr Choice kTopKNames[] = {{"-1", "off"}};
constexpr Choice kMinPChoices[] = {{"", "the checkpoint's"}, {"0", "off"}, {"0.01"}, {"0.05"}, {"0.1"}};
constexpr Choice kPresencePenaltyChoices[] = {{"", "off"}, {"0", "off"}, {"0.5"}, {"1.0"}, {"1.5"}};
constexpr Choice kRepetitionPenaltyChoices[] = {{"", "the checkpoint's"}, {"1", "off"}, {"1.05"}, {"1.1"}};
constexpr Choice kThinkingChoices[] = {{"auto", "auto (the model's)"}, {"on"}, {"off"}};
constexpr Choice kToolGrammarChoices[] = {{"off"}, {"syntax"}, {"strict"}};
constexpr Choice kCjkMaskDefaultChoices[] = {{"auto"}, {"on"}, {"off"}};
constexpr Choice kGrammarMatchChoices[] = {{"0", "no limit"}, {"20"}, {"100"}};
// XEN_THINKING_DEFAULT, a name settings files already use for this setting: read as XEN_THINKING, with a notice
// naming it.
constexpr std::string_view kThinkingFormerKeys[] = {"XEN_THINKING_DEFAULT"};

constexpr Setting kEntries[] = {
    {.key = "XEN_TEMPERATURE", .flag = "--temperature", .label = "Temperature", .group = Group::sampling, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 100, .choices = kTemperatureChoices, .empty_ok = true}, .bind = bind<&serve::Options::temperature>(), .value_hint = "X",
     .brief = "How random the answers of requests without their own `temperature` are. Lower = more focused and repeatable; maths and code often do "
         "best low.\n"
         "\n"
         "`empty`  the model's recommended value (Qwen3.8: 1.0)\n"
         "`0`  greedy: always the most likely token\n"
         "`0.3`  focused (maths, code)\n"
         "\n"
         "A request's own value always wins."},
    {.key = "XEN_TOP_P", .flag = "--top-p", .label = "Top-p", .group = Group::sampling, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .choices = kTopPChoices, .empty_ok = true, .lo_open = true}, .bind = bind<&serve::Options::top_p>(), .value_hint = "X",
     .brief = "Requests without their own `top_p` sample only from the most likely tokens that together reach this probability.\n"
         "\n"
         "`empty`  the model's recommended value (Qwen3.8: 0.95)\n"
         "`1`  off"},
    {.key = "XEN_TOP_K", .flag = "--top-k", .label = "Top-k", .group = Group::sampling, .kind = Kind::integer,
     .bounds = {.lo = -1, .hi = 1073741824, .choices = kTopKChoices, .empty_ok = true}, .names = kTopKNames, .bind = bind<&serve::Options::top_k>(),
     .unit = "tokens", .value_hint = "N",
     .brief = "Requests without their own `top_k` sample only from this many most likely tokens.\n"
         "\n"
         "`empty`  the model's recommended value (Qwen3.8: 20)\n"
         "`0`  off"},
    {.key = "XEN_MIN_P", .flag = "--min-p", .label = "Min-p", .group = Group::sampling, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .choices = kMinPChoices, .empty_ok = true}, .bind = bind<&serve::Options::min_p>(), .value_hint = "X",
     .brief = "Requests without their own `min_p` drop tokens less likely than this fraction of the most likely one.\n"
         "\n"
         "`empty`  the model's (0: off)"},
    {.key = "XEN_PRESENCE_PENALTY", .flag = "--presence-penalty", .label = "Presence penalty", .group = Group::sampling, .kind = Kind::real,
     .bounds = {.lo = -2, .hi = 2, .choices = kPresencePenaltyChoices, .empty_ok = true}, .bind = bind<&serve::Options::presence_penalty>(),
     .value_hint = "X",
     .brief = "Requests without their own `presence_penalty` are pushed away from tokens they already wrote (positive: fewer repeats, more new words; "
         "negative: the opposite).\n"
         "\n"
         "`empty` / `0`  off\n"
         "\n"
         "Takes: - a little decode speed: penalised requests sample from the whole vocabulary on the CPU."},
    {.key = "XEN_REPETITION_PENALTY", .flag = "--repetition-penalty", .label = "Repetition penalty", .group = Group::sampling, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 100, .choices = kRepetitionPenaltyChoices, .empty_ok = true, .lo_open = true},
     .bind = bind<&serve::Options::repetition_penalty>(), .value_hint = "X",
     .brief = "Requests without their own `repetition_penalty` make every token already seen (prompt or answer) less likely by this factor.\n"
         "\n"
         "`empty`  the model's (1: off)\n"
         "`1.05`  mild\n"
         "\n"
         "Takes: - decode speed: penalised requests leave the cards' token pick and sample from the whole vocabulary on the CPU, and with "
         "a drafter fewer drafted tokens are accepted."},
    {.key = "XEN_CONSTRAINT_IN_PROMPT", .flag = "--constraint-in-prompt", .label = "Tell the model the output format", .group = Group::sampling,
     .kind = Kind::toggle, .bind = bind<&serve::Options::constraint_in_prompt>(), .value_hint = "0|1", .stub_reads = true,
     .brief = "Structured output (response_format, guided_json / regex / grammar / choice): one line naming the schema, pattern, grammar or "
         "choices at the end of the last user message, as OpenAI's structured outputs show the model its schema. The grammar still enforces "
         "the format; the model knows it in advance, so it writes the fields in the schema's order, with its types and formats, instead of "
         "being corrected token by token. A request's constraint_in_prompt (true / false) overrides it.\n"
         "\n"
         "`on`  the default\n"
         "`off`  the prompt as sent\n"
         "\n"
         "Gives: + field accuracy (JSON-schema extraction 94-97% -> 99.6-100% on Qwen4), shorter answers. Takes: - the line's prompt tokens "
         "(a schema's size); the line moves to each turn's last user message, so the prefix cache reuses a constrained conversation "
         "only up to the previous user message.\n"
         "Output: changes for constrained requests (a different prompt), in builds without xgrammar too."},
    {.key = "XEN_TOOL_GRAMMAR", .flag = "--tool-grammar", .label = "Constrain tool calls", .group = Group::sampling, .kind = Kind::choice,
     .bounds = {.choices = kToolGrammarChoices}, .bind = bind<&serve::Options::tool_grammar>(), .value_hint = "off|syntax|strict",
     .stub_reads = true,
     .brief = "Tool calls with tool_choice auto on a chat format that has a tool-call grammar (Qwen4, Qwen3.8, Muse; a build with xgrammar): a "
         "call is constrained once the model starts one. Text and reasoning stay free. A request's tool_grammar (\"off\" / \"syntax\" / "
         "\"strict\", or true = strict / false = off) overrides it.\n"
         "\n"
         "`syntax`  the default: a call that opens with <tool_call> is well-formed (its markup closes, one function line, "
         "parameter blocks), so it parses unless max_tokens cuts it; the tool name and the values are the model's, so a client still sees an unknown tool or a wrong value\n"
         "`strict`  also one of the offered tools' names, then that tool's parameters with their names, types and required set\n"
         "`off`  calls as the model writes them\n"
         "\n"
         "Not covered: a call written without <tool_call>, or one inside the reasoning that does not go on with <function=. The parser still reads those.\n"
         "Note (Muse): its own call markup (<atem:invoke>); the grammar holds the whole reply, every message header included, and even at "
         "`syntax` a call names an offered tool. With tool_choice required and thinking off the model writes its own calls under this "
         "grammar, and with a format of its own beside the tools the reply is either calls or the answer in that format.\n"
         "Gives: + no malformed markup in the calls it covers (syntax); + no unknown tool, misnamed or missing parameter or wrong type (strict). Takes: - a "
         "grammar compile per distinct tool list (cached).\n"
         "Output: changes for tool calls the model would have written malformed."},
    {.key = "XEN_GRAMMAR_MATCH_MS", .flag = "--grammar-match-ms", .label = "Grammar matching limit", .group = Group::sampling,
     .kind = Kind::integer, .bounds = {.lo = 0, .choices = kGrammarMatchChoices}, .bind = bind<&serve::Options::grammar_match_ms>(),
     .unit = "ms", .value_hint = "N", .stub_reads = true,
     .brief = "Structured output: the most time a request's grammar may take to match, per generated token. Each step waits for every "
         "request's token mask, so one slow grammar (a client's pattern of thousands of alternatives) slows every request beside it. "
         "A client's regex or grammar whose masks take longer than this is refused when it arrives (400); a request that runs past it "
         "after its first second ends with an error. The server's own tool-call grammar stops constraining instead, and the "
         "request goes on.\n"
         "\n"
         "`20`  the default\n"
         "`0`  no limit\n"
         "\n"
         "Gives: + the other requests keep their speed beside a client's slow grammar.\n"
         "Takes: - a legitimate grammar slower than this is refused or cut: raise it for such clients.\n"
         "Output: the same for every grammar under the limit."},
    {.key = "XEN_CJK_MASK", .flag = "--cjk-mask", .label = "Chinese character mask", .group = Group::sampling, .kind = Kind::toggle,
     .bind = bind<&serve::Options::cjk_mask>(), .value_hint = "0|1", .needs = {Capability::deny_tokens}, .unsupported = Unsupported::refused,
     .output = Output::numerics, .moves_memory = true, .stub_reads = true,
     .brief = "Some models put single Chinese characters into answers in other languages. With the mask a request's answer, its reasoning "
         "included, cannot take a token that holds a Han character. Which requests are masked: `XEN_CJK_MASK_DEFAULT`, or a request's own `cjk_mask` (true / false).\n"
         "\n"
         "`0`  the default: no mask, a request's `cjk_mask` is not read\n"
         "`1`  the token ids with Han characters are collected at the start\n"
         "\n"
         "Gives: + no Chinese characters where nobody asked for them.\n"
         "Takes: - one more launch per card at every token pick, - VRAM for the set on each card, a bit per token id (some tens of KiB).\n"
         "Output: changes for masked requests only.\n"
         "Note: Han characters are Chinese hanzi, Japanese kanji and Korean hanja; kana, Hangul and CJK punctuation stay. A rare character "
         "without a token of its own can still be spelled from byte tokens."},
    {.key = "XEN_CJK_MASK_DEFAULT", .flag = "--cjk-mask-default", .label = "Mask requests by default", .group = Group::sampling, .kind = Kind::choice,
     .bounds = {.choices = kCjkMaskDefaultChoices}, .bind = bind<&serve::Options::cjk_mask_default>(), .value_hint = "auto|on|off",
     .needs = {Capability::deny_tokens}, .output = Output::numerics, .stub_reads = true,
     .brief = "Whether a request that sends no `cjk_mask` is masked.\n"
         "\n"
         "`auto`  yes, unless the last user message (the prompt of `/v1/completions`) has Chinese or Japanese text in it or names one of the two "
         "languages or their characters, in English, German, French, Spanish, Portuguese, Italian, Bulgarian or Russian\n"
         "`on`  yes\n"
         "`off`  no\n"
         "\n"
         "A request whose output format or tool grammar holds Han characters is not masked: the format could not be written.\n"
         "Note: earlier turns, the system message and tool results do not count. A client that puts other text into the user's message, or "
         "a system prompt that wants Chinese answers, sends `cjk_mask`."},
    {.key = "XEN_THINKING", .flag = "--thinking", .label = "Thinking", .group = Group::sampling, .kind = Kind::choice,
     .bounds = {.choices = kThinkingChoices}, .bind = bind<&serve::Options::thinking>(), .value_hint = "auto|on|off", .stub_reads = true,
     .brief = "Whether chat requests that send neither `enable_thinking` (in `chat_template_kwargs`) nor `reasoning_effort` reason before "
         "they answer.\n"
         "\n"
         "`auto`  the model's default (every shipped model thinks)\n"
         "`on`  they think\n"
         "`off`  they answer at once: no `reasoning` in the reply\n"
         "\n"
         "A request's own value always wins.\n"
         "Gives: + with `off`, shorter and sooner replies.\n"
         "Output: the template's no-thinking prompt for the requests it applies to.\n"
         "Note: whether the model calls a tool more or less often without thinking depends on the prompt; try both on your own requests. "
         "`XEN_THINKING_DEFAULT` is read as this setting.\n"
         "Tip: Qwen3.8 Flash-Next's template reasons at effort `xhigh` when a request sends no `reasoning_effort`: long reasoning. "
         "A client that wants less sends `reasoning_effort` `medium` or `low`.",
     .former_keys = kThinkingFormerKeys},
};

}  // namespace

std::span<const Setting> sampling() { return kEntries; }

}  // namespace xenithium::settings::entries
