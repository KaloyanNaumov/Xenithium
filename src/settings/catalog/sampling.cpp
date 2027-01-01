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
constexpr Choice kThinkingBudgetNames[] = {{"0", "no budget"}};
constexpr Choice kToolGrammarChoices[] = {{"off"}, {"syntax"}, {"strict"}};
constexpr Choice kGrammarMatchChoices[] = {{"0", "no limit"}, {"20"}, {"100"}};
// XEN_THINKING_DEFAULT, a name settings files already use for this setting: read as XEN_THINKING, with a notice
// naming it.
constexpr std::string_view kThinkingFormerKeys[] = {"XEN_THINKING_DEFAULT"};
constexpr Choice kCjkMaskDefaultChoices[] = {{"auto", "auto (the user's latest turn decides)"}, {"on"}, {"off"}};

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
         "`on`  tell the model the format\n"
         "`off`  the prompt as sent (the default here)\n"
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
    {.key = "XEN_THINKING_BUDGET", .flag = "--thinking-budget", .label = "Thinking budget", .group = Group::sampling, .kind = Kind::integer,
     .bounds = {.lo = 0}, .names = kThinkingBudgetNames, .bind = bind<&serve::Options::thinking_budget>(), .unit = "tokens", .value_hint = "N",
     .brief = "How many reasoning tokens a thinking chat request may spend before the server closes its reasoning block itself and lets it "
         "answer. It is the budget of requests that send no `thinking_token_budget` of their own (a budget table, when set, decides instead).\n"
         "\n"
         "`0`  no budget: such requests reason as long as they like and are not touched\n"
         "\n"
         "A request's own `thinking_token_budget` always wins: a number of tokens, or `-1` for no budget.\n"
         "The block is closed with `XEN_THINKING_END_STR`; the same cut happens early when `max_tokens` would run out inside the close and "
         "leave the answer empty. A request that closes its own block first is never touched. `xenithium:thinking_cuts_total` counts the cuts.\n"
         "Gives: + a reasoning loop cannot eat `max_tokens` and leave an empty answer.\n"
         "Takes: - a cut reasoning block: the answer follows from what was thought so far.\n"
         "Note: requests with structured output (`response_format`, `guided_choice`, a forced tool call) are cut too; their close ends at `</think>`, "
         "where the grammar starts."},
    {.key = "XEN_THINKING_BUDGET_TABLE", .flag = "--thinking-budget-table", .label = "Thinking budget per effort", .group = Group::sampling,
     .kind = Kind::text, .bounds = {.empty_ok = true}, .bind = bind<&serve::Options::thinking_budget_table>(), .value_hint = "EFFORT=N,...",
     .brief = "Reasoning-token budgets by the `reasoning_effort` a request sends, as `effort=tokens` pairs: `minimal=512,low=1024,medium=4096,high=8192,"
         "default=8192`. The effort is the request's `reasoning_effort`, else `reasoning.effort`, else `chat_template_kwargs.reasoning_effort`; "
         "`default` covers a request that sends none or one the table does not name.\n"
         "\n"
         "`empty`  no table: `XEN_THINKING_BUDGET` for every request\n"
         "`-1` or no number  no budget for that effort\n"
         "\n"
         "With a table, a thinking chat request gets the entry of its effort (no budget when the table has none for it and no `default`); a "
         "request that turns thinking off, or sends the effort `none` / `off`, gets none. A request's own `thinking_token_budget` always wins.\n"
         "Note: a malformed table stops the start with the entry named."},
    {.key = "XEN_THINKING_END_STR", .flag = "--thinking-end-str", .label = "Thinking close text", .group = Group::sampling, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .bind = bind<&serve::Options::thinking_end_str>(), .value_hint = "TEXT",
     .brief = "The text the server writes into a reply when it closes a reasoning block (a thinking budget ran out), one token per step, before the "
         "answer. The block's own `</think>` follows when the text does not end with it.\n"
         "\n"
         "`empty`  a short built-in sentence, a line break, `</think>` and a blank line\n"
         "\n"
         "Note: it is part of the reply's reasoning; a sentence that tells the model to answer now keeps the answer on topic."},
    {.key = "XEN_CJK_MASK", .flag = "--cjk-mask", .label = "Han mask", .group = Group::sampling, .kind = Kind::toggle,
     .bind = bind<&serve::Options::cjk_mask>(), .value_hint = "0|1", .needs = {Capability::han_mask}, .unsupported = Unsupported::refused,
     .output = Output::numerics, .stub_reads = true,
     .brief = "Keeps Han characters (Chinese ideographs, U+3400-4DBF, U+4E00-9FFF, U+F900-FAFF) out of the answers of the requests that get the mask: "
         "the model's picks cannot take a token that holds one (kana, Cyrillic, Latin and CJK punctuation stay open). A multilingual model "
         "sometimes slips one into a Bulgarian or English answer; this removes the slip, not the language.\n"
         "\n"
         "`0`  off: nothing is built or launched, requests' `cjk_mask` is checked and ignored\n"
         "`1`  on: the ids are marked at the load (about 55,700 on the Qwen3.8 tokenizer) and each step takes one extra small launch per card\n"
         "\n"
         "Which requests get it: `XEN_CJK_MASK_DEFAULT`; a request's own `cjk_mask` (true / false) wins.\n"
         "Gives: + no Han in the answer of a request that gets the mask.\n"
         "Takes: - one small launch per card per step (two with the two-stage head); a few ids stay reachable: Han Ext-A and compatibility "
         "ideographs without a whole token, spelled through the lone `0xE3` / `0xEF` byte pieces.\n"
         "Output: a masked request's picks differ only where its unmasked pick was a Han token; the draft model is not masked, so a drafted "
         "Han token is rejected (acceptance, never the text)."},
    {.key = "XEN_CJK_MASK_DEFAULT", .flag = "--cjk-mask-default", .label = "Han mask default", .group = Group::sampling, .kind = Kind::choice,
     .bounds = {.choices = kCjkMaskDefaultChoices}, .bind = bind<&serve::Options::cjk_mask_default>(), .value_hint = "auto|on|off",
     .needs = {Capability::han_mask}, .unsupported = Unsupported::refused, .output = Output::numerics, .stub_reads = true,
     .brief = "Whether a request that sends no `cjk_mask` gets the Han mask (needs `XEN_CJK_MASK` 1).\n"
         "\n"
         "`auto`  yes, unless the user's latest message carries Han or kana or asks in words for Chinese or Japanese (Bulgarian and "
         "English; earlier turns, system and developer turns, tool rows and blocks an agent client injects into the turn do not count), or the request's "
         "own output format (enum values, choices, property names) holds Han\n"
         "`on`  always\n"
         "`off`  never\n"
         "\n"
         "A request's own `cjk_mask` (a bool, also in `vllm_xargs`) always wins; a persona that wants Chinese sends `false`. Requests with no chat "
         "turns (`/v1/completions`) decide by their prompt's tokens in `auto`."},
};

}  // namespace

std::span<const Setting> sampling() { return kEntries; }

}  // namespace xenithium::settings::entries
