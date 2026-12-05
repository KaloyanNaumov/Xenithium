// A JSON Schema "pattern" (ECMA-262 syntax) compiled to a byte-level DFA over the string's UTF-8 value, for
// json_constraint.cpp: the constraint steps one state per byte of the decoded string and keeps it in its frame, so
// the regex has to be a table, not a matcher that is run on a whole string.
//
// Semantics: a match anywhere in the string (JSON Schema patterns are not anchored); ^ and $ anchor at the
// string's start and end. Every state the DFA keeps can still reach a match (dead branches are removed), so a
// constraint walking it never offers a byte that leads nowhere.
// Supported: literals, ., [...] and [^...] classes with ranges, \d \D \w \W \s \S (also inside classes), the escapes
// \t \n \v \f \r \0 \xHH \uHHHH \u{H...} \cX and escaped punctuation, groups ( ), (?: ), (?<name> ), alternation |,
// the quantifiers * + ? {n} {n,} {n,m} (a lazy ? suffix is accepted: the language is the same), ^ at the start and $
// at the end of a top-level branch.
// Not supported (an error naming the construct): lookaround, backreferences, \b \B, ^ / $ elsewhere, a pattern over
// kMaxPatternBytes, more than kMaxRegexStates DFA states (bounded repeats are unrolled), or more compile work than the
// caller's budget (each NFA state a closure visits and each byte an edge covers costs one unit), so a short pattern
// with a large unrolled repeat is refused in bounded time instead of building gigabytes of subsets.
// Copyright 2026 Nick Farrell. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::text {

constexpr int kMaxRegexStates = 4096;
constexpr size_t kMaxPatternBytes = 4096;
constexpr int64_t kRegexWork = 20000000;  // the default budget for one compile_regex call (~0.2 s)

struct RegexDfa {
  int32_t start = 0;
  std::vector<int32_t> next;  // [state * 256 + byte]: the next state, -1 = no match can follow
  std::vector<uint8_t> accept;  // per state: the bytes so far match
  int32_t step(int32_t s, uint8_t b) const { return next[static_cast<size_t>(s) * 256 + b]; }
  size_t states() const { return accept.size(); }
};

// false + err (a message for a 400) when the pattern is not valid, uses an unsupported construct, matches no string,
// or needs too many states or too much work. work: the budget left (in, out); null = kRegexWork for this call.
bool compile_regex(const std::string &pattern, RegexDfa &out, std::string &err, int64_t *work = nullptr);

// Does `s` match (for the tests: the DFA run over the bytes)?
bool regex_matches(const RegexDfa &d, const std::string &s);

}  // namespace xenithium::text
