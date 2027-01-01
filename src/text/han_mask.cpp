#include "xenithium/text/han_mask.hpp"

#include <algorithm>
#include <array>
#include <ranges>

#include "xenithium/text/tokenizer.hpp"
#include "xenithium/text/unicode.hpp"

namespace xenithium::text {

namespace {

struct Range {
  char32_t lo, hi;
  [[nodiscard]] constexpr bool overlaps(Range o) const { return lo <= o.hi && o.lo <= hi; }
};

// Extension A, the unified block, the compatibility block, planes 2 and 3
constexpr std::array<Range, 4> kHan = {{{0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xF900, 0xFAFF}, {0x20000, 0x3FFFF}}};
// what shares a first byte with Han and must stay writable: CJK punctuation and kana, full-width and half-width forms, emoji
constexpr std::array<Range, 3> kKept = {{{0x3000, 0x31FF}, {0xFF00, 0xFFEF}, {0x10000, 0x1FFFF}}};

constexpr bool any_overlap(const auto &ranges, Range r) {
  return std::ranges::any_of(ranges, [r](Range x) { return x.overlaps(r); });
}
constexpr bool is_han(char32_t c) { return any_overlap(kHan, {c, c}); }
constexpr bool is_kana(char32_t c) { return (c >= 0x3041 && c <= 0x3096) || (c >= 0x30A1 && c <= 0x30FA) || (c >= 0xFF66 && c <= 0xFF9D); }

// The code points a cut-off UTF-8 sequence can still become.
Range completions(std::string_view cut) {
  const auto lead = static_cast<uint8_t>(cut[0]);
  const int length = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2;
  char32_t lo = lead & (0xFFu >> (length + 1));
  for (const char c : cut.substr(1)) lo = lo << 6 | (static_cast<uint8_t>(c) & 0x3F);
  const int open = 6 * (length - static_cast<int>(cut.size()));
  lo <<= open;
  return {lo, lo | ((char32_t{1} << open) - 1)};
}

std::u32string decoded(std::string_view utf8) {
  std::u32string t;
  unicode::decode_utf8(utf8, t);
  return t;
}

// Lower case of the scripts kNames is written in.
char32_t lower(char32_t c) {
  if ((c >= U'A' && c <= U'Z') || (c >= U'А' && c <= U'Я')) return c + 0x20;
  return c;
}

// How the two languages and their characters are called, as the beginnings of words: English, German, French, Spanish,
// Portuguese, Italian, Bulgarian, Russian.
constexpr std::u32string_view kNames[] = {
    U"chines", U"chino", U"chinês", U"cines", U"mandarin", U"cantones", U"kantones", U"cantonai", U"hanzi",
    U"japanes", U"japanis", U"japon", U"giappones", U"kanji",
    U"китайск", U"мандарин", U"кантонск", U"японск", U"йероглиф", U"иероглиф", U"канджи", U"кандзи"};

}  // namespace

bool has_han(std::string_view utf8) { return std::ranges::any_of(decoded(utf8), is_han); }

bool writes_han(std::string_view bytes) {
  for (size_t i = 0, len = 1; i < bytes.size(); i += len) {
    switch (utf8_at(bytes, i, len)) {
      case Utf8::complete:
        if (has_han(bytes.substr(i, len))) return true;
        break;
      case Utf8::incomplete: {
        const Range r = completions(bytes.substr(i));
        return any_overlap(kHan, r) && !any_overlap(kKept, r);
      }
      case Utf8::invalid: break;
    }
  }
  return false;
}

std::vector<uint64_t> han_token_set(const Tokenizer &tok, int64_t vocab) {
  std::vector<uint64_t> bits(static_cast<size_t>((vocab + 63) / 64), 0);
  std::string bytes;
  const auto ids = static_cast<int32_t>(std::min<int64_t>(tok.vocab_size(), vocab));
  for (int32_t id = 0; id < ids; ++id) {
    if (tok.is_special(id)) continue;
    bytes.clear();
    tok.decode_piece(id, bytes, false);
    if (writes_han(bytes)) bits[static_cast<size_t>(id) >> 6] |= uint64_t{1} << (id & 63);
  }
  return bits;
}

bool asks_for_han(std::string_view utf8) {
  std::u32string t = decoded(utf8);
  if (std::ranges::any_of(t, is_han)) return true;
  for (size_t i = 1; i < t.size(); ++i)  // two in a row: one alone is an emoticon's
    if (is_kana(t[i - 1]) && is_kana(t[i])) return true;
  std::ranges::transform(t, t.begin(), lower);
  for (const std::u32string_view name : kNames)
    for (size_t at = t.find(name); at != std::u32string::npos; at = t.find(name, at + 1))
      if (at == 0 || !unicode::is_letter(t[at - 1])) return true;
  return false;
}

std::string last_user_text(const json::Value &messages) {
  for (const json::Value &m : messages.arr | std::views::reverse) {
    const std::string *role = m.get_string("role");
    if (!role || *role != "user") continue;
    const json::Value *content = m.get("content");
    if (!content) return {};
    std::string text = content->str;
    for (const json::Value &part : content->arr)
      if (const std::string *s = part.get_string("text")) text += (text.empty() ? "" : "\n") + *s;
    return text;
  }
  return {};
}

}  // namespace xenithium::text
