#include "xenithium/text/han_mask.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <ranges>

#include "xenithium/text/tokenizer.hpp"
#include "xenithium/text/unicode.hpp"

namespace xenithium::text::han {

using namespace std::string_view_literals;
namespace uc = xenithium::text::unicode;

// ---- the set ---------------------------------------------------------------------------------------------------

namespace {

constexpr bool is_kana(char32_t c) { return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF65 && c <= 0xFF9F); }
constexpr bool overlaps_han(uint32_t lo, uint32_t hi) {
  return (lo <= 0x4DBF && 0x3400 <= hi) || (lo <= 0x9FFF && 0x4E00 <= hi) || (lo <= 0xFAFF && 0xF900 <= hi);
}
constexpr bool overlaps_kana(uint32_t lo, uint32_t hi) {
  return (lo <= 0x30FF && 0x3040 <= hi) || (lo <= 0x31FF && 0x31F0 <= hi) || (lo <= 0xFF9F && 0xFF65 <= hi);
}
constexpr bool is_lead(uint8_t b) { return (b >= 0xE3 && b <= 0xE9) || b == 0xEF; }  // 3-byte leads reaching Han

// Han in the valid UTF-8 of `b`; invalid bytes and a cut tail are skipped (Python's decode(errors="ignore")). valid: no byte
// was skipped.
bool lenient_has_han(std::string_view b, bool &valid) {
  valid = true;
  bool han = false;
  for (size_t i = 0; i < b.size();) {
    size_t len = 1;
    const Utf8 u = utf8_at(b, i, len);
    if (u == Utf8::complete) {
      std::u32string cp;
      uc::decode_utf8(b.substr(i, len), cp);
      if (!cp.empty() && is_han(cp[0])) han = true;
    } else {
      valid = false;
    }
    i += len;
  }
  return han;
}

// An incomplete trailing 3-byte sequence that can only finish as Han.
bool trailing_lead_masked(std::string_view b) {
  const size_t n = b.size();
  for (size_t k = 1; k <= 2; ++k) {  // the lead at n - 1 (lone) or n - 2 (lead + one continuation)
    if (n < k) break;
    const size_t i = n - k;
    const uint8_t lead = static_cast<uint8_t>(b[i]);
    bool cont = true;
    for (size_t j = i + 1; j < n; ++j) cont = cont && static_cast<uint8_t>(b[j]) >= 0x80 && static_cast<uint8_t>(b[j]) <= 0xBF;
    if (is_lead(lead) && cont) {
      const uint32_t base = static_cast<uint32_t>(lead & 0x0F) << 12;
      uint32_t lo, hi;
      if (k == 1) {
        lo = base, hi = base + 0xFFF;
      } else {
        lo = base | (static_cast<uint32_t>(static_cast<uint8_t>(b[i + 1]) & 0x3F) << 6);
        hi = lo + 0x3F;
      }
      return overlaps_han(lo, hi) && !overlaps_kana(lo, hi);
    }
  }
  return false;
}

}  // namespace

bool has_han(std::string_view utf8) {
  std::u32string t;
  uc::decode_utf8(utf8, t);
  return std::any_of(t.begin(), t.end(), [](char32_t c) { return is_han(c); });
}

Class classify(std::string_view b) {
  bool valid = true;
  const bool han = lenient_has_han(b, valid);
  if (han) return Class::han;
  if (valid) return Class::allowed;
  return trailing_lead_masked(b) ? Class::partial : Class::allowed;
}

bool Mask::prompt_has_han(const int32_t *ids, size_t n) const {
  for (size_t i = 0; i < n; ++i)
    if (prompt_flagged(ids[i])) return true;
  return false;
}

Mask build(int64_t ids, int64_t vocab, const PieceFn &piece) {
  Mask m;
  m.vocab = vocab;
  const size_t words = static_cast<size_t>((vocab + 63) / 64);
  m.bits.assign(words, 0);
  m.prompt_bits.assign(words, 0);
  m.counts.ids = static_cast<uint64_t>(ids);
  m.counts.beyond = vocab > ids ? static_cast<uint64_t>(vocab - ids) : 0;
  std::string bytes;
  const int64_t n = std::min(ids, vocab);
  for (int64_t id = 0; id < n; ++id) {
    bytes.clear();
    const bool special = piece(static_cast<int32_t>(id), bytes);
    bool valid = true;
    const bool han_text = lenient_has_han(bytes, valid);
    const Class cls = han_text ? Class::han : valid ? Class::allowed : trailing_lead_masked(bytes) ? Class::partial : Class::allowed;
    bool lead_byte = false;
    if (!valid)
      for (const char c : bytes) lead_byte = lead_byte || is_lead(static_cast<uint8_t>(c));
    if (han_text || (!valid && (cls != Class::allowed || lead_byte))) {  // the prompt scan: a split character may be Han
      m.prompt_bits[static_cast<size_t>(id) >> 6] |= uint64_t{1} << (id & 63);
      ++m.counts.prompt_ids;
    }
    if (special) {
      ++m.counts.special;
      continue;
    }
    if (cls == Class::allowed) continue;
    m.bits[static_cast<size_t>(id) >> 6] |= uint64_t{1} << (id & 63);
    (cls == Class::han ? m.counts.han : m.counts.partial)++;
  }
  m.counts.masked = m.counts.han + m.counts.partial;
  return m;
}

Mask build(const Tokenizer &tok, int64_t vocab) {
  return build(tok.vocab_size(), vocab, [&tok](int32_t id, std::string &out) {
    tok.decode_piece(id, out, /*skip_special=*/false);
    return tok.is_special(id);
  });
}

// ---- the gate --------------------------------------------------------------------------------------------------

namespace {

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
  return s;
}

std::string lower_ascii(std::string_view s) {
  std::string o(s);
  for (char &c : o)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
  return o;
}

// Python's str.lower() for the scripts the patterns use (ASCII, Cyrillic); the length in code points never changes.
char32_t lower_cp(char32_t c) {
  if (c >= 'A' && c <= 'Z') return c + 32;
  if (c >= 0x410 && c <= 0x42F) return c + 32;
  if (c >= 0x400 && c <= 0x40F) return c + 80;
  return c;
}

bool ws(char32_t c) { return uc::is_space(c); }
bool word(char32_t c) { return c == U'_' || uc::is_letter(c) || uc::is_number(c); }

}  // namespace

std::string_view mode_name(Mode m) { return m == Mode::on ? "on"sv : m == Mode::off ? "off"sv : "auto"sv; }

Mode parse_mode(std::string_view text, bool &ok) {
  ok = true;
  const std::string t = lower_ascii(trim(text));
  if (t.empty() || t == "auto") return Mode::automatic;
  if (t == "on") return Mode::on;
  if (t == "off") return Mode::off;
  ok = false;
  return Mode::automatic;
}

bool parse_flag(const json::Value &v, bool &out) {
  if (v.is_bool()) return out = v.b, true;
  if (v.is_number()) {
    if (v.num == 0.0) return out = false, true;
    if (v.num == 1.0) return out = true, true;
    return false;
  }
  if (v.is_string()) {
    const std::string t = lower_ascii(trim(v.str));
    if (t == "1" || t == "true" || t == "on" || t == "yes") return out = true, true;
    if (t == "0" || t == "false" || t == "off" || t == "no") return out = false, true;
  }
  return false;
}

// ---- the user's own words --------------------------------------------------------------------------------------

namespace {

constexpr std::u32string_view kMarker = U"⟦openclaw:ctx⟧";  // 14 code points
constexpr std::u32string_view kTrailing = U"Context: ⟦openclaw:ctx⟧";

std::u32string strip(std::u32string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && ws(s[a])) ++a;
  while (b > a && ws(s[b - 1])) --b;
  return std::u32string(s.substr(a, b - a));
}
std::u32string lower_of(std::u32string_view s) {
  std::u32string o(s);
  for (char32_t &c : o) c = lower_cp(c);
  return o;
}
bool ends_with(std::u32string_view s, std::u32string_view e) { return s.size() >= e.size() && s.substr(s.size() - e.size()) == e; }
bool starts_with(std::u32string_view s, std::u32string_view e) { return s.size() >= e.size() && s.substr(0, e.size()) == e; }

// "(untrusted metadata):" or "(untrusted, X):" (X without ")") at the end of the line (searched anywhere in it)
bool legacy_block_header(std::u32string_view s) {
  const std::u32string l = lower_of(s);
  if (!ends_with(l, U"):")) return false;
  if (ends_with(l, U"(untrusted metadata):")) return true;
  constexpr std::u32string_view open = U"(untrusted, ";
  for (size_t at = l.find(open); at != std::u32string::npos; at = l.find(open, at + 1)) {
    const size_t from = at + open.size();
    if (from > l.size() - 2) continue;
    if (l.find(U')', from) == l.size() - 2) return true;  // the first ")" after the open is the one of the final "):"
  }
  return false;
}
// "Untrusted context (metadata ...):" the whole line
bool legacy_trailing_header(std::u32string_view s) {
  const std::u32string l = lower_of(s);
  constexpr std::u32string_view open = U"untrusted context (metadata";
  if (!starts_with(l, open) || !ends_with(l, U"):") || l.size() < open.size() + 2) return false;
  return l.find(U')', open.size()) == l.size() - 2;
}

size_t openclaw_block_end(const std::vector<std::u32string> &lines, size_t i) {
  ++i;
  if (i < lines.size() && strip(lines[i]) == U"```json") {
    ++i;
    while (i < lines.size() && strip(lines[i]) != U"```") ++i;
    return i + 1;
  }
  while (i < lines.size() && !strip(lines[i]).empty()) ++i;
  return i;
}

std::u32string strip_openclaw(const std::u32string &text) {
  std::vector<std::u32string> lines;
  for (size_t a = 0;;) {
    const size_t nl = text.find(U'\n', a);
    if (nl == std::u32string::npos) {
      lines.push_back(text.substr(a));
      break;
    }
    lines.push_back(text.substr(a, nl - a));
    a = nl + 1;
  }
  std::u32string out;
  bool first = true;
  size_t i = 0;
  while (i < lines.size()) {
    const std::u32string s = strip(lines[i]);
    const std::u32string nxt = i + 1 < lines.size() ? lower_of(strip(lines[i + 1])) : std::u32string();
    const bool legacy_trailing = legacy_trailing_header(s);
    if ((s == U"Context:" || legacy_trailing) && nxt == U"<active_memory_plugin>") {
      ++i;  // the header of an active-memory block; the tag pass cuts the block
      continue;
    }
    if (s == kTrailing || legacy_trailing) break;  // trailing inbound context, to the end of the turn
    if ((s.size() > 14 && ends_with(s, kMarker)) || legacy_block_header(s)) {
      i = openclaw_block_end(lines, i);
      continue;
    }
    if (!first) out.push_back(U'\n');
    out += lines[i];
    first = false;
    ++i;
  }
  return out;
}

// <memory-context> / <system-reminder> / <active_memory_plugin> ... the same closing tag, else to the end of the text
size_t tag_name_at(const std::u32string &l, size_t p, size_t &after_open) {
  static constexpr std::array<std::u32string_view, 3> names = {U"memory-context", U"system-reminder", U"active_memory_plugin"};
  if (p >= l.size() || l[p] != U'<') return names.size();
  size_t q = p + 1;
  while (q < l.size() && ws(l[q])) ++q;
  for (size_t k = 0; k < names.size(); ++k) {
    if (l.compare(q, names[k].size(), names[k]) != 0) continue;
    size_t r = q + names[k].size();
    while (r < l.size() && ws(l[r])) ++r;
    if (r < l.size() && l[r] == U'>') return after_open = r + 1, k;
  }
  return names.size();
}

std::u32string cut_tag_blocks(const std::u32string &text) {
  static constexpr std::array<std::u32string_view, 3> names = {U"memory-context", U"system-reminder", U"active_memory_plugin"};
  const std::u32string low = lower_of(text);
  std::u32string out;
  size_t i = 0;
  while (i < text.size()) {
    size_t after = 0;
    const size_t k = low[i] == U'<' ? tag_name_at(low, i, after) : names.size();
    if (k == names.size()) {
      out.push_back(text[i++]);
      continue;
    }
    // the first "</ name >" after the opening tag (non-greedy), else the end of the text
    size_t end = text.size();
    for (size_t p = after; p < low.size(); ++p) {
      if (low[p] != U'<') continue;
      size_t q = p + 1;
      while (q < low.size() && ws(low[q])) ++q;
      if (q >= low.size() || low[q] != U'/') continue;
      ++q;
      while (q < low.size() && ws(low[q])) ++q;
      if (low.compare(q, names[k].size(), names[k]) != 0) continue;
      q += names[k].size();
      while (q < low.size() && ws(low[q])) ++q;
      if (q < low.size() && low[q] == U'>') {
        end = q + 1;
        break;
      }
    }
    i = end;
  }
  return out;
}

// [System note: The following is recalled memory context, ...]  (case-insensitive, up to the first "]")
std::u32string cut_hermes_note(const std::u32string &text) {
  const std::u32string low = lower_of(text);
  constexpr std::u32string_view head = U"[system note:";
  constexpr std::u32string_view mid = U"the following is recalled memory context,";
  std::u32string out;
  size_t i = 0;
  while (i < text.size()) {
    if (low.compare(i, head.size(), head) == 0) {
      size_t p = i + head.size();
      while (p < low.size() && ws(low[p])) ++p;
      if (low.compare(p, mid.size(), mid) == 0) {
        const size_t close = low.find(U']', p + mid.size());
        if (close != std::u32string::npos) {
          i = close + 1;
          continue;
        }
      }
    }
    out.push_back(text[i++]);
  }
  return out;
}

void content_texts(const json::Value &content, std::vector<std::string_view> &out) {
  if (content.is_string()) {
    out.push_back(content.str);
  } else if (content.is_array()) {
    for (const json::Value &part : content.arr) {
      if (part.is_string()) out.push_back(part.str);
      else if (part.is_object())
        if (const std::string *t = part.get_string("text")) out.push_back(*t);
    }
  }
}

std::string to_utf8(std::u32string_view s) {
  std::string o;
  for (const char32_t c : s) uc::append_utf8(c, o);
  return o;
}

}  // namespace

std::string user_own_text(const json::Value &content) {
  std::vector<std::string_view> parts;
  content_texts(content, parts);
  std::string joined;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) joined.push_back('\n');
    joined.append(parts[i]);
  }
  std::u32string t;
  uc::decode_utf8(joined, t);
  return to_utf8(cut_hermes_note(cut_tag_blocks(strip_openclaw(t))));
}

std::string latest_user_text(const json::Value &messages) {
  if (!messages.is_array()) return {};
  const json::Value *last = nullptr;
  for (const json::Value &m : messages.arr) {
    if (!m.is_object()) continue;
    const std::string *role = m.get_string("role");
    if (role && *role == "user") last = &m;
  }
  const json::Value *c = last ? last->get("content") : nullptr;
  return c ? user_own_text(*c) : std::string();
}

// ---- the ask for Chinese ---------------------------------------------------------------------------------------
// The vLLM line's _ASK_RE, by hand:
//   (?:^|[.!?;:,]) \s* FILLERS OPENER [^.!?;:,\n]{0,80}? TARGET        (a clause: an opener, then the target within it)
//   ^ \s* FILLERS TARGET \s*(?:,?\s*(?:моля|please))?\s* [.!?]* \s* $  (a line that is only the target)
// over the lower-cased text as code points (MULTILINE: ^ after a "\n", $ before one). Words are maximal runs of \w, so the
// patterns' \b after a word is a whole-word comparison.

namespace {

using View = std::u32string_view;

struct Text {
  View t;
  size_t n() const { return t.size(); }
  bool at_eol(size_t p) const { return p >= t.size() || t[p] == U'\n'; }
  size_t skip_ws(size_t p) const {
    while (p < t.size() && ws(t[p])) ++p;
    return p;
  }
  // \s+ : the position after one or more whitespace, or npos
  size_t ws1(size_t p) const {
    const size_t q = skip_ws(p);
    return q == p ? std::u32string::npos : q;
  }
  size_t word_end(size_t p) const {
    while (p < t.size() && word(t[p])) ++p;
    return p;
  }
  // the maximal word at p equals w
  bool is_word(size_t p, View w) const {
    const size_t e = word_end(p);
    return e - p == w.size() && t.compare(p, w.size(), w) == 0;
  }
  // `\s*` then one of: the end of the line ($), or a character that is none of \w, \s and the `excluded` one, or a word of
  // `words` (the lookahead of a target: the target ends the clause, or is followed by a word that keeps it about the language)
  bool tail_ok(size_t p, char32_t excluded, std::initializer_list<View> words) const {
    const size_t run_end = skip_ws(p);
    for (size_t q = p; q <= run_end; ++q) {
      if (at_eol(q)) return true;
      const char32_t c = t[q];
      if (!word(c) && !ws(c) && c != excluded) return true;
      for (const View w : words)
        if (is_word(q, w)) return true;
    }
    return false;
  }
};

constexpr std::array<View, 15> kBgBase = {U"пиши",     U"изпиши",   U"запиши",    U"преведи", U"превеждай", U"отговори",   U"отговаряй", U"кажи",
                                          U"говори",   U"продължи", U"продължавай", U"обясни",  U"разкажи",  U"покажи",     U"дай"};
constexpr std::array<View, 13> kBg2sg = {U"пишеш",   U"изпишеш", U"запишеш",    U"преведеш", U"отговориш", U"кажеш",  U"говориш",
                                         U"продължиш", U"обясниш",  U"разкажеш",  U"покажеш",  U"дадеш",     U"напишеш"};
constexpr std::array<View, 10> kEnVerb = {U"write", U"translate", U"answer", U"reply", U"respond", U"say", U"speak", U"continue", U"explain", U"rewrite"};

bool is_bg_imperative(View w) {
  if (w == U"напиши" || w == U"напишите") return true;
  for (const View b : kBgBase) {
    if (w == b) return true;
    if (w.size() == b.size() + 2 && w.substr(0, b.size()) == b && w.substr(b.size()) == U"те") return true;
  }
  return false;
}
bool is_bg_2sg(View w) { return std::find(kBg2sg.begin(), kBg2sg.end(), w) != kBg2sg.end(); }

// the positions an opener at p can end at (every alternative of _OPENERS, \b included)
std::vector<size_t> opener_ends(const Text &x, size_t p) {
  std::vector<size_t> ends;
  if (p >= x.n() || !word(x.t[p])) return ends;
  const size_t e1 = x.word_end(p);
  const View w1 = x.t.substr(p, e1 - p);
  if (is_bg_imperative(w1)) ends.push_back(e1);
  // (можеш|можете) \s+ ли \s+ да \s+ (?:(?:ми|ни|го|я|ги)\s+)* BG_2SG
  if (w1 == U"можеш" || w1 == U"можете") {
    size_t q = x.ws1(e1);
    if (q != std::u32string::npos && x.is_word(q, U"ли")) {
      q = x.ws1(q + 2);
      if (q != std::u32string::npos && x.is_word(q, U"да")) {
        q = x.ws1(q + 2);
        while (q != std::u32string::npos) {
          const size_t e = x.word_end(q);
          const View w = x.t.substr(q, e - q);
          if (is_bg_2sg(w)) {
            ends.push_back(e);
            break;
          }
          if (w == U"ми" || w == U"ни" || w == U"го" || w == U"я" || w == U"ги") q = x.ws1(e);
          else break;
        }
      }
    }
  }
  // как \s+ се \s+ (казва|пише|изписва|превежда|произнася)
  if (w1 == U"как") {
    size_t q = x.ws1(e1);
    if (q != std::u32string::npos && x.is_word(q, U"се")) {
      q = x.ws1(q + 2);
      if (q != std::u32string::npos) {
        const size_t e = x.word_end(q);
        const View w = x.t.substr(q, e - q);
        if (w == U"казва" || w == U"пише" || w == U"изписва" || w == U"превежда" || w == U"произнася") ends.push_back(e);
      }
    }
  }
  // (?:(can|could|would|will) \s+ you \s+ (?:please \s+)?)? (VERB | tell\s+me | give\s+me | show\s+me | put\s+it)
  auto verb_at = [&](size_t q) {
    if (q == std::u32string::npos || q >= x.n() || !word(x.t[q])) return;
    const size_t e = x.word_end(q);
    const View w = x.t.substr(q, e - q);
    if (std::find(kEnVerb.begin(), kEnVerb.end(), w) != kEnVerb.end()) ends.push_back(e);
    const bool two = w == U"tell" || w == U"give" || w == U"show";
    if (two || w == U"put") {
      const size_t r = x.ws1(e);
      if (r != std::u32string::npos && x.is_word(r, two ? View(U"me") : View(U"it"))) ends.push_back(r + 2);
    }
  };
  verb_at(p);
  if (w1 == U"can" || w1 == U"could" || w1 == U"would" || w1 == U"will") {
    size_t q = x.ws1(e1);
    if (q != std::u32string::npos && x.is_word(q, U"you")) {
      q = x.ws1(q + 3);
      if (q != std::u32string::npos) {
        verb_at(q);
        if (x.is_word(q, U"please")) verb_at(x.ws1(q + 6));
      }
    }
  }
  // how \s+ (do|would|can|should) \s+ (you|i|we|one) \s+ (say|write|spell|translate)
  if (w1 == U"how") {
    size_t q = x.ws1(e1);
    if (q != std::u32string::npos) {
      size_t e = x.word_end(q);
      View w = x.t.substr(q, e - q);
      if (w == U"do" || w == U"would" || w == U"can" || w == U"should") {
        q = x.ws1(e);
        if (q != std::u32string::npos) {
          e = x.word_end(q);
          w = x.t.substr(q, e - q);
          if (w == U"you" || w == U"i" || w == U"we" || w == U"one") {
            q = x.ws1(e);
            if (q != std::u32string::npos) {
              e = x.word_end(q);
              w = x.t.substr(q, e - q);
              if (w == U"say" || w == U"write" || w == U"spell" || w == U"translate") ends.push_back(e);
            }
          }
        }
      }
    }
  }
  return ends;
}

// FILLERS: (?:(?:моля(?:\s+(?:те|ви))?|добре|ок|ok|okay|хайде|сега|и|а|ами|also|please|pls|kindly|now|and|then|so)[\s,]+)*
// every position the run of fillers can end at, from p
std::vector<size_t> filler_ends(const Text &x, size_t p) {
  std::vector<size_t> ends{p};
  static constexpr std::array<View, 18> single = {U"добре", U"ок", U"ok", U"okay", U"хайде", U"сега", U"и", U"а", U"ами",
                                                  U"also",  U"please", U"pls", U"kindly", U"now", U"and", U"then", U"so", U"моля"};
  auto after_sep = [&](size_t e) {  // [\s,]+ (the next word starts with a letter, so the longest run)
    size_t q = e;
    while (q < x.n() && (ws(x.t[q]) || x.t[q] == U',')) ++q;
    return q == e ? std::u32string::npos : q;
  };
  auto add = [&](size_t q) {
    if (q != std::u32string::npos && std::find(ends.begin(), ends.end(), q) == ends.end()) ends.push_back(q);
  };
  for (size_t i = 0; i < ends.size(); ++i) {  // a worklist: each position may start another filler
    const size_t cur = ends[i];
    if (cur >= x.n() || !word(x.t[cur])) continue;
    const size_t e = x.word_end(cur);
    const View w = x.t.substr(cur, e - cur);
    if (std::find(single.begin(), single.end(), w) != single.end()) add(after_sep(e));
    if (w == U"моля") {  // "моля те" / "моля ви" is one filler too
      const size_t q = x.ws1(e);
      if (q != std::u32string::npos && (x.is_word(q, U"те") || x.is_word(q, U"ви"))) add(after_sep(q + 2));
    }
  }
  return ends;
}

// The target at q, if one starts there: the ends it can have (\b before it, not negated; the lookaheads inside).
std::vector<size_t> target_ends(const Text &x, size_t q) {
  std::vector<size_t> ends;
  if (q >= x.n() || !word(x.t[q])) return ends;
  if (q > 0 && word(x.t[q - 1])) return ends;  // \b
  if (negated_before(x.t, q)) return ends;
  const View T = x.t;
  auto lit = [&](size_t p, View s) { return T.compare(p, s.size(), s) == 0; };
  // the bytes of a literal that ends in a word: its end is a word end
  auto lit_word = [&](size_t p, View s) { return lit(p, s) && (p + s.size() >= x.n() || !word(T[p + s.size()])); };

  // ---- Bulgarian
  if (lit(q, U"на")) {
    size_t p = x.ws1(q + 2);
    if (p != std::u32string::npos) {
      auto tail = [&](size_t e) { return x.tail_ok(e, U'-', {U"език", U"езика", U"йероглифи", U"символи", U"моля", U"ли", U"също", U"сега", U"отново", U"пак"}); };
      if (lit(p, U"китайски")) {
        if (lit(p, U"китайския") && tail(p + 9)) ends.push_back(p + 9);  // китайски(я)? , greedy first
        if (tail(p + 8)) ends.push_back(p + 8);
      }
      if (lit(p, U"мандарин")) {
        if (lit(p, U"мандарински") && tail(p + 11)) ends.push_back(p + 11);
        if (tail(p + 8)) ends.push_back(p + 8);
      }
    }
  }
  if (lit_word(q, U"по-китайски")) ends.push_back(q + 11);
  if (lit(q, U"с")) {  // с(?:ъс)? \s+ ((?:китайски\s+)?йероглифи | китайски \s+ (символи|знаци))
    auto rest = [&](size_t a) {
      if (a == std::u32string::npos) return;
      if (lit_word(a, U"йероглифи")) ends.push_back(a + 9);
      if (!lit(a, U"китайски")) return;
      const size_t b = x.ws1(a + 8);
      if (b == std::u32string::npos) return;
      if (lit_word(b, U"йероглифи")) ends.push_back(b + 9);
      if (lit_word(b, U"символи")) ends.push_back(b + 7);
      if (lit_word(b, U"знаци")) ends.push_back(b + 5);
    };
    rest(x.ws1(q + 1));
    if (lit(q + 1, U"ъс")) rest(x.ws1(q + 3));
  }

  // ---- English
  auto lang_tail = [&](size_t e) {
    return x.tail_ok(e, 0, {U"please", U"language", U"script", U"characters", U"too", U"only", U"instead", U"again", U"now", U"and", U"then", U"as", U"for", U"with"});
  };
  const size_t w1e = x.word_end(q);
  const View w1 = T.substr(q, w1e - q);
  if (w1 == U"in" || w1 == U"into" || w1 == U"to") {
    size_t p = x.ws1(w1e);
    if (p != std::u32string::npos) {
      std::vector<size_t> starts{p};
      if (lit(p, U"simplified")) {
        const size_t a = x.ws1(p + 10);
        if (a != std::u32string::npos) starts.push_back(a);
      }
      if (lit(p, U"traditional")) {
        const size_t a = x.ws1(p + 11);
        if (a != std::u32string::npos) starts.push_back(a);
      }
      for (const size_t s : starts)
        for (const View lang : {View(U"chinese"), View(U"mandarin"), View(U"cantonese")})
          if (lit(s, lang) && lang_tail(s + lang.size())) ends.push_back(s + lang.size());
    }
  }
  if (w1 == U"with" || w1 == U"using" || w1 == U"in") {
    const size_t p = x.ws1(w1e);
    if (p != std::u32string::npos) {
      for (const View lang : {View(U"chinese"), View(U"han")})
        if (lit(p, lang)) {
          const size_t a = x.ws1(p + lang.size());
          if (a != std::u32string::npos && lit_word(a, U"characters")) ends.push_back(a + 10);
        }
    }
  }
  if (w1 == U"in") {
    const size_t p = x.ws1(w1e);
    if (p != std::u32string::npos && lit_word(p, U"hanzi")) ends.push_back(p + 5);
  }
  return ends;
}

// Japanese, as target_ends: an answer in it needs kanji, and those are Han characters.
std::vector<size_t> japanese_ends(const Text &x, size_t q) {
  std::vector<size_t> ends;
  if (q >= x.n() || !word(x.t[q]) || (q > 0 && word(x.t[q - 1])) || negated_before(x.t, q)) return ends;
  const auto lit_word = [&](size_t p, View s) { return x.t.compare(p, s.size(), s) == 0 && (p + s.size() >= x.n() || !word(x.t[p + s.size()])); };
  const size_t w1e = x.word_end(q);
  const View w1 = x.t.substr(q, w1e - q);
  const size_t p = x.ws1(w1e);
  if (p != std::u32string::npos) {
    if (w1 == U"на" && lit_word(p, U"японски") &&
        x.tail_ok(p + 7, U'-', {U"език", U"езика", U"йероглифи", U"символи", U"моля", U"ли", U"също", U"сега", U"отново", U"пак"}))
      ends.push_back(p + 7);
    if (w1 == U"с" || w1 == U"със")
      for (const View s : {View(U"канджи"), View(U"японски йероглифи"), View(U"японски символи"), View(U"японски знаци")})
        if (lit_word(p, s)) ends.push_back(p + s.size());
    if ((w1 == U"in" || w1 == U"into" || w1 == U"to") && lit_word(p, U"japanese") &&
        x.tail_ok(p + 8, 0, {U"please", U"language", U"script", U"characters", U"too", U"only", U"instead", U"again", U"now", U"and", U"then", U"as", U"for", U"with"}))
      ends.push_back(p + 8);
    if (w1 == U"in" || w1 == U"into" || w1 == U"to" || w1 == U"with" || w1 == U"using")
      for (const View s : {View(U"kanji"), View(U"japanese characters")})
        if (lit_word(p, s)) ends.push_back(p + s.size());
  }
  if (lit_word(q, U"по-японски")) ends.push_back(q + 10);
  return ends;
}

bool is_clause_punct(char32_t c) { return c == U'.' || c == U'!' || c == U'?' || c == U';' || c == U':' || c == U','; }

// the tail of the line-only form: \s*(?:,?\s*(?:моля|please))?\s*[.!?]*\s*$
bool only_tail(const Text &x, size_t p) {
  auto finish = [&](size_t q) {
    q = x.skip_ws(q);
    while (q < x.n() && (x.t[q] == U'.' || x.t[q] == U'!' || x.t[q] == U'?')) ++q;
    const size_t run_end = x.skip_ws(q);
    for (size_t e = q; e <= run_end; ++e)
      if (x.at_eol(e)) return true;
    return false;
  };
  if (finish(p)) return true;
  size_t q = x.skip_ws(p);
  if (q < x.n() && x.t[q] == U',') ++q;
  q = x.skip_ws(q);
  for (const View w : {View(U"моля"), View(U"please")})
    if (x.t.compare(q, w.size(), w) == 0 && finish(q + w.size())) return true;
  return false;
}

}  // namespace

bool negated_before(std::u32string_view t, size_t q) {
  if (q < 2 || !ws(t[q - 1])) return false;
  for (const View w : {View(U"не"), View(U"not"), View(U"no"), View(U"never"), View(U"никога"), View(U"than"), View(U"вместо")}) {
    if (q - 1 < w.size()) continue;
    const size_t s = q - 1 - w.size();
    if (t.compare(s, w.size(), w) != 0) continue;
    if (s == 0 || !word(t[s - 1])) return true;  // \b before the word
  }
  return false;
}

namespace {

// A question for the characters themselves: "what is" / "what's" / "какъв е" / "кой е" or an opener, then one of `names`
// ("kanji for") in the same clause. "What is ... in Chinese" alone is no ask: people also ask why an answer came in Chinese.
bool asks_characters(const Text &x, size_t p, std::initializer_list<View> names) {
  std::vector<size_t> ends = opener_ends(x, p);
  if (p < x.n() && word(x.t[p])) {
    const size_t e = x.word_end(p), q = x.ws1(e);
    const View w = x.t.substr(p, e - p);
    if (w == U"what" && e + 1 < x.n() && (x.t[e] == U'\'' || x.t[e] == U'’') && x.is_word(e + 1, U"s")) ends.push_back(e + 2);
    if (q != std::u32string::npos && ((w == U"what" && (x.is_word(q, U"is") || x.is_word(q, U"are"))) || ((w == U"какъв" || w == U"кой") && x.is_word(q, U"е"))))
      ends.push_back(x.word_end(q));
  }
  for (const size_t e : ends)
    for (size_t q = e; q < x.n() && q <= e + 80 && !(x.t[q] == U'\n' || x.t[q] == U'.' || x.t[q] == U'!' || x.t[q] == U'?' || x.t[q] == U';' || x.t[q] == U':' || x.t[q] == U','); ++q)
      if (word(x.t[q]) && !word(x.t[q - 1]))
        for (const View s : names)
          if (x.t.compare(q, s.size(), s) == 0 && (q + s.size() >= x.n() || !word(x.t[q + s.size()]))) return true;
  return false;
}

// The ask of the pattern above for one language: target = its ends at a position; characters = what a question for its
// characters names.
template <class Target>
bool asked(std::string_view utf8, const Target &target, std::initializer_list<View> characters) {
  std::u32string raw;
  uc::decode_utf8(utf8, raw);
  const std::u32string low = lower_of(raw);
  const Text x{low};
  // line starts (^) and the positions after a clause punctuation
  std::vector<size_t> starts{0};
  for (size_t i = 0; i < low.size(); ++i)
    if (low[i] == U'\n' || is_clause_punct(low[i])) starts.push_back(i + 1);
  for (const size_t s : starts) {
    const size_t p = x.skip_ws(s);
    for (const size_t fp : filler_ends(x, p)) {
      if (asks_characters(x, fp, characters)) return true;
      for (const size_t e : opener_ends(x, fp)) {
        for (size_t k = 0; k <= 80; ++k) {  // [^.!?;:,\n]{0,80}? then the target
          const size_t q = e + k;
          if (!target(x, q).empty()) return true;
          if (q >= low.size() || is_clause_punct(low[q]) || low[q] == U'\n') break;
        }
      }
    }
  }
  // a line that is only the target
  for (const size_t s : starts) {
    if (s != 0 && low[s - 1] != U'\n') continue;
    const size_t p = x.skip_ws(s);
    for (const size_t fp : filler_ends(x, p))
      for (const size_t te : target(x, fp))
        if (only_tail(x, te)) return true;
  }
  return false;
}

// Two kana letters in a row: Japanese text (one alone is an emoticon's).
bool has_kana_text(std::string_view utf8) {
  std::u32string t;
  uc::decode_utf8(utf8, t);
  const auto letter = [](char32_t c) { return (c >= 0x3041 && c <= 0x3096) || (c >= 0x30A1 && c <= 0x30FA) || (c >= 0xFF66 && c <= 0xFF9D); };
  for (size_t i = 1; i < t.size(); ++i)
    if (letter(t[i - 1]) && letter(t[i])) return true;
  return false;
}

// Han in what a schema makes the answer hold word for word: enum and const strings, property names (not descriptions).
bool schema_has_han(const json::Value &s, int depth) {
  constexpr int kMaxDepth = 64;
  if (depth > kMaxDepth) return false;
  const auto text = [](const json::Value &v) { return v.is_string() && has_han(v.str); };
  if (s.is_array()) return std::ranges::any_of(s.arr, [&](const json::Value &v) { return schema_has_han(v, depth + 1); });
  for (const auto &[key, v] : s.obj) {
    if (key == "const" && text(v)) return true;
    if (key == "enum" && std::ranges::any_of(v.arr, text)) return true;
    if (key == "properties" && std::ranges::any_of(v.obj, [](const auto &p) { return has_han(p.first); })) return true;
    if (schema_has_han(v, depth + 1)) return true;
  }
  return false;
}

}  // namespace

bool asked_for_chinese(std::string_view utf8) {
  return asked(utf8, target_ends, {U"chinese character for", U"chinese characters for", U"hanzi for", U"китайския йероглиф за", U"китайският йероглиф за"});
}
bool asked_for_japanese(std::string_view utf8) {
  return asked(utf8, japanese_ends, {U"japanese character for", U"japanese characters for", U"kanji for", U"японския йероглиф за", U"японският йероглиф за"});
}

bool format_has_han(const json::Value &request) {
  const auto choices = [](const json::Value *c) { return c && std::ranges::any_of(c->arr, [](const json::Value &v) { return v.is_string() && has_han(v.str); }); };
  const json::Value *so = request.get_object("structured_outputs");
  if (choices(request.get_array("guided_choice")) || choices(so ? so->get_array("choice") : nullptr)) return true;
  for (const json::Value *schema : {request.get("guided_json"), so ? so->get("json") : nullptr, request.get("response_format")}) {
    if (!schema) continue;
    json::Value parsed;
    if (schema->is_string() && json::parse(schema->str, parsed)) schema = &parsed;
    if (schema_has_han(*schema, 0)) return true;
  }
  return false;
}

const char *auto_rule(const json::Value &messages) {
  const std::string text = latest_user_text(messages);
  if (has_han(text)) return "auto-latest-user-han";
  if (asked_for_chinese(text)) return "auto-asked-chinese";
  if (has_kana_text(text)) return "auto-latest-user-kana";
  if (asked_for_japanese(text)) return "auto-asked-japanese";
  return nullptr;
}

Decision decide_chat(Mode mode, std::optional<bool> explicit_flag, const json::Value *messages) {
  if (explicit_flag) return {*explicit_flag, *explicit_flag ? nullptr : "explicit"};
  if (mode != Mode::automatic) return {mode == Mode::on, mode == Mode::on ? nullptr : "default-off"};
  const char *rule = messages ? auto_rule(*messages) : nullptr;
  return {rule == nullptr, rule};
}

Decision decide_prompt(Mode mode, std::optional<bool> explicit_flag, bool prompt_has_han) {
  if (explicit_flag) return {*explicit_flag, *explicit_flag ? nullptr : "explicit"};
  if (mode != Mode::automatic) return {mode == Mode::on, mode == Mode::on ? nullptr : "default-off"};
  return {!prompt_has_han, prompt_has_han ? "auto-prompt-han" : nullptr};
}

}  // namespace xenithium::text::han
