// xenithium-test-han-mask: the token ids that write Han characters and the texts that ask for them (text/han_mask).
// XENITHIUM_TOKENIZER_MODEL: a checkpoint folder whose tokenizer.json is checked too.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "xenithium/text/han_mask.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace text = xenithium::text;
namespace json = xenithium::json;

namespace {

int failures = 0, checks = 0;
void expect(bool ok, const std::string &what) {
  ++checks;
  if (!ok) ++failures, std::printf("FAIL %s\n", what.c_str());
}

void test_token_bytes() {
  const auto yes = [](std::string_view b, const char *what) { expect(text::writes_han(b), std::string("writes Han: ") + what); };
  const auto no = [](std::string_view b, const char *what) { expect(!text::writes_han(b), std::string("writes no Han: ") + what); };
  yes("中", "U+4E2D"), yes(" 中a", "between other text"), yes("㐀", "extension A"), yes("豈", "compatibility"), yes("𠀀", "extension B");
  yes("\xE4", "the start of U+4000-4FFF"), yes("\xE4\xB8", "two bytes of three"), yes("a\xE9", "text, then a start"), yes("\xE3\x90", "extension A's start");
  yes("\xEF\xA4", "a compatibility start"), yes("\xF0\xA0", "extension B's start");
  no("", "empty"), no("hello", "Latin"), no("Бъл", "Cyrillic"), no("カな", "kana"), no("한국", "Hangul"), no("。「", "CJK punctuation"), no("Ａ", "full-width"), no("😀", "emoji"), no("䷀", "a hexagram");
  no("\xE3", "a start kana share"), no("\xE3\x82", "kana's start"), no("\xEF", "a start full-width forms share"), no("\xF0", "a start emoji share"), no("\xF0\x9F", "emoji's start");
  no("\xE4\xB7", "hexagrams' start"), no("\xB8\xAD", "continuation bytes"), no("\xD0", "a Cyrillic start"), no("\xE2\x80", "a dash's start");
}

void test_asks() {
  for (const char *t : {"Translate this into Chinese", "how do you say water in JAPANESE?", "What is the kanji for water?", "Übersetze das ins Chinesische", "Traduis en chinois",
                        "Tradúcelo al chino", "Traduza para o japonês", "Scrivilo in giapponese", "Напиши го на китайски", "ПРЕВЕДИ НА ЯПОНСКИ", "Напиши иероглиф", "好", "what does 道 mean", "ありがとう"})
    expect(text::asks_for_han(t), std::string("asks: ") + t);
  for (const char *t : {"", "Hello", "Ein Gedicht über das Meer", "Écris un poème", "Разкажи за Китай", "The machines are on", "¯\\_(ツ)_/¯", "한국어로 답해 주세요"})
    expect(!text::asks_for_han(t), std::string("does not ask: ") + t);
}

void test_last_user_text() {
  const auto of = [](const char *s) {
    json::Value v;
    expect(json::parse(s, v), std::string("parses: ") + s);
    return text::last_user_text(v);
  };
  expect(of(R"([{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"},{"role":"tool","content":"d"}])") == "c", "the last user message, not the tool's");
  expect(of(R"([{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url"},{"type":"text","text":"b"}]}])") == "a\nb", "its text parts");
  expect(of(R"([{"role":"system","content":"a"}])").empty() && of("[]").empty() && of(R"([{"role":"user"}])").empty(), "no user text");
}

void test_tokenizer() {
  const char *dir = std::getenv("XENITHIUM_TOKENIZER_MODEL");
  text::Tokenizer tok;
  std::string err;
  if (!dir || !tok.load(dir, err)) {
    std::printf("SKIP the checkpoint's tokenizer: XENITHIUM_TOKENIZER_MODEL%s\n", err.empty() ? " is not set" : (": " + err).c_str());
    return;
  }
  const int64_t vocab = (tok.vocab_size() + 511) / 256 * 256;  // a logits row past the last id
  const std::vector<uint64_t> bits = text::han_token_set(tok, vocab);
  const auto denied = [&](int32_t id) { return ((bits[static_cast<size_t>(id) >> 6] >> (id & 63)) & 1) != 0; };
  int n = 0, special = 0;
  for (int32_t id = 0; id < vocab; ++id) n += denied(id), special += denied(id) && (id >= tok.vocab_size() || tok.is_special(id));
  std::printf("%d of %d ids write Han\n", n, tok.vocab_size());
  expect(n > 0 && special == 0, "some ids are in the set, no special one and none past the tokenizer's");
  const auto open = [&](const char *t) {
    for (const int32_t id : tok.encode(t))
      if (denied(id)) return false;
    return true;
  };
  for (const char *t : {"Hello, world. 123 — “ok” 😀", "Здравей, как си?", "Schöne Grüße, à bientôt", "ありがとう、カタカナ。", "안녕하세요", "Ａ１"}) expect(open(t), std::string("stays writable: ") + t);
  for (const char *t : {"中文", "服务", "道"}) expect(!open(t), std::string("is not: ") + t);
}

}  // namespace

int main() {
  test_token_bytes();
  test_asks();
  test_last_user_text();
  test_tokenizer();
  std::printf("han-mask: %d checks, %d failed\n", checks, failures);
  return failures != 0;
}
