// xenithium-test-schema-constraint-host: what a client's JSON schema may cost and what it holds (text/json_constraint), on the host.
//   1. a schema whose references lead back to itself, or whose alternatives multiply through shared $defs, is refused or
//      matched at once: its mask runs inside the engine's step, where a deep recursion ends the server and a long walk
//      stops every request;
//   2. a string's minLength / maxLength does not cost a mask per character (counted over a byte vocabulary; with
//      XEN_TEST_TOKENIZER_DIR also against a request's matching time, over a real one);
//   3. an additional property never takes a declared name, and anyOf beside properties keeps them.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "byte_tokenizer.hpp"
#include "xenithium/core/constraint_budget.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

using Spec = std::shared_ptr<const core::ConstraintSpec>;
using Vocab = std::shared_ptr<const text::ConstraintVocab>;

Spec compile(const Vocab &cv, const std::string &schema, std::string &err) {
  json::Value v;
  err.clear();
  if (!json::parse(schema, v, &err)) return nullptr;
  return text::compile_json_constraint(v, false, cv, -1, err);
}

double ms_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

// `levels` definitions, each an anyOf of `width` references to the next one; the last is a string.
std::string nested_any_of(int levels, int width) {
  std::string s = R"({"$defs":{)";
  for (int i = 0; i < levels; ++i) {
    s += std::string(i ? "," : "") + "\"a" + std::to_string(i) + "\":{\"anyOf\":[";
    for (int w = 0; w < width; ++w) s += std::string(w ? "," : "") + (i + 1 < levels ? "{\"$ref\":\"#/$defs/a" + std::to_string(i + 1) + "\"}" : R"({"type":"string"})");
    s += "]}";
  }
  return s + R"(},"$ref":"#/$defs/a0"})";
}

void reference_cases(const text::Tokenizer &tok, const Vocab &cv) {
  std::string err;
  for (const char *s : {R"({"$ref":"#"})", R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
                        R"({"type":"object","properties":{"x":{"anyOf":[{"$ref":"#/$defs/A"}]}},"$defs":{"A":{"$ref":"#/$defs/A"}}})"})
    expect(!compile(cv, s, err) && err.find("itself") != std::string::npos, std::string("a $ref that leads only to itself is refused: ") + s + " (" + err + ")");
  {  // alternatives beside the loop still describe values
    const Spec spec = compile(cv, R"({"anyOf":[{"$ref":"#"},{"type":"string"}]})", err);
    expect(spec != nullptr, "anyOf of itself and a string compiles: " + err);
    if (spec) {
      const auto good = text::walk_constraint(*spec, tok.encode(R"("ab")")), bad = text::walk_constraint(*spec, tok.encode("1"));
      expect(good.first_rejected < 0 && good.complete && bad.first_rejected == 0, "... and stands for the string");
    }
  }
  {  // ordinary recursion, through a property
    const Spec spec = compile(cv, R"({"$defs":{"n":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/n"},{"type":"null"}]}},"required":["v","next"]}},"$ref":"#/$defs/n"})", err);
    expect(spec && text::walk_constraint(*spec, tok.encode(R"({"v":1,"next":{"v":2,"next":null}})")).complete, "a recursive object still matches: " + err);
  }
  for (const int levels : {4, 9}) {
    const auto t0 = std::chrono::steady_clock::now();
    const Spec spec = compile(cv, nested_any_of(levels, 8), err);
    const bool ok = spec && text::walk_constraint(*spec, tok.encode(R"("ab")")).complete;
    expect(ok && ms_since(t0) < 1000, std::to_string(levels) + " levels of anyOf over shared $defs match in " + std::to_string(ms_since(t0)) + " ms");
  }
  {  // many different alternatives at one place: bounded by work, the request fails and the step goes on
    std::string s = R"({"anyOf":[)";
    for (int i = 1; i <= 200; ++i) s += std::string(i > 1 ? "," : "") + R"({"type":"string","pattern":"^[a-z ]*)" + std::string(static_cast<size_t>(i % 100 + 1), 'x') + R"($"})";
    const Spec spec = compile(cv, s + "]}", err);
    if (spec) {
      const auto t0 = std::chrono::steady_clock::now();
      auto c = spec->start();
      for (const int32_t t : tok.encode("\"aaaaaaaaaaaaaaaa")) c->allowed(), c->accept(t);
      expect(ms_since(t0) < 10000, "200 patterns at one place take " + std::to_string(ms_since(t0)) + " ms for 17 tokens");
    } else {
      expect(!err.empty(), "200 patterns at one place are refused: " + err);
    }
  }
}

void length_cases(const text::Tokenizer &tok, const Vocab &cv) {
  std::string err;
  const std::string body(600, 'a');
  struct Case {
    const char *bounds;
    int most;
  };
  for (const Case &c : {Case{R"("minLength":1)", 30}, {R"("maxLength":2000)", 30}, {R"("minLength":3,"maxLength":900)", 30}, {R"("pattern":"^[a-c]+$","minLength":2)", 30},
                        {R"("pattern":"^[a-c]+$","maxLength":900)", 30}}) {
    const Spec spec = compile(cv, std::string(R"({"type":"object","properties":{"fact":{"type":"string",)") + c.bounds + R"(}},"required":["fact"]})", err);
    if (!spec) {
      expect(false, std::string(c.bounds) + " compiles: " + err);
      continue;
    }
    const auto w = text::walk_constraint(*spec, tok.encode("{\"fact\":\"" + body + "\"}"));
    expect(w.first_rejected < 0 && w.complete && w.masks_computed <= c.most, std::string(c.bounds) + ": 600 characters take " + std::to_string(w.masks_computed) + " masks");
  }
  // the bounds hold to the character, near them and far from them
  struct Bound {
    const char *schema, *what;
    int min, max;
  };
  for (const Bound &b : {Bound{R"({"type":"string","minLength":3,"maxLength":40})", "3 to 40", 3, 40}, {R"({"type":"string","minLength":20})", "20 and more", 20, 100000},
                         {R"({"type":"string","maxLength":5})", "up to 5", 0, 5}, {R"({"type":"string","pattern":"^(?:é|b)*$","minLength":4,"maxLength":30})", "a pattern, 4 to 30", 4, 30}}) {
    const Spec spec = compile(cv, b.schema, err);
    bool ok = spec != nullptr;
    for (int n = 0; ok && n <= 60; ++n) {
      std::string s = "\"";
      for (int i = 0; i < n; ++i) s += i % 2 ? "é" : "b";
      const auto w = text::walk_constraint(*spec, tok.encode(s + "\""));
      const bool in = n >= b.min && n <= b.max;
      ok = in == (w.first_rejected < 0 && w.complete);
      if (!ok) std::printf("   %s: length %d\n", b.what, n);
    }
    expect(ok, std::string("lengths 0 to 60 against ") + b.what + " " + err);
  }
  {
    const Spec spec = compile(cv, R"({"type":"array","items":{"type":"integer"},"minItems":2})", err);
    expect(spec && !text::walk_constraint(*spec, tok.encode("[1]")).complete && text::walk_constraint(*spec, tok.encode("[1,2,3,4,5]")).complete, "minItems without maxItems");
  }
}

void object_cases(const text::Tokenizer &tok, const Vocab &cv) {
  std::string err;
  struct Case {
    const char *schema;
    std::vector<const char *> good, bad;
  };
  for (const Case &c : std::vector<Case>{
           {R"({"type":"object","properties":{"id":{"type":"integer"},"b":{"type":"string"}},"required":["id","b"],"additionalProperties":true})",
            {R"({"id":1,"b":"x"})", R"({"id":1,"b":"x","c":[1]})", R"({"i":0,"id":1,"b":"x"})", R"({"idx":0,"id":1,"b":"x"})"},
            {R"({"id":"wrong","id":1,"b":"x"})", R"({"id":1,"b":2})", R"({"b":"x","id":1,"b":"x"})"}},
           {R"({"type":"object","properties":{"kind":{"type":"string"}},"required":["kind"],"anyOf":[{"properties":{"a":{"type":"integer"}},"required":["a"]},{"properties":{"b":{"type":"integer"}},"required":["b"]}]})",
            {R"({"kind":"k","a":1})", R"({"kind":"k","b":1})"},
            {R"({"a":1})", R"({"kind":"k"})"}},
           {R"({"type":"object","properties":{"kind":{"type":"string"}},"required":["kind"],"oneOf":[{"$ref":"#/$defs/A"},{"properties":{"kind":{"const":"b"}}}],"$defs":{"A":{"type":"object","properties":{"kind":{"const":"a"},"n":{"type":"integer"}},"required":["n"]}}})",
            {R"({"kind":"a","n":1})", R"({"kind":"b"})"},
            {R"({"kind":"a"})", R"({"kind":"c"})"}},
           {R"({"type":"object","anyOf":[{"properties":{"a":{"type":"integer"}},"required":["a"]},{"properties":{"b":{"type":"integer"}},"required":["b"]}]})", {R"({"a":1})", R"({"b":1})"}, {"{}"}}}) {
    const Spec spec = compile(cv, c.schema, err);
    expect(spec != nullptr, std::string("compiles: ") + c.schema + " " + err);
    if (!spec) continue;
    for (const char *s : c.good) {
      const auto w = text::walk_constraint(*spec, tok.encode(s));
      expect(w.first_rejected < 0 && w.complete, std::string("taken: ") + s);
    }
    for (const char *s : c.bad) {
      const auto w = text::walk_constraint(*spec, tok.encode(s));
      expect(w.first_rejected >= 0 || !w.complete, std::string("not taken: ") + s);
    }
  }
}

// A paragraph as a bounded string over a real vocabulary, under the matching time a request has (--grammar-match-ms 20).
void real_vocabulary(const char *dir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) return expect(false, "tokenizer: " + err);
  const auto cv = text::ConstraintVocab::build(tok, tok.vocab_size() + 64, {tok.token_id("<|im_end|>")});
  std::string body;
  for (int i = 0; i < 4; ++i) body += "The weekly job moved to the night, and a mail is sent when it fails; the last failure was seen only after three days. ";
  for (const char *bounds : {R"("minLength":1)", R"("maxLength":2000)", R"("maxLength":480)", R"("pattern":"^\\S.*$","maxLength":2000)"}) {
    const Spec spec = compile(cv, std::string(R"({"type":"object","properties":{"fact":{"type":"string",)") + bounds + R"(}},"required":["fact"]})", err);
    if (!spec) {
      expect(false, std::string(bounds) + " compiles: " + err);
      continue;
    }
    auto c = core::budget_constraint(spec->start(), core::MatchBudget{std::chrono::milliseconds(20)});
    const auto ids = tok.encode("{\"fact\": \"" + body + "\"}");
    const auto t0 = std::chrono::steady_clock::now();
    size_t at = 0;
    for (; at < ids.size() && !c->failed(); ++at) c->allowed(), c->accept(ids[at]);
    expect(!c->failed(), std::string(bounds) + ": " + std::to_string(at) + " of " + std::to_string(ids.size()) + " tokens in " + std::to_string(ms_since(t0)) + " ms " + c->failure());
  }
}

}  // namespace

int main() {
  const std::string dir = byte_tokenizer::write_tokenizer_dir("schema-constraint");
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) {
    std::printf("tokenizer: %s\n", err.c_str());
    return 1;
  }
  const auto cv = text::ConstraintVocab::build(tok, byte_tokenizer::kVocab, {byte_tokenizer::kEos});
  length_cases(tok, cv);
  object_cases(tok, cv);
  if (const char *real = std::getenv("XEN_TEST_TOKENIZER_DIR"); real && *real) real_vocabulary(real);
  else std::printf("schema-constraint-host: XEN_TEST_TOKENIZER_DIR not set, the real-vocabulary cases skipped\n");
  reference_cases(tok, cv);  // last: a recursion here ends the process
  std::filesystem::remove_all(dir);
  std::printf("%d failures\n", g_failures);
  return g_failures ? 1 : 0;
}
