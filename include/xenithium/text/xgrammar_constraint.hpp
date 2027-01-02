// Structured output through xgrammar (https://github.com/mlc-ai/xgrammar, Apache-2.0): regular expressions, grammars
// (xgrammar's EBNF or Lark), structural tags, and the JSON schemas the native grammar
// (json_constraint.hpp) cannot express. Opt-in at build time: -DXENITHIUM_XGRAMMAR=ON with XENITHIUM_XGRAMMAR_SOURCE =
// an xgrammar checkout (its dlpack and picojson submodules initialised). Without it every compile answers an error
// that says so (the server turns it into a 400), and xgrammar_available() is false.
// The vocabulary is the native grammar's: a token's decoded bytes, special tokens never inside a document. Structural
// tags are the exception: they compile against a second view in which the chat format's markup tokens (Qwen's
// <think>, </think>, <tool_call>, </tool_call>, special in Qwen4) are text, so a tag can begin or end with one (named in
// a token element, or spelled as text: either way the special token itself). The model's EOS ids end a document.
// Known differences from the native JSON grammar (json_constraint.hpp), which only matter for the schemas it refuses
// and xgrammar then serves: a string with minLength / maxLength cannot contain escapes, and pattern / format override
// minLength / maxLength (xgrammar's converter).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::text {

bool xgrammar_available();

// The tokenizer as xgrammar sees it plus its grammar compiler (which caches compiled grammars); built once per
// tokenizer and shared by every grammar.
class XgrammarVocab {
 public:
  // markup: the special tokens a structural tag may contain (the chat parser's markup).
  static std::shared_ptr<const XgrammarVocab> build(const Tokenizer &tok, int64_t model_vocab, const std::vector<int32_t> &eos,
                                                    const std::vector<int32_t> &markup, std::string &err);
  ~XgrammarVocab();
  struct Impl;
  Impl &impl() const { return *impl_; }

 private:
  XgrammarVocab();
  std::unique_ptr<Impl> impl_;
};

enum class XgrammarKind : uint8_t {
  regex,           // the whole output matches the expression (Rust regex syntax)
  grammar,         // EBNF with a `root` rule, or Lark with a `start` rule (told apart by grammar_is_lark)
  structural_tag,  // xgrammar's structural tag JSON ({"type": "structural_tag", "format": ...})
  json_schema,     // a JSON schema (the fallback for schemas the native grammar refuses)
};
const char *xgrammar_kind_name(XgrammarKind k);

// True when the text looks like a Lark grammar rather than EBNF: no line defines a rule with `::=`.
bool grammar_is_lark(const std::string &grammar);

// A second way to start before start_after (a tool call opened inside the reasoning): `token`, once the model's own tokens
// after it have gone on as the constrained text for `bytes` bytes. Until then nothing is forced: the token alone may be
// a mention.
struct StartWith {
  int32_t token = -1;  // -1 = none
  int bytes = 0;
};

// What follows <tool_call> before the tool grammar takes over (StartWith::bytes). It ends before the '=': a tokenizer
// can join that to what comes next (`=>` of a call with no name), and a token reaching past the watched bytes into a
// broken call would end the watch instead of being masked.
inline constexpr std::string_view kCallOpening = "\n<function";

// start_after >= 0: the constraint starts after this token (a thinking chat's </think>); every token is allowed before
// it. start_with: see StartWith. nullptr + err (a message for a 400) when the source does not compile.
std::shared_ptr<const core::ConstraintSpec> compile_xgrammar_constraint(const XgrammarVocab &vocab, XgrammarKind kind,
                                                                        const std::string &source, int32_t start_after,
                                                                        std::string &err, StartWith start_with = {});

// The first rule of a JSON schema that neither grammar enforces, in words for a client's error; empty = none. xgrammar
// compiles these and drops them without a sign: not, if with then / else, and allOf with more than one schema (any JSON
// value then). Only what the document can reach counts: an unused $defs entry does not, nor the data of const / enum.
std::string unenforced_schema_rule(const json::Value &schema);

// Whether a number or integer the document can reach has a minimum, maximum, exclusiveMinimum or exclusiveMaximum: the
// native grammar takes any number there, xgrammar enforces them.
bool has_number_limits(const json::Value &schema);

// For the gates: as walk_constraint (json_constraint.hpp).
struct XgrammarWalk {
  int first_rejected = -1;
  bool complete = false;
};
XgrammarWalk walk_xgrammar(const core::ConstraintSpec &spec, const std::vector<int32_t> &ids);

}  // namespace xenithium::text
