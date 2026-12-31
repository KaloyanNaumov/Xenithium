// Xenithium · structured output through xgrammar (see the header).
#include "xenithium/text/xgrammar_constraint.hpp"

#include <string>
#include <vector>
#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <atomic>
#include <exception>
#include <optional>
#include <string_view>

#include "xenithium/util/json.hpp"

#if XENITHIUM_HAVE_XGRAMMAR
#include <xgrammar/xgrammar.h>
#endif

namespace xenithium::text {

namespace {

// "#", "#/$defs/x", "#/a/0/b": what a local reference names (JSON pointer), or null.
const json::Value *schema_ref(const json::Value &root, const std::string &ref) {
  if (ref.empty() || ref[0] != '#') return nullptr;
  const json::Value *v = &root;
  for (size_t at = 1; at < ref.size();) {
    if (ref[at] != '/') return nullptr;
    const size_t end = std::min(ref.find('/', at + 1), ref.size());
    std::string key;
    for (size_t i = at + 1; i < end; ++i) {
      if (ref[i] == '~' && i + 1 < end && (ref[i + 1] == '0' || ref[i + 1] == '1')) key += ref[++i] == '0' ? '~' : '/';
      else key += ref[i];
    }
    if (v->is_array()) {
      if (key.empty() || key.size() > 9 || key.find_first_not_of("0123456789") != std::string::npos) return nullptr;
      const size_t n = std::stoul(key);
      v = n < v->arr.size() ? &v->arr[n] : nullptr;
    } else {
      v = v->is_object() ? v->get(key) : nullptr;
    }
    if (!v) return nullptr;
    at = end;
  }
  return v;
}

// Every schema the document can reach, until `stop` returns true for one (then true). `stop` also sees which of them are
// read for their type and the rules beside it (typed): not a reference, a constant or a combination.
template <class Stop>
bool any_schema(const json::Value &schema, const Stop &stop) {
  std::vector<const json::Value *> todo{&schema};
  std::unordered_set<const json::Value *> seen;  // a recursive schema refers to itself
  const auto each = [&](const json::Value *list) {
    for (size_t i = list->arr.size(); i-- > 0;) todo.push_back(&list->arr[i]);
  };
  while (!todo.empty()) {
    const json::Value &s = *todo.back();
    todo.pop_back();
    if (!s.is_object() || !seen.insert(&s).second) continue;
    const bool typed = !s.get_string("$ref") && !s.get("const") && !s.get("enum") && !s.get_array("anyOf") && !s.get_array("oneOf") && !s.get_array("allOf");
    if (stop(s, typed)) return true;
    // the order in which both grammars read a schema: what comes first decides, the rest beside it is not read
    if (const std::string *ref = s.get_string("$ref")) {
      if (const json::Value *v = schema_ref(schema, *ref)) todo.push_back(v);
      continue;
    }
    if (s.get("const") || s.get("enum")) continue;
    if (const json::Value *a = s.get_array("anyOf")) { each(a); continue; }
    if (const json::Value *a = s.get_array("oneOf")) { each(a); continue; }
    if (const json::Value *a = s.get_array("allOf")) {
      each(a);
      continue;
    }
    for (const char *k : {"properties", "patternProperties"})
      if (const json::Value *m = s.get_object(k))
        for (const auto &member : m->obj) todo.push_back(&member.second);
    if (const json::Value *a = s.get_array("prefixItems")) each(a);
    for (const char *k : {"items", "additionalProperties", "propertyNames", "unevaluatedProperties", "unevaluatedItems"})
      if (const json::Value *v = s.get(k)) todo.push_back(v);
  }
  return false;
}

}  // namespace

std::string unenforced_schema_rule(const json::Value &schema) {
  std::string rule;
  any_schema(schema, [&](const json::Value &s, bool) {
    if (s.get("not")) rule = "'not'";
    else if (s.get("if") && (s.get("then") || s.get("else"))) rule = "'if' with 'then' or 'else'";
    else if (s.get_string("$ref") || s.get("const") || s.get("enum") || s.get_array("anyOf") || s.get_array("oneOf")) return false;
    else if (const json::Value *a = s.get_array("allOf"); a && a->arr.size() > 1) rule = "'allOf' with more than one schema";
    return !rule.empty();
  });
  return rule;
}

bool has_number_limits(const json::Value &schema) {
  const auto number = [](const json::Value *t) { return t && t->is_string() && (t->str == "number" || t->str == "integer"); };
  return any_schema(schema, [&](const json::Value &s, bool typed) {
    const json::Value *t = s.get("type");
    if (!typed || !(number(t) || (t && t->is_array() && std::any_of(t->arr.begin(), t->arr.end(), [&](const json::Value &x) { return number(&x); })))) return false;
    for (const char *k : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})
      if (s.get(k)) return true;
    return false;
  });
}

const char *xgrammar_kind_name(XgrammarKind k) {
  switch (k) {
    case XgrammarKind::regex: return "regex";
    case XgrammarKind::grammar: return "grammar";
    case XgrammarKind::structural_tag: return "structural_tag";
    case XgrammarKind::json_schema: return "json_schema";
  }
  return "?";
}

// Lark unless a line (comments `#` / `//` removed) defines a rule with `::=`.
bool grammar_is_lark(const std::string &g) {
  if (g.empty()) return false;
  size_t from = 0;
  while (from <= g.size()) {
    size_t to = g.find('\n', from);
    if (to == std::string::npos) to = g.size();
    std::string_view line(g.data() + from, to - from);
    const size_t c1 = line.find('#'), c2 = line.find("//");
    line = line.substr(0, std::min(c1, c2));
    if (line.find("::=") != std::string_view::npos) return false;
    from = to + 1;
  }
  return true;
}

#if XENITHIUM_HAVE_XGRAMMAR

bool xgrammar_available() { return true; }

struct XgrammarVocab::Impl {
  const Tokenizer *tok = nullptr;
  int64_t vocab = 0;
  std::vector<int32_t> eos, markup;
  // plain: special tokens never in a document (regex, grammars, JSON schemas); tags: the markup tokens are text
  std::unique_ptr<xgrammar::TokenizerInfo> info, tag_info;
  std::unique_ptr<xgrammar::GrammarCompiler> compiler, tag_compiler;
};

XgrammarVocab::XgrammarVocab() : impl_(std::make_unique<Impl>()) {}
XgrammarVocab::~XgrammarVocab() = default;

std::shared_ptr<const XgrammarVocab> XgrammarVocab::build(const Tokenizer &tok, int64_t model_vocab,
                                                           const std::vector<int32_t> &eos, const std::vector<int32_t> &markup,
                                                           std::string &err) {
  std::shared_ptr<XgrammarVocab> v(new XgrammarVocab());
  Impl &m = *v->impl_;
  m.tok = &tok;
  m.vocab = model_vocab;
  m.eos = eos;
  // RAW: each entry is the token's bytes. "" = a special token (xgrammar never puts one inside a document); ids past the
  // tokenizer's are padded as special by vocab_size.
  const int32_t n = static_cast<int32_t>(std::min<int64_t>(tok.vocab_size(), model_vocab));
  std::vector<std::string> enc(static_cast<size_t>(n));
  for (int32_t id = 0; id < n; ++id)
    if (!tok.is_special(id)) tok.decode_piece(id, enc[static_cast<size_t>(id)], false);
  std::vector<int32_t> stops;
  for (int32_t e : eos)
    if (e >= 0 && e < model_vocab) stops.push_back(e);
  std::vector<std::string> tag_enc = enc;
  for (int32_t id : markup)
    if (id >= 0 && id < n && tok.is_special(id) && std::find(stops.begin(), stops.end(), id) == stops.end()) {
      tok.decode_piece(id, tag_enc[static_cast<size_t>(id)], false);
      if (!tag_enc[static_cast<size_t>(id)].empty()) m.markup.push_back(id);
    }
  try {
    m.info = std::make_unique<xgrammar::TokenizerInfo>(enc, xgrammar::VocabType::RAW, static_cast<int>(model_vocab), stops, false);
    m.compiler = std::make_unique<xgrammar::GrammarCompiler>(*m.info, 8, true, int64_t{256} << 20);
    if (!m.markup.empty()) {
      m.tag_info = std::make_unique<xgrammar::TokenizerInfo>(tag_enc, xgrammar::VocabType::RAW, static_cast<int>(model_vocab), stops, false);
      m.tag_compiler = std::make_unique<xgrammar::GrammarCompiler>(*m.tag_info, 8, true, int64_t{256} << 20);
    }
  } catch (const std::exception &e) {
    err = std::string("xgrammar: ") + e.what();
    return nullptr;
  } catch (...) {
    err = "xgrammar: the tokenizer could not be set up";
    return nullptr;
  }
  return v;
}

namespace {

// Token names in a structural tag ("token", "exclude_tokens", "trigger_tokens") -> this tokenizer's ids: special
// tokens are not in the vocabulary xgrammar sees, so it could not resolve them by name.
// An embedded JSON schema is the client's data, not tag syntax: left as sent (its "token" may be a property, a const).
// A special token outside `markup` is not in the vocabulary the tag compiles against: an error, not a tag that can
// never match.
bool resolve_token_names(json::Value &v, const Tokenizer &tok, const std::vector<int32_t> &markup, std::string &err) {
  auto id_of = [&](json::Value &x) {
    int32_t id = -1;
    std::string name;
    if (x.is_string()) {
      name = x.str;
      id = tok.token_id(x.str);
      if (id < 0) {
        err = "token \"" + x.str + "\" is not in the vocabulary";
        return false;
      }
    } else if (x.is_number()) {  // an id: an integer in [0, vocabulary) (a cast of anything else is undefined)
      if (!x.is_int() || x.num < 0 || x.num >= static_cast<double>(tok.vocab_size())) {
        err = "token id " + (x.str.empty() ? json::dump(x) : x.str) + " must be an integer in [0, " + std::to_string(tok.vocab_size()) + ")";
        return false;
      }
      id = static_cast<int32_t>(x.num);
      name = std::to_string(id);
    } else {
      return true;
    }
    if (id >= 0 && id < tok.vocab_size() && tok.is_special(id) && std::find(markup.begin(), markup.end(), id) == markup.end()) {
      err = "token \"" + name + "\" is a special token a structural tag cannot contain";
      return false;
    }
    x = json::Value::integer(id);
    return true;
  };
  if (v.is_array()) {
    for (auto &x : v.arr)
      if (!resolve_token_names(x, tok, markup, err)) return false;
  } else if (v.is_object()) {
    for (auto &kv : v.obj) {
      if (kv.first == "json_schema") continue;
      if (kv.first == "token") {
        if (!id_of(kv.second)) return false;
      } else if ((kv.first == "exclude_tokens" || kv.first == "trigger_tokens") && kv.second.is_array()) {
        for (auto &x : kv.second.arr)
          if (!id_of(x)) return false;
      } else if (!resolve_token_names(kv.second, tok, markup, err)) {
        return false;
      }
    }
  }
  return true;
}

// The older structural tag form ({"structures": [{"begin", "schema", "end"}], "triggers": [...]}) -> xgrammar's format.
json::Value structural_tag_format(const json::Value &in) {
  const json::Value *st = in.get_array("structures");
  if (!st || in.get("format")) return in;
  json::Value tags = json::Value::array();
  for (const auto &s : st->arr) {
    json::Value content = json::Value::object();
    content.set("type", json::Value::string("json_schema"));
    if (const json::Value *sc = s.get("schema")) content.set("json_schema", *sc);
    json::Value tag = json::Value::object();
    tag.set("type", json::Value::string("tag"));
    if (const json::Value *b = s.get("begin")) tag.set("begin", *b);
    tag.set("content", content);
    if (const json::Value *e = s.get("end")) tag.set("end", *e);
    tags.push(tag);
  }
  json::Value fmt = json::Value::object();
  fmt.set("type", json::Value::string("triggered_tags"));
  fmt.set("triggers", in.get_array("triggers") ? *in.get_array("triggers") : json::Value::array());
  fmt.set("tags", tags);
  json::Value out = json::Value::object();
  out.set("type", json::Value::string("structural_tag"));
  out.set("format", fmt);
  return out;
}

// An xgrammar call that throws (an internal check, an allocation) runs on the engine's step threads, where an
// exception ends the process. Each call is caught here instead: the request's constraint stops constraining (failed(),
// as after a rejected token) and the server keeps serving everyone else. The engine ends a request whose client asked for
// the format with an error; one under the server's own tool-call grammar goes on. Reported once per process.
namespace {
void xg_failed(const char* where, const char* what) {
  static std::atomic<bool> told{false};
  if (!told.exchange(true)) std::fprintf(stderr, "structured output: xgrammar %s failed (%s); a request with its own format ends with an error, one under the tool-call grammar goes on\n", where, what);
}
// a request whose matcher could not be made: nothing masked, failed from the start
class FreeConstraint final : public core::TokenConstraint {
 public:
  const uint64_t* allowed() override { return nullptr; }
  void accept(int32_t) override {}
  bool failed() const override { return true; }
};
}  // namespace

class XgConstraint final : public core::TokenConstraint {
 public:
  XgConstraint(const xgrammar::CompiledGrammar &g, int64_t vocab, int32_t start_after, StartWith with, std::shared_ptr<const std::vector<uint64_t>> special)
      : m_(g), info_(g.GetTokenizerInfo()), wait_(start_after), with_(with), words_((vocab + 31) / 32), special_(std::move(special)) {}
  XgConstraint(xgrammar::GrammarMatcher m, xgrammar::TokenizerInfo info, int64_t words, int32_t wait, StartWith with, std::shared_ptr<const std::vector<uint64_t>> special)
      : m_(std::move(m)), info_(std::move(info)), wait_(wait), with_(with), words_(words), special_(std::move(special)) {}

  const uint64_t *allowed() override {
    if (wait_ >= 0 || failed_ || m_.IsTerminated()) return nullptr;
    if (have_) return last_;  // the same state: asked again (a fallback, a check before the walk)
    // xgrammar's int32 bitmask (bit t of word t / 32) is the engine's uint64 one (bit t of word t / 64) on a
    // little-endian host: the same bytes. Allocated at the first ask (a copy that only walks drafts never needs it).
    if (mask_.empty()) mask_.assign(static_cast<size_t>((words_ + 1) / 2), 0);
    DLTensor t{};
    t.data = mask_.data();
    t.device = DLDevice{kDLCPU, 0};
    t.ndim = 1;
    t.dtype = DLDataType{kDLInt, 32, 1};
    t.shape = &words_;
    try {
      last_ = m_.FillNextTokenBitmask(&t) ? mask_.data() : nullptr;  // false: nothing masked
    } catch (const std::exception& e) {
      xg_failed("mask", e.what());
      failed_ = true;
      last_ = nullptr;
    }
    have_ = true;
    return last_;
  }

  // while a start_with is watched the engine must follow every token: not waiting, nothing masked
  int32_t waiting_for() const override { return probe_ ? -1 : wait_; }
  bool starts_at(int32_t token) const override { return wait_ >= 0 && token >= 0 && (token == wait_ || token == with_.token); }
  bool failed() const override { return failed_; }

  std::unique_ptr<core::TokenConstraint> clone() const override {
    std::unique_ptr<XgConstraint> c;
    try {
      c = std::make_unique<XgConstraint>(m_.Fork(), info_, words_, wait_, with_, special_);
    } catch (const std::exception& e) {
      xg_failed("fork", e.what());
      return nullptr;  // the engine selects the rows after without masks
    }
    c->failed_ = failed_;
    c->probe_left_ = probe_left_;
    if (probe_) try {
        c->probe_.emplace(probe_->Fork());
      } catch (const std::exception& e) {
        xg_failed("fork", e.what());
        return nullptr;
      }
    return c;
  }

  void forced(std::vector<int32_t> &out, int max) override {
    out.clear();
    if (wait_ >= 0 || failed_ || max <= 0 || m_.IsTerminated()) return;
    try {
      out = m_.FindJumpForwardTokens();  // greedy tokens of the forced text; the last withheld when a longer token could start there
    } catch (const std::exception& e) {
      xg_failed("jump-forward", e.what());
      out.clear();
      return;
    }
    if (static_cast<int>(out.size()) > max) out.resize(static_cast<size_t>(max));
  }

  void accept(int32_t token) override {
    if (wait_ >= 0) {
      wait(token);
      return;
    }
    if (failed_ || m_.IsTerminated()) return;
    have_ = false;
    try {
      if (!m_.AcceptToken(token)) failed_ = true;
    } catch (const std::exception& e) {
      xg_failed("accept", e.what());
      failed_ = true;
    }
  }

  // One token against the grammar without its mask (xgrammar's AcceptToken: a refused token leaves the state as it
  // was). A special token is decided by the mask: xgrammar logs a warning for each one it refuses.
  bool try_accept(int32_t token) override {
    if (wait_ >= 0 || failed_ || m_.IsTerminated()) return core::TokenConstraint::try_accept(token);  // nothing constrained here
    if (token < 0 || static_cast<int64_t>(token >> 5) >= words_) return false;
    if (special_ && core::mask_allows(special_->data(), token)) return core::TokenConstraint::try_accept(token);  // special: by the mask
    try {
      if (!m_.AcceptToken(token)) return false;
    } catch (const std::exception& e) {
      xg_failed("accept", e.what());
      failed_ = true;
      return true;
    }
    have_ = false;
    return true;
  }

  bool complete() const { return wait_ < 0 && !failed_ && (m_.IsTerminated() || m_.IsCompleted()); }

 private:
  // One token before the constraint starts. start_with may only be a mention in the reasoning, so it forces nothing: a
  // copy of the grammar follows the model's own tokens, and takes over once they are the constrained text for
  // with_.bytes bytes. A token the copy refuses ends the watch, and the wait goes on.
  void wait(int32_t token) {
    try {
      if (probe_) {
        const auto &text = info_.GetDecodedVocab();
        if (token != wait_ && probe_->AcceptToken(token)) {
          probe_left_ -= token >= 0 && static_cast<size_t>(token) < text.size() ? static_cast<int>(text[static_cast<size_t>(token)].size()) : 0;
          if (probe_left_ > 0) return;
          m_ = std::move(*probe_);
          probe_.reset();
          wait_ = -1;
          have_ = false;
          return;
        }
        probe_.reset();
      }
      if (token == wait_) {
        wait_ = -1;
      } else if (token >= 0 && token == with_.token) {
        probe_.emplace(m_.Fork());
        probe_left_ = with_.bytes;
        if (!probe_->AcceptToken(token)) probe_.reset();
      }
    } catch (const std::exception& e) {
      xg_failed("start", e.what());
      probe_.reset();
      if (token == wait_) wait_ = -1;
    }
  }

  xgrammar::GrammarMatcher m_;
  xgrammar::TokenizerInfo info_;                   // the tokens' texts (shared, not a copy of them)
  std::optional<xgrammar::GrammarMatcher> probe_;  // the copy that follows a start_with
  int probe_left_ = 0;                             // the bytes it still has to follow
  int32_t wait_;  // the token waited for, -1 = none (constraining)
  StartWith with_;
  bool failed_ = false;
  std::vector<uint64_t> mask_;
  int64_t words_;
  bool have_ = false;  // last_ is this state's answer
  std::shared_ptr<const std::vector<uint64_t>> special_;  // the tokenizer's special tokens (bit t of word t / 64)
  const uint64_t *last_ = nullptr;
};

class XgSpec final : public core::ConstraintSpec {
 public:
  XgSpec(xgrammar::CompiledGrammar g, int64_t vocab, int32_t start_after, StartWith start_with)
      : g_(std::move(g)), vocab_(vocab), start_after_(start_after), start_with_(start_with) {
    auto b = std::make_shared<std::vector<uint64_t>>(static_cast<size_t>((vocab + 63) / 64), 0);
    for (const int32_t t : g_.GetTokenizerInfo().GetSpecialTokenIds())
      if (t >= 0 && static_cast<size_t>(t >> 6) < b->size()) (*b)[static_cast<size_t>(t >> 6)] |= uint64_t{1} << (t & 63);
    special_ = std::move(b);
  }
  std::unique_ptr<core::TokenConstraint> start() const override {
    try {
      return std::make_unique<XgConstraint>(g_, vocab_, start_after_, start_with_, special_);
    } catch (const std::exception& e) {
      xg_failed("start", e.what());
      return std::make_unique<FreeConstraint>();
    }
  }

 private:
  xgrammar::CompiledGrammar g_;
  int64_t vocab_;
  int32_t start_after_;
  StartWith start_with_;
  std::shared_ptr<const std::vector<uint64_t>> special_;
};

}  // namespace

std::shared_ptr<const core::ConstraintSpec> compile_xgrammar_constraint(const XgrammarVocab &vocab, XgrammarKind kind,
                                                                        const std::string &source, int32_t start_after,
                                                                        std::string &err, StartWith start_with) {
  auto &m = vocab.impl();
  try {
    switch (kind) {
      case XgrammarKind::regex:
        return std::make_shared<XgSpec>(m.compiler->CompileRegex(source), m.vocab, start_after, start_with);
      case XgrammarKind::grammar:
        return std::make_shared<XgSpec>(grammar_is_lark(source) ? m.compiler->CompileLark(source) : m.compiler->CompileGrammar(source, "root"),
                                        m.vocab, start_after, start_with);
      case XgrammarKind::json_schema:
        // Whitespace runs at most 32 bytes, as the native grammar (a greedy model would otherwise emit it forever).
        return std::make_shared<XgSpec>(m.compiler->CompileJSONSchema(source, true, std::nullopt, std::nullopt, true, 32),
                                        m.vocab, start_after, start_with);
      case XgrammarKind::structural_tag: {
        json::Value v;
        std::string perr;
        if (!json::parse(source, v, &perr) || !v.is_object()) {
          err = "structural_tag must be a JSON object: " + perr;
          return nullptr;
        }
        v = structural_tag_format(v);
        if (!resolve_token_names(v, *m.tok, m.markup, err)) return nullptr;
        auto &c = m.tag_compiler ? *m.tag_compiler : *m.compiler;
        return std::make_shared<XgSpec>(c.CompileStructuralTag(json::dump(v)), m.vocab, start_after, start_with);
      }
    }
  } catch (const std::exception &e) {
    err = e.what();
    if (const size_t nl = err.find('\n'); nl != std::string::npos && nl > 0) err.resize(nl);  // the first line only
    // xgrammar's checks prefix "[hh:mm:ss] path/file.cc:line: ": the message is what follows
    if (!err.empty() && err[0] == '[')
      if (const size_t b = err.find("] "); b != std::string::npos)
        if (const size_t c = err.find(": ", b + 2); c != std::string::npos) err.erase(0, c + 2);
    if (err.empty()) err = "invalid";
    err = std::string(xgrammar_kind_name(kind)) + ": " + err;
    return nullptr;
  } catch (...) {
    err = std::string(xgrammar_kind_name(kind)) + ": invalid";
    return nullptr;
  }
  err = "unknown structured output kind";
  return nullptr;
}

XgrammarWalk walk_xgrammar(const core::ConstraintSpec &spec, const std::vector<int32_t> &ids) {
  XgrammarWalk r;
  auto c = spec.start();
  auto *k = static_cast<XgConstraint *>(c.get());
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint64_t *mk = k->allowed();
    if (mk && !((mk[static_cast<size_t>(ids[i]) >> 6] >> (ids[i] & 63)) & 1)) {
      r.first_rejected = static_cast<int>(i);
      break;
    }
    k->accept(ids[i]);
  }
  r.complete = k->complete();
  return r;
}

#else  // built without xgrammar

namespace {
const char *kOff = "this server was built without xgrammar (cmake -DXENITHIUM_XGRAMMAR=ON)";
}

bool xgrammar_available() { return false; }

struct XgrammarVocab::Impl {};
XgrammarVocab::XgrammarVocab() : impl_(std::make_unique<Impl>()) {}
XgrammarVocab::~XgrammarVocab() = default;

std::shared_ptr<const XgrammarVocab> XgrammarVocab::build(const Tokenizer &, int64_t, const std::vector<int32_t> &, const std::vector<int32_t> &,
                                                           std::string &err) {
  err = kOff;
  return nullptr;
}

std::shared_ptr<const core::ConstraintSpec> compile_xgrammar_constraint(const XgrammarVocab &, XgrammarKind, const std::string &, int32_t,
                                                                        std::string &err, StartWith) {
  err = kOff;
  return nullptr;
}

XgrammarWalk walk_xgrammar(const core::ConstraintSpec &, const std::vector<int32_t> &) { return {}; }

#endif

}  // namespace xenithium::text
