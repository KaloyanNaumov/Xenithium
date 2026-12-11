// Xenithium · DeepSeek-V4.1-Flash's chat format (arch deepseek41): the format class and its output parser.
// The prompt comes from the checkpoint's own chat_template.jinja through the Jinja interpreter (text/jinja.hpp): it
// renders that template byte for byte as llama.cpp does (tests/data/chat_golden_deepseek41.json), so there is no
// built-in renderer. Known gaps, outside this file: llama.cpp maps reasoning_effort minimal / medium / xhigh to low /
// unset / max (here the template rejects them), and prints a tool without a description as "" (here null).
// Output grammar (llama.cpp common/parsers/deepseek.cpp, V4.1): the generation prompt ends in <think> (thinking) or
// </think> (chat), so a thinking answer starts inside the reasoning. Tool calls are one DSML block:
//   <｜DSML｜ calls>
//   <｜DSML｜ invoke name="NAME">
//   <｜DSML｜ parameter name="K" string="true">raw text</｜DSML｜ parameter>
//   <｜DSML｜ parameter name="K" string="false">JSON value</｜DSML｜ parameter>
//   </｜DSML｜ invoke>
//   </｜DSML｜ calls>
// <think>, </think> and ｜DSML｜ are user-defined tokens the detokenizer prints.
#include "chat_internal.hpp"

namespace xenithium::text {

namespace {

using namespace chat::detail;

constexpr std::string_view kParamOpen = "<｜DSML｜ parameter name=\"", kParamClose = "</｜DSML｜ parameter>";

constexpr Literal kDsmlLiterals[] = {
    {"</think>", kThinkEnd},
    {"<｜DSML｜ calls>", kToolStart},
    {"</｜DSML｜ calls>", kToolEnd},
    {"<｜DSML｜ invoke name=\"", kFuncPrefix},
    {"</｜DSML｜ invoke>", kFuncEnd},
};

// Thinking on, the output starts in reasoning; </think> ends it, and so does the calls block (as in llama.cpp).
// Reasoning is kept as generated, but whitespace before a calls block is dropped. Content is the text after the
// reasoning, as generated; whitespace before a calls block is dropped. A call is a complete invoke (its
// </｜DSML｜ invoke> seen) with a non-empty name that is one of the request's tools; its arguments are the complete
// parameters in order: string="true" the text as is, string="false" the JSON value (the text as a string when it is
// not JSON); a repeated name keeps its last value. Text after the calls block, and an invoke cut off by the end of
// generation, are dropped. Without tools (or tool_choice "none") nothing is a call: the markup is content, as in
// llama.cpp.
class DsmlParser final : public text::OutputParser {
 public:
  DsmlParser(bool thinking, bool tools, const Value *schemas)
      : tools_(tools), schemas_(schemas), lex_(kDsmlLiterals), reasoning_(thinking) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    out_ = &out;
    lex_.feed(text, [&](Lit k, std::string_view t) { step(k, t); });
  }

  void finish(std::vector<text::Delta> &out) override {
    out_ = &out;
    lex_.finish([&](Lit k, std::string_view t) { step(k, t); });
    emit(text::Delta::reasoning, rws_);
    emit(text::Delta::content, held_);
    rws_.clear();
    held_.clear();
  }

  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return markup_; }

 private:
  void step(Lit k, std::string_view t) {
    if (markup_) {
      if (in_block_) block(k, t);
      return;
    }
    if (tools_ && k == kToolStart) {
      rws_.clear();
      held_.clear();
      reasoning_ = false;
      markup_ = in_block_ = true;
      return;
    }
    if (reasoning_ && k == kThinkEnd) {
      emit(text::Delta::reasoning, rws_);
      rws_.clear();
      reasoning_ = false;
      return;
    }
    if (reasoning_) {
      hold(text::Delta::reasoning, rws_, t);
    } else {
      hold(text::Delta::content, held_, t);
    }
  }

  void block(Lit k, std::string_view t) {
    if (k == kToolEnd) {
      in_block_ = false;
    } else if (k == kFuncPrefix) {
      in_invoke_ = true;
      invoke_.clear();
    } else if (k == kFuncEnd) {
      if (in_invoke_) end_invoke();
      in_invoke_ = false;
    } else if (in_invoke_) {
      invoke_ += t;
    }
  }

  // Text whose trailing whitespace waits: a calls block after it drops that whitespace.
  void hold(text::Delta::Kind kind, std::string &pending, std::string_view t) {
    pending += t;
    const size_t end = last_nonspace_end(pending);
    if (end == 0) return;
    emit(kind, std::string_view(pending).substr(0, end));
    pending.erase(0, end);
  }

  void emit(text::Delta::Kind kind, std::string_view t) {
    if (t.empty()) return;
    if (!out_->empty() && out_->back().kind == kind) out_->back().text += t;
    else out_->push_back({kind, std::string(t), 0});
  }

  // invoke_: NAME">\n<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>\n...
  void end_invoke() {
    const std::string_view s = invoke_;
    const size_t q = s.find("\">");
    if (q == npos || q == 0) return;
    const std::string name(s.substr(0, q));
    if (!tool_known(name)) return;
    Value args = Value::object();
    for (size_t p = s.find(kParamOpen, q); p != npos; p = s.find(kParamOpen, p)) {
      const size_t k0 = p + kParamOpen.size(), k1 = s.find('"', k0);
      if (k1 == npos) break;
      const std::string_view attr = s.substr(k1);
      bool is_string;
      if (starts_with(attr, "\" string=\"true\">")) is_string = true;
      else if (starts_with(attr, "\" string=\"false\">")) is_string = false;
      else break;
      const size_t v0 = k1 + (is_string ? 16 : 17), v1 = s.find(kParamClose, v0);
      if (v1 == npos) break;
      const std::string raw(s.substr(v0, v1 - v0));
      Value v;
      if (is_string || !json::parse(raw, v)) v = Value::string(raw);
      args.set(std::string(s.substr(k0, k1 - k0)), std::move(v));
      p = v1 + kParamClose.size();
    }
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, json::dump(args, json::Style::python), calls_});
    ++calls_;
  }

  bool tool_known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : nullptr;
      if (n && *n == name) return true;
    }
    return false;
  }

  const bool tools_;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  Lexer lex_;
  bool reasoning_;
  bool markup_ = false, in_block_ = false, in_invoke_ = false;
  std::string rws_, held_, invoke_;
  int calls_ = 0;
};

class Deepseek41Chat final : public text::ChatFormat {
 public:
  bool render(const Value &, const Value *, const text::ChatOptions &, std::string &, std::string &err) const override {
    err = "deepseek41 has no built-in renderer: the checkpoint's chat_template.jinja renders its prompts";
    return false;
  }
  // The template's view: enable_thinking unset or null = thinking, else its truthiness.
  bool thinking(const Value *v) const override {
    if (!v || v->is_null()) return true;
    switch (v->type) {
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
      default: return true;
    }
  }
  // The template's order: thinking_mode ("chat" = off), then enable_thinking, then thinking (not a string), else on.
  bool thinking_of(const Value *et, const Value *kwargs, const Value *) const override {
    const Value *mode = kwargs ? kwargs->get("thinking_mode") : nullptr;
    if (mode && !mode->is_null()) return !(mode->type == Type::string && mode->str == "chat");
    if (et && !et->is_null()) return thinking(et);
    const Value *t = kwargs ? kwargs->get("thinking") : nullptr;
    if (t && !t->is_null() && t->type != Type::string) return thinking(t);
    return true;
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return std::make_unique<DsmlParser>(thinking, tools, nullptr);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && tools->is_array() && !tools->arr.empty();
    return std::make_unique<DsmlParser>(thinking, have, have ? tools : nullptr);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return std::make_unique<DsmlParser>(thinking, false, nullptr);
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_deepseek41_chat_format() { return std::make_unique<Deepseek41Chat>(); }

}  // namespace xenithium::text
