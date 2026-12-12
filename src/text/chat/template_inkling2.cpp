// Xenithium · Inkling 2 Mini's chat format (arch inkling2).
// The prompt comes from the pack's own chat_template.jinja (section tokenizer/chat_template.jinja, written into the model
// folder by arch::inkling2::ensure_tokenizer_files) through the Jinja interpreter (text/jinja.hpp). There is no
// built-in renderer: a fine-tune changes the template, and the pack ships the model's own.
// Output parser: the qwen3 reasoning (<think> ... </think>) + XML tool-call parser. Thinking is off unless the request
// turns it on (enable_thinking / thinking truthy): the parser then reads the answer as plain content.
// Not checked against the reference yet: the template's own thinking default and its tool-call markup (no golden
// prompts of this model are in tests/data).
#include "chat_internal.hpp"

namespace xenithium::text {

namespace {

using namespace chat::detail;

class Inkling2Chat final : public text::ChatFormat {
 public:
  bool render(const Value &, const Value *, const text::ChatOptions &, std::string &, std::string &err) const override {
    err = "inkling2 has no built-in renderer: the pack's chat_template.jinja renders its prompts";
    return false;
  }
  // The template's view: unset or null = no thinking, else its truthiness.
  bool thinking(const Value *v) const override {
    if (!v || v->is_null()) return false;
    switch (v->type) {
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
      default: return false;
    }
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return make_qwen3_parser(thinking, tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && tools->is_array() && !tools->arr.empty();
    return make_qwen3_parser(thinking, have, have ? tools : nullptr);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_qwen3_parser(thinking, false, nullptr, {.raw_content = true});
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_inkling2_chat_format() { return std::make_unique<Inkling2Chat>(); }

}  // namespace xenithium::text
