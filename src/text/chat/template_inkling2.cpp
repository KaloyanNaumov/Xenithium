// Xenithium · Inkling 2 Mini's chat format (arch inkling2).
// The prompt comes from the pack's own chat_template.jinja (section tokenizer/chat_template.jinja, written into the model
// folder by arch::inkling2::ensure_tokenizer_files) through the Jinja interpreter (text/jinja.hpp). There is no
// built-in renderer: a fine-tune changes the template, and the pack ships the model's own.
// Output parser: the reply's parts are <|message_model|><|content_thinking|> ... <|end_message|> (reasoning) and
// <|message_model|><|content_text|> ... <|end_message|> (content). Inkling2Parser drops the markers, sends thinking parts
// out as reasoning and the rest through the qwen3 parser (thinking off: plain content and XML tool calls).
// Not checked against the reference yet: the template's own thinking default and its tool-call markup (no golden
// prompts of this model are in tests/data).
#include "chat_internal.hpp"

namespace xenithium::text {

namespace {

using namespace chat::detail;

class Inkling2Parser final : public text::OutputParser {
 public:
  explicit Inkling2Parser(std::unique_ptr<text::OutputParser> content) : content_(std::move(content)) {}
  void feed(std::string_view text, std::vector<Delta> &out) override {
    pending_.append(text);
    size_t done = 0;
    for (;;) {
      const size_t open = pending_.find("<|", done);
      if (open == std::string::npos) break;
      const size_t close = pending_.find("|>", open + 2);
      if (close == std::string::npos && pending_.size() - open < kMarkerMax) {  // a marker cut by the end of this text
        pass(std::string_view(pending_).substr(done, open - done), out);
        pending_.erase(0, open);
        return;
      }
      const size_t end = close == std::string::npos ? open + 2 : close + 2;
      pass(std::string_view(pending_).substr(done, open - done), out);
      const std::string_view marker = std::string_view(pending_).substr(open, end - open);
      if (marker == "<|content_thinking|>") thinking_ = true;
      else if (marker == "<|content_text|>" || marker == "<|end_message|>" || marker == "<|message_model|>") thinking_ = false;
      else pass(marker, out);
      done = end;
    }
    size_t keep = pending_.size();
    if (keep > done && pending_.back() == '<') --keep;  // maybe the start of a marker
    pass(std::string_view(pending_).substr(done, keep - done), out);
    pending_.erase(0, keep);
  }
  void finish(std::vector<Delta> &out) override {
    pass(pending_, out);
    pending_.clear();
    content_->finish(out);
  }
  int tool_calls() const override { return content_->tool_calls(); }
  bool tool_markup() const override { return content_->tool_markup(); }

 private:
  static constexpr size_t kMarkerMax = 32;  // longer than every Inkling 2 marker
  void pass(std::string_view text, std::vector<Delta> &out) {
    if (text.empty()) return;
    if (thinking_) out.push_back({Delta::reasoning, std::string(text), 0});
    else content_->feed(text, out);
  }
  std::unique_ptr<text::OutputParser> content_;
  std::string pending_;
  bool thinking_ = false;
};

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
  std::unique_ptr<text::OutputParser> parser(bool, bool tools) const override {
    return std::make_unique<Inkling2Parser>(make_qwen3_parser(false, tools, nullptr));
  }
  std::unique_ptr<text::OutputParser> parser(bool, const Value *tools) const override {
    const bool have = tools && tools->is_array() && !tools->arr.empty();
    return std::make_unique<Inkling2Parser>(make_qwen3_parser(false, have, have ? tools : nullptr));
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool) const override {
    return std::make_unique<Inkling2Parser>(make_qwen3_parser(false, false, nullptr, {.raw_content = true}));
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_inkling2_chat_format() { return std::make_unique<Inkling2Chat>(); }

}  // namespace xenithium::text
