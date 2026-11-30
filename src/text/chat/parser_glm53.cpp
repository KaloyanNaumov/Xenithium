// Xenithium · GLM-5.3-Flash's chat format (arch glm53): the renderer (template_glm53.cpp) and its output parser.
// The output grammar is GLM-4.7's (<think>...</think>, <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>
// </tool_call>; the tags are plain tokens the detokenizer prints, the control tokens it skips), so the parser is the
// GLM-4.7 one (parser_glm47.cpp). One difference: the template opens <think> in every generation prompt and has no
// enable_thinking, so the output always starts inside the reasoning.
#include "chat_internal.hpp"

namespace xenithium::text {

namespace {

using namespace chat::detail;

class Glm53Chat final : public text::ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    // developer turns are kept as they are and rendered as <|system|> in place (llama.cpp's mapping)
    if (!normalise_messages(messages, msgs, err, true, opt.images)) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    return render_template_glm53(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
  // The generation prompt always ends in <think>, whatever enable_thinking says.
  bool thinking(const Value *) const override { return true; }
  std::unique_ptr<text::OutputParser> parser(bool, bool tools) const override { return make_glm47_parser(true, tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool) const override { return make_glm47_parser(true, false, nullptr, true); }
  std::unique_ptr<text::OutputParser> parser(bool, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_glm47_parser(true, have, have ? tools : nullptr);
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_glm53_chat_format() { return std::make_unique<Glm53Chat>(); }

}  // namespace xenithium:text
