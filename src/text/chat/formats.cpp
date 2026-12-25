// Xenithium · the built-in chat formats behind text:ChatFormat (xenithium/text/chat_formats.hpp):
// render: the request normalisation (request.cpp) followed by the arch's chat template rendered by hand
// (template_*.cpp), or the checkpoint's own template through the Jinja interpreter (JinjaChat).
// parser: the reasoning + tool-call parsers of a non-streaming response (parser_*.cpp).
// tests/data/chat_golden*.json hold the cases of every rule; comments say why a rule exists, the goldens say that it
// holds.
#include <algorithm>
#include <cctype>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/text/chat_formats.hpp"

#include "chat_internal.hpp"

namespace xenithium::text {

using chat::detail::Message;
using chat::detail::Type;
using chat::detail::Value;
using namespace chat::detail;

namespace {

// The structural tag of xgrammar's qwen_3_5 builtin (builtin_structural_tag.py) for Qwen XML tool calls
// (<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>...): once the model writes "<tool_call>"
// the call is in that form and is one of the offered tools' names, then that tool's parameters (qwen_xml: a string raw, anything else as
// JSON) with their schema's names, types and required set. Reasoning markers stay outside it.
// The markup alone (XEN_TOOL_GRAMMAR syntax): "<function=" any name ">\n", then any number of "<parameter=" any name
// ">\n" any text "\n</parameter>\n", then the call's end; the name and the values are the model's.
// Argument text that may quote whole calls ("<tool_call>\n<function" to "</function>\n</tool_call>"): inside one nothing ends the
// argument, as in the parser. Beside the plain form, not instead of it: a quote the model leaves open must not hold it.
Value quoting_text(Value excludes) {
  auto strings = [](const char *s) {
    Value v = Value::array();
    v.push(Value::string(s));
    return v;
  };
  Value any = Value::object(), quote = Value::object(), tags = Value::array(), v = Value::object();
  any.set("type", Value::string("any_text"));
  quote.set("type", Value::string("tag"));
  quote.set("begin", Value::string("<tool_call>\n<function"));
  quote.set("content", std::move(any));
  quote.set("end", Value::string("</function>\n</tool_call>"));
  tags.push(std::move(quote));
  v.set("type", Value::string("triggered_tags"));
  v.set("triggers", strings("<tool_call>\n<function"));
  v.set("tags", std::move(tags));
  if (!excludes.arr.empty()) v.set("excludes", std::move(excludes));
  return v;
}

Value qwen_xml_call_markup() {
  auto rx = [](const char *p) {
    Value v = Value::object();
    v.set("type", Value::string("regex"));
    v.set("pattern", Value::string(p));
    return v;
  };
  auto seq = [](Value a, Value b) {
    Value e = Value::array();
    e.push(std::move(a));
    e.push(std::move(b));
    Value v = Value::object();
    v.set("type", Value::string("sequence"));
    v.set("elements", std::move(e));
    return v;
  };
  Value any = Value::object();
  any.set("type", Value::string("any_text"));
  Value param = Value::object();
  param.set("type", Value::string("tag"));
  param.set("begin", Value::string("<parameter="));
  param.set("content", seq(rx("[^<>\\n]+>\\n"), std::move(any)));
  param.set("end", Value::string("\n</parameter>\n"));
  Value quoting = param;
  quoting.set("content", seq(rx("[^<>\\n]+>\\n"), quoting_text(Value::array())));
  Value ptags = Value::array();
  ptags.push(std::move(param));
  ptags.push(std::move(quoting));
  Value params = Value::object();
  params.set("type", Value::string("tags_with_separator"));
  params.set("tags", std::move(ptags));
  params.set("separator", Value::string(""));
  params.set("at_least_one", Value::boolean(false));
  params.set("stop_after_first", Value::boolean(false));
  Value call = Value::object();
  call.set("type", Value::string("tag"));
  call.set("begin", Value::string("<tool_call>\n<function="));
  call.set("content", seq(rx("[^<>\\n]+>\\n"), std::move(params)));
  call.set("end", Value::string("</function>\n</tool_call>"));
  return call;
}

Value typed(const char *type) {
  Value v = Value::object();
  v.set("type", Value::string(type));
  return v;
}

Value elements(const char *type, Value list) {
  Value v = typed(type);
  v.set("elements", std::move(list));
  return v;
}

// Whether every "$ref" in a schema points into its $defs / definitions, which a parameter's own schema takes along.
bool refs_in_defs(const Value &v) {
  for (const Value &x : v.arr)
    if (!refs_in_defs(x)) return false;
  for (const auto &kv : v.obj) {
    if (kv.first == "$ref" && kv.second.is_string() && !kv.second.str.starts_with("#/$defs/") && !kv.second.str.starts_with("#/definitions/")) return false;
    if (!refs_in_defs(kv.second)) return false;
  }
  return true;
}

// A string with no rule on its text: the value is written raw.
bool plain_string(const Value &schema) {
  const std::string *type = schema.get_string("type");
  if (!type || *type != "string") return false;
  for (const auto &kv : schema.obj)
    if (kv.first != "type" && kv.first != "description" && kv.first != "title" && kv.first != "default" && kv.first != "examples") return false;
  return true;
}

// `value`, then a newline.
Value line_of(Value value) {
  Value newline = typed("const_string"), list = Value::array();
  newline.set("value", Value::string("\n"));
  list.push(std::move(value));
  list.push(std::move(newline));
  return elements("sequence", std::move(list));
}

// One raw string parameter of a strict call, with the newline after it: `begin`, `name` when that is a format of its
// own, the text. The text ends where the format's parser ends it, and cannot hold the markup the parser would cut the
// call at: the client gets the value the grammar saw.
Value raw_parameter(const std::string &begin, const Value &name, ToolArgs parser) {
  Value cuts = Value::array(), text = typed("any_text"), forms = Value::array();
  cuts.push(Value::string("</function>"));
  if (parser != ToolArgs::qwen4_detector)  // there a "</parameter>" inside a line ends the value too
    for (const char *mark : {"<parameter=", "</parameter"}) cuts.push(Value::string(mark));
  text.set("excludes", cuts);
  for (Value content : {text, quoting_text(cuts)}) {
    if (name.is_object()) {
      Value list = Value::array();
      list.push(name);
      list.push(std::move(content));
      content = elements("sequence", std::move(list));
    }
    Value tag = typed("tag");
    tag.set("begin", Value::string(begin));
    tag.set("content", std::move(content));
    tag.set("end", Value::string("\n</parameter>"));
    forms.push(std::move(tag));
  }
  return line_of(elements("or", std::move(forms)));
}

// One declared parameter of a strict call, with the newline after it.
Value qwen_xml_parameter(const std::string &name, const Value &schema, const Value &tool_schema, ToolArgs parser) {
  if (plain_string(schema)) return raw_parameter("<parameter=" + name + ">\n", Value(), parser);
  Value props = Value::object(), required = Value::array(), one = typed("object");
  props.set(name, schema);
  required.push(Value::string(name));
  one.set("properties", std::move(props));
  one.set("required", std::move(required));
  one.set("additionalProperties", Value::boolean(false));
  for (const char *defs : {"$defs", "definitions"})
    if (const Value *d = tool_schema.get(defs)) one.set(defs, *d);
  Value value = typed("json_schema");
  value.set("json_schema", std::move(one));
  value.set("style", Value::string("qwen_xml"));
  return line_of(std::move(value));
}

// A pattern for the parameter names that are not in `names`, which all start with the same `depth` characters.
std::string other_names(const std::vector<std::string> &names, size_t depth = 0) {
  auto escaped = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_' ? std::string(1, c) : std::string("\\") + c; };
  std::map<char, std::vector<std::string>> next;
  bool ends = depth == 0;  // a name ends here (or none has begun): one more character is needed
  for (const auto &n : names)
    if (n.size() == depth) ends = true;
    else next[n[depth]].push_back(n);
  std::string others = "[^<>\\n", known;
  for (const auto &[c, tail] : next) {
    others += escaped(c);
    known += "|" + escaped(c) + other_names(tail, depth + 1);
  }
  return "(" + others + "][^<>\\n]*" + known + ")" + (ends ? "" : "?");
}

// A parameter the schema does not name (additionalProperties `schema`). Null: a schema this form does not hold.
Value other_parameter(const Value &props, const Value &schema, ToolArgs parser) {
  std::vector<std::string> names;
  for (const auto &kv : props.obj) {
    if (std::ranges::any_of(kv.first, [](char c) { return static_cast<unsigned char>(c) >= 0x80; })) return Value();
    names.push_back(kv.first);
  }
  Value name = typed("regex");
  name.set("pattern", Value::string(other_names(names) + ">\\n"));
  if (schema.is_bool() || (schema.is_object() && schema.obj.empty()) || plain_string(schema)) return raw_parameter("<parameter=", name, parser);
  const std::string *type = schema.get_string("type");
  if (!type || *type == "string" || schema.get("$ref")) return Value();
  Value begin = typed("const_string"), value = typed("json_schema"), end = typed("const_string"), list = Value::array();
  begin.set("value", Value::string("<parameter="));
  value.set("json_schema", schema);
  end.set("value", Value::string("\n</parameter>\n"));
  for (Value *v : {&begin, &name, &value, &end}) list.push(std::move(*v));
  return elements("sequence", std::move(list));
}

// A strict call's parameters: the required ones in the schema's order, the optional ones anywhere between them. A
// grammar that also fixes where the optional ones go makes a model that wrote a later one first leave the earlier one
// out, or call again to add it. An optional one may repeat (the last value counts). Null: the schema has rules this
// form does not hold (minProperties, not, ...).
Value qwen_xml_parameters(const Value &schema, ToolArgs parser) {
  const std::string *type = schema.get_string("type");
  const Value *props = schema.get_object("properties"), *req = schema.get_array("required");
  if (!type || *type != "object" || !props || !refs_in_defs(schema)) return Value();
  for (const auto &kv : schema.obj) {
    const std::string_view k = kv.first;
    if (k != "additionalProperties" && k != "type" && k != "properties" && k != "required" && k != "description" && k != "title" && k != "$schema" && k != "$defs" && k != "definitions") return Value();
  }
  auto is_required = [&](std::string_view name) {
    return req && std::ranges::any_of(req->arr, [&](const Value &r) { return r.is_string() && r.str == name; });
  };
  if (req)
    for (const Value &r : req->arr)
      if (!r.is_string() || !props->get(r.str)) return Value();
  Value optional = Value::array();
  for (const auto &kv : props->obj) {
    if (kv.first.empty() || kv.first.find_first_of("<>\n") != std::string::npos) return Value();
    if (!is_required(kv.first)) optional.push(qwen_xml_parameter(kv.first, kv.second, schema, parser));
  }
  if (const Value *more = schema.get("additionalProperties"); more && !(more->is_bool() && !more->b)) {
    Value other = other_parameter(*props, *more, parser);
    if (!other.is_object()) return Value();
    optional.push(std::move(other));
  }
  Value any_optional;
  if (!optional.arr.empty()) {
    any_optional = typed("star");
    any_optional.set("content", optional.arr.size() == 1 ? optional.arr[0] : elements("or", optional));
  }
  Value list = Value::array();
  if (any_optional.is_object()) list.push(any_optional);
  for (const auto &kv : props->obj) {
    if (!is_required(kv.first)) continue;
    list.push(qwen_xml_parameter(kv.first, kv.second, schema, parser));
    if (any_optional.is_object()) list.push(any_optional);
  }
  if (list.arr.empty()) {  // no parameters
    Value none = typed("const_string");
    none.set("value", Value::string(""));
    list.push(std::move(none));
  }
  return list.arr.size() == 1 ? list.arr[0] : elements("sequence", std::move(list));
}

// Two object schemas that both hold, as one: the properties of both, the required names of both. Null: they set the same
// property or rule in ways this does not join.
Value both_schemas(const Value &a, const Value &b) {
  Value out = a;
  for (const auto &[key, rule] : b.obj) {
    const Value *had = a.get(key);
    if (key == "description" || key == "title" || key == "$schema") continue;
    if (!had || json::dump(*had) == json::dump(rule)) {
      out.set(key, rule);
    } else if (key == "properties" && had->is_object() && rule.is_object()) {
      Value props = *had;
      for (const auto &[name, p] : rule.obj) {
        const Value *q = had->get(name);
        const bool narrower = p.is_object() && (p.get("const") || p.get("enum"));  // a variant's tag: {"kind": {"const": "a"}}
        if (q && !(q->is_object() && q->obj.empty()) && !narrower && json::dump(*q) != json::dump(p)) return Value();
        props.set(name, p);
      }
      out.set(key, std::move(props));
    } else if (key == "required" && had->is_array() && rule.is_array()) {
      Value names = *had;
      for (const Value &n : rule.arr)
        if (std::ranges::none_of(had->arr, [&](const Value &x) { return x.str == n.str; })) names.push(n);
      out.set(key, std::move(names));
    } else if (key == "additionalProperties" && ((had->is_bool() && !had->b) || (rule.is_bool() && !rule.b))) {
      out.set(key, Value::boolean(false));
    } else {
      return Value();
    }
  }
  return out;
}

// The plain object schemas a tool's schema stands for: "$ref" followed, "allOf" joined, one per "anyOf" / "oneOf" variant
// (that only one "oneOf" variant holds is not checked). False: too many, or a form this does not read.
bool schema_variants(const Value &schema, const Value &root, int depth, std::vector<Value> &out) {
  constexpr size_t kMost = 16;
  if (depth > 8 || !schema.is_object()) return false;
  Value rest = Value::object();
  std::vector<std::vector<Value>> parts;  // each: one of these holds too
  for (const auto &[key, rule] : schema.obj) {
    if (key == "$ref") {
      const Value *to = nullptr;
      for (const std::string at : {"$defs", "definitions"})
        if (const std::string head = "#/" + at + "/"; rule.is_string() && rule.str.starts_with(head))
          if (const Value *defs = root.get_object(at)) to = defs->get(rule.str.substr(head.size()));
      if (!to || !schema_variants(*to, root, depth + 1, parts.emplace_back())) return false;
    } else if (key == "allOf" || key == "anyOf" || key == "oneOf") {
      if (!rule.is_array() || rule.arr.empty()) return false;
      if (key != "allOf") parts.emplace_back();
      for (const Value &x : rule.arr)
        if (!schema_variants(x, root, depth + 1, key == "allOf" ? parts.emplace_back() : parts.back())) return false;
    } else {
      rest.set(key, rule);
    }
  }
  std::vector<Value> all = {std::move(rest)};
  for (const auto &part : parts) {
    std::vector<Value> joined;
    for (const Value &a : all)
      for (const Value &b : part) {
        if (joined.size() == kMost) return false;
        joined.push_back(both_schemas(a, b));
        if (!joined.back().is_object()) return false;
      }
    all.swap(joined);
  }
  out.insert(out.end(), std::make_move_iterator(all.begin()), std::make_move_iterator(all.end()));
  return out.size() <= kMost;
}

// The parameters of a strict call to a tool: one form per variant of its schema. Null: as qwen_xml_parameters.
Value strict_parameters(const Value &schema, ToolArgs parser) {
  std::vector<Value> variants;
  if (!schema_variants(schema, schema, 0, variants)) return Value();
  Value forms = Value::array();
  for (const Value &v : variants) {
    Value form = qwen_xml_parameters(v, parser);
    if (!form.is_object()) return Value();
    forms.push(std::move(form));
  }
  return forms.arr.size() == 1 ? forms.arr[0] : elements("or", std::move(forms));
}

Value qwen_xml_tool_grammar(const Value &tools, bool parallel_calls, bool strict, ToolArgs parser) {
  Value tags = Value::array();
  if (!strict) tags.push(qwen_xml_call_markup());
  else for (const Value &t : tools.arr) {
    const Value *f = t.get_object("function");
    const std::string *name = f ? f->get_string("name") : nullptr;
    if (!name) continue;
    const Value schema = text::tool_arguments_schema(t);
    Value content = strict_parameters(schema, parser);
    const bool by_parameter = content.is_object();
    if (!by_parameter) {
      content = typed("json_schema");
      content.set("json_schema", schema);
      content.set("style", Value::string("qwen_xml"));
    }
    Value tag = Value::object();
    tag.set("type", Value::string("tag"));
    tag.set("begin", Value::string("<tool_call>\n<function=" + *name + ">\n"));
    tag.set("content", std::move(content));
    tag.set("end", Value::string(by_parameter ? "</function>\n</tool_call>" : "\n</function>\n</tool_call>"));
    tags.push(std::move(tag));
  }
  if (tags.arr.empty()) return Value();
  Value trig = Value::array(), ex = Value::array();
  trig.push(Value::string("<tool_call>"));  // the opening alone: other spacing or a JSON-style call cannot follow it
  ex.push(Value::string("<think>"));  // not </think>: a grammar that started at a draft in the reasoning must let it end
  Value fmt = Value::object();
  fmt.set("type", Value::string("triggered_tags"));
  fmt.set("triggers", std::move(trig));
  fmt.set("tags", std::move(tags));
  fmt.set("excludes", std::move(ex));
  fmt.set("stop_after_first", Value::boolean(!parallel_calls));
  Value out = Value::object();
  out.set("type", Value::string("structural_tag"));
  out.set("format", std::move(fmt));
  return out;
}

class Glm47Chat final : public text::ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = true, .images = opt.images, .muse_media = opt.muse_media})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    return render_template_flint(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
  // The parser's view: on unless chat_template_kwargs sets enable_thinking (a JSON null counts as unset).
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
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return make_glm47_parser(thinking, tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_glm47_parser(thinking, false, nullptr, true);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_glm47_parser(thinking, have, have ? tools : nullptr);
  }
  bool exclude_tools_on_none() const override { return true; }
  bool system_turns_anywhere() const override { return true; }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

class Qwen3Chat final : public text::ChatFormat {
 public:
  explicit Qwen3Chat(ChatTemplate t) : tpl_(t) {}
  Value tool_call_grammar(const Value &tools, bool parallel_calls, bool strict) const override {
    return tpl_ == ChatTemplate::qwen38 ? qwen_xml_tool_grammar(tools, parallel_calls, strict, Qwen3ParserOptions{}.args) : Value();
  }
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out,
              std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.images = opt.images, .muse_media = opt.muse_media})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    if (tpl_ == ChatTemplate::nanbeige43) return render_template_nanbeige(msgs, have_tools ? &tl : nullptr, opt, out, err);
    return render_template_qwen38(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }

  // chat_template_kwargs.get("enable_thinking", True) under Python truthiness: an explicit null
  // is off here although the template treats it as undefined (on).
  bool thinking(const Value *v) const override {
    if (!v) return true;
    switch (v->type) {
      case Type::null: return false;
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
    }
    return true;
  }

  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return tpl_ == ChatTemplate::muse_glimmer ? make_muse_parser(thinking, tools, nullptr)
                                              : make_qwen3_parser(thinking, tools, nullptr);
  }

  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return tpl_ == ChatTemplate::muse_glimmer ? make_muse_parser(thinking, false, nullptr)
                                              : make_qwen3_parser(thinking, false, nullptr, {.raw_content = true});
  }

  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return tpl_ == ChatTemplate::muse_glimmer ? make_muse_parser(thinking, have, have ? tools : nullptr)
                                              : make_qwen3_parser(thinking, have, have ? tools : nullptr);
  }

 private:
  ChatTemplate tpl_;
};

// Qwen4 (encoding_qwen4.py): the prompt as segments, message data tokenized without special-token matching; thinking
// follows the (enable_thinking, reasoning_effort) table ("off" pre-fills an empty think block); the qwen3 reasoning parser
// with Qwen4Detector's argument reading.
class Qwen4Chat final : public text::ChatFormat {
  static constexpr Qwen3ParserOptions kQwen4Parser{.args = ToolArgs::qwen4_detector};

 public:
  bool segmented() const override { return true; }
  bool join_tool_parts() const override { return false; }
  bool system_turns_anywhere() const override { return true; }
  bool effort_levels() const override { return true; }
  Value tool_call_grammar(const Value &tools, bool parallel_calls, bool strict) const override {
    return qwen_xml_tool_grammar(tools, parallel_calls, strict, kQwen4Parser.args);
  }
  bool render_segments(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::vector<text::PromptSegment> &out,
                       std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = true, .images = opt.images, .muse_media = opt.muse_media, .join_tool_parts = false})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;  // validation; the tools render as sent
    return render_template_qwen4(messages, msgs, have_tools ? tools : nullptr, opt, out, err);
  }
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<text::PromptSegment> segs;
    if (!render_segments(messages, tools, opt, segs, err)) return false;
    out.clear();
    for (const auto &s : segs) out += s.text;
    return true;
  }
  bool thinking(const Value *v) const override { return thinking_with_effort(v, nullptr); }
  bool effort_off_disables_thinking() const override { return true; }
  // The generation starts inside the reasoning unless the effective effort is "off" (an invalid pair never renders).
  bool thinking_with_effort(const Value *enable_thinking, const Value *reasoning_effort) const override {
    text::ChatOptions o;
    o.enable_thinking = text::flag_of(enable_thinking);
    o.reasoning_effort = reasoning_effort;
    std::string err;
    return qwen4_effort(o, err) != "off";
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return make_qwen3_parser(thinking, tools, nullptr, kQwen4Parser);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_qwen3_parser(thinking, have, have ? tools : nullptr, kQwen4Parser);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_qwen3_parser(thinking, false, nullptr, {.raw_content = true, .args = ToolArgs::qwen4_detector});
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

// Mistral Tekken v15 (NemoChonk): segmented prompt with [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS],
// [INST]/[/INST], [TOOL_CALLS]/[ARGS], [TOOL_RESULTS]/[/TOOL_RESULTS], and streaming [THINK]/[/THINK] +
// [TOOL_CALLS]name[ARGS]{...} (with optional [CALL_ID] or legacy JSON array) output parser.
class MistralV15OutputParser final : public text::OutputParser {
 public:
  MistralV15OutputParser(bool tools, const Value *schemas, bool suppress = false)
      : tools_(tools), suppress_(suppress), schemas_(schemas) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    out_ = &out;
    buf_.append(text);
    drain(false);
  }
  void finish(std::vector<text::Delta> &out) override {
    out_ = &out;
    drain(true);
    if (in_call()) flush_call();
    if (suppress_) {
      emit_content(held_);
    } else if (calls_ == 0 && !called_) {
      if (!(tool_seen_ && !emitted_ && all_space(held_))) emit_content(held_);
    }
    held_.clear();
  }
  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return called_; }

 private:
  enum class State : uint8_t { content, think, call_name, call_id, call_args };
  enum class Tag : uint8_t { none, think_open, think_close, tool_calls, args, call_id };
  struct TagSpec {
    std::string_view lit;
    Tag tag;
  };
  static constexpr TagSpec kTags[] = {
      {"[THINK]", Tag::think_open},       {"[/THINK]", Tag::think_close},
      {"[TOOL_CALLS]", Tag::tool_calls},  {"[ARGS]", Tag::args},
      {"[CALL_ID]", Tag::call_id},
  };

  bool in_call() const { return st_ == State::call_name || st_ == State::call_id || st_ == State::call_args; }

  void emit_reasoning(std::string_view sv) {
    if (sv.empty()) return;
    if (!out_->empty() && out_->back().kind == text::Delta::reasoning) out_->back().text.append(sv);
    else out_->push_back({text::Delta::reasoning, std::string(sv), 0});
  }

  void emit_content(std::string_view sv) {
    if (sv.empty()) return;
    emitted_ = true;
    if (!out_->empty() && out_->back().kind == text::Delta::content) out_->back().text.append(sv);
    else out_->push_back({text::Delta::content, std::string(sv), 0});
  }

  void push_content(std::string_view sv) {
    if (sv.empty()) return;
    if (suppress_) {
      held_.append(sv);
      return;
    }
    held_.append(sv);
    const size_t end = last_nonspace_end(held_);
    if (end == 0) return;
    emit_content(std::string_view(held_).substr(0, end));
    held_.erase(0, end);
  }

  bool tool_known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : t.get_string("name");
      if (n && *n == name) return true;
    }
    return false;
  }

  void emit_one_call(const std::string &name, Value args) {
    if (suppress_ || name.empty()) return;
    if (tools_ && !tool_known(name)) return;
    if (!args.is_object()) args = Value::object();
    fix_arg_types(args, schemas_, name);
    called_ = true;
    if (!tools_) return;
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, json::dump(args, json::Style::python), calls_});
    ++calls_;
  }

  void flush_call() {
    st_ = State::content;
    const std::string name(py_strip(name_));
    const std::string raw_args(py_strip(args_));
    name_.clear();
    args_.clear();
    if (suppress_) return;
    if (name.empty() && raw_args.empty()) return;

    // Legacy Mistral JSON format: [TOOL_CALLS][{"name": "...", "arguments": {...}}]
    if (raw_args.empty() && !name.empty() && (name.front() == '[' || name.front() == '{')) {
      Value body;
      if (py_json_loads(name, body)) {
        auto handle_obj = [&](const Value &obj) {
          if (!obj.is_object()) return;
          const Value *nm = obj.get("name");
          if (!nm || !nm->is_string() || nm->str.empty()) return;
          Value a = Value::object();
          const Value *av = obj.get("arguments");
          if (!av) av = obj.get("parameters");
          if (av && av->is_object()) a = *av;
          else if (av && av->is_string()) {
            if (!py_json_loads(av->str, a) || !a.is_object()) a = Value::object();
          }
          emit_one_call(nm->str, std::move(a));
        };
        if (body.is_array()) {
          for (const auto &item : body.arr) handle_obj(item);
        } else {
          handle_obj(body);
        }
        return;
      }
    }

    if (name.empty()) return;
    Value args = Value::object();
    if (!raw_args.empty()) {
      if (!py_json_loads(raw_args, args) || !args.is_object()) {
        // Malformed / truncated JSON arguments: pass raw string through if tools enabled & known.
        if (tools_ && !tool_known(name)) return;
        called_ = true;
        if (!tools_) return;
        out_->push_back({text::Delta::tool_start, name, calls_});
        out_->push_back({text::Delta::tool_args, raw_args, calls_});
        ++calls_;
        return;
      }
    }
    emit_one_call(name, std::move(args));
  }

  void on_text(std::string_view sv) {
    if (sv.empty()) return;
    switch (st_) {
      case State::think: emit_reasoning(sv); break;
      case State::content: push_content(sv); break;
      case State::call_name: name_.append(sv); break;
      case State::call_id: break;
      case State::call_args: args_.append(sv); break;
    }
  }

  void on_tag(Tag tag) {
    switch (tag) {
      case Tag::think_open:
        if (in_call()) flush_call();
        st_ = State::think;
        break;
      case Tag::think_close:
        if (st_ == State::think) st_ = State::content;
        break;
      case Tag::tool_calls:
        if (in_call()) flush_call();
        tool_seen_ = true;
        st_ = State::call_name;
        name_.clear();
        args_.clear();
        break;
      case Tag::call_id:
        if (st_ == State::call_name) st_ = State::call_id;
        else if (st_ == State::call_args) args_.append("[CALL_ID]");
        else on_text("[CALL_ID]");
        break;
      case Tag::args:
        if (st_ == State::call_name || st_ == State::call_id) st_ = State::call_args;
        else if (st_ == State::call_args) args_.append("[ARGS]");
        else on_text("[ARGS]");
        break;
      case Tag::none: break;
    }
  }

  void drain(bool final) {
    const std::string_view b = buf_;
    size_t from = 0, i = 0;
    while (i < b.size()) {
      if (b[i] != '[') {
        ++i;
        continue;
      }
      const std::string_view rest = b.substr(i);
      Tag hit = Tag::none;
      size_t hit_len = 0;
      bool partial = false;
      for (const auto &sp : kTags) {
        if (starts_with(rest, sp.lit)) {
          hit = sp.tag;
          hit_len = sp.lit.size();
          break;
        }
        if (rest.size() < sp.lit.size() && starts_with(sp.lit, rest)) partial = true;
      }
      if (hit != Tag::none) {
        if (i > from) on_text(b.substr(from, i - from));
        on_tag(hit);
        i += hit_len;
        from = i;
      } else if (partial && !final) {
        break;
      } else {
        ++i;
      }
    }
    if (i > from) on_text(b.substr(from, i - from));
    buf_.erase(0, i);
  }

  const bool tools_, suppress_;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  std::string buf_, name_, args_, held_;
  State st_ = State::content;
  bool tool_seen_ = false, called_ = false, emitted_ = false;
  int calls_ = 0;
};

class MistralV15Chat final : public text::ChatFormat {
 public:
  bool segmented() const override { return true; }
  bool render_segments(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::vector<text::PromptSegment> &out,
                       std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = false, .images = opt.images})) return false;
    out.clear();
    auto push_sp = [&](std::string s) { out.push_back({std::move(s), true}); };
    auto push_data = [&](std::string s) {
      if (!s.empty()) out.push_back({std::move(s), false});
    };
    push_sp("<s>");
    std::string effort = "high";
    if (opt.reasoning_effort && opt.reasoning_effort->is_string() && !opt.reasoning_effort->str.empty()) {
      const std::string e = ascii_lower(opt.reasoning_effort->str);
      if (e == "low" || e == "high" || e == "max") effort = e;
      else if (e == "medium") effort = "high";
    } else if (opt.enable_thinking == text::Flag::no) {
      effort = "low";
    }
    bool first_user = true;
    for (size_t i = 0; i < msgs.size(); ++i) {
      const Message &m = msgs[i];
      if (m.role == "system") {
        push_sp("[SYSTEM_PROMPT]");
        push_data(m.joined("\n"));
        push_sp("[/SYSTEM_PROMPT]");
      } else if (m.role == "user") {
        if (first_user) {
          if (tools && tools->is_array() && !tools->arr.empty()) {
            push_sp("[AVAILABLE_TOOLS]");
            push_data(json::dump(*tools));
            push_sp("[/AVAILABLE_TOOLS]");
          }
          push_sp("[MODEL_SETTINGS]");
          push_data("{\"reasoning_effort\": \"" + effort + "\"}");
          push_sp("[/MODEL_SETTINGS]");
          first_user = false;
        }
        push_sp("[INST]");
        push_data(m.joined("\n"));
        push_sp("[/INST]");
      } else if (m.role == "assistant") {
        if (m.reasoning && m.reasoning->is_string() && !m.reasoning->str.empty()) {
          push_sp("[THINK]");
          push_data(m.reasoning->str);
          push_sp("[/THINK]");
        }
        push_data(m.joined("\n"));
        for (const auto &c : m.calls) {
          push_sp("[TOOL_CALLS]");
          push_data(c.name);
          push_sp("[ARGS]");
          push_data(c.args.is_string() ? c.args.str : json::dump(c.args));
        }
        push_sp("</s>");
      } else if (m.role == "tool") {
        push_sp("[TOOL_RESULTS]");
        push_data(m.joined("\n"));
        push_sp("[/TOOL_RESULTS]");
      }
    }
    return true;
  }
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<text::PromptSegment> segs;
    if (!render_segments(messages, tools, opt, segs, err)) return false;
    out.clear();
    for (const auto &s : segs) out += s.text;
    return true;
  }
  bool thinking(const Value *) const override { return false; }  // model emits explicit [THINK] ... [/THINK]
  std::unique_ptr<text::OutputParser> parser(bool, bool tools) const override {
    return std::make_unique<MistralV15OutputParser>(tools, nullptr, false);
  }
  std::unique_ptr<text::OutputParser> parser(bool, const Value *tools) const override {
    return std::make_unique<MistralV15OutputParser>(tools != nullptr, tools, false);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool) const override {
    return std::make_unique<MistralV15OutputParser>(false, nullptr, true);
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

// The checkpoint's template through the Jinja interpreter, over the normalised conversation.
class JinjaChat final : public text::ChatFormat {
 public:
  JinjaChat(std::unique_ptr<text::ChatFormat> base, std::shared_ptr<const text::jinja::Template> tpl, Value globals, bool keep_developer)
      : base_(std::move(base)), tpl_(std::move(tpl)), globals_(std::move(globals)), keep_developer_(keep_developer) {}

  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = keep_developer_, .images = opt.images, .muse_media = opt.muse_media, .join_tool_parts = base_->join_tool_parts()}))
      return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    const bool parts = tpl_->iterates_content();
    Value conv = Value::array();
    for (const auto &m : msgs) {
      Value o = Value::object();
      o.set("role", Value::string(m.role));
      if (parts) {
        Value c = Value::array();
        for (size_t k = 0; k < m.parts.size(); ++k) {
          Value part = Value::object();
          if (k < m.image.size() && m.image[k]) {  // the template prints its own placeholder for an image / video item
            part.set("type", Value::string(m.image[k] == 2 ? "video" : "image"));
          } else {
            part.set("type", Value::string("text"));
            part.set("text", Value::string(m.parts[k]));
          }
          c.push(std::move(part));
        }
        o.set("content", std::move(c));
      } else {
        o.set("content", Value::string(m.joined("\n")));
      }
      if (m.reasoning) o.set("reasoning_content", *m.reasoning);
      if (!m.calls.empty()) {
        Value calls = Value::array();
        for (const auto &c : m.calls) {
          Value fn = Value::object();
          fn.set("name", Value::string(c.name));
          fn.set("arguments", c.args);
          Value call = Value::object();
          call.set("id", Value::string(c.id));
          call.set("type", Value::string("function"));
          call.set("function", std::move(fn));
          calls.push(std::move(call));
        }
        o.set("tool_calls", std::move(calls));
      }
      if (m.tool_call_id) o.set("tool_call_id", *m.tool_call_id);
      conv.push(std::move(o));
    }
    Value ctx = globals_;
    if (opt.kwargs && opt.kwargs->is_object())  // null kwargs are dropped (the template sees them undefined)
      for (const auto &kv : opt.kwargs->obj)
        if (!kv.second.is_null()) ctx.set(kv.first, kv.second);
    ctx.set("messages", std::move(conv));
    if (have_tools) {
      Value t = Value::array();
      for (auto &x : tl) t.push(std::move(x));
      ctx.set("tools", std::move(t));
    } else {
      ctx.set("tools", Value());
    }
    ctx.set("add_generation_prompt", Value::boolean(opt.add_generation_prompt));
    auto flag = [&](const char *k, text::Flag f) {
      if (f == text::Flag::yes || f == text::Flag::no) ctx.set(k, Value::boolean(f == text::Flag::yes));
      else if (f == text::Flag::unset) ctx.erase(k);
    };
    flag("enable_thinking", opt.enable_thinking);
    flag("preserve_thinking", opt.preserve_thinking);
    if (opt.reasoning_effort) ctx.set("reasoning_effort", *opt.reasoning_effort);
    return tpl_->render(ctx, out, err);
  }
  bool thinking(const Value *v) const override { return base_->thinking(v); }
  bool thinking_with_effort(const Value *v, const Value *effort) const override { return base_->thinking_with_effort(v, effort); }
  bool effort_off_disables_thinking() const override { return base_->effort_off_disables_thinking(); }
  bool effort_levels() const override { return base_->effort_levels(); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override { return base_->parser_no_tool_calls(thinking); }
  void finish_content(std::string &content, bool tool_markup) const override { base_->finish_content(content, tool_markup); }
  bool exclude_tools_on_none() const override { return base_->exclude_tools_on_none(); }
  Value tool_call_grammar(const Value &tools, bool parallel_calls, bool strict) const override {
    return base_->tool_call_grammar(tools, parallel_calls, strict);
  }

 private:
  std::unique_ptr<text::ChatFormat> base_;
  std::shared_ptr<const text::jinja::Template> tpl_;
  Value globals_;
  bool keep_developer_;
};

}  // namespace

std::unique_ptr<ChatFormat> make_jinja_chat_format(std::unique_ptr<ChatFormat> base, std::shared_ptr<const jinja::Template> tpl, json::Value globals,
                                                   bool keep_developer) {
  return std::make_unique<JinjaChat>(std::move(base), std::move(tpl), std::move(globals), keep_developer);
}

Value tool_arguments_schema(const Value &tool) {
  const Value *f = tool.get_object("function");
  const Value *given = f ? f->get("parameters") : nullptr;
  Value s = given && given->is_object() ? *given : Value::object();
  if (s.obj.empty()) s.set("properties", Value::object());
  if (!s.get("type")) s.set("type", Value::string("object"));
  return s;
}

std::unique_ptr<ChatFormat> make_chat_format(ChatTemplate t) {
  if (t == ChatTemplate::flint) return std::make_unique<Glm47Chat>();
  if (t == ChatTemplate::qwen4) return std::make_unique<Qwen4Chat>();
  if (t == ChatTemplate::mistral_v15) return std::make_unique<MistralV15Chat>();
  return std::make_unique<Qwen3Chat>(t);  // muse_glimmer: the Qwen renderer + the atem tool-call parser
}

}  // namespace xenithium:text
