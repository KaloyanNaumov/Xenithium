// Xenithium · the built-in chat formats behind text:ChatFormat (xenithium/text/chat_formats.hpp):
// render: the request normalisation (request.cpp) followed by the arch's chat template rendered by hand
// (template_*.cpp), or the checkpoint's own template through the Jinja interpreter (JinjaChat).
// parser: the reasoning + tool-call parsers of a non-streaming response (parser_*.cpp).
// tests/data/chat_golden*.json hold the cases of every rule; comments say why a rule exists, the goldens say that it
// holds.
#include <cstring>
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

// `parameter`, which ends with a "</parameter>" line. Qwen4's parser keeps such a line in the value when text follows it
// (qwen4_value_end), so there the text may go on after it, up to the next one, as one of `texts`. A '<' or white space
// after the line stays the call's: a real end cannot turn into text. After the parameter, not inside its text: two
// readings of the text side by side would cost a check of the vocabulary at every token.
Value with_more_text(Value parameter, const std::vector<Value> &texts, ToolArgs parser) {
  if (parser != ToolArgs::qwen4_detector) return parameter;
  Value first = typed("regex"), forms = Value::array(), more = typed("star"), list = Value::array(), whole = Value::array();
  first.set("pattern", Value::string("[^<\\s]"));
  for (const Value &text : texts) {
    Value tag = typed("tag");
    tag.set("begin", Value::string(""));
    tag.set("content", text);
    tag.set("end", Value::string("\n</parameter>\n"));
    forms.push(std::move(tag));
  }
  list.push(std::move(first));
  list.push(elements("or", std::move(forms)));
  more.set("content", elements("sequence", std::move(list)));
  whole.push(std::move(parameter));
  whole.push(std::move(more));
  return elements("sequence", std::move(whole));
}

Value qwen_xml_call_markup(ToolArgs parser) {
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
  const std::vector<Value> texts = {typed("any_text"), quoting_text(Value::array())};
  Value forms = Value::array(), params = typed("star");
  for (const Value &text : texts) {
    Value param = typed("tag");
    param.set("begin", Value::string("<parameter="));
    param.set("content", seq(rx("[^<>\\n]+>\\n"), text));
    param.set("end", Value::string("\n</parameter>\n"));
    forms.push(std::move(param));
  }
  params.set("content", with_more_text(elements("or", std::move(forms)), texts, parser));
  Value call = Value::object();
  call.set("type", Value::string("tag"));
  call.set("begin", Value::string("<tool_call>\n<function="));
  call.set("content", seq(rx("[^<>\\n]+>\\n"), std::move(params)));
  call.set("end", Value::string("</function>\n</tool_call>"));
  return call;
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
  const std::vector<Value> texts = {text, quoting_text(cuts)};
  for (Value content : texts) {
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
  return with_more_text(line_of(elements("or", std::move(forms))), texts, parser);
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
// `form` writes one parameter: form.one(name, its schema, the tool's schema), form.other(properties, additionalProperties).
template <class Form>
Value ordered_parameters(const Value &schema, const Form &form) {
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
    if (!is_required(kv.first)) optional.push(form.one(kv.first, kv.second, schema));
  }
  if (const Value *more = schema.get("additionalProperties"); more && !(more->is_bool() && !more->b)) {
    Value other = form.other(*props, *more);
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
    list.push(form.one(kv.first, kv.second, schema));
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

struct QwenXmlForm {
  ToolArgs parser;
  Value one(const std::string &name, const Value &schema, const Value &tool_schema) const { return qwen_xml_parameter(name, schema, tool_schema, parser); }
  Value other(const Value &props, const Value &schema) const { return other_parameter(props, schema, parser); }
};

// The parameters of a strict call to a tool: one form per variant of its schema. Null: as ordered_parameters.
template <class Form>
Value strict_parameters(const Value &schema, const Form &form) {
  std::vector<Value> variants;
  if (!schema_variants(schema, schema, 0, variants)) return Value();
  Value forms = Value::array();
  for (const Value &v : variants) {
    Value params = ordered_parameters(v, form);
    if (!params.is_object()) return Value();
    forms.push(std::move(params));
  }
  return forms.arr.size() == 1 ? forms.arr[0] : elements("or", std::move(forms));
}

Value qwen_xml_tool_grammar(const Value &tools, bool parallel_calls, bool strict, ToolArgs parser) {
  Value tags = Value::array();
  if (!strict) tags.push(qwen_xml_call_markup(parser));
  else for (const Value &t : tools.arr) {
    const Value *f = t.get_object("function");
    const std::string *name = f ? f->get_string("name") : nullptr;
    if (!name) continue;
    const Value schema = text::tool_arguments_schema(t);
    Value content = strict_parameters(schema, QwenXmlForm{parser});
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

// ---- Muse: a reply is messages, " to=RECIPIENT<|message|>BODY<|eom|>" and then "<|start|>assistant" before each next
// one. A call is a message to the tool. The grammar holds every header to self, commentary, user or an offered tool, and
// the body of a tool's message to a call of that tool; the other bodies are free, markup quoted in them included.
Value constant(std::string text) {
  Value v = typed("const_string");
  v.set("value", Value::string(std::move(text)));
  return v;
}
Value marker(const char *token) {  // the special token itself, never its spelling in ordinary ones
  Value v = typed("token");
  v.set("token", Value::string(token));
  return v;
}
Value sequence_of(std::vector<Value> parts) {
  Value list = Value::array();
  for (Value &p : parts) list.push(std::move(p));
  return elements("sequence", std::move(list));
}
Value any_of(std::vector<Value> forms) {
  if (forms.size() == 1) return std::move(forms[0]);
  Value list = Value::array();
  for (Value &f : forms) list.push(std::move(f));
  return elements("or", std::move(list));
}
Value star(Value content) {
  Value v = typed("star");
  v.set("content", std::move(content));
  return v;
}
Value pattern(const char *regex) {
  Value v = typed("regex");
  v.set("pattern", Value::string(regex));
  return v;
}
Value tag_of(std::string begin, Value content, std::string end) {
  Value v = typed("tag");
  v.set("begin", Value::string(std::move(begin)));
  v.set("content", std::move(content));
  v.set("end", Value::string(std::move(end)));
  return v;
}

std::string muse_attribute(std::string_view s) {  // the template's esc_attr
  std::string out;
  for (const char c : s)
    switch (c) {
      case '&': out += "&amp;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '\r': case '\n': out += ' '; break;
      default: out += c;
    }
  return out;
}

// `begin`, `name` when that is a format of its own, a raw value, the parameter's end. The value ends at its first closing
// tag, or, once it has quoted the markup ("<atem:"), at any (as in the parser): never past the message.
Value muse_raw_parameter(const std::string &begin, const Value &name) {
  const std::string end = "</atem:parameter>\n";
  Value plain = typed("any_text"), excludes = Value::array(), forms = Value::array();
  excludes.push(Value::string("<atem:"));
  plain.set("excludes", std::move(excludes));
  // text without "<ate" and "</ate", the first "<atem:", then text without "<|e", "<|m", "<|s" (the message's end, the
  // next header). Alternatives on one level: nested ones, or a repeated "<+", cost 100 ms a mask instead of 0.01.
  Value quoting = pattern("([^<]|<<|<[^a/<]|<a[^t<]|<at[^e<]|</[^a<]|</a[^t<]|</at[^e<])*<atem:([^<]|<<|<[^|<]|<\\|[^ems<])*");
  for (Value *value : {&plain, &quoting}) {
    Value content = name.is_object() ? sequence_of({name, std::move(*value)}) : std::move(*value);
    forms.push(tag_of(begin, std::move(content), end));
  }
  return elements("or", std::move(forms));
}

// `pattern` for a whole value, or empty when it is not enforced: JSON Schema finds a pattern anywhere in the text, the
// grammar matches all of it, so only one tied to both ends; and only syntax that means the same in both.
// A pattern is taken up to kWholePatternMostBytes; a count above kWholePatternMostCount ("{65}") compiles for a second and
// more.
constexpr size_t kWholePatternLeastBytes = 3, kWholePatternMostBytes = 256;  // "^.$" is the shortest tied to both ends
constexpr int kWholePatternMostCount = 64;
std::string whole_value_pattern(const std::string &p) {
  if (p.size() < kWholePatternLeastBytes || p.size() > kWholePatternMostBytes || p.front() != '^' || p.back() != '$') return {};
  int depth = 0;
  bool set = false;
  for (size_t i = 1; i + 1 < p.size(); ++i) {
    const char c = p[i];
    if (c < 0x20 || c > 0x7e) return {};
    if (c == '\\') {
      if (++i + 1 >= p.size()) return {};  // the last "$" is a character
      if (std::isalnum(static_cast<unsigned char>(p[i])) && !std::strchr("dDwWsSnrt", p[i])) return {};
    } else if (set) {
      set = c != ']';
    } else if (c == '[') {
      set = true;
    } else if (c == '(') {
      if (p[i + 1] == '?' && p[i + 2] != ':') return {};
      ++depth;
    } else if (c == ')') {
      --depth;
    } else if (c == '{') {  // a high count compiles for a second and more
      int count = 0;
      for (; i + 1 < p.size() && p[i] != '}'; ++i) {
        count = std::isdigit(static_cast<unsigned char>(p[i])) ? count * 10 + (p[i] - '0') : 0;
        if (count > kWholePatternMostCount) return {};
      }
    } else if (c == '^' || c == '$' || (c == '|' && depth == 0)) {  // "^a|b$" is not tied to both ends
      return {};
    }
  }
  return depth == 0 && !set ? p : std::string();
}

// A string's `pattern`, or its length up to kMuseMostEnforcedChars characters (codes): near a higher limit each token's
// mask took 15 to 30 ms on two B70 cards. Null: no rule on the text, or one that is not enforced.
constexpr int kMuseMostEnforcedChars = 4;
Value muse_limited_text(const Value &schema) {
  if (const std::string *p = schema.get_string("pattern")) {
    const std::string whole = whole_value_pattern(*p);
    return whole.empty() ? Value() : pattern(whole.c_str());
  }
  const Value *most = schema.get("maxLength"), *least = schema.get("minLength");
  if (!most || !most->is_int() || most->num < 0 || most->num > kMuseMostEnforcedChars) return Value();
  const int to = static_cast<int>(most->num), from = least && least->is_int() && least->num > 0 && least->num <= to ? static_cast<int>(least->num) : 0;
  return pattern(("[\\s\\S]{" + std::to_string(from) + "," + std::to_string(to) + "}").c_str());
}

struct MuseForm {
  Value one(const std::string &name, const Value &schema, const Value &tool_schema) const {
    const std::string begin = "<atem:parameter name=\"" + muse_attribute(name) + "\">";
    if (const Value *en = schema.get_array("enum"); en && !en->arr.empty() && std::ranges::all_of(en->arr, [](const Value &x) { return x.is_string() || x.is_null(); })) {
      Value any = Value::array();
      for (const Value &x : en->arr) any.push(constant(begin + (x.is_null() ? "null" : x.str) + "</atem:parameter>\n"));
      return any.arr.size() == 1 ? any.arr[0] : elements("or", std::move(any));
    }
    const std::vector<std::string> types = schema_types(&schema);
    if (!schema.get("$ref") && std::ranges::find(types, "string") != types.end()) {
      if (types.size() == 1)
        if (Value text = muse_limited_text(schema); text.is_object()) return tag_of(begin, std::move(text), "</atem:parameter>\n");
      return muse_raw_parameter(begin, Value());
    }
    Value typed_schema = schema, value = typed("json_schema");
    for (const char *defs : {"$defs", "definitions"})
      if (const Value *d = tool_schema.get(defs)) typed_schema.set(defs, *d);
    value.set("json_schema", std::move(typed_schema));
    return tag_of(begin, std::move(value), "</atem:parameter>\n");
  }
  Value any(const std::string &name_pattern) const { return muse_raw_parameter("<atem:parameter name=\"", pattern(name_pattern.c_str())); }
  Value other(const Value &props, const Value &) const {
    std::vector<std::string> names;
    for (const auto &kv : props.obj) {
      if (std::ranges::any_of(kv.first, [](char c) { return static_cast<unsigned char>(c) >= 0x80 || c == '"' || c == '&' || c == '\''; })) return Value();
      names.push_back(kv.first);
    }
    return any(other_names(names) + "\">");  // its type stays the parser's
  }
};

// The reply: (message or call, <|eom|><|start|>assistant)* and then a message or a call. parallel_calls false: calls only at
// the end, so it ends with its first one.
// to_answer: reasoning and then calls (more of it between them), or the header of the answer to the user, where this
// grammar ends; no answer after calls. Commentary only where a call follows: before the answer it would be content outside
// the format, and without it a model that announces its calls answers instead, or calls the wrong tool.
// calls: as to_answer, without the answer.
enum class MuseReply { free, to_answer, calls };
Value muse_tool_grammar(const Value &tools, bool parallel_calls, bool strict, MuseReply reply) {
  std::vector<Value> calls;
  for (const Value &t : tools.arr) {
    const Value *f = t.get_object("function");
    const std::string *name = f ? f->get_string("name") : nullptr;
    if (!name || name->empty() || name->find_first_of("<\r\n") != std::string::npos) return Value();  // a tool the headers could not name
    Value params;
    if (strict) params = strict_parameters(text::tool_arguments_schema(t), MuseForm{});
    if (!params.is_object()) params = star(MuseForm{}.any("[^\"<>\\n]+\">"));
    calls.push_back(sequence_of({constant(" to=" + *name), marker("<|message|>"),
                                 tag_of("<atem:function_calls>\n<atem:invoke name=\"" + muse_attribute(*name) + "\">\n", std::move(params), "</atem:invoke>\n</atem:function_calls>")}));
  }
  if (calls.empty()) return Value();
  const Value call = any_of(std::move(calls)), next = sequence_of({marker("<|eom|>"), marker("<|start|>"), constant("assistant")});
  Value body = typed("any_text"), excludes = Value::array();
  for (const char *m : {"<|eom|>", "<|start|>"}) excludes.push(Value::string(m));
  body.set("excludes", std::move(excludes));
  const auto message = [&](const char *to) { return sequence_of({constant(std::string(" to=") + to), marker("<|message|>"), body}); };
  Value out = typed("structural_tag");
  if (reply != MuseReply::free) {
    const Value thoughts = star(sequence_of({message("self"), next}));
    Value told = typed("optional");
    told.set("content", sequence_of({message("commentary"), next, thoughts}));
    const Value more = parallel_calls ? star(sequence_of({next, thoughts, call})) : constant("");
    std::vector<Value> ends = {sequence_of({std::move(told), call, more})};
    if (reply == MuseReply::to_answer) ends.push_back(sequence_of({constant(" to=user"), marker("<|message|>")}));
    out.set("format", sequence_of({thoughts, any_of(std::move(ends))}));
  } else {
    const Value said = any_of({message("self"), message("commentary"), message("user")}), either = any_of({said, call});
    out.set("format", sequence_of({star(sequence_of({parallel_calls ? either : said, next})), either}));
  }
  return out;
}

// reasoning_effort words past a format's levels: its nearest level.
std::string_view nearest_effort(std::string_view word, std::initializer_list<std::pair<std::string_view, std::string_view>> levels) {
  for (const auto &[from, to] : levels)
    if (word == from) return to;
  return {};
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
    if (tpl_ == ChatTemplate::muse_glimmer) return muse_tool_grammar(tools, parallel_calls, strict, MuseReply::free);
    return tpl_ == ChatTemplate::qwen38 ? qwen_xml_tool_grammar(tools, parallel_calls, strict, Qwen3ParserOptions{}.args) : Value();
  }
  Value calls_or_answer_grammar(const Value &tools, bool parallel_calls, bool strict, bool answer) const override {
    return tpl_ == ChatTemplate::muse_glimmer ? muse_tool_grammar(tools, parallel_calls, strict, answer ? MuseReply::to_answer : MuseReply::calls) : Value();
  }
  // Qwen3.8's template takes xhigh (its default), medium and low and raises on anything else
  std::string_view effort_level(std::string_view word) const override {
    if (tpl_ != ChatTemplate::qwen38) return {};
    return nearest_effort(word, {{"minimal", "low"}, {"high", "xhigh"}, {"max", "xhigh"}, {"ultra", "xhigh"}});
  }
  // Muse writes its reasoning and its answer as messages to `self` and to `user` (the generation prompt opens the first
  // header; a later message brings its whole header)
  std::optional<MessageHeaders> message_headers() const override {
    if (tpl_ != ChatTemplate::muse_glimmer) return std::nullopt;
    return MessageHeaders{.think = " to=self<|message|>", .answer = " to=user<|message|>", .end = "<|eom|>",
                          .next = "<|start|>assistant to=user<|message|>", .prompt_tail = "<|start|>assistant", .answer_marker = "<|message|>"};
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
  std::string_view effort_level(std::string_view word) const override { return nearest_effort(word, {{"max", "xhigh"}, {"ultra", "xhigh"}}); }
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
    if (!normalise_messages(messages, msgs, err,
                            {.keep_developer = false, .images = opt.images, .join_tool_parts = false}))
      return false;
    out.clear();
    auto push_sp = [&](std::string s) { out.push_back({std::move(s), true}); };
    auto push_data = [&](std::string s) {
      if (!s.empty()) out.push_back({std::move(s), false});
    };
    // NemoChonk's image placeholder is [IMG], a special token; text parts stay data so a client's text cannot become one.
    // Content parts render in order with no separator, as in mistral-common's v15 encoder. A single trailing image
    // after text is moved first for user and tool messages (force_img_first / the v15 template's render_content).
    auto push_content = [&](const Message &m, bool image_first) {
      const bool any_media = std::any_of(m.image.begin(), m.image.end(), [](uint8_t x) { return x != 0; });
      if (!any_media) {
        push_data(m.joined("\n"));
        return;
      }
      std::vector<size_t> order(m.parts.size());
      for (size_t k = 0; k < order.size(); ++k) order[k] = k;
      const size_t images = static_cast<size_t>(std::count(m.image.begin(), m.image.end(), 1));
      if (image_first && images == 1 && !m.parts.empty() && static_cast<size_t>(m.image.size()) == m.parts.size() &&
          m.image.back() == 1 &&
          std::none_of(m.image.begin(), m.image.end() - 1, [](uint8_t x) { return x != 0; }))
        std::rotate(order.begin(), order.end() - 1, order.end());
      for (const size_t k : order) {
        if (k < m.image.size() && m.image[k] == 1) push_sp("[IMG]");
        else push_data(m.parts[k]);
      }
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
        push_content(m, /*image_first=*/true);
        push_sp("[/INST]");
      } else if (m.role == "assistant") {
        if (m.reasoning && m.reasoning->is_string() && !m.reasoning->str.empty()) {
          push_sp("[THINK]");
          push_data(m.reasoning->str);
          push_sp("[/THINK]");
        }
        push_content(m, /*image_first=*/false);
        for (const auto &c : m.calls) {
          push_sp("[TOOL_CALLS]");
          push_data(c.name);
          push_sp("[ARGS]");
          push_data(c.args.is_string() ? c.args.str : json::dump(c.args));
        }
        push_sp("</s>");
      } else if (m.role == "tool") {
        push_sp("[TOOL_RESULTS]");
        push_content(m, /*image_first=*/true);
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
  bool thinking_of(const Value *v, const Value *kwargs, const Value *effort) const override { return base_->thinking_of(v, kwargs, effort); }
  bool effort_levels() const override { return base_->effort_levels(); }
  std::string_view effort_level(std::string_view word) const override { return base_->effort_level(word); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override { return base_->parser_no_tool_calls(thinking); }
  void finish_content(std::string &content, bool tool_markup) const override { base_->finish_content(content, tool_markup); }
  bool exclude_tools_on_none() const override { return base_->exclude_tools_on_none(); }
  Value tool_call_grammar(const Value &tools, bool parallel_calls, bool strict) const override {
    return base_->tool_call_grammar(tools, parallel_calls, strict);
  }
  Value calls_or_answer_grammar(const Value &tools, bool parallel_calls, bool strict, bool answer) const override {
    return base_->calls_or_answer_grammar(tools, parallel_calls, strict, answer);
  }
  std::optional<MessageHeaders> message_headers() const override { return base_->message_headers(); }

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

namespace {

// `v` with every local $ref moved: "#/$defs/X" and "#/definitions/X" to "#/$defs/<tool>_X", and any other ("#", a
// path) to the same place in the tool's whole schema, kept as "#/$defs/<tool>" (`whole` says that one is needed).
void move_refs(Value &v, const std::string &tool, bool &whole) {
  for (Value &x : v.arr) move_refs(x, tool, whole);
  for (auto &[key, x] : v.obj) {
    if (key != "$ref" || !x.is_string() || !x.str.starts_with("#")) {
      move_refs(x, tool, whole);
      continue;
    }
    bool named = false;
    for (const std::string_view head : {"#/$defs/", "#/definitions/"})
      if (!named && x.str.starts_with(head)) {
        x.str = "#/$defs/" + tool + "_" + x.str.substr(head.size());
        named = true;
      }
    if (named) continue;
    x.str = "#/$defs/" + tool + x.str.substr(1);
    whole = true;
  }
}

}  // namespace

Value required_calls_schema(const Value &tools, bool parallel_calls) {
  Value any = Value::array(), defs = Value::object();
  for (size_t i = 0; i < tools.arr.size(); ++i) {
    const Value *f = tools.arr[i].get_object("function");
    const std::string *name = f ? f->get_string("name") : nullptr;
    if (!name) continue;
    Value params = tool_arguments_schema(tools.arr[i]);
    const std::string tool = "tool" + std::to_string(i);  // two tools may each have a "$defs" of the same name
    bool whole = false;
    Value own = Value::object();
    for (const char *k : {"$defs", "definitions"}) {
      if (const Value *d = params.get_object(k))
        for (const auto &[def, schema] : d->obj) own.set(tool + "_" + def, schema);
      params.erase(k);
    }
    move_refs(params, tool, whole);
    for (auto &[def, schema] : own.obj) move_refs(schema, tool, whole);
    for (auto &[def, schema] : own.obj) defs.set(def, std::move(schema));
    if (whole) defs.set(tool, params);
    Value one_name = Value::object(), names = Value::array();
    one_name.set("type", Value::string("string"));
    names.push(Value::string(*name));
    one_name.set("enum", std::move(names));
    Value props = Value::object(), required = Value::array(), branch = Value::object();
    props.set("name", std::move(one_name));
    props.set("parameters", std::move(params));
    required.push(Value::string("name"));
    required.push(Value::string("parameters"));
    branch.set("properties", std::move(props));
    branch.set("required", std::move(required));
    any.push(std::move(branch));
  }
  Value items = Value::object(), out = Value::object();
  items.set("type", Value::string("object"));
  items.set("anyOf", std::move(any));
  out.set("type", Value::string("array"));
  out.set("minItems", Value::integer(1));
  if (!parallel_calls) out.set("maxItems", Value::integer(1));
  out.set("items", std::move(items));
  if (!defs.obj.empty()) out.set("$defs", std::move(defs));
  return out;
}

std::unique_ptr<ChatFormat> make_chat_format(ChatTemplate t) {
  if (t == ChatTemplate::flint) return std::make_unique<Glm47Chat>();
  if (t == ChatTemplate::qwen4) return std::make_unique<Qwen4Chat>();
  if (t == ChatTemplate::mistral_v15) return std::make_unique<MistralV15Chat>();
  return std::make_unique<Qwen3Chat>(t);  // muse_glimmer: the Qwen renderer + the atem tool-call parser
}

}  // namespace xenithium:text
