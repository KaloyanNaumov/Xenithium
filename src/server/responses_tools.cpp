// Xenithium · the Responses tools -> chat function tools rules (server/responses_tools.hpp).
#include "xenithium/server/responses_tools.hpp"

#include <algorithm>
#include <utility>

namespace xenithium::server::responses {

namespace {

using json::Value;

constexpr std::string_view kDefaultNamespace = "functions";  // the API's name for tools in no namespace
constexpr std::string_view kCustomInput = "input";           // the one argument a custom tool is offered with

Value string_parameter_schema(std::string_view parameter, std::string_view description) {
  Value property = Value::object();
  property.set("type", Value::string("string"));
  property.set("description", Value::string(description));
  Value properties = Value::object();
  properties.set(parameter, std::move(property));
  Value required = Value::array();
  required.push(Value::string(parameter));
  Value schema = Value::object();
  schema.set("type", Value::string("object"));
  schema.set("properties", std::move(properties));
  schema.set("required", std::move(required));
  return schema;
}

// The function a custom tool is offered as. Its grammar is not enforced; the model reads it, since a tool's description
// may leave the input's form to the grammar alone.
Value custom_function(const Value &tool, const std::string &prompt_name) {
  std::string description;
  if (const std::string *d = tool.get_string("description")) description = *d;
  if (const Value *format = tool.get_object("format"))
    if (const std::string *grammar = format->get_string("definition"))
      description += "\n\nThe input must match this grammar:\n" + *grammar;
  Value fn = Value::object();
  fn.set("name", Value::string(prompt_name));
  fn.set("description", Value::string(description));
  fn.set("parameters", string_parameter_schema(kCustomInput, "The tool's input, as raw text"));
  return fn;
}

}  // namespace

ToolRef resolve_tool(const ToolNames &names, std::string_view prompt_name) {
  const auto it = names.find(std::string(prompt_name));
  return it != names.end() ? it->second : ToolRef{.ns = {}, .name = std::string(prompt_name), .custom = false};
}

std::string prompt_tool_name(std::string_view ns, std::string_view name) {
  if (ns.empty() || ns == kDefaultNamespace) return std::string(name);
  return std::string(ns) + "." + std::string(name);
}

std::string custom_arguments(std::string_view input) {
  Value arguments = Value::object();
  arguments.set(kCustomInput, Value::string(input));
  return json::dump(arguments, json::Style::python);
}

std::string custom_input(const std::string &arguments) {
  Value parsed;
  if (json::parse(arguments, parsed) && parsed.is_object())
    if (const std::string *input = parsed.get_string(kCustomInput)) return *input;
  return arguments;
}

bool ToolCatalog::add(const Value &tools, const std::string &where, std::string &err, std::vector<std::string> *left_out) {
  if (!tools.is_array()) {
    err = where + " must be a list";
    return false;
  }
  for (size_t i = 0; i < tools.arr.size(); ++i) {
    declared_ = true;
    if (!add_one(tools.arr[i], {}, where + "[" + std::to_string(i) + "]", err, left_out)) return false;
  }
  return true;
}

bool ToolCatalog::add_one(const Value &tool, std::string_view ns, const std::string &where, std::string &err,
                          std::vector<std::string> *left_out) {
  if (!tool.is_object()) {
    err = where + ": a tool must be an object";
    return false;
  }
  const std::string *type = tool.get_string("type");
  if (!type || type->empty()) {
    err = where + ": a tool needs a type";
    return false;
  }
  const bool function = *type == "function", custom = *type == "custom", group = *type == "namespace" && ns.empty();
  if (!function && !custom && !group) {  // left out of the prompt, not refused: clients send these with every request
    if (left_out) left_out->push_back(*type);
    return true;
  }
  const std::string *name = tool.get_string("name");
  if (!name || name->empty()) {
    err = where + ": a " + *type + " tool needs a name";
    return false;
  }
  if (group) {
    const Value *members = tool.get_array("tools");
    if (!members) {
      err = where + ": a namespace tool needs a tools list";
      return false;
    }
    for (size_t i = 0; i < members->arr.size(); ++i)
      if (!add_one(members->arr[i], *name, where + ".tools[" + std::to_string(i) + "]", err, left_out)) return false;
    return true;
  }
  Entry entry{.prompt_name = prompt_tool_name(ns, *name),
              .ref = {.ns = ns == kDefaultNamespace ? std::string() : std::string(ns), .name = *name, .custom = custom},
              .chat_tool = Value::object()};
  Value fn = Value::object();
  if (custom) {
    fn = custom_function(tool, entry.prompt_name);
  } else {
    for (const auto &kv : tool.obj)
      if (kv.first != "type") fn.set(kv.first, kv.second);
    fn.set("name", Value::string(entry.prompt_name));
  }
  entry.chat_tool.set("type", Value::string("function"));
  entry.chat_tool.set("function", std::move(fn));
  put(std::move(entry));
  return true;
}

void ToolCatalog::put(Entry entry) {
  const auto same = std::ranges::find(entries_, entry.prompt_name, &Entry::prompt_name);
  if (same != entries_.end())
    *same = std::move(entry);
  else
    entries_.push_back(std::move(entry));
}

Value ToolCatalog::chat_tools() const {
  Value out = Value::array();
  for (const Entry &e : entries_) out.push(e.chat_tool);
  return out;
}

ToolNames ToolCatalog::names() const {
  ToolNames out;
  for (const Entry &e : entries_)
    if (e.ref.custom || !e.ref.ns.empty()) out.emplace(e.prompt_name, e.ref);
  return out;
}

}  // namespace xenithium::server::responses
