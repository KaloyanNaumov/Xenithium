// Xenithium · the tools of a Responses request as the chat path's function tools, and the way back. A tool may sit in a
// namespace, and a "custom" tool takes raw text where a function takes JSON arguments; the chat format has neither, so
// each becomes a function under one prompt name, and ToolNames says what a called name stands for.
#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::server::responses {

struct ToolRef {
  std::string ns;  // empty: the default namespace
  std::string name;
  bool custom = false;  // takes raw text: a call of it is answered as a custom_tool_call
};

// Prompt name -> tool, for the tools whose prompt name is not the whole story (namespaced or custom).
using ToolNames = std::unordered_map<std::string, ToolRef>;

// The tool a called name stands for: a plain function of that name when `names` does not list it.
[[nodiscard]] ToolRef resolve_tool(const ToolNames &names, std::string_view prompt_name);

// The name a tool has in the prompt: "ns.name", or the bare name in the default namespace (none, or "functions").
[[nodiscard]] std::string prompt_tool_name(std::string_view ns, std::string_view name);

// A custom tool's call as the chat path carries it: the arguments {"input": text}. custom_input gives the arguments
// back as they are when they are not of that form (the model wrote something else).
[[nodiscard]] std::string custom_arguments(std::string_view input);
[[nodiscard]] std::string custom_input(const std::string &arguments);

// The tools of one request, gathered from its `tools` list and its additional_tools input items.
class ToolCatalog {
 public:
  // Adds one tool list; a later declaration of a prompt name replaces the earlier one in place. Tools this server
  // cannot offer (hosted ones such as web_search) are left out, their types appended to left_out when given.
  // false + err: a malformed tool; `where` names the list in it.
  [[nodiscard]] bool add(const json::Value &tools, const std::string &where, std::string &err, std::vector<std::string> *left_out);
  [[nodiscard]] bool declared() const { return declared_; }  // the request sent a tool of any type
  [[nodiscard]] json::Value chat_tools() const;              // the chat request's `tools`, empty when none is offered
  [[nodiscard]] ToolNames names() const;

 private:
  struct Entry {
    std::string prompt_name;
    ToolRef ref;
    json::Value chat_tool;
  };
  [[nodiscard]] bool add_one(const json::Value &tool, std::string_view ns, const std::string &where, std::string &err,
                             std::vector<std::string> *left_out);
  void put(Entry entry);

  std::vector<Entry> entries_;
  bool declared_ = false;
};

}  // namespace xenithium::server::responses
