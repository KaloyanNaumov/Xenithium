// Xenithium · the Anthropic Messages API (POST /v1/messages, POST /v1/messages/count_tokens) on top of the chat path.
// Stateless, like /v1/responses: a request is translated into the chat request it means (system -> a system message,
// text / image / tool_use / tool_result / thinking blocks and system entries -> messages, tools -> chat tools,
// tool_choice, thinking, stop_sequences, output_config.format -> guided_json), served by the chat machinery (template, images, parsers), and its output written back as content
// blocks: thinking, text, tool_use. Streaming emits the API's typed events (message_start ... message_stop). Errors
// use the API's envelope ({"type":"error","error":{"type":...,"message":...}}), see error_type.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::server::messages {

// The Messages request -> the chat completions request it means. false + err / param (a 400). system_turns: the chat
// format takes a system turn after other turns (ChatFormat::system_turns_anywhere).
bool to_chat(const json::Value &req, json::Value &chat, std::string &err, std::string &param, bool system_turns = false);

// The reasoning level output_config.effort asks for, in qwen4's levels: low; medium and high -> high; xhigh and max ->
// xhigh. nullptr without one.
const char *effort_level(const json::Value &req);

// The API's error type for an HTTP status (400 invalid_request_error, 404 not_found_error, 429 rate_limit_error...).
const char *error_type(int status);
// {"type":"error","error":{"type":error_type(status),"message":message}}
std::string error_body(int status, std::string_view message);

struct Call {
  std::string name, arguments;
};

// The content blocks of a finished message: thinking (when not empty), text (when there is content), one tool_use per call.
json::Value content_blocks(const std::string &reasoning, const std::string &content, const std::vector<Call> &calls);

// The chat finish reason as the API's stop_reason: max_tokens for "length", stop_sequence when a stop sequence ended
// it, tool_use when the model called a tool, end_turn otherwise.
const char *stop_reason(const char *finish, bool has_calls, bool stop_sequence);

// cached: the input tokens the prefix cache served (cache_read_input_tokens)
json::Value usage(long long input, long long cached, long long output);

// A message object. stop / stop_sequence / usage: null when absent (a stream's message_start; no stop sequence).
std::string message_json(std::string_view id, std::string_view model, const json::Value *content, const char *stop, const json::Value *usage,
                         const std::string *stop_sequence = nullptr);

// The streaming output: a state machine (one content block open at a time; a change of kind or of tool call closes
// the open block). Each call appends SSE events ("event: <type>\ndata: {...}\n\n") to sse.
class Stream {
 public:
  void start(std::string_view id, std::string_view model, long long input, long long cached, std::string &sse);  // message_start
  void reasoning(std::string_view text, std::string &sse);
  void content(std::string_view text, std::string &sse);
  void tool_start(std::string_view name, std::string &sse);
  void tool_args(std::string_view args, std::string &sse);
  void close(std::string &sse);  // closes the open block, if any
  // message_delta (stop_reason and the final usage) + message_stop
  void finish(const char *stop, const std::string *stop_sequence, const json::Value &usage, std::string &sse);
  void error(int status, std::string_view message, std::string &sse);

 private:
  enum class State { none, text, thinking, tool } st_ = State::none;
  int index_ = 0;
  void emit(const char *type, json::Value ev, std::string &sse);
  void open(State s, std::string_view name, std::string &sse);
  void delta(const char *kind, const char *field, std::string_view text, std::string &sse);
};

}  // namespace xenithium::server::messages
