// Xenithium · the Responses API over the chat path: the input-item -> message rules, the output
// items, the streaming state machine.
#include "xenithium/server/responses.hpp"

#include "xenithium/util/random_hex.hpp"


namespace xenithium::server::responses {

namespace {

using json::Value;

// The item of one call, without its id and status. input: a custom tool's text, a function's arguments.
Value call_item(const ToolRef &tool, const std::string &call_id, const std::string &input) {
  Value it = Value::object();
  it.set(tool.custom ? "input" : "arguments", Value::string(input));
  it.set("call_id", Value::string(call_id));
  it.set("name", Value::string(tool.name));
  if (!tool.ns.empty()) it.set("namespace", Value::string(tool.ns));
  it.set("type", Value::string(tool.custom ? "custom_tool_call" : "function_call"));
  return it;
}

const char *call_id_prefix(const ToolRef &tool) { return tool.custom ? "ctc_" : "fc_"; }

bool fail(std::string &err, std::string &param, std::string m, std::string p) {
  err = std::move(m);
  param = std::move(p);
  return false;
}

bool truthy(const Value *v) { return v && v->is_bool() && v->b; }

// Responses content parts as the chat parts they mean; anything else is kept for the chat path to judge.
bool chat_content(const Value &content, const std::string &where, Value &out, std::string &err, std::string &param) {
  if (!content.is_array()) {
    out = content;
    return true;
  }
  out = Value::array();
  for (const Value &p : content.arr) {
    const std::string *type = p.is_object() ? p.get_string("type") : nullptr;
    if (type && (*type == "input_text" || *type == "output_text")) {
      Value t = Value::object();
      t.set("type", Value::string("text"));
      if (const Value *tx = p.get("text")) t.set("text", *tx);
      out.push(std::move(t));
    } else if (type && *type == "input_file") {
      return fail(err, param, where + ": input_file parts are not supported", "input");
    } else {
      out.push(p);
    }
  }
  return true;
}

// The conversation's last turn when it is an assistant's, else null.
Value *last_assistant(Value &messages) {
  if (messages.arr.empty()) return nullptr;
  Value &last = messages.arr.back();
  const std::string *role = last.get_string("role");
  return role && *role == "assistant" ? &last : nullptr;
}

// A past call: joins the assistant turn before it, else opens one.
void add_call(Value &messages, const std::string &call_id, const std::string &name, const std::string &arguments) {
  Value fn = Value::object();
  fn.set("name", Value::string(name));
  fn.set("arguments", Value::string(arguments));
  Value tc = Value::object();
  tc.set("id", Value::string(call_id));
  tc.set("type", Value::string("function"));
  tc.set("function", std::move(fn));
  if (!last_assistant(messages)) {
    Value m = Value::object();
    m.set("role", Value::string("assistant"));
    messages.push(std::move(m));
  }
  Value &turn = messages.arr.back();
  Value *calls = turn.get("tool_calls");
  if (!calls || !calls->is_array()) calls = &turn.set("tool_calls", Value::array());
  calls->push(std::move(tc));
}

// What one Codex agent wrote to another, as text. The part named encrypted_content holds the message itself when the
// provider is one that does not encrypt, as here. false: a part of neither kind.
bool agent_message_text(const Value &content, std::string &text) {
  for (const Value &part : content.arr) {
    const std::string *type = part.is_object() ? part.get_string("type") : nullptr;
    if (!type || (*type != "input_text" && *type != "encrypted_content")) return false;
    const std::string *piece = part.get_string(*type == "input_text" ? "text" : "encrypted_content");
    if (!piece) return false;
    text += *piece;
  }
  return true;
}

std::string_view namespace_of(const Value &item) {
  const std::string *ns = item.get_string("namespace");
  return ns ? std::string_view(*ns) : std::string_view();
}

// The text of an assistant item's content (the first part's text).
const std::string *first_text(const Value &content) {
  if (content.is_string()) return &content.str;
  if (content.is_array() && !content.arr.empty() && content.arr[0].is_object()) return content.arr[0].get_string("text");
  return nullptr;
}

}  // namespace

bool to_chat(const Value &r, Value &chat, std::string &err, std::string &param, std::vector<std::string> *left_out, ToolNames *names) {
  chat = Value::object();
  if (const Value *v = r.get("previous_response_id"); v && !v->is_null())
    return fail(err, param, "previous_response_id is not supported: this server stores no responses; send the whole conversation in input",
                "previous_response_id");
  if (truthy(r.get("background"))) return fail(err, param, "background responses are not supported: this server stores no responses", "background");
  if (const Value *v = r.get("prompt"); v && !v->is_null()) return fail(err, param, "prompt templates are not supported", "prompt");
  if (const Value *v = r.get("previous_input_messages"); v && !v->is_null())
    return fail(err, param, "previous_input_messages is not supported", "previous_input_messages");
  if (const Value *v = r.get("conversation"); v && !v->is_null()) return fail(err, param, "conversations are not supported: this server stores none", "conversation");

  Value messages = Value::array();
  if (const Value *ins = r.get("instructions"); ins && !ins->is_null()) {
    if (!ins->is_string()) return fail(err, param, "instructions must be a string", "instructions");
    if (!ins->str.empty()) {
      Value m = Value::object();
      m.set("role", Value::string("system"));
      m.set("content", *ins);
      messages.push(std::move(m));
    }
  }
  const Value *input = r.get("input");
  if (!input || input->is_null()) return fail(err, param, "input is required", "input");
  ToolCatalog catalog;
  if (const Value *tools = r.get("tools"); tools && !tools->is_null())
    if (!catalog.add(*tools, "tools", err, left_out)) return fail(err, param, err, "tools");
  if (input->is_string()) {
    Value m = Value::object();
    m.set("role", Value::string("user"));
    m.set("content", *input);
    messages.push(std::move(m));
  } else if (input->is_array()) {
    for (size_t i = 0; i < input->arr.size(); ++i) {
      const Value &item = input->arr[i];
      const std::string where = "input[" + std::to_string(i) + "]";
      if (!item.is_object()) return fail(err, param, where + ": an input item must be an object", "input");
      const std::string *type = item.get_string("type");
      const std::string *role = item.get_string("role");
      if (role && (!type || *type == "message")) {
        if (*role == "assistant") {
          const Value *c = item.get("content");
          const std::string *text = c ? first_text(*c) : nullptr;
          if (!text) return fail(err, param, where + ": an assistant message needs text content", "input");
          if (Value *pa = last_assistant(messages); pa && (!pa->get("content") || pa->get("content")->is_null())) {
            pa->set("content", Value::string(*text));
            continue;
          }
          Value m = Value::object();
          m.set("role", Value::string("assistant"));
          m.set("content", Value::string(*text));
          messages.push(std::move(m));
          continue;
        }
        Value m = Value::object();
        m.set("role", Value::string(*role));
        if (const Value *c = item.get("content")) {
          Value content;
          if (!chat_content(*c, where, content, err, param)) return false;
          m.set("content", std::move(content));
        }
        messages.push(std::move(m));
        continue;
      }
      if (!type) return fail(err, param, where + ": an input item needs a type or a role", "input");
      if (*type == "function_call") {
        const std::string *call_id = item.get_string("call_id"), *name = item.get_string("name"), *args = item.get_string("arguments");
        if (!call_id || !name || !args) return fail(err, param, where + ": a function_call needs call_id, name and arguments (strings)", "input");
        add_call(messages, *call_id, prompt_tool_name(namespace_of(item), *name), *args);
      } else if (*type == "custom_tool_call") {
        const std::string *call_id = item.get_string("call_id"), *name = item.get_string("name"), *text = item.get_string("input");
        if (!call_id || !name || !text) return fail(err, param, where + ": a custom_tool_call needs call_id, name and input (strings)", "input");
        add_call(messages, *call_id, prompt_tool_name(namespace_of(item), *name), custom_arguments(*text));
      } else if (*type == "function_call_output" || *type == "custom_tool_call_output") {
        const std::string *call_id = item.get_string("call_id");
        const Value *out = item.get("output");
        if (!call_id || !out) return fail(err, param, where + ": a " + *type + " needs call_id and output", "input");
        Value content;
        if (!chat_content(*out, where, content, err, param)) return false;
        Value m = Value::object();
        m.set("role", Value::string("tool"));
        m.set("content", std::move(content));
        m.set("tool_call_id", Value::string(*call_id));
        messages.push(std::move(m));
      } else if (*type == "agent_message") {  // from a sub-agent or to one: input to this turn
        const Value *content = item.get_array("content");
        std::string text;
        if (!content || !agent_message_text(*content, text))
          return fail(err, param, where + ": an agent_message needs input_text / encrypted_content parts", "input");
        Value m = Value::object();
        m.set("role", Value::string("user"));
        m.set("content", Value::string(text));
        messages.push(std::move(m));
      } else if (*type == "additional_tools") {  // tools declared inside the conversation
        const Value *tools = item.get("tools");
        if (!tools) return fail(err, param, where + ": an additional_tools item needs tools", "input");
        if (!catalog.add(*tools, where + ".tools", err, left_out)) return fail(err, param, err, "input");
      } else if (*type == "reasoning") {
        if (const Value *enc = item.get("encrypted_content"); enc && !enc->is_null())
          return fail(err, param, "Encrypted content is not supported.", "input");
        std::string text;
        const Value *content = item.get_array("content");
        const Value *summary = item.get_array("summary");
        if (content && !content->arr.empty() && content->arr[0].get_string("text")) text = *content->arr[0].get_string("text");
        else if (summary && !summary->arr.empty() && summary->arr[0].get_string("text")) text = *summary->arr[0].get_string("text");
        if (Value *pa = last_assistant(messages); pa && !pa->get("reasoning")) {
          pa->set("reasoning", Value::string(text));
          continue;
        }
        Value m = Value::object();
        m.set("role", Value::string("assistant"));
        m.set("reasoning", Value::string(text));
        messages.push(std::move(m));
      } else {
        return fail(err, param, "Unsupported input item type: " + *type, "input");
      }
    }
  } else {
    return fail(err, param, "input must be a string or a list of input items", "input");
  }
  chat.set("messages", std::move(messages));

  Value offered = catalog.chat_tools();
  const bool no_tool_left = offered.arr.empty() && catalog.declared();
  if (!offered.arr.empty()) chat.set("tools", std::move(offered));
  if (names) *names = catalog.names();
  if (const Value *tc = r.get("tool_choice"); tc && !tc->is_null()) {
    // the chat path takes a forced call without tools as a plain answer: the client would wait for a call in vain
    if (no_tool_left && (tc->is_object() || (tc->is_string() && tc->str == "required")))
      return fail(err, param, "tool_choice asks for a tool call, but none of the request's tools can be called here", "tool_choice");
    if (tc->is_string()) {
      chat.set("tool_choice", *tc);
    } else if (tc->is_object()) {
      const std::string *type = tc->get_string("type");
      const std::string *name = tc->get_string("name");
      if (!type || (*type != "function" && *type != "custom") || !name)
        return fail(err, param, "tool_choice: only \"auto\", \"none\", \"required\" or {\"type\": \"function\" or \"custom\", \"name\": ...}", "tool_choice");
      Value fn = Value::object();
      fn.set("name", Value::string(prompt_tool_name(namespace_of(*tc), *name)));
      Value o = Value::object();
      o.set("type", Value::string("function"));
      o.set("function", std::move(fn));
      chat.set("tool_choice", std::move(o));
    } else {
      return fail(err, param, "tool_choice must be a string or an object", "tool_choice");
    }
  }
  if (const Value *text = r.get("text"); text && !text->is_null()) {
    const Value *fmt = text->is_object() ? text->get("format") : nullptr;
    if (fmt && !fmt->is_null()) {
      const std::string *type = fmt->is_object() ? fmt->get_string("type") : nullptr;
      if (!type) return fail(err, param, "text.format needs a type", "text");
      if (*type == "json_object") {
        Value rf = Value::object();
        rf.set("type", Value::string("json_object"));
        chat.set("response_format", std::move(rf));
      } else if (*type == "json_schema") {
        const Value *schema = fmt->get("schema");
        if (schema && !schema->is_null()) {  // a json_schema format without a schema is unconstrained
          Value js = Value::object();
          js.set("name", Value::string(fmt->get_string("name") ? *fmt->get_string("name") : "response"));
          js.set("schema", *schema);
          if (const Value *st = fmt->get("strict")) js.set("strict", *st);
          Value rf = Value::object();
          rf.set("type", Value::string("json_schema"));
          rf.set("json_schema", std::move(js));
          chat.set("response_format", std::move(rf));
        }
      } else if (*type != "text") {
        return fail(err, param, "text.format type must be text, json_object or json_schema", "text");
      }
    }
  }
  if (const Value *rs = r.get("reasoning"); rs && rs->is_object())
    if (const Value *eff = rs->get("effort"); eff && !eff->is_null()) chat.set("reasoning_effort", *eff);
  if (const Value *v = r.get("max_output_tokens"); v && !v->is_null()) chat.set("max_tokens", *v);
  bool lp = false;
  if (const Value *inc = r.get("include"); inc && inc->is_array())
    for (const Value &x : inc->arr) lp |= x.is_string() && x.str == "message.output_text.logprobs";
  if (lp) {
    chat.set("logprobs", Value::boolean(true));
    const Value *tl = r.get("top_logprobs");
    chat.set("top_logprobs", tl && !tl->is_null() ? *tl : Value::integer(0));
  }
  for (const char *k : {"model", "stream", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                        "repetition_penalty", "seed", "stop", "ignore_eos", "logit_bias", "parallel_tool_calls",
                        "chat_template_kwargs", "skip_special_tokens", "include_stop_str_in_output", "min_tokens",
                        "thinking_token_budget", "cjk_mask", "xen_speculative", "vllm_xargs", "tool_grammar", "constraint_in_prompt"})
    if (const Value *v = r.get(k)) chat.set(k, *v);
  return true;
}

json::Value output_items(const std::string &reasoning, const std::string &content, const std::string &lp_items, bool with_lp,
                         const std::vector<Call> &calls, const ToolNames &names) {
  Value out = Value::array();
  if (!reasoning.empty()) {
    Value part = Value::object();
    part.set("text", Value::string(reasoning));
    part.set("type", Value::string("reasoning_text"));
    Value parts = Value::array();
    parts.push(std::move(part));
    Value it = Value::object();
    it.set("id", Value::string("rs_" + util::random_hex(32)));
    it.set("summary", Value::array());
    it.set("type", Value::string("reasoning"));
    it.set("content", std::move(parts));
    it.set("encrypted_content", Value());
    it.set("status", Value());
    out.push(std::move(it));
  }
  if (!content.empty()) {
    Value part = Value::object();
    part.set("annotations", Value::array());
    part.set("text", Value::string(content));
    part.set("type", Value::string("output_text"));
    if (with_lp) {
      Value lps;
      json::parse("[" + lp_items + "]", lps);
      part.set("logprobs", std::move(lps));
    } else {
      part.set("logprobs", Value());
    }
    Value parts = Value::array();
    parts.push(std::move(part));
    Value it = Value::object();
    it.set("id", Value::string("msg_" + util::random_hex(32)));
    it.set("content", std::move(parts));
    it.set("role", Value::string("assistant"));
    it.set("status", Value::string("completed"));
    it.set("type", Value::string("message"));
    out.push(std::move(it));
  }
  for (const Call &c : calls) {
    const ToolRef tool = resolve_tool(names, c.name);
    Value it = call_item(tool, c.call_id, tool.custom ? custom_input(c.arguments) : c.arguments);
    it.set("id", Value::string(call_id_prefix(tool) + util::random_hex(32)));
    it.set("status", Value::string("completed"));
    out.push(std::move(it));
  }
  return out;
}

json::Value usage(long long input, long long cached, long long output, long long reasoning) {
  Value in_d = Value::object();
  in_d.set("cached_tokens", Value::integer(cached));
  Value out_d = Value::object();
  out_d.set("reasoning_tokens", Value::integer(reasoning));
  Value u = Value::object();
  u.set("input_tokens", Value::integer(input));
  u.set("input_tokens_details", std::move(in_d));
  u.set("output_tokens", Value::integer(output));
  u.set("output_tokens_details", std::move(out_d));
  u.set("total_tokens", Value::integer(input + output));
  return u;
}

std::string response_json(const Meta &m, const char *status, const json::Value *output, const json::Value *usage_v,
                          const json::Value *timings) {
  const Value &r = m.request;
  auto echo = [&](const char *k) -> Value {
    const Value *v = r.get(k);
    return v ? *v : Value();
  };
  Value o = Value::object();
  o.set("id", Value::string(m.id));
  o.set("created_at", Value::integer(m.created));
  if (std::string(status) == "incomplete") {
    Value d = Value::object();
    d.set("reason", Value::string("max_output_tokens"));
    o.set("incomplete_details", std::move(d));
  } else {
    o.set("incomplete_details", Value());
  }
  o.set("instructions", echo("instructions"));
  o.set("metadata", echo("metadata"));
  o.set("model", Value::string(m.model));
  o.set("object", Value::string("response"));
  o.set("output", output ? *output : Value::array());
  const Value *ptc = r.get("parallel_tool_calls");
  o.set("parallel_tool_calls", Value::boolean(!(ptc && ptc->is_bool()) || ptc->b));
  o.set("temperature", Value::real(m.temperature));
  const Value *tc = r.get("tool_choice");
  o.set("tool_choice", tc && !tc->is_null() ? *tc : Value::string("auto"));
  const Value *tools = r.get("tools");
  o.set("tools", tools && tools->is_array() ? *tools : Value::array());
  o.set("top_p", Value::real(m.top_p));
  o.set("background", Value::boolean(false));
  o.set("max_output_tokens", Value::integer(m.max_output_tokens));
  o.set("max_tool_calls", echo("max_tool_calls"));
  o.set("previous_response_id", Value());
  o.set("prompt", Value());
  o.set("reasoning", echo("reasoning"));
  o.set("service_tier", r.get_string("service_tier") ? *r.get("service_tier") : Value::string("auto"));
  o.set("status", Value::string(status));
  o.set("text", echo("text"));
  o.set("top_logprobs", Value::integer(m.top_logprobs));
  o.set("truncation", Value::string("disabled"));
  o.set("usage", usage_v ? *usage_v : Value());
  if (timings) o.set("timings", *timings);
  o.set("user", echo("user"));
  return json::dump(o);
}

// ---- streaming

void Stream::emit(const char *type, json::Value ev, std::string &sse) {
  ev.set("sequence_number", Value::integer(seq_++));
  ev.set("type", Value::string(type));
  sse += "event: ";
  sse += type;
  sse += "\ndata: ";
  json::write(ev, sse);
  sse += "\n\n";
}

void Stream::created(const Meta &m, std::string &sse) {
  for (const char *type : {"response.created", "response.in_progress"}) {
    Value ev = Value::object();
    Value resp;
    json::parse(response_json(m, "in_progress", nullptr, nullptr), resp);
    ev.set("response", std::move(resp));
    emit(type, std::move(ev), sse);
  }
}

void Stream::open(State s, std::string &sse) {
  st_ = s;
  item_id_ = util::random_hex(32);
  text_.clear();
  Value ev = Value::object();
  ev.set("output_index", Value::integer(output_index_));
  Value item = Value::object();
  item.set("id", Value::string(item_id_));
  if (s == State::content) {
    item.set("content", Value::array());
    item.set("role", Value::string("assistant"));
    item.set("status", Value::string("in_progress"));
    item.set("type", Value::string("message"));
    ev.set("item", std::move(item));
    emit("response.output_item.added", std::move(ev), sse);
    Value pe = Value::object();
    pe.set("content_index", Value::integer(0));
    pe.set("item_id", Value::string(item_id_));
    pe.set("output_index", Value::integer(output_index_));
    Value part = Value::object();
    part.set("annotations", Value::array());
    part.set("text", Value::string(""));
    part.set("type", Value::string("output_text"));
    part.set("logprobs", Value::array());
    pe.set("part", std::move(part));
    emit("response.content_part.added", std::move(pe), sse);
  } else if (s == State::reasoning) {
    item.set("summary", Value::array());
    item.set("type", Value::string("reasoning"));
    item.set("status", Value::string("in_progress"));
    ev.set("item", std::move(item));
    emit("response.output_item.added", std::move(ev), sse);
    Value pe = Value::object();
    pe.set("content_index", Value::integer(0));
    pe.set("item_id", Value::string(item_id_));
    pe.set("output_index", Value::integer(output_index_));
    Value part = Value::object();
    part.set("text", Value::string(""));
    part.set("type", Value::string("reasoning_text"));
    pe.set("part", std::move(part));
    emit("response.reasoning_part.added", std::move(pe), sse);
  } else if (s == State::tool) {
    item = call_item(tool_, call_id_, "");
    item.set("id", Value::string(item_id_));
    item.set("status", Value::string("in_progress"));
    ev.set("item", std::move(item));
    emit("response.output_item.added", std::move(ev), sse);
  }
}

void Stream::close(std::string &sse) {
  if (st_ == State::none) return;
  if (st_ == State::content) {
    Value part = Value::object();
    part.set("annotations", Value::array());
    part.set("text", Value::string(text_));
    part.set("type", Value::string("output_text"));
    part.set("logprobs", Value());
    Value d = Value::object();
    d.set("content_index", Value::integer(0));
    d.set("item_id", Value::string(item_id_));
    d.set("logprobs", Value::array());
    d.set("output_index", Value::integer(output_index_));
    d.set("text", Value::string(text_));
    emit("response.output_text.done", std::move(d), sse);
    Value pd = Value::object();
    pd.set("content_index", Value::integer(0));
    pd.set("item_id", Value::string(item_id_));
    pd.set("output_index", Value::integer(output_index_));
    pd.set("part", part);
    emit("response.content_part.done", std::move(pd), sse);
    Value item = Value::object();
    item.set("id", Value::string(item_id_));
    Value parts = Value::array();
    if (!text_.empty()) parts.push(std::move(part));
    item.set("content", std::move(parts));
    item.set("role", Value::string("assistant"));
    item.set("status", Value::string("completed"));
    item.set("type", Value::string("message"));
    Value od = Value::object();
    od.set("item", std::move(item));
    od.set("output_index", Value::integer(output_index_));
    emit("response.output_item.done", std::move(od), sse);
  } else if (st_ == State::reasoning) {
    Value part = Value::object();
    part.set("text", Value::string(text_));
    part.set("type", Value::string("reasoning_text"));
    Value d = Value::object();
    d.set("content_index", Value::integer(0));
    d.set("item_id", Value::string(item_id_));
    d.set("output_index", Value::integer(output_index_));
    d.set("text", Value::string(text_));
    emit("response.reasoning_text.done", std::move(d), sse);
    Value pd = Value::object();
    pd.set("content_index", Value::integer(0));
    pd.set("item_id", Value::string(item_id_));
    pd.set("output_index", Value::integer(output_index_));
    pd.set("part", part);
    emit("response.reasoning_part.done", std::move(pd), sse);
    Value item = Value::object();
    item.set("id", Value::string(item_id_));
    item.set("summary", Value::array());
    item.set("type", Value::string("reasoning"));
    Value parts = Value::array();
    parts.push(std::move(part));
    item.set("content", std::move(parts));
    item.set("status", Value::string("completed"));
    Value od = Value::object();
    od.set("item", std::move(item));
    od.set("output_index", Value::integer(output_index_));
    emit("response.output_item.done", std::move(od), sse);
  } else {
    const std::string input = tool_.custom ? custom_input(text_) : text_;
    if (tool_.custom) {
      Value d = Value::object();
      d.set("call_id", Value::string(call_id_));
      d.set("delta", Value::string(input));
      d.set("item_id", Value::string(item_id_));
      d.set("output_index", Value::integer(output_index_));
      emit("response.custom_tool_call_input.delta", std::move(d), sse);
      Value done = Value::object();
      done.set("input", Value::string(input));
      done.set("item_id", Value::string(item_id_));
      done.set("output_index", Value::integer(output_index_));
      emit("response.custom_tool_call_input.done", std::move(done), sse);
    } else if (tool_delta_) {
      Value d = Value::object();
      d.set("arguments", Value::string(input));
      d.set("item_id", Value::string(item_id_));
      d.set("name", Value::string(tool_.name));
      d.set("output_index", Value::integer(output_index_));
      emit("response.function_call_arguments.done", std::move(d), sse);
    }
    Value item = call_item(tool_, call_id_, input);
    item.set("id", Value::string(item_id_));
    item.set("status", Value::string("completed"));
    calls_.emplace_back(call_id_, item_id_);
    Value od = Value::object();
    od.set("item", std::move(item));
    od.set("output_index", Value::integer(output_index_));
    emit("response.output_item.done", std::move(od), sse);
  }
  ++output_index_;
  st_ = State::none;
}

void Stream::reasoning(std::string_view text, std::string &sse) {
  if (st_ != State::reasoning) {
    close(sse);
    open(State::reasoning, sse);
  }
  text_ += text;
  Value d = Value::object();
  d.set("content_index", Value::integer(0));
  d.set("delta", Value::string(text));
  d.set("item_id", Value::string(item_id_));
  d.set("output_index", Value::integer(output_index_));
  emit("response.reasoning_text.delta", std::move(d), sse);
}

void Stream::content(std::string_view text, std::string_view lp_items, std::string &sse) {
  if (text.empty()) return;  // no message is opened for an empty content delta
  if (st_ != State::content) {
    close(sse);
    open(State::content, sse);
  }
  text_ += text;
  Value d = Value::object();
  d.set("content_index", Value::integer(0));
  d.set("delta", Value::string(text));
  d.set("item_id", Value::string(item_id_));
  Value lps = Value::array();
  if (!lp_items.empty()) json::parse("[" + std::string(lp_items) + "]", lps);
  d.set("logprobs", std::move(lps));
  d.set("output_index", Value::integer(output_index_));
  emit("response.output_text.delta", std::move(d), sse);
}

void Stream::tool_start(ToolRef tool, int index, std::string &sse) {
  close(sse);
  call_id_ = "call_" + util::random_hex(32);
  tool_ = std::move(tool);
  tool_index_ = index;
  tool_delta_ = false;
  open(State::tool, sse);
}

void Stream::tool_args(std::string_view args, std::string &sse) {
  if (st_ != State::tool || args.empty()) return;
  text_ += args;
  if (tool_.custom) return;
  tool_delta_ = true;
  Value d = Value::object();
  d.set("delta", Value::string(args));
  d.set("item_id", Value::string(item_id_));
  d.set("output_index", Value::integer(output_index_));
  emit("response.function_call_arguments.delta", std::move(d), sse);
}

void Stream::completed(const Meta &m, const char *status, const json::Value &output_v, const json::Value &usage_v,
                       const json::Value *timings, std::string &sse) {
  close(sse);
  Value output = output_v;  // its calls carry the ids the stream gave them: a client answers with either
  size_t n = 0;
  for (Value &it : output.arr)
    if (const std::string *t = it.get_string("type"); t && (*t == "function_call" || *t == "custom_tool_call") && n < calls_.size()) {
      it.set("call_id", Value::string(calls_[n].first));
      it.set("id", Value::string(calls_[n].second));
      ++n;
    }
  Value ev = Value::object();
  Value resp;
  json::parse(response_json(m, status, &output, &usage_v, timings), resp);
  ev.set("response", std::move(resp));
  if (timings) ev.set("timings", *timings);
  emit("response.completed", std::move(ev), sse);  // also when the status is incomplete
}

void Stream::error(int code, std::string_view message, std::string &sse) {
  Value ev = Value::object();
  ev.set("code", Value::string(std::to_string(code)));
  ev.set("message", Value::string(message));
  ev.set("param", Value());
  emit("error", std::move(ev), sse);
}

}  // namespace xenithium:server:responses
