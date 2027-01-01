// Xenithium · the Anthropic Messages API over the chat path: the block -> message rules, the output blocks, the
// streaming state machine.
#include "xenithium/server/messages.hpp"

#include "xenithium/util/random_hex.hpp"


namespace xenithium::server::messages {

namespace {

using json::Value;

bool fail(std::string &err, std::string &param, std::string m, std::string p) {
  err = std::move(m);
  param = std::move(p);
  return false;
}

bool truthy(const Value *v) { return v && v->is_bool() && v->b; }

Value text_message(const char *role, std::string_view text) {
  Value m = Value::object();
  m.set("role", Value::string(role));
  m.set("content", Value::string(text));
  return m;
}

void join(std::string &into, std::string_view text) {
  if (!into.empty()) into += "\n\n";
  into += text;
}

// An image block as the chat image part it means.
bool image_part(const Value &block, Value &part, std::string &err) {
  const Value *src = block.get_object("source");
  const std::string *type = src ? src->get_string("type") : nullptr;
  std::string url;
  if (type && *type == "base64") {
    const std::string *mt = src->get_string("media_type"), *data = src->get_string("data");
    if (!mt || !data) {
      err = "a base64 image source needs media_type and data";
      return false;
    }
    url = "data:" + *mt + ";base64," + *data;
  } else if (type && *type == "url") {
    const std::string *u = src->get_string("url");
    if (!u) {
      err = "a url image source needs a url";
      return false;
    }
    url = *u;
  } else {
    err = "an image source must be base64 or url";
    return false;
  }
  Value iu = Value::object();
  iu.set("url", Value::string(url));
  part = Value::object();
  part.set("type", Value::string("image_url"));
  part.set("image_url", std::move(iu));
  return true;
}

// A tool_result's content: a string, or text blocks (joined into out) and image blocks (as chat image parts, appended
// to images).
bool tool_result_content(const Value &content, std::string &out, Value &images, std::string &err) {
  if (content.is_null()) return true;
  if (content.is_string()) {
    out = content.str;
    return true;
  }
  if (!content.is_array()) {
    err = "a tool_result content must be a string or a list of blocks";
    return false;
  }
  for (const Value &b : content.arr) {
    const std::string *t = b.is_object() ? b.get_string("type") : nullptr;
    const std::string *text = b.is_object() ? b.get_string("text") : nullptr;
    if (t && *t == "image") {
      Value part;
      if (!image_part(b, part, err)) return false;
      images.push(std::move(part));
      continue;
    }
    if (!t || *t != "text" || !text) {
      err = "a tool_result supports text and image blocks only";
      return false;
    }
    join(out, *text);
  }
  return true;
}

// The text of a system prompt or a system entry: a string, or text blocks joined.
bool system_text(const Value &v, std::string &out) {
  if (v.is_string()) {
    out = v.str;
    return true;
  }
  if (!v.is_array()) return false;
  for (const Value &b : v.arr) {
    const std::string *t = b.is_object() ? b.get_string("text") : nullptr;
    if (!t) return false;
    join(out, *t);
  }
  return true;
}

// One message of the request -> the chat messages it means, appended to out. A system entry (Claude Code sends its
// reminders as such) is a system turn when the template takes one there (system_turns), else a user turn that marks
// it the way Claude Code does when an API refuses the entry; one without text only carries per-turn settings.
bool convert_message(const Value &m, const std::string &where, bool system_turns, Value &out, std::string &err) {
  const std::string *role = m.is_object() ? m.get_string("role") : nullptr;
  if (!role || (*role != "user" && *role != "assistant" && *role != "system")) {
    err = where + ": role must be \"user\", \"assistant\" or \"system\"";
    return false;
  }
  const Value *content = m.get("content");
  if (!content || content->is_null()) {
    err = where + ": content is required";
    return false;
  }
  if (*role == "system") {
    std::string text;
    if (!system_text(*content, text)) {
      err = where + ": a system entry's content must be a string or text blocks";
      return false;
    }
    if (!text.empty()) out.push(system_turns ? text_message("system", text) : text_message("user", "<system-reminder>\n" + text + "\n</system-reminder>"));
    return true;
  }
  if (content->is_string()) {
    out.push(text_message(role->c_str(), content->str));
    return true;
  }
  if (!content->is_array()) {
    err = where + ": content must be a string or a list of blocks";
    return false;
  }
  const bool user = *role == "user";
  std::string text, reasoning;
  Value parts = Value::array();  // a user message's text and image parts
  bool has_image = false;
  Value calls = Value::array();  // an assistant message's tool calls
  // The images of the tool_results so far: they follow the tool turns in a user turn, as templates render no image in a
  // tool turn and keep a run of tool turns together.
  Value tool_images = Value::array();
  auto flush = [&] {  // the pending user parts, after the tool results' images, as one message
    if (parts.arr.empty() && tool_images.arr.empty()) return;
    Value msg = Value::object();
    msg.set("role", Value::string("user"));
    if (!tool_images.arr.empty()) {
      for (Value &p : parts.arr) tool_images.push(std::move(p));
      parts = std::move(tool_images);
      tool_images = Value::array();
      has_image = true;
    }
    if (has_image) {
      msg.set("content", std::move(parts));
    } else {
      std::string s;
      for (const Value &p : parts.arr) join(s, *p.get_string("text"));
      msg.set("content", Value::string(s));
    }
    out.push(std::move(msg));
    parts = Value::array();
    has_image = false;
  };
  for (size_t i = 0; i < content->arr.size(); ++i) {
    const Value &b = content->arr[i];
    const std::string at = where + ".content[" + std::to_string(i) + "]";
    const std::string *type = b.is_object() ? b.get_string("type") : nullptr;
    if (!type) {
      err = at + ": a block needs a type";
      return false;
    }
    if (*type == "text") {
      const std::string *t = b.get_string("text");
      if (!t) {
        err = at + ": a text block needs text";
        return false;
      }
      if (user) {
        Value p = Value::object();
        p.set("type", Value::string("text"));
        p.set("text", Value::string(*t));
        parts.push(std::move(p));
      } else {
        join(text, *t);
      }
    } else if (user && *type == "image") {
      Value p;
      if (!image_part(b, p, err)) {
        err = at + ": " + err;
        return false;
      }
      parts.push(std::move(p));
      has_image = true;
    } else if (user && *type == "tool_result") {
      const std::string *id = b.get_string("tool_use_id");
      if (!id) {
        err = at + ": a tool_result needs tool_use_id";
        return false;
      }
      std::string body;
      Value images = Value::array();
      if (const Value *c = b.get("content"); c && !tool_result_content(*c, body, images, err)) {
        err = at + ": " + err;
        return false;
      }
      if (truthy(b.get("is_error"))) body = "The tool call failed:\n" + body;  // chat turns have no flag for it
      if (!images.arr.empty()) {
        if (!body.empty()) body += "\n";
        body += images.arr.size() == 1 ? "[the tool result's image follows in the next message]"
                                       : "[the tool result's " + std::to_string(images.arr.size()) + " images follow in the next message]";
        for (Value &p : images.arr) tool_images.push(std::move(p));
      }
      if (!parts.arr.empty()) flush();  // text before the result: its own turn; the run of tool turns stays together
      Value msg = Value::object();
      msg.set("role", Value::string("tool"));
      msg.set("content", Value::string(body));
      msg.set("tool_call_id", Value::string(*id));
      out.push(std::move(msg));
    } else if (!user && *type == "tool_use") {
      const std::string *id = b.get_string("id"), *name = b.get_string("name");
      if (!id || !name) {
        err = at + ": a tool_use needs id and name";
        return false;
      }
      const Value *input = b.get("input");
      Value fn = Value::object();
      fn.set("name", Value::string(*name));
      fn.set("arguments", Value::string(json::dump(input ? *input : Value::object())));
      Value tc = Value::object();
      tc.set("id", Value::string(*id));
      tc.set("type", Value::string("function"));
      tc.set("function", std::move(fn));
      calls.push(std::move(tc));
    } else if (!user && *type == "thinking") {
      if (const std::string *t = b.get_string("thinking")) join(reasoning, *t);
    } else {
      err = at + ": unsupported block type '" + *type + "'";
      return false;
    }
  }
  if (user) {
    flush();
    return true;
  }
  Value msg = Value::object();
  msg.set("role", Value::string("assistant"));
  if (!text.empty() || calls.arr.empty()) msg.set("content", Value::string(text));
  if (!reasoning.empty()) msg.set("reasoning", Value::string(reasoning));
  if (!calls.arr.empty()) msg.set("tool_calls", std::move(calls));
  out.push(std::move(msg));
  return true;
}

}  // namespace

bool to_chat(const Value &r, Value &chat, std::string &err, std::string &param, bool system_turns) {
  chat = Value::object();
  Value messages = Value::array();
  if (const Value *sys = r.get("system"); sys && !sys->is_null()) {
    std::string text;
    if (!system_text(*sys, text)) return fail(err, param, "system must be a string or a list of text blocks", "system");
    if (!text.empty()) messages.push(text_message("system", text));
  }
  const Value *msgs = r.get("messages");
  if (!msgs || !msgs->is_array()) return fail(err, param, "messages is required and must be a list", "messages");
  for (size_t i = 0; i < msgs->arr.size(); ++i) {
    std::string e;
    if (!convert_message(msgs->arr[i], "messages[" + std::to_string(i) + "]", system_turns, messages, e)) return fail(err, param, e, "messages");
  }
  chat.set("messages", std::move(messages));

  if (const Value *tools = r.get("tools"); tools && !tools->is_null()) {
    if (!tools->is_array()) return fail(err, param, "tools must be a list", "tools");
    Value out = Value::array();
    for (const Value &t : tools->arr) {
      if (const std::string *type = t.is_object() ? t.get_string("type") : nullptr; type && *type != "custom")
        return fail(err, param, "only custom (function) tools are supported (tool type '" + *type + "')", "tools");
      const std::string *name = t.is_object() ? t.get_string("name") : nullptr;
      if (!name) return fail(err, param, "a tool needs a name", "tools");
      if (truthy(t.get("defer_loading")))  // a client with a fallback (Claude Code) then sends every tool up front
        return fail(err, param, "tool search is not supported: tool '" + *name + "' has defer_loading", "tools");
      Value fn = Value::object();
      fn.set("name", Value::string(*name));
      if (const Value *d = t.get("description"); d && d->is_string()) fn.set("description", *d);
      const Value *schema = t.get("input_schema");
      fn.set("parameters", schema && schema->is_object() ? *schema : Value::object());
      Value ct = Value::object();
      ct.set("type", Value::string("function"));
      ct.set("function", std::move(fn));
      out.push(std::move(ct));
    }
    if (!out.arr.empty()) chat.set("tools", std::move(out));
  }
  if (const Value *tc = r.get("tool_choice"); tc && !tc->is_null()) {
    const std::string *type = tc->is_object() ? tc->get_string("type") : nullptr;
    if (!type) return fail(err, param, "tool_choice must be an object with a type", "tool_choice");
    if (*type == "auto" || *type == "none") {
      chat.set("tool_choice", Value::string(*type));
    } else if (*type == "any") {
      chat.set("tool_choice", Value::string("required"));
    } else if (*type == "tool") {
      const std::string *name = tc->get_string("name");
      if (!name) return fail(err, param, "tool_choice of type tool needs a name", "tool_choice");
      Value fn = Value::object();
      fn.set("name", Value::string(*name));
      Value o = Value::object();
      o.set("type", Value::string("function"));
      o.set("function", std::move(fn));
      chat.set("tool_choice", std::move(o));
    } else {
      return fail(err, param, "tool_choice type must be auto, any, tool or none", "tool_choice");
    }
    if (truthy(tc->get("disable_parallel_tool_use"))) chat.set("parallel_tool_calls", Value::boolean(false));
  }
  if (const Value *th = r.get_object("thinking")) {
    const std::string *type = th->get_string("type");
    if (type && (*type == "enabled" || *type == "disabled")) {
      Value kw = Value::object();
      kw.set("enable_thinking", Value::boolean(*type == "enabled"));
      chat.set("chat_template_kwargs", std::move(kw));
    }
    // the API's cap on the reasoning: this server's reasoning-token budget (a request's own field below wins)
    if (const Value *b = th->get("budget_tokens"); type && *type == "enabled" && b && b->is_number()) chat.set("thinking_token_budget", *b);
  }
  if (const Value *oc = r.get_object("output_config"))  // effort: read by the server (messages::effort_level)
    if (const Value *f = oc->get("format"); f && !f->is_null()) {
      const std::string *type = f->is_object() ? f->get_string("type") : nullptr;
      const Value *schema = f->is_object() ? f->get_object("schema") : nullptr;
      if (!type || *type != "json_schema" || !schema)
        return fail(err, param, "output_config.format must be {\"type\": \"json_schema\", \"schema\": {...}}", "output_config");
      chat.set("guided_json", *schema);  // the structured-output grammar, after the reasoning when thinking is on
    }
  if (const Value *ss = r.get("stop_sequences"); ss && !ss->is_null()) chat.set("stop", *ss);
  // A client names a Claude model (Claude Code's background calls do) whatever the server serves: those run on the
  // served model. Any other name has to be the served one (the chat path answers 404 otherwise).
  if (const std::string *m = r.get_string("model"); m && m->rfind("claude-", 0) != 0) chat.set("model", Value::string(*m));
  for (const char *k : {"max_tokens", "stream", "temperature", "top_p", "top_k", "tool_grammar", "constraint_in_prompt", "thinking_token_budget", "cjk_mask", "xen_speculative",
                        "vllm_xargs"})
    if (const Value *v = r.get(k); v && !v->is_null()) chat.set(k, *v);
  return true;
}

const char *effort_level(const json::Value &req) {
  const Value *oc = req.get_object("output_config");
  const std::string *e = oc ? oc->get_string("effort") : nullptr;
  if (!e) return nullptr;
  if (*e == "low") return "low";
  if (*e == "medium" || *e == "high") return "high";
  if (*e == "xhigh" || *e == "max") return "xhigh";
  return nullptr;
}

const char *error_type(int status) {
  switch (status) {
    case 400: return "invalid_request_error";
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 413: return "request_too_large";
    case 429: return "rate_limit_error";
    case 503:
    case 529: return "overloaded_error";
    default: return "api_error";
  }
}

std::string error_body(int status, std::string_view message) {
  Value e = Value::object();
  e.set("type", Value::string(error_type(status)));
  e.set("message", Value::string(message));
  Value o = Value::object();
  o.set("type", Value::string("error"));
  o.set("error", std::move(e));
  return json::dump(o);
}

json::Value content_blocks(const std::string &reasoning, const std::string &content, const std::vector<Call> &calls) {
  Value out = Value::array();
  if (!reasoning.empty()) {
    Value b = Value::object();
    b.set("type", Value::string("thinking"));
    b.set("thinking", Value::string(reasoning));
    b.set("signature", Value::string(""));
    out.push(std::move(b));
  }
  if (!content.empty()) {
    Value b = Value::object();
    b.set("type", Value::string("text"));
    b.set("text", Value::string(content));
    out.push(std::move(b));
  }
  for (const Call &c : calls) {
    Value input;
    if (!json::parse(c.arguments, input) || !input.is_object()) input = Value::object();
    Value b = Value::object();
    b.set("type", Value::string("tool_use"));
    b.set("id", Value::string("toolu_" + util::random_hex(24)));
    b.set("name", Value::string(c.name));
    b.set("input", std::move(input));
    out.push(std::move(b));
  }
  return out;
}

const char *stop_reason(const char *finish, bool has_calls, bool stop_sequence) {
  if (std::string_view(finish) == "length") return "max_tokens";  // before the calls: the last one may be cut short
  if (stop_sequence) return "stop_sequence";
  return has_calls ? "tool_use" : "end_turn";
}

json::Value usage(long long input, long long cached, long long output) {
  Value u = Value::object();
  u.set("input_tokens", Value::integer(input > cached ? input - cached : 0));  // the API's input_tokens leaves out the cache's share
  u.set("output_tokens", Value::integer(output));
  u.set("cache_creation_input_tokens", Value::integer(0));
  u.set("cache_read_input_tokens", Value::integer(cached));
  return u;
}

std::string message_json(std::string_view id, std::string_view model, const json::Value *content, const char *stop, const json::Value *usage_v,
                         const std::string *stop_sequence) {
  Value o = Value::object();
  o.set("id", Value::string(id));
  o.set("type", Value::string("message"));
  o.set("role", Value::string("assistant"));
  o.set("model", Value::string(model));
  o.set("content", content ? *content : Value::array());
  o.set("stop_reason", stop ? Value::string(stop) : Value());
  o.set("stop_sequence", stop_sequence ? Value::string(*stop_sequence) : Value());
  o.set("usage", usage_v ? *usage_v : Value());
  return json::dump(o);
}

// ---- streaming

void Stream::emit(const char *type, json::Value ev, std::string &sse) {
  ev.set("type", Value::string(type));
  sse += "event: ";
  sse += type;
  sse += "\ndata: ";
  json::write(ev, sse);
  sse += "\n\n";
}

void Stream::start(std::string_view id, std::string_view model, long long input, long long cached, std::string &sse) {
  Value ev = Value::object();
  Value msg;
  const Value u = usage(input, cached, 0);
  json::parse(message_json(id, model, nullptr, nullptr, &u), msg);
  ev.set("message", std::move(msg));
  emit("message_start", std::move(ev), sse);
}

void Stream::open(State s, std::string_view name, std::string &sse) {
  st_ = s;
  Value block = Value::object();
  if (s == State::text) {
    block.set("type", Value::string("text"));
    block.set("text", Value::string(""));
  } else if (s == State::thinking) {
    block.set("type", Value::string("thinking"));
    block.set("thinking", Value::string(""));
    block.set("signature", Value::string(""));
  } else {
    block.set("type", Value::string("tool_use"));
    block.set("id", Value::string("toolu_" + util::random_hex(24)));
    block.set("name", Value::string(name));
    block.set("input", Value::object());
  }
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  ev.set("content_block", std::move(block));
  emit("content_block_start", std::move(ev), sse);
}

void Stream::delta(const char *kind, const char *field, std::string_view text, std::string &sse) {
  Value d = Value::object();
  d.set("type", Value::string(kind));
  d.set(field, Value::string(text));
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  ev.set("delta", std::move(d));
  emit("content_block_delta", std::move(ev), sse);
}

void Stream::close(std::string &sse) {
  if (st_ == State::none) return;
  if (st_ == State::thinking) delta("signature_delta", "signature", "", sse);
  Value ev = Value::object();
  ev.set("index", Value::integer(index_));
  emit("content_block_stop", std::move(ev), sse);
  ++index_;
  st_ = State::none;
}

void Stream::reasoning(std::string_view text, std::string &sse) {
  if (text.empty()) return;
  if (st_ != State::thinking) {
    close(sse);
    open(State::thinking, {}, sse);
  }
  delta("thinking_delta", "thinking", text, sse);
}

void Stream::content(std::string_view text, std::string &sse) {
  if (text.empty()) return;  // no block is opened for an empty content delta
  if (st_ != State::text) {
    close(sse);
    open(State::text, {}, sse);
  }
  delta("text_delta", "text", text, sse);
}

void Stream::tool_start(std::string_view name, std::string &sse) {
  close(sse);
  open(State::tool, name, sse);
}

void Stream::tool_args(std::string_view args, std::string &sse) {
  if (st_ != State::tool || args.empty()) return;
  delta("input_json_delta", "partial_json", args, sse);
}

void Stream::finish(const char *stop, const std::string *stop_sequence, const json::Value &usage_v, std::string &sse) {
  close(sse);
  Value d = Value::object();
  d.set("stop_reason", Value::string(stop));
  d.set("stop_sequence", stop_sequence ? Value::string(*stop_sequence) : Value());
  Value ev = Value::object();
  ev.set("delta", std::move(d));
  ev.set("usage", usage_v);
  emit("message_delta", std::move(ev), sse);
  emit("message_stop", Value::object(), sse);
}

void Stream::error(int status, std::string_view message, std::string &sse) {
  Value e = Value::object();
  e.set("type", Value::string(error_type(status)));
  e.set("message", Value::string(message));
  Value ev = Value::object();
  ev.set("error", std::move(e));
  emit("error", std::move(ev), sse);
}

}  // namespace xenithium::server::messages
