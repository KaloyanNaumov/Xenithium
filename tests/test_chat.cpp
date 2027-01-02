// Host-only gate for qwen38's chat format against the golden
// (tests/data/chat_golden.json; Qwen4: chat_golden_qwen4.json, its reference encoder's text and token ids):
// render: every case byte-equal to the golden's prompt, or rejected (with the golden's exact
// message where the case asks for it).
// parser: every model output parsed to the golden's non-streaming reasoning / content /
// tool calls, fed whole, one byte at a time and in random chunks (all identical).
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace json = xenithium::json;
namespace text = xenithium::text;

int g_checks = 0, g_failures = 0;
bool g_verbose = false;

bool check(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
  } else if (g_verbose) {
    std::printf("[PASS] %s\n", what.c_str());
  }
  return ok;
}

std::string show(const std::string &s) {
  std::string o;
  json::write_string(s, o);
  return o;
}

// Python str.lstrip over the whitespace a model actually emits around content.
std::string lstrip_py(const std::string &s) {
  size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f)) {
      ++i;
    } else if (s.compare(i, 2, "\xc2\xa0") == 0 || s.compare(i, 2, "\xc2\x85") == 0) {
      i += 2;
    } else if (s.compare(i, 3, "\xe3\x80\x80") == 0 || s.compare(i, 3, "\xe2\x80\xa8") == 0 ||
               s.compare(i, 3, "\xe2\x80\xa9") == 0) {
      i += 3;
    } else {
      break;
    }
  }
  return s.substr(i);
}

// ---- render ------------------------------------------------------------------------------------

void render_case(const text::ChatFormat &fmt, const json::Value &c) {
  const std::string name = "render/" + *c.get_string("name");
  const json::Value &req = *c.get("request");
  const json::Value *opts = c.get("options");
  text::ChatOptions opt;
  if (const json::Value *v = opts->get("add_generation_prompt")) opt.add_generation_prompt = v->is_bool() && v->b;
  opt.enable_thinking = text::flag_of(opts->get("enable_thinking"));
  opt.preserve_thinking = text::flag_of(opts->get("preserve_thinking"));
  opt.reasoning_effort = opts->get("reasoning_effort");
  if (const json::Value *v = opts->get("images")) opt.images = v->is_bool() && v->b;  // the server has image input
  // every option but add_generation_prompt is a chat_template_kwargs member (the Jinja renderer passes them all)
  json::Value kw = json::Value::object();
  for (const auto &m : opts->obj)
    if (m.first != "add_generation_prompt") kw.set(m.first, m.second);
  opt.kwargs = &kw;
  std::string out, err;
  const bool ok = fmt.render(*req.get("messages"), req.get("tools"), opt, out, err);
  if (const std::string *want = c.get_string("prompt")) {
    if (!check(ok && out == *want, name)) {
      if (!ok) std::printf("    rejected: %s\n", err.c_str());
      size_t i = 0;
      while (i < out.size() && i < want->size() && out[i] == (*want)[i]) ++i;
      std::printf("    first difference at byte %zu\n    want: %s\n    got:  %s\n", i,
                  show(want->substr(i, 120)).c_str(), show(out.substr(i, 120)).c_str());
    }
    return;
  }
  const json::Value *exact = c.get("error_exact");
  const std::string &want = *c.get_string("error");
  if (!check(!ok, name + " rejected")) return;
  if (exact && exact->is_bool() && exact->b && !check(err == want, name + " message"))
    std::printf("    want: %s\n    got:  %s\n", want.c_str(), err.c_str());
}

// ---- parser ------------------------------------------------------------------------------------

struct Parsed {
  std::string reasoning, content;
  std::vector<std::pair<std::string, std::string>> calls;
  bool well_formed = true;  // tool_start then its tool_args, indices 0, 1...
  int count = 0;
  bool markup = false;  // the parser's tool_markup
  bool operator==(const Parsed &o) const {
    return reasoning == o.reasoning && content == o.content && calls == o.calls;
  }
};

bool g_no_tool_calls = false;  // the case's request has tool_choice "none" (parser_no_tool_calls)

Parsed run_parser(const text::ChatFormat &fmt, bool thinking, const json::Value *tools,
                  const std::string &output, const std::vector<size_t> &cuts) {
  auto p = g_no_tool_calls ? fmt.parser_no_tool_calls(thinking) : fmt.parser(thinking, tools);
  std::vector<text::Delta> d;
  size_t from = 0;
  for (size_t cut : cuts) {
    p->feed(std::string_view(output).substr(from, cut - from), d);
    from = cut;
  }
  p->feed(std::string_view(output).substr(from), d);
  p->finish(d);
  Parsed r;
  for (const auto &x : d) {
    switch (x.kind) {
      case text::Delta::reasoning: r.reasoning += x.text; break;
      case text::Delta::content: r.content += x.text; break;
      case text::Delta::tool_start:
        r.well_formed &= x.index == static_cast<int>(r.calls.size());
        r.calls.push_back({x.text, ""});
        break;
      case text::Delta::tool_args:
        r.well_formed &= !r.calls.empty() && x.index == static_cast<int>(r.calls.size()) - 1 &&
                         r.calls.back().second.empty();
        if (!r.calls.empty()) r.calls.back().second = x.text;
        break;
    }
  }
  r.count = p->tool_calls();
  r.markup = p->tool_markup();
  return r;
}

std::string describe(const Parsed &p) {
  std::string s = "reasoning=" + show(p.reasoning) + " content=" + show(p.content) + " calls=[";
  for (const auto &c : p.calls) s += c.first + " " + c.second + "; ";
  return s + "]";
}

int g_deviations = 0;

void parser_case(const text::ChatFormat &fmt, const json::Value &c) {
  const std::string name = "parser/" + *c.get_string("name");
  if (const std::string *skip = c.get_string("skip")) {
    std::printf("[SKIP] %s: %s\n", name.c_str(), skip->c_str());
    return;
  }
  const std::string &output = *c.get_string("output");
  // The parser's view of enable_thinking must match the golden's truthiness.
  const bool thinking = fmt.thinking(c.get("enable_thinking"));
  check(thinking == c.get("thinking")->b, name + " thinking()");
  const json::Value *tools = c.get("tools");
  if (tools && tools->is_null()) tools = nullptr;
  const json::Value *req = c.get_object("request");
  const std::string *tc = req ? req->get_string("tool_choice") : nullptr;
  g_no_tool_calls = tc && *tc == "none" && req->get_array("tools") && !req->get_array("tools")->arr.empty();

  const json::Value &exp = *c.get("expected");
  Parsed want;
  if (const std::string *s = exp.get_string("reasoning")) want.reasoning = *s;
  if (const std::string *s = exp.get_string("content")) want.content = *s;
  for (const auto &tc : exp.get("tool_calls")->arr)
    want.calls.push_back({*tc.get_string("name"), *tc.get_string("arguments")});

  Parsed whole = run_parser(fmt, thinking, tools, output, {});
  // A whole answer goes through finish_content (as the server's non-streamed answers do), which
  // must give the golden's content exactly. The streamed content may differ in one
  // documented way: content followed by tool-call markup keeps its leading whitespace (released
  // before the call was known); the golden's content has it stripped.
  std::string fin = whole.content;
  fmt.finish_content(fin, whole.markup);
  bool same = whole.reasoning == want.reasoning && whole.calls == want.calls && fin == want.content;
  bool deviation = false;
  if (whole.content != want.content) {
    deviation = c.get("reference_tools_called")->b && lstrip_py(whole.content) == want.content;
    same &= deviation;
  }
  if (!check(same && whole.well_formed && whole.count == static_cast<int>(whole.calls.size()), name)) {
    std::printf("    want: %s\n    got:  %s\n", describe(want).c_str(), describe(whole).c_str());
  } else if (deviation) {
    ++g_deviations;
    std::printf("[DEV ] %s: content %s, reference %s (leading whitespace before a tool call)\n",
                name.c_str(), show(whole.content).c_str(), show(want.content).c_str());
  }

  // Chunking must not matter: one byte at a time, and random splits.
  std::vector<size_t> bytes;
  for (size_t i = 1; i < output.size(); ++i) bytes.push_back(i);
  const Parsed by_byte = run_parser(fmt, thinking, tools, output, bytes);
  if (!check(by_byte == whole && by_byte.well_formed, name + " 1-byte chunks"))
    std::printf("    whole: %s\n    bytes: %s\n", describe(whole).c_str(), describe(by_byte).c_str());
  std::mt19937 rng(static_cast<uint32_t>(output.size() * 2654435761u + 7));
  for (int round = 0; round < 8; ++round) {
    std::vector<size_t> cuts;
    for (size_t i = 1; i < output.size(); ++i)
      if (rng() % 5 == 0) cuts.push_back(i);
    const Parsed split = run_parser(fmt, thinking, tools, output, cuts);
    if (!check(split == whole && split.well_formed, name + " random chunks #" + std::to_string(round))) {
      std::printf("    whole: %s\n    split: %s\n", describe(whole).c_str(), describe(split).c_str());
      break;
    }
  }
}

// A recovery case beyond the golden (calls the reference parser loses): the whole result must be `want`, and every
// split of the output (each single cut, one byte at a time) must give the same result.
int g_recovery = 0;
void recovery_case(const text::ChatFormat &fmt, const std::string &name, bool thinking, const json::Value *tools,
                   const std::string &output, const Parsed &want) {
  ++g_recovery;
  const std::string n = "recovery/" + name;
  const Parsed whole = run_parser(fmt, thinking, tools, output, {});
  if (!check(whole == want && whole.well_formed && whole.count == static_cast<int>(whole.calls.size()), n))
    std::printf("    want: %s\n    got:  %s\n", describe(want).c_str(), describe(whole).c_str());
  bool ok = true;
  for (size_t i = 1; i < output.size() && ok; ++i) {
    const Parsed split = run_parser(fmt, thinking, tools, output, {i});
    if (!(split == whole && split.well_formed)) {
      ok = false;
      std::printf("    cut %zu: %s\n    whole: %s\n", i, describe(split).c_str(), describe(whole).c_str());
    }
  }
  check(ok, n + " every cut");
  std::vector<size_t> bytes;
  for (size_t i = 1; i < output.size(); ++i) bytes.push_back(i);
  const Parsed by_byte = run_parser(fmt, thinking, tools, output, bytes);
  if (!check(by_byte == whole && by_byte.well_formed, n + " 1-byte chunks"))
    std::printf("    whole: %s\n    bytes: %s\n", describe(whole).c_str(), describe(by_byte).c_str());
}

Parsed want_of(std::string reasoning, std::string content, std::vector<std::pair<std::string, std::string>> calls) {
  Parsed p;
  p.reasoning = std::move(reasoning);
  p.content = std::move(content);
  p.calls = std::move(calls);
  return p;
}

void muse_cases() {
  auto fmt = text::open_chat_format("muse_glimmer");
  if (!check(fmt != nullptr, "open_chat_format(muse_glimmer)")) return;
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"cmd":{"type":"string"},"n":{"type":"integer"}}}}}])",
                    tools), "Muse tools");
  const std::string call = "<atem:function_calls>\n<atem:invoke name=\"shell\">\n"
                           "<atem:parameter name=\"cmd\">echo assistant to=self</atem:parameter>\n"
                           "<atem:parameter name=\"n\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
  const std::string shell = "<|start|>assistant to=shell<|message|>" + call;
  const std::string args = R"({"cmd": "echo assistant to=self", "n": 3})";
  const std::string plan = " to=self<|message|>Check.<|eom|>";
  const std::string answer = "<|start|>assistant to=user<|message|>Done.<|eot|>";
  recovery_case(*fmt, "muse/answer", true, nullptr, plan + answer, want_of("Check.", "Done.", {}));
  recovery_case(*fmt, "muse/disabled", false, nullptr, plan + answer, want_of("", "Done.", {}));
  recovery_case(*fmt, "muse/direct", false, nullptr, "391", want_of("", "391", {}));
  recovery_case(*fmt, "muse/user", true, nullptr, "to=user<|message|>assistant to=shell is text",
                want_of("", "assistant to=shell is text", {}));
  recovery_case(*fmt, "muse/commentary", true, &tools,
                plan + "<|start|>assistant to=commentary<|message|>Checking.<|eom|>" + shell,
                want_of("Check.", "Checking.", {{"shell", args}}));
  recovery_case(*fmt, "muse/parallel", true, &tools, plan + shell + "<|eom|>" + shell,
                want_of("Check.", "", {{"shell", args}, {"shell", args}}));
  recovery_case(*fmt, "muse/self_literal", true, &tools, " to=self<|message|>assistant to=user: " + call + "<|eom|>",
                want_of("assistant to=user: " + call, "", {}));
  recovery_case(*fmt, "muse/tool_example", true, &tools, " to=user<|message|>" + call, want_of("", call, {}));
  recovery_case(*fmt, "muse/legacy", true, &tools, "plan" + call, want_of("plan\n", "", {{"shell", args}}));
  recovery_case(*fmt, "muse/truncated", true, &tools, plan + "<|start|>assistant to=she", want_of("Check.", "", {}));
  // an invented namespace on a plain tool (the template's examples are all `tool.function`) calls the tool itself
  const auto namespaced_call = [&](const std::string &name) {
    return "<|start|>assistant to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n"
           "<atem:parameter name=\"cmd\">echo assistant to=self</atem:parameter>\n"
           "<atem:parameter name=\"n\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";
  };
  for (const std::string invented : {"shell.shell", "functions.shell"})
    recovery_case(*fmt, "muse/namespace_" + invented, true, &tools, plan + namespaced_call(invented),
                  want_of("Check.", "", {{"shell", args}}));
  // a name the request does not offer at all stays as the model wrote it (no schema types its arguments)
  recovery_case(*fmt, "muse/namespace_unknown", true, &tools, plan + namespaced_call("tools.grep"),
                want_of("Check.", "", {{"tools.grep", R"({"cmd": "echo assistant to=self", "n": "3"})"}}));
  {  // a reply without message headers resolves the invented namespace too
    std::string legacy = call;
    legacy.replace(legacy.find("\"shell\""), 7, "\"shell.shell\"");
    recovery_case(*fmt, "muse/namespace_legacy", true, &tools, "plan" + legacy, want_of("plan\n", "", {{"shell", args}}));
  }

  recovery_case(*fmt, "muse/cutoff", true, &tools, " to=self", want_of("", "", {}));
  recovery_case(*fmt, "muse/no_tools", true, nullptr, shell + "<|eom|>" + answer, want_of("", "Done.", {}));
  recovery_case(*fmt, "muse/incomplete_call", true, &tools,
                shell.substr(0, shell.find("</atem:invoke>")) + "<|eom|>" + answer, want_of("", "Done.", {}));
  recovery_case(*fmt, "muse/continued", true, nullptr, plan + "<|start|>assistant" + plan + answer,
                want_of("Check.\nCheck.", "Done.", {}));

  // A value that holds the call markup itself (a file about it) is one value, and its text is kept as written.
  json::Value files;
  check(json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"}}}}},
                       {"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}])",
                    files), "Muse file tools");
  const auto param = [](const std::string &k, const std::string &v) { return "<atem:parameter name=\"" + k + "\">" + v + "</atem:parameter>\n"; };
  const auto invoke = [](const std::string &n, const std::string &body) {
    return "<atem:function_calls>\n<atem:invoke name=\"" + n + "\">\n" + body + "</atem:invoke>\n</atem:function_calls>";
  };
  const auto write_of = [](const std::string &content, bool mode) {
    json::Value a = json::Value::object();
    a.set("path", json::Value::string("a.md"));
    a.set("content", json::Value::string(content));
    if (mode) a.set("mode", json::Value::integer(420));
    return json::dump(a, json::Style::python);
  };
  const std::string to_write = "<|start|>assistant to=write<|message|>", eot = "<|eot|>";
  const std::pair<const char *, std::string> texts[] = {
      {"newline", "\nline\nnext\n"},
      {"qwen_markup", "<tool_call>\n<function=x>\n<parameter=k>\n1\n</parameter>\n</function>\n</tool_call>\n<parameter name=\"x\">1</parameter>"},
      {"tags_in_prose", "Open with `<atem:invoke name=\"demo\">`, close `</atem:parameter>` and `</atem:invoke>`."},
      {"example", "Use:\n" + invoke("demo", param("message", "hi") + param("n", "1")) + "\nThat is all.\n"},
      {"example_last", "Use:\n" + invoke("demo", param("message", "hi"))},
      {"two_examples", invoke("demo", param("a", "1")) + "\n\nor\n" + invoke("shell", param("cmd", "ls")) + "\n"},
  };
  for (const auto &[name, text] : texts) {
    const std::string head = param("path", "a.md") + param("content", text);
    const std::string n = std::string("muse/quoted_") + name;
    recovery_case(*fmt, n, true, &files, plan + to_write + invoke("write", head) + eot, want_of("Check.", "", {{"write", write_of(text, false)}}));
    recovery_case(*fmt, n + "_then_more", true, &files,
                  plan + to_write + invoke("write", head + param("mode", "420")) + "<|eom|>" + "<|start|>assistant to=shell<|message|>" +
                      invoke("shell", param("cmd", "ls")) + eot,
                  want_of("Check.", "", {{"write", write_of(text, true)}, {"shell", R"({"cmd": "ls"})"}}));
  }
  recovery_case(*fmt, "muse/two_calls_in_one_message", true, &files,
                to_write + invoke("shell", param("cmd", "a")) + "\n" + invoke("shell", param("cmd", "b")) + eot,
                want_of("", "", {{"shell", R"({"cmd": "a"})"}, {"shell", R"({"cmd": "b"})"}}));
  // a value that quotes the markup, then a second call under an invented namespace: that call still ends the value
  recovery_case(*fmt, "muse/quoted_value_then_namespaced_call", true, &files,
                to_write + invoke("write", param("path", "a.md") + param("content", "Use:\n" + invoke("demo", param("m", "1")))) + "\n" +
                    invoke("shell.shell", param("cmd", "ls")) + eot,
                want_of("", "", {{"write", write_of("Use:\n" + invoke("demo", param("m", "1")), false)}, {"shell", R"({"cmd": "ls"})"}}));
  {  // the same before a call to a namespace tool's function (`fs.ls`): an offered name, so it ends the value too
    json::Value with_ns;
    check(json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
                          {"type":"namespace","name":"fs","tools":[{"type":"function","function":{"name":"ls","parameters":{"type":"object","properties":{"dir":{"type":"string"}}}}}]}])",
                      with_ns), "Muse namespace tools");
    recovery_case(*fmt, "muse/quoted_value_then_namespace_tool", true, &with_ns,
                  to_write + invoke("write", param("path", "a.md") + param("content", "Use:\n" + invoke("demo", param("m", "1")))) + "\n" +
                      invoke("fs.ls", param("dir", "src")) + eot,
                  want_of("", "", {{"write", write_of("Use:\n" + invoke("demo", param("m", "1")), false)}, {"fs.ls", R"({"dir": "src"})"}}));
  }
  json::Value level;
  check(json::parse(R"([{"type":"function","function":{"name":"set","parameters":{"type":"object","properties":{"level":{"type":"string","enum":["low","high"]},"n":{"type":"integer"}}}}}])", level), "Muse enum tool");
  recovery_case(*fmt, "muse/typed_value_on_its_own_line", true, &level,
                "<|start|>assistant to=set<|message|>" + invoke("set", param("level", "\nlow\n") + param("n", "\n3\n")) + eot,
                want_of("", "", {{"set", R"({"level": "low", "n": 3})"}}));
  recovery_case(*fmt, "muse/last_value_never_closed", true, &level,
                "<|start|>assistant to=set<|message|>" + invoke("set", param("n", "3") + "<atem:parameter name=\"level\">low\n") + eot,
                want_of("", "", {{"set", R"({"n": 3})"}}));
  recovery_case(*fmt, "muse/invented_parameter_after_markup", true, &level,
                "<|start|>assistant to=set<|message|>" + invoke("set", param("text", "see <atem:x> and " + invoke("demo", param("m", "1") + param("k", "2")) + ".") + param("mode", "w")) + eot,
                want_of("", "", {{"set", json::dump([&] {
                                    json::Value v = json::Value::object();
                                    v.set("text", json::Value::string("see <atem:x> and " + invoke("demo", param("m", "1") + param("k", "2")) + "."));
                                    v.set("mode", json::Value::string("w"));
                                    return v;
                                  }(), json::Style::python)}}));
  recovery_case(*fmt, "muse/one_line_on_its_own", true, &level,
                "<|start|>assistant to=set<|message|>" + invoke("set", param("a", "\nOslo\n") + param("b", "\nx\ny\n") + param("c", "z\n")) + eot,
                want_of("", "", {{"set", R"({"a": "Oslo", "b": "\nx\ny\n", "c": "z\n"})"}}));
  recovery_case(*fmt, "muse/no_parameters", true, &files, to_write + invoke("shell", "") + eot, want_of("", "", {{"shell", "{}"}}));
  recovery_case(*fmt, "muse/escaped_name", true, &files, to_write + invoke("shell", param("a&quot;b&amp;lt;", "1")) + eot,
                want_of("", "", {{"shell", R"({"a\"b&lt;": "1"})"}}));
  {  // cut off by the token limit right after a quoted example: not a call
    auto p = fmt->parser(true, &files);
    std::vector<text::Delta> out;
    p->feed(to_write + "<atem:function_calls>\n<atem:invoke name=\"write\">\n" + param("path", "a.md") + "<atem:parameter name=\"content\">Use:\n" +
                invoke("demo", param("message", "hi")), out);
    p->cut();
    p->finish(out);
    check(out.empty() && p->tool_calls() == 0, "Muse: a call cut off after a quoted example is dropped");
  }

  auto parser = fmt->parser(true, &tools);
  std::vector<text::Delta> d;
  parser->feed(" to=self<|mess", d);
  check(d.empty(), "Muse buffers a split header");
  parser->feed("age|>Plan<|eom|><|start|>assistant to=user<|message|>Hello", d);
  check(d.size() == 2 && d[0].kind == text::Delta::reasoning && d[0].text == "Plan" &&
        d[1].kind == text::Delta::content && d[1].text == "Hello", "Muse streams both bodies before finish");
}

void recovery_cases(const text::ChatFormat &fmt) {
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"execute_code","parameters":{"type":"object","properties":{"code":{"type":"string"}}}}},
                       {"type":"function","function":{"name":"terminal","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}])",
                    tools),
        "recovery tools json");
  const json::Value *t = &tools;
  // (A) a Hermes JSON call inside <tool_call>: returned, its arguments typed by the schema.
  recovery_case(fmt, "json_call", true, t,
                "r</think>Now the driver:\n\n<tool_call>\n{\"name\": \"terminal\", \"arguments\": {\"command\": \"ls -l\", \"timeout\": \"30\"}}\n</tool_call>",
                want_of("r", "Now the driver:", {{"terminal", "{\"command\": \"ls -l\", \"timeout\": 30}"}}));
  recovery_case(fmt, "json_call_string_args", false, t,
                "Flushing:<tool_call>{\"name\": \"terminal\", \"arguments\": \"{\\\"command\\\": \\\"sync\\\"}\"}</tool_call>",
                want_of("", "Flushing:", {{"terminal", "{\"command\": \"sync\"}"}}));
  recovery_case(fmt, "json_call_parameters", false, t,
                "<tool_call>{\"name\": \"execute_code\", \"parameters\": {\"code\": \"print(1 > 0)\"}}</tool_call>",
                want_of("", "", {{"execute_code", "{\"code\": \"print(1 > 0)\"}"}}));
  recovery_case(fmt, "json_call_then_xml_call", false, t,
                "a<tool_call>{\"name\": \"terminal\", \"arguments\": {}}</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>",
                want_of("", "a", {{"terminal", "{}"}, {"execute_code", "{\"code\": \"x\"}"}}));
  recovery_case(fmt, "json_call_not_json", false, t, "a<tool_call>not json</tool_call> b", want_of("", "a b", {}));
  recovery_case(fmt, "json_call_cut", false, t, "a<tool_call>{\"name\": \"terminal\", \"argu", want_of("", "a", {}));
  // A </tool_call> outside any parameter closes a call with no </function>: the next call is its own.
  recovery_case(fmt, "tool_end_without_function_end", false, t,
                "go<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\ny\n</parameter>\n</function>\n</tool_call>",
                want_of("", "go", {{"terminal", "{\"command\": \"ls\"}"}, {"execute_code", "{\"code\": \"y\"}"}}));
  // (B) a call that lost its `<function` prefix, for a request tool name.
  recovery_case(fmt, "missing_function_prefix", true, t,
                "r</think>Copying and re-running:\n\n=execute_code>\n<parameter=code>\nfrom hermes_tools import terminal\nprint(terminal('ls'))\n</parameter>",
                want_of("r", "Copying and re-running:", {{"execute_code", "{\"code\": \"from hermes_tools import terminal\\nprint(terminal('ls'))\"}"}}));
  recovery_case(fmt, "missing_function_prefix_closed", false, t,
                "=terminal>  \n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>\nafter",
                want_of("", "", {{"terminal", "{\"command\": \"pwd\"}"}}));
  // ... never for an unknown name, nor without the <parameter= that follows, nor mid-line.
  recovery_case(fmt, "missing_prefix_unknown_name", false, t,
                "Running:\n\n=execute_cod>\n<parameter=code>\nx\n</parameter>",
                want_of("", "Running:\n\n=execute_cod>\n<parameter=code>\nx\n</parameter>", {}));
  recovery_case(fmt, "missing_prefix_longer_name", false, t,
                "=terminals>\n<parameter=command>\nx\n</parameter>",
                want_of("", "=terminals>\n<parameter=command>\nx\n</parameter>", {}));
  recovery_case(fmt, "prose_eq_name_gt", false, t, "Set a=foo> b and\n=terminal> is the arrow\n=terminal>\nno param\n=",
                want_of("", "Set a=foo> b and\n=terminal> is the arrow\n=terminal>\nno param\n=", {}));
  recovery_case(fmt, "prose_mid_line", false, t, "x =terminal>\n<parameter=command>\nls\n</parameter>",
                want_of("", "x =terminal>\n<parameter=command>\nls\n</parameter>", {}));
  // (C) inside <tool_call>, a `<function=` that lost its `<` (or `<function`): the call is returned; with no
  // parameters it is an empty call (the tool reports the missing argument instead of the turn ending silently).
  recovery_case(fmt, "preamble_function_lost_lt", true, t,
                "r</think>Testing:\n\n<tool_call>\nfunction=execute_code>\n<parameter=code>\nprint(1 > 0)\n</parameter>\n</function>\n</tool_call>",
                want_of("r", "Testing:", {{"execute_code", "{\"code\": \"print(1 > 0)\"}"}}));
  recovery_case(fmt, "preamble_eq_name", false, t,
                "<tool_call>\n=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"terminal", "{\"command\": \"ls\"}"}}));
  recovery_case(fmt, "preamble_function_lost_lt_no_params", false, t,
                "Checking:\n<tool_call>\nfunction=execute_code>\n</function>\n</tool_call>",
                want_of("", "Checking:", {{"execute_code", "{}"}}));
  recovery_case(fmt, "preamble_lost_lt_then_call", false, t,
                "<tool_call>\nfunction=terminal>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\ny\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"terminal", "{\"command\": \"pwd\"}"}, {"execute_code", "{\"code\": \"y\"}"}}));
  recovery_case(fmt, "preamble_unknown_name", false, t,
                "a<tool_call>\nfunction=execute_cod>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>",
                want_of("", "a", {}));
  // With no tools in the request the prefix-less form stays text.
  recovery_case(fmt, "missing_prefix_no_tools", false, nullptr, "=terminal>\n<parameter=command>\nls\n</parameter>",
                want_of("", "=terminal>\n<parameter=command>\nls\n</parameter>", {}));
  // (D) a call to one of the request's tools inside the thinking block (no </think>, no <tool_call>) ends the reasoning.
  const std::string inline_call = "Checking.\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>";
  const Parsed ls = want_of("Checking.\n", "", {{"terminal", "{\"command\": \"ls\"}"}});
  recovery_case(fmt, "call_in_thinking", true, t, inline_call, ls);
  recovery_case(fmt, "call_in_thinking_cut", true, t, "Checking.\n<function=terminal>\n<parameter=command>\nls",
                want_of("Checking.\n", "<tool_call>\n<function=terminal>\n<parameter=command>\nls", {}));
  // The output ends inside a call (max_tokens, a stop string): text, not a call with the open argument missing.
  recovery_case(fmt, "cut_in_name", false, t, "a<tool_call>\n<function=term", want_of("", "a<tool_call>\n<function=term", {}));
  recovery_case(fmt, "cut_in_second_call", false, t,
                "<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\nx",
                want_of("", "<tool_call>\n<function=execute_code>\n<parameter=code>\nx", {{"terminal", "{\"command\": \"ls\"}"}}));
  json::Value rq;
  check(json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}])", rq), "required tools parse");
  recovery_case(fmt, "cut_before_required", false, &rq, "<tool_call>\n<function=write>\n<parameter=path>\n/a\n</parameter>\n",
                want_of("", "<tool_call>\n<function=write>\n<parameter=path>\n/a\n</parameter>\n", {}));
  recovery_case(fmt, "closing_tags_missing", false, &rq, "<tool_call>\n<function=write>\n<parameter=path>\n/a\n</parameter>\n<parameter=content>\nx\n</parameter>\n",
                want_of("", "", {{"write", "{\"path\": \"/a\", \"content\": \"x\"}"}}));
  // An argument whose schema is a local $ref has that schema's type; references that lead only to each other name none.
  json::Value rf;
  check(json::parse(R"([{"type":"function","function":{"name":"find","parameters":{"type":"object","properties":{"filter":{"$ref":"#/$defs/Filter"},"loop":{"$ref":"#/$defs/A"}},
    "$defs":{"Filter":{"type":"object","properties":{"a":{"type":"integer"}}},"A":{"anyOf":[{"$ref":"#/$defs/B"},{"$ref":"#/$defs/B"}]},"B":{"anyOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/A"}]}}}}}])", rf), "$ref tools parse");
  recovery_case(fmt, "ref_argument", false, &rf,
                "<tool_call>\n<function=find>\n<parameter=filter>\n{\"a\": 1}\n</parameter>\n<parameter=loop>\n7\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"find", "{\"filter\": {\"a\": 1}, \"loop\": \"7\"}"}}));
  // ... another name stays reasoning (the reference does too), and so does a name cut off before its `>`.
  recovery_case(fmt, "call_in_thinking_unknown_name", true, t, "a <function=x> b</think>c", want_of("a <function=x> b", "c", {}));
  recovery_case(fmt, "call_in_thinking_cut_name", true, t, "a <function=termin", want_of("a <function=termin", "", {}));
  // ... with no tools the same text stays reasoning.
  recovery_case(fmt, "call_in_thinking_no_tools", true, nullptr, inline_call, want_of(inline_call, "", {}));
  // ... and the ordinary endings are unchanged: </think> then a call, <tool_call> inside the thinking block.
  recovery_case(fmt, "call_after_think_end", true, t, "Checking.</think>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>",
                want_of("Checking.", "", {{"terminal", "{\"command\": \"ls\"}"}}));
  recovery_case(fmt, "tool_call_in_thinking", true, t,
                "Checking.\n<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", ls);
}

// The goldens by the source tree's path (a compile definition): __FILE__ can be relative to the build dir (ccache's
// base_dir rewrites it), which ctest's working directory does not match.
std::string default_golden(const char *file) { return std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/" + file; }

bool load_golden(const std::string &path, json::Value &golden) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::printf("chat: cannot open %s\n", path.c_str());
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string err;
  if (!json::parse(ss.str(), golden, &err)) {
    std::printf("chat: bad golden %s: %s\n", path.c_str(), err.c_str());
    return false;
  }
  return true;
}

// ---- qwen4 ------------------------------------------------------------------------------------------

text::ChatOptions options_of(const json::Value &opts, json::Value &kw) {
  text::ChatOptions opt;
  if (const json::Value *v = opts.get("add_generation_prompt")) opt.add_generation_prompt = v->is_bool() && v->b;
  opt.enable_thinking = text::flag_of(opts.get("enable_thinking"));
  opt.preserve_thinking = text::flag_of(opts.get("preserve_thinking"));
  opt.reasoning_effort = opts.get("reasoning_effort");
  if (const json::Value *v = opts.get("images")) opt.images = v->is_bool() && v->b;
  kw = json::Value::object();
  for (const auto &m : opts.obj)
    if (m.first != "add_generation_prompt") kw.set(m.first, m.second);
  opt.kwargs = &kw;
  return opt;
}

// Qwen4's encoder: every golden render byte-equal (text and, with the tokenizer, the ids of the segment-wise
// encoding), the reference's exact messages for the thinking-control errors; the qwen3 parser with Qwen4Detector's
// argument reading on the detector's cases; the thinking switch the server derives; the format chosen by model_type;
// the compatibility Jinja template over the same renders (with the checkpoint).
struct Qwen4Counts {
  size_t render = 0, ids = 0, parser = 0, jinja = 0, jinja_same = 0;
};

Qwen4Counts test_qwen4(const json::Value &golden, const std::string &model) {
  Qwen4Counts n;
  auto fmt = text::open_chat_format("qwen4");
  if (!check(fmt != nullptr, "open_chat_format(qwen4)")) return n;
  text::Tokenizer tok;
  std::string terr;
  const bool have_tok = !model.empty() && tok.load(model, terr);
  if (!have_tok) std::printf("chat: [SKIP] qwen4 token ids: no tokenizer (%s)\n", model.empty() ? "XENITHIUM_TOKENIZER_MODEL_QWEN4 unset" : terr.c_str());
  for (const auto &c : golden.get_array("render")->arr) {
    // reasoning_effort values the reference rejects but the engine takes as aliases (OpenAI clients send them):
    // medium / minimal / none render as high / low / off
    static const std::pair<const char *, const char *> kAlias[] = {{"medium", "high"}, {"minimal", "low"}, {"none", "off"}};
    const json::Value *eff = c.get("options") ? c.get("options")->get("reasoning_effort") : nullptr;
    const char *alias_to = nullptr;
    for (const auto &a : kAlias)
      if (eff && eff->is_string() && eff->str == a.first) alias_to = a.second;
    if (alias_to) {
      json::Value o = *c.get("options"), kw_a, kw_b;
      o.set("reasoning_effort", json::Value::string(alias_to));
      const text::ChatOptions opt_a = options_of(*c.get("options"), kw_a), opt_b = options_of(o, kw_b);
      const json::Value &req = *c.get("request");
      std::string a, b, ea, eb;
      check(fmt->render(*req.get("messages"), req.get("tools"), opt_a, a, ea) && fmt->render(*req.get("messages"), req.get("tools"), opt_b, b, eb) &&
                a == b,
            "qwen4/" + *c.get_string("name") + ": reasoning_effort " + eff->str + " renders as " + alias_to);
      ++n.render;
      continue;
    }
    render_case(*fmt, c);
    ++n.render;
    const std::string name = "qwen4/" + *c.get_string("name");
    json::Value kw;
    const text::ChatOptions opt = options_of(*c.get("options"), kw);
    std::vector<text::PromptSegment> segs;
    std::string err, joined;
    const json::Value &req = *c.get("request");
    const bool ok = fmt->render_segments(*req.get("messages"), req.get("tools"), opt, segs, err);
    const json::Value *want_ids = c.get_array("ids");
    if (!want_ids) {
      check(!ok, name + " segments rejected");
      continue;
    }
    for (const auto &sg : segs) joined += sg.text;
    check(ok && joined == *c.get_string("prompt"), name + " segments = text");
    if (!have_tok) continue;
    std::vector<int32_t> want;
    const std::vector<int32_t> ids = text::encode_segments(tok, segs);
    for (const auto &x : want_ids->arr) want.push_back(static_cast<int32_t>(std::stol(x.str)));
    if (!check(ids == want, name + " ids")) {
      size_t k = 0;
      while (k < ids.size() && k < want.size() && ids[k] == want[k]) ++k;
      std::printf("    first difference at token %zu of %zu / %zu\n", k, ids.size(), want.size());
    }
    ++n.ids;
  }
  for (const auto &c : golden.get_array("parser")->arr) {
    parser_case(*fmt, c);
    ++n.parser;
  }
  // Qwen4Detector's typing beyond the golden: a schema type that the value is not keeps the text; no schema = json.loads
  {
    const json::Value tools = [] {
      json::Value t;
      json::parse(R"([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "i": {"type": "integer"}, "n": {"type": ["null", "number"]}, "b": {"type": "boolean"}, "e": {"enum": [1, 2]},
        "a": {"anyOf": [{"type": "null"}, {"type": "array"}]}, "s": {"type": "string"}}}}}])", t);
      return t;
    }();
    auto p = fmt->parser(true, &tools);
    std::vector<text::Delta> d;
    p->feed("r</think><tool_call>\n<function=f>\n<parameter=i>\n7.0\n</parameter>\n<parameter=n>\nabc\n</parameter>\n"
            "<parameter=b>\n1\n</parameter>\n<parameter=e>\n2\n</parameter>\n<parameter=a>\n[1]\n</parameter>\n"
            "<parameter=s>\n{\"k\": 1}\n</parameter>\n<parameter=x>\n{\"k\": [true]}\n</parameter>\n<parameter=i>\n8\n</parameter>\n"
            "</function>\n</tool_call>", d);
    p->finish(d);
    const std::string want = R"({"i": 8, "n": "abc", "b": "1", "e": 2, "a": [1], "s": "{\"k\": 1}", "x": {"k": [true]}})";
    if (!check(d.size() == 3 && d[2].kind == text::Delta::tool_args && d[2].text == want, "qwen4 parser: detector typing") && d.size() == 3)
      std::printf("    got: %s\n", d[2].text.c_str());
  }
  // The parser's thinking switch: an effort of "off" (alone in chat_template_kwargs, or enable_thinking false) starts
  // the output after the pre-filled </think>.
  {
    const json::Value off = json::Value::string("off"), low = json::Value::string("low"), f = json::Value::boolean(false),
                      t = json::Value::boolean(true), nul;
    check(fmt->thinking_with_effort(nullptr, nullptr) && fmt->thinking_with_effort(&nul, &low) && fmt->thinking_with_effort(&t, nullptr),
          "qwen4 thinking on by default");
    check(!fmt->thinking_with_effort(nullptr, &off) && !fmt->thinking_with_effort(&f, nullptr) && !fmt->thinking_with_effort(&f, &off),
          "qwen4 thinking off: reasoning_effort off alone, enable_thinking false");
    check(!fmt->thinking(&f) && fmt->thinking(nullptr), "qwen4 thinking(enable_thinking)");
    check(fmt->effort_off_disables_thinking() && !text::open_chat_format("qwen38")->effort_off_disables_thinking(),
          "reasoning_effort off turns thinking off on qwen4 only (the server's enable_thinking default)");
    // the effort alone in chat_template_kwargs renders the pre-filled empty think block
    json::Value msgs, kw = json::Value::object();
    json::parse(R"([{"role": "user", "content": "hi"}])", msgs);
    kw.set("reasoning_effort", off);
    text::ChatOptions opt;
    opt.kwargs = &kw;
    opt.reasoning_effort = kw.get("reasoning_effort");
    std::string out, err;
    check(fmt->render(msgs, nullptr, opt, out, err) && out.size() > 15 && out.compare(out.size() - 15, 15, "<think></think>") == 0 &&
              out.find("Reasoning effort is set to off.") != std::string::npos,
          "qwen4 reasoning_effort off alone");
  }
  // A segmented format: "auto" keeps the built-in renderer (a flat Jinja string cannot tokenize message data apart).
  {  // a value that quotes the call markup: a </parameter> inside a line ends nothing, so a </tool_call> after it is text too
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"content":{"type":"string"}}}}}])", tools);
    const std::string value = "Use:\n<tool_call>\n  <parameter name=\"a\">1</parameter>\n</tool_call>\nDone.";
    const std::string reply = "<tool_call>\n<function=w>\n<parameter=content>\n" + value + "\n</parameter>\n</function>\n</tool_call>";
    for (const size_t step : {size_t{1}, size_t{7}, reply.size()}) {  // streamed in pieces and whole
      auto parser = text::open_chat_format("qwen4")->parser(false, &tools);
      std::vector<text::Delta> d;
      for (size_t i = 0; i < reply.size(); i += step) parser->feed(std::string_view(reply).substr(i, step), d);
      parser->finish(d);
      std::string args;
      for (const auto &x : d)
        if (x.kind == text::Delta::tool_args) args += x.text;
      json::Value v;
      const std::string *got = json::parse(args, v) ? v.get_string("content") : nullptr;
      check(parser->tool_calls() == 1 && got && *got == value, "qwen4 parser: a value that quotes the markup is kept whole (pieces of " + std::to_string(step) + "): " + args);
    }
  }
  {  // a call in the reasoning: a mention or an example when a </think> follows, a call when the reply ends with it
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}])", tools);
    const std::string call = "<tool_call>\n<function=w>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>";
    struct Case { const char *what; std::string reply, reasoning, content; int calls; };
    const Case cases[] = {
        {"a mention", "Use <tool_call> and </tool_call>.\n</think>\n\n" + call, "Use <tool_call> and </tool_call>.\n", "", 1},
        {"mentions side by side", "<tool_call> <tool_call><b></think>Hi", "<tool_call> <tool_call><b>", "Hi", 0},
        {"an example, then the call", "Draft:\n" + call + "\nGood.</think>\n\n" + call, "Draft:\n" + call + "\nGood.", "", 1},
        {"an example without <tool_call>", "Draft: <function=w>\n</function> ok</think>Done", "Draft: <function=w>\n</function> ok", "Done", 0},
        {"a call that ends the reply", "Now.\n" + call, "Now.\n", "", 1},
        {"a JSON call that ends the reply", "Now.\n<tool_call>\n{\"name\": \"w\", \"arguments\": {\"a\": \"1\"}}\n</tool_call>", "Now.\n", "", 1},
        {"a mention cut by the end", "Use <tool_call>", "Use <tool_call>", "", 0},
        {"an argument with </think>", "Now.\n<tool_call>\n<function=w>\n<parameter=a>\nx</think>y\n</parameter>\n</function>\n</tool_call>", "Now.\n", "", 1}};
    for (const char *format : {"qwen4", "qwen38"})
      for (const Case &c : cases)
        for (const size_t step : {size_t{1}, size_t{5}, c.reply.size()}) {
          auto parser = text::open_chat_format(format)->parser(true, &tools);
          std::vector<text::Delta> d;
          for (size_t i = 0; i < c.reply.size(); i += step) parser->feed(std::string_view(c.reply).substr(i, step), d);
          parser->finish(d);
          std::string reasoning, content;
          for (const auto &x : d)
            if (x.kind == text::Delta::reasoning) reasoning += x.text;
            else if (x.kind == text::Delta::content) content += x.text;
          check(parser->tool_calls() == c.calls && reasoning == c.reasoning && content == c.content,
                std::string(format) + " parser, in the reasoning: " + c.what + " (pieces of " + std::to_string(step) + "): " + std::to_string(parser->tool_calls()) + " calls [" + reasoning + "] [" + content + "]");
        }
  }
  {  // an argument that quotes whole calls, laid out as the format writes them; a reply cut at its limit
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}}}}}])", tools);
    auto call = [](const std::string &a) { return "<tool_call>\n<function=w>\n<parameter=a>\n" + a + "\n</parameter>\n</function>\n</tool_call>"; };
    const std::string plain = call("1"), odd = "<tool_call>\n<function name=\"N\">\n<parameter name=\"P\">\n</parameter>\n</function>\n</tool_call>";
    const std::string text = "Use `<tool_call>`:\n```\n" + plain + "\n```\nor\n" + odd + "\nand " + plain + ". End `</tool_call>`.", deep = "x\n" + call("y\n" + plain + "\nz") + "\nw",
                      open = "Starts with\n<tool_call>\n<function=NAME>\nand so on.";
    struct Case { const char *what; std::string reply; bool cut; std::vector<std::string> a; };
    const Case cases[] = {{"quotes", call(text), false, {text}}, {"quotes, then a second call", call(text) + "\n" + plain, false, {text, "1"}}, {"a quote in a quote", call(deep), false, {deep}},
                          {"a quote left open", call(open), false, {open}}, {"a quote left open, then a second call", call(open) + "\n" + call(text), false, {open, text}},
                          {"two plain calls", plain + "\n" + plain, false, {"1", "1"}}, {"cut in a draft", "Try\n" + plain + "\nor maybe", true, {}}};
    for (const char *format : {"qwen4", "qwen38"})
      for (const Case &c : cases)
        for (const size_t step : {size_t{1}, size_t{9}, c.reply.size()}) {
          auto parser = text::open_chat_format(format)->parser(c.cut, &tools);  // the cut one is in its reasoning
          std::vector<text::Delta> d;
          for (size_t i = 0; i < c.reply.size(); i += step) parser->feed(std::string_view(c.reply).substr(i, step), d);
          if (c.cut) parser->cut();
          parser->finish(d);
          std::vector<std::string> got;
          for (const auto &x : d)
            if (json::Value v; x.kind == text::Delta::tool_args && json::parse(x.text, v)) got.push_back(v.get_string("a") ? *v.get_string("a") : "?");
          std::string all;
          for (const auto &g : got) all += "[" + g + "]";
          check(got == c.a && parser->tool_calls() == static_cast<int>(c.a.size()), std::string(format) + " parser: " + c.what + " (pieces of " + std::to_string(step) + "): " + all);
        }
  }
  {  // qwen4: a value with a "</parameter>" line of its own. It ends at the one the rest of the call follows
    auto json_args = [](std::initializer_list<std::pair<const char *, std::string>> args) {
      json::Value v = json::Value::object();
      for (const auto &[name, value] : args) v.set(name, json::Value::string(value));
      return json::dump(v, json::Style::python);
    };
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}}}}}])", tools);
    auto value = [](const std::string &name, const std::string &v) { return "<parameter=" + name + ">\n" + v + "\n</parameter>\n"; };
    auto call = [](const std::string &values) { return "<tool_call>\n<function=w>\n" + values + "</function>\n</tool_call>"; };
    const std::string b = value("b", "x"), line = "one\n</parameter>\ntwo", example = "Use:\n```\n" + value("path", "foo") + "```\nend",
                      two = "```\n" + value("a", "1") + value("b", "2") + "```\nend", quote = "one\n</parameter>\nthen\n" + call(b) + "\nend", open = "one\n<parameter=foo>\ntwo";
    struct Case { const char *what; std::string reply; std::vector<std::string> args; };
    const Case cases[] = {
        {"a line", call(value("a", line)), {json_args({{"a", line}})}},
        {"a line, then a parameter", call(value("a", line) + b), {json_args({{"a", line}, {"b", "x"}})}},
        {"a line, then a second call", call(value("a", line)) + "\n" + call(b), {json_args({{"a", line}}), json_args({{"b", "x"}})}},
        {"an example", call(value("a", example)), {json_args({{"a", example}})}},
        {"an example, then a parameter", call(value("a", example) + b), {json_args({{"a", example}, {"b", "x"}})}},
        {"an example with the tool's own names", call(value("a", two)), {json_args({{"a", two}})}},
        {"a line, then a whole call", call(value("a", quote)), {json_args({{"a", quote}})}},
        {"an opening line alone", call(value("a", open) + b), {json_args({{"a", open}, {"b", "x"}})}},
        {"a parameter the tool does not have", call(value("a", "1y") + value("c", "z")), {json_args({{"a", "1y"}, {"c", "z"}})}},
        {"closed twice", call(value("a", "1y\n</parameter>") + b), {json_args({{"a", "1y"}, {"b", "x"}})}},
        {"text after the last value", call(value("a", "1y") + "stray\n"), {json_args({{"a", "1y"}})}},
        {"text between two parameters", call(value("a", "1y") + ",\n" + b), {json_args({{"a", "1y"}, {"b", "x"}})}},
        {"a misspelt next parameter", call(value("a", "1y") + "<parameter name=\"b\">\nx\n</parameter>\n"), {json_args({{"a", "1y"}})}},
        {"text for </function>, then a second call", "<tool_call>\n<function=w>\n" + value("a", "1y") + "Done.\n</tool_call>\n" + call(b), {json_args({{"a", "1y"}}), json_args({{"b", "x"}})}}};
    for (const Case &c : cases)
      for (const size_t step : {size_t{1}, size_t{9}, c.reply.size()}) {
        auto parser = text::open_chat_format("qwen4")->parser(false, &tools);
        std::vector<text::Delta> d;
        for (size_t i = 0; i < c.reply.size(); i += step) parser->feed(std::string_view(c.reply).substr(i, step), d);
        parser->finish(d);
        std::vector<std::string> got;
        std::string all;
        for (const auto &x : d)
          if (x.kind == text::Delta::tool_args) got.push_back(x.text), all += x.text;
        check(got == c.args, std::string("qwen4 parser, a </parameter> line in a value: ") + c.what + " (pieces of " + std::to_string(step) + "): " + all);
      }
  }
  check(text::open_chat_format("qwen4")->segmented() && !text::open_chat_format("qwen38")->segmented(), "qwen4 is the segmented format");
  {
    const char *tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp ? tmp : "/tmp") + "/xenithium-chat-XXXXXX";
    if (::mkdtemp(tmpl.data())) {
      const std::string dir = tmpl;
      std::ofstream(dir + "/chat_template.jinja") << "{{ messages[0].content }}";
      std::string note;
      auto f = text::open_chat_format("qwen4", dir, "auto", &note);
      json::Value msgs;
      json::parse(R"([{"role": "user", "content": "<think>"}])", msgs);
      text::ChatOptions opt;
      std::vector<text::PromptSegment> segs;
      std::string err;
      check(f && f->render_segments(msgs, nullptr, opt, segs, err) && segs.size() > 4 && !segs[4].special && segs[4].text == "<think>",
            "qwen4 auto keeps the built-in renderer beside a chat template (" + note + ")");
      std::remove((dir + "/chat_template.jinja").c_str());
      ::rmdir(dir.c_str());
    }
  }
  // The checkpoint's compatibility template through the Jinja interpreter: the same text as the encoder (its errors are
  // its own raise_exception messages).
  if (!model.empty()) {
    std::string note;
    auto jf = text::open_chat_format("qwen4", model, "jinja", &note);
    if (check(jf != nullptr, "qwen4 jinja: " + note)) {
      std::printf("chat: qwen4 jinja: %s\n", note.c_str());
      for (const auto &c : golden.get_array("render")->arr) {
        json::Value cc = c;
        cc.set("name", json::Value::string("jinja-qwen4/" + *c.get_string("name")));
        cc.set("error_exact", json::Value::boolean(false));
        const int before = g_failures;
        render_case(*jf, cc);
        ++n.jinja;
        n.jinja_same += g_failures == before;
      }
    }
  }
  return n;
}

}  // namespace

int main(int argc, char **argv) {
  std::string path = default_golden("chat_golden.json");
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-v") g_verbose = true;
    else path = a;
  }
  json::Value golden;
  if (!load_golden(path, golden)) return 2;
  auto fmt = text::open_chat_format("qwen38");
  if (!check(fmt != nullptr, "open_chat_format(qwen38)")) return 1;
  {
    std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/muse-tool-XXXXXX";
    if (check(::mkdtemp(dir.data()) != nullptr, "Muse tool template directory")) {
      std::ofstream(dir + "/chat_template.jinja")
          << "{% for message in messages %}{% for part in message.content %}{{ part.type }};{% endfor %}{% endfor %}";
      std::string note, out, err;
      auto f = text::open_chat_format("muse_glimmer", dir, "jinja", &note);
      json::Value msgs;
      json::parse(R"([{"role":"tool","tool_call_id":"test","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"a"}},{"type":"text","text":"b"},{"type":"image_url","image_url":{"url":"b"}}]}])", msgs);
      text::ChatOptions opt;
      opt.images = opt.muse_media = true;
      check(f && f->render(msgs, nullptr, opt, out, err) && out == "text;image;text;image;", "Muse tool image order: " + note);
      std::remove((dir + "/chat_template.jinja").c_str());
      ::rmdir(dir.c_str());
    }
  }

  const auto &render = golden.get_array("render")->arr;
  const auto &parser = golden.get_array("parser")->arr;
  for (const auto &c : render) {
    // deliberate deviation from the reference renderer: this server accepts the Responses API's
    // input_text / output_text parts as text (the acceptance is covered in test_server.cpp); the
    // golden case pins the reference's rejection of them, so it is skipped here.
    if (*c.get_string("name") == "list_content_parts") continue;
    render_case(*fmt, c);
  }
  for (const auto &c : parser) parser_case(*fmt, c);
  g_no_tool_calls = false;
  recovery_cases(*fmt);
  muse_cases();

  // The bool overload is the schema-less form: same parse, arguments left as strings.
  {
    auto p = fmt->parser(true, true);
    std::vector<text::Delta> d;
    p->feed("r</think><tool_call><function=f><parameter=n>\n5\n</parameter></function></tool_call>", d);
    p->finish(d);
    check(d.size() == 3 && d[1].kind == text::Delta::tool_start && d[1].text == "f" &&
              d[2].text == "{\"n\": \"5\"}" && p->tool_calls() == 1,
          "parser(thinking, bool): untyped arguments");
  }

  // Nanbeige4.3 (arch llama): its template's renders (the parser is the same as above).
  size_t nb_render = 0;
  {
    json::Value nb;
    auto fmt_nb = text::open_chat_format("llama");
    if (check(fmt_nb != nullptr, "open_chat_format(llama)") && load_golden(default_golden("chat_golden_nanbeige.json"), nb)) {
      const auto &r = nb.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_nb, c);
      nb_render = r.size();
    } else {
      check(false, "chat_golden_nanbeige.json");
    }
  }

  // Recursive Flint (arch flint): its template's renders and its own (GLM-4.7-style) parser.
  size_t fl_render = 0, fl_parser = 0;
  {
    json::Value fl;
    auto fmt_fl = text::open_chat_format("flint");
    if (check(fmt_fl != nullptr, "open_chat_format(flint)") && load_golden(default_golden("chat_golden_flint.json"), fl)) {
      check(fmt_fl->exclude_tools_on_none(), "flint: tool_choice none renders no tools");
      const auto &r = fl.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_fl, c);
      const auto &pc = fl.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_fl, c);
      fl_render = r.size(), fl_parser = pc.size();
    } else {
      check(false, "chat_golden_flint.json");
    }
  }

  // GLM-5.3-Flash (arch glm53): llama.cpp's renders of its template, its parser (GLM-4.7-style, reasoning always open),
  // and the Jinja renderer over the same template (tests/data/glm53_chat_template.jinja) against the same renders.
  size_t glm_render = 0, glm_parser = 0;
  {
    json::Value gl;
    auto fmt_gl = text::open_chat_format("glm53");
    if (check(fmt_gl != nullptr, "open_chat_format(glm53)") && load_golden(default_golden("chat_golden_glm53.json"), gl)) {
      auto named = [](const json::Value &c, const std::string &prefix) {
        json::Value cc = c;
        cc.set("name", json::Value::string(prefix + *c.get_string("name")));
        return cc;
      };
      const auto &r = gl.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_gl, named(c, "glm53/"));
      const auto &pc = gl.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_gl, named(c, "glm53/"));
      glm_render = r.size(), glm_parser = pc.size();
      std::string note;
      auto jf = text::open_chat_format("glm53", "", default_golden("glm53_chat_template.jinja"), &note);
      if (check(jf != nullptr, "jinja glm53: " + note)) {
        for (const auto &c : r) render_case(*jf, named(c, "jinja-glm53/"));
      }
    } else {
      check(false, "chat_golden_glm53.json");
    }
  }

  // DeepSeek-V4.1-Flash (arch deepseek41): the Jinja renderer over its template (tests/data/deepseek41_chat_template.jinja)
  // against llama.cpp's renders, and its DSML parser. It has no built-in renderer.
  size_t ds_render = 0, ds_parser = 0;
  {
    json::Value ds;
    auto fmt_ds = text::open_chat_format("deepseek41");
    if (check(fmt_ds != nullptr, "open_chat_format(deepseek41)") && load_golden(default_golden("chat_golden_deepseek41.json"), ds)) {
      auto named = [](const json::Value &c, const std::string &prefix) {
        json::Value cc = c;
        cc.set("name", json::Value::string(prefix + *c.get_string("name")));
        return cc;
      };
      const auto &r = ds.get_array("render")->arr;
      std::string note;
      auto jf = text::open_chat_format("deepseek41", "", default_golden("deepseek41_chat_template.jinja"), &note);
      if (check(jf != nullptr, "jinja deepseek41: " + note)) {
        for (const auto &c : r) render_case(*jf, named(c, "jinja-deepseek41/"));
      }
      const auto &pc = ds.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_ds, named(c, "deepseek41/"));
      ds_render = r.size(), ds_parser = pc.size();
    } else {
      check(false, "chat_golden_deepseek41.json");
    }
  }

  // The Jinja renderer (text/jinja.hpp) over each checkpoint's own template against the same golden renders: the
  // interpreter's gate. A checkpoint that is not on this machine is skipped.
  size_t jinja_cases = 0;
  {
    const char *home = std::getenv("HOME");
    const std::string models = std::getenv("XENITHIUM_MODELS") ? std::getenv("XENITHIUM_MODELS") : std::string(home ? home : "") + "/models";
    const struct {
      const char *arch, *dir, *golden;
    } sets[] = {{"qwen38", "qwen38-w4a16", "chat_golden.json"},
                {"llama", "nanbeige43-33b-int4", "chat_golden_nanbeige.json"},
                {"flint", "flint-int4", "chat_golden_flint.json"}};
    for (const auto &st : sets) {
      const std::string dir = models + "/" + st.dir;
      std::ifstream probe(dir + "/tokenizer_config.json");
      if (!probe) {
        std::printf("chat: [SKIP] jinja %s: %s not present\n", st.arch, dir.c_str());
        continue;
      }
      std::string note;
      auto jf = text::open_chat_format(st.arch, dir, "jinja", &note);
      if (!check(jf != nullptr, std::string("jinja ") + st.arch + ": " + note)) continue;
      std::printf("chat: jinja %s: %s\n", st.arch, note.c_str());
      json::Value g;
      if (!load_golden(default_golden(st.golden), g)) continue;
      for (const auto &c : g.get_array("render")->arr) {
        json::Value cc = c;
        cc.set("name", json::Value::string(std::string("jinja-") + st.arch + "/" + *c.get_string("name")));
        render_case(*jf, cc);
        ++jinja_cases;
      }
    }
  }

  // Qwen4 (the arch-independent format of a qwen4_moe checkpoint); the tokenizer and the compatibility template come
  // from its folder: XENITHIUM_TOKENIZER_MODEL_QWEN4, else XENITHIUM_MODELS (~/models)/qwen4-35b-a3b-fp8 when present.
  Qwen4Counts q4;
  {
    json::Value g;
    const char *home = std::getenv("HOME");
    std::string model = std::getenv("XENITHIUM_TOKENIZER_MODEL_QWEN4") ? std::getenv("XENITHIUM_TOKENIZER_MODEL_QWEN4") : "";
    if (model.empty()) {
      const std::string d = (std::getenv("XENITHIUM_MODELS") ? std::string(std::getenv("XENITHIUM_MODELS")) : std::string(home ? home : "") + "/models") +
                            "/qwen4-35b-a3b-fp8";
      if (std::ifstream(d + "/config.json")) model = d;
    }
    if (load_golden(default_golden("chat_golden_qwen4.json"), g)) q4 = test_qwen4(g, model);
    else check(false, "chat_golden_qwen4.json");
  }

  // Mistral v15 (nemochonk) reasoning + parallel tool-call parser and multi-turn rendering.
  {
    auto mf = text::make_chat_format(text::ChatTemplate::mistral_v15);
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"web_search","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}}}}}])", tools);

    auto run_parse = [&](const std::string &raw, bool byte_by_byte, bool suppress, std::string &reas, std::string &cont,
                         std::vector<std::pair<std::string, std::string>> &calls) {
      reas.clear();
      cont.clear();
      calls.clear();
      auto p = suppress ? mf->parser_no_tool_calls(false) : mf->parser(false, &tools);
      std::vector<text::Delta> ds;
      if (byte_by_byte) {
        for (size_t i = 0; i < raw.size(); ++i) p->feed(std::string_view(raw).substr(i, 1), ds);
      } else {
        p->feed(raw, ds);
      }
      p->finish(ds);
      for (const auto &d : ds) {
        if (d.kind == text::Delta::reasoning) reas += d.text;
        else if (d.kind == text::Delta::content) cont += d.text;
        else if (d.kind == text::Delta::tool_start) calls.push_back({d.text, ""});
        else if (d.kind == text::Delta::tool_args && !calls.empty()) calls.back().second = d.text;
      }
    };

    const std::string multi =
        "[THINK]Need to search.[/THINK]"
        "[TOOL_CALLS]web_search[ARGS]{\"query\": \"q1\", \"limit\": 6}"
        "[TOOL_CALLS]web_search[ARGS]{\"query\": \"q2\", \"limit\": 6}";
    std::string r1, c1, r2, c2;
    std::vector<std::pair<std::string, std::string>> tc1, tc2;
    run_parse(multi, false, false, r1, c1, tc1);
    run_parse(multi, true, false, r2, c2, tc2);
    check(r1 == "Need to search." && c1.empty() && tc1.size() == 2 && tc1[0].first == "web_search" &&
              tc1[0].second == "{\"query\": \"q1\", \"limit\": 6}" && tc1[1].second == "{\"query\": \"q2\", \"limit\": 6}",
          "mistral_v15: parallel [TOOL_CALLS]name[ARGS]json");
    check(r1 == r2 && c1 == c2 && tc1 == tc2, "mistral_v15: streaming byte-by-byte == whole");

    // With [CALL_ID]
    run_parse("[TOOL_CALLS]web_search[CALL_ID]abc123[ARGS]{\"query\": \"id_test\", \"limit\": \"5\"}", true, false, r1, c1, tc1);
    check(tc1.size() == 1 && tc1[0].first == "web_search" && tc1[0].second == "{\"query\": \"id_test\", \"limit\": 5}",
          "mistral_v15: [CALL_ID] + schema int coercion");

    // Legacy JSON array format
    run_parse("[TOOL_CALLS][{\"name\": \"web_search\", \"arguments\": {\"query\": \"legacy\"}}]", true, false, r1, c1, tc1);
    check(tc1.size() == 1 && tc1[0].first == "web_search" && tc1[0].second == "{\"query\": \"legacy\"}",
          "mistral_v15: legacy JSON array fallback");

    // Suppressed (tool_choice none)
    run_parse("Hello[TOOL_CALLS]web_search[ARGS]{\"query\": \"x\"}", true, true, r1, c1, tc1);
    check(tc1.empty() && c1 == "Hello", "mistral_v15: tool_choice none drops calls");

    // Multi-turn render with assistant tool_calls + tool result
    json::Value msgs;
    json::parse(R"([
      {"role":"user","content":"Search news"},
      {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"news\"}"}}]},
      {"role":"tool","tool_call_id":"c1","content":"{\"hits\":[]}"}
    ])", msgs);
    std::string rendered, rerr;
    text::ChatOptions opt;
    check(mf->render(msgs, &tools, opt, rendered, rerr) &&
              rendered.find("[TOOL_CALLS]web_search[ARGS]{\"query\":\"news\"}</s>[TOOL_RESULTS]{\"hits\":[]}[/TOOL_RESULTS]") != std::string::npos,
          "mistral_v15: multi-turn assistant tool_calls + tool result render");

    // Image parts render as NemoChonk's [IMG] marker in its own special segment (message text stays data), concatenated
    // without separators as in mistral-common's v15 encoder. A quoted [IMG] in user text is never a marker.
    json::Value imgs;
    json::parse(R"([{"role":"user","content":[{"type":"text","text":"Compare"},{"type":"image_url","image_url":{"url":"a"}},{"type":"text","text":"now"}]}])", imgs);
    text::ChatOptions iopt;
    iopt.images = true;
    std::vector<text::PromptSegment> segs;
    std::string jerr, joined;
    const bool iok = mf->render_segments(imgs, nullptr, iopt, segs, jerr);
    for (const auto &s : segs) joined += s.text;
    int markers = 0, literal_markers = 0;
    for (const auto &s : segs) {
      if (s.text == "[IMG]" && s.special) ++markers;
      if (!s.special && s.text.find("[IMG]") != std::string::npos) ++literal_markers;
    }
    const std::string want =
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Compare[IMG]now[/INST]";
    check(iok && joined == want && markers == 1 && literal_markers == 0, "mistral_v15: image part renders [IMG] as a special token (markers " +
                                                                              std::to_string(markers) + "): " + joined);

    // A single trailing image after text is placed first for user and tool messages (mistral-common v15).
    json::Value trailing;
    json::parse(R"([{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"a"}}]}])", trailing);
    std::string trrender, trerr;
    check(mf->render(trailing, nullptr, iopt, trrender, trerr) &&
              trrender.find("[INST][IMG]Describe[/INST]") != std::string::npos,
          "mistral_v15: a trailing user image renders before its text");

    json::Value quoted;
    json::parse(R"([{"role":"user","content":"say [IMG] literally"}])", quoted);
    std::string qtext, qerr;
    std::vector<text::PromptSegment> qsegs;
    bool qmark = false;
    const bool qok = mf->render_segments(quoted, nullptr, iopt, qsegs, qerr);
    for (const auto &s : qsegs) {
      qtext += s.text;
      qmark |= s.special && s.text.find("[IMG]") != std::string::npos;
    }
    check(qok && qmark == false && qtext.find("[INST]say [IMG] literally[/INST]") != std::string::npos,
          "mistral_v15: a literal [IMG] in message text stays data, not a marker");

    json::Value timg;
    json::parse(R"([
      {"role":"user","content":"hi"},
      {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"x\"}"}}]},
      {"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":"a"}},{"type":"text","text":"after"}]}
    ])",
                timg);
    std::string trender, terr;
    check(mf->render(timg, nullptr, iopt, trender, terr) &&
              trender.find("[TOOL_RESULTS]before[IMG]after[/TOOL_RESULTS]") != std::string::npos,
          "mistral_v15: tool result keeps text and image parts in order");
    json::Value ttrail;
    json::parse(R"([{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"web_search","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"result"},{"type":"image_url","image_url":{"url":"a"}}]}])", ttrail);
    check(mf->render(ttrail, nullptr, iopt, trender, terr) &&
              trender.find("[TOOL_RESULTS][IMG]result[/TOOL_RESULTS]") != std::string::npos,
          "mistral_v15: a trailing tool result image renders before its text");
  }

  std::printf("chat: %zu render cases, %zu parser cases, %d leading-whitespace deviations; nanbeige43 %zu render cases; flint %zu render, %zu parser; "
              "glm53 %zu render (+ jinja), %zu parser; deepseek41 %zu jinja render, %zu parser; jinja %zu render cases\n",
              render.size(), parser.size(), g_deviations, nb_render, fl_render, fl_parser, glm_render, glm_parser, ds_render, ds_parser,
              jinja_cases);
  std::printf("chat: %d tool-call recovery cases\n", g_recovery);
  std::printf("chat: qwen4 %zu render cases (%zu with ids), %zu parser cases; its Jinja template %zu of %zu renders identical\n", q4.render, q4.ids,
              q4.parser, q4.jinja_same, q4.jinja);
  std::printf("chat: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
