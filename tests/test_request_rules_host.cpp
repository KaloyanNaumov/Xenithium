// xenithium-test-request-rules-host: what a request's fields turn into, through the real server over the scripted stub
// engine: effort words, the Messages API's reasoning cap and this server's own fields, the schema of
// tool_choice "required", seeds of several choices, a call the output ends inside of, argument types behind a $ref, the
// call ids of a Responses stream.
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "byte_tokenizer.hpp"
#include "xenithium/core/stub_engine.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/util/http.hpp"

using namespace xenithium;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

// The stub with every submit's parameters kept.
struct Recorder final : core::Engine {
  explicit Recorder(core::StubEngine &s) : stub(s) {}
  core::StubEngine &stub;
  std::mutex mu;
  std::vector<core::SamplingParams> sampling;
  void start(core::EventSink *sink) override { stub.start(sink); }
  void stop() override { stub.stop(); }
  void submit(uint64_t id, std::vector<int32_t> prompt, const core::SamplingParams &p) override {
    {
      std::lock_guard<std::mutex> lk(mu);
      sampling.push_back(p);
    }
    stub.submit(id, std::move(prompt), p);
  }
  void cancel(uint64_t id) override { stub.cancel(id); }
  core::Stats stats() const override { return stub.stats(); }
  const core::ModelInfo &model() const override { return stub.model(); }
  bool ready() const override { return stub.ready(); }
};

struct Fixture {
  text::Tokenizer tok;
  std::unique_ptr<text::ChatFormat> chat;
  std::unique_ptr<core::StubEngine> stub;
  std::unique_ptr<Recorder> rec;
  std::unique_ptr<server::Server> srv;
  std::thread th;
  std::string base;

  Fixture(const std::string &dir, const char *format, const std::string &script) {
    std::string err;
    if (!tok.load(dir, err)) std::printf("tokenizer: %s\n", err.c_str()), std::exit(1);
    chat = text::open_chat_format(format);
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 8192;
    sc.script = tok.encode(script);
    sc.script.push_back(byte_tokenizer::kEos);
    sc.eos_ids = {byte_tokenizer::kEos};
    sc.step_ms = 0.2;
    sc.tokens_per_step = 3;
    sc.slots = 4;
    stub = std::make_unique<core::StubEngine>(sc);
    rec = std::make_unique<Recorder>(*stub);
    server::Config cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.sse_keepalive_ms = 0;
    cfg.eos_ids = {byte_tokenizer::kEos};
    cfg.cjk_mask = true;
    cfg.cjk_mask_default = text::han::Mode::automatic;
    cfg.cjk_mask_set = std::make_shared<const text::han::Mask>(text::han::build(tok, tok.vocab_size()));
    srv = std::make_unique<server::Server>(cfg, *rec, tok, chat.get());
    if (!srv->listen(err)) std::printf("listen: %s\n", err.c_str()), std::exit(1);
    rec->start(srv->sink());
    base = "http://127.0.0.1:" + std::to_string(srv->port());
    th = std::thread([this] { srv->run(); });
  }
  ~Fixture() {
    srv->stop();
    th.join();
    rec->stop();
  }
  json::Value post(const std::string &path, const std::string &body, int &status) const {
    const http::Response r = http::request("POST", base + path, body, 30);
    status = r.status;
    json::Value v;
    json::parse(r.body, v);
    return v;
  }
  // the parameters of the requests one body submits
  std::vector<core::SamplingParams> submitted(const std::string &path, const std::string &body, int &status) {
    {
      std::lock_guard<std::mutex> lk(rec->mu);
      rec->sampling.clear();
    }
    post(path, body, status);
    std::lock_guard<std::mutex> lk(rec->mu);
    return rec->sampling;
  }
};

const std::string kUser = R"("messages":[{"role":"user","content":"hi"}],"max_tokens":8)";

void effort_words(const std::string &dir) {
  for (const char *format : {"qwen38", "qwen4"}) {
    Fixture f(dir, format, "ok");
    for (const char *word : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
      int chat = 0, kwargs = 0;
      f.post("/v1/chat/completions", "{" + kUser + ",\"reasoning_effort\":\"" + word + "\"}", chat);
      expect(chat == 200, std::string(format) + ": reasoning_effort " + word + " is served (" + std::to_string(chat) + ")");
      if (std::string(word) == "none") continue;
      f.post("/v1/chat/completions", "{" + kUser + ",\"chat_template_kwargs\":{\"reasoning_effort\":\"" + word + "\"}}", kwargs);
      expect(kwargs == 200, std::string(format) + ": ... and in chat_template_kwargs (" + std::to_string(kwargs) + ")");
    }
    int bad = 0;
    f.post("/v1/chat/completions", "{" + kUser + ",\"reasoning_effort\":\"lots\"}", bad);
    expect(bad == 400, std::string(format) + ": an unknown word is still a 400");
  }
}

void messages_fields(const std::string &dir) {
  Fixture f(dir, "qwen38", "ok");
  int st = 0;
  const auto budget = [&](const std::string &extra) {
    const auto p = f.submitted("/v1/messages", "{" + kUser + extra + "}", st);
    return p.size() == 1 ? p[0].thinking_budget : -99;
  };
  expect(budget(R"(,"thinking":{"type":"enabled","budget_tokens":1024})") == 1024 && st == 200, "messages: budget_tokens is the reasoning budget");
  expect(budget(R"(,"thinking":{"type":"enabled","budget_tokens":1024},"thinking_token_budget":7)") == 7, "messages: the request's own thinking_token_budget wins");
  expect(budget("") == -2 && budget(R"(,"thinking":{"type":"disabled"})") == -2, "messages: no cap sent, the server's default");
  auto p = f.submitted("/v1/messages", "{" + kUser + R"(,"cjk_mask":false,"xen_speculative":false})", st);
  expect(p.size() == 1 && !p[0].cjk_mask && !p[0].speculative, "messages: cjk_mask and xen_speculative are read");
  p = f.submitted("/v1/messages", "{" + kUser + R"(,"vllm_xargs":{"cjk_mask":false}})", st);
  expect(p.size() == 1 && !p[0].cjk_mask, "messages: ... and vllm_xargs");
  p = f.submitted("/v1/messages", "{" + kUser + "}", st);
  expect(p.size() == 1 && p[0].cjk_mask, "messages: without them the mask is on");
}

void required_calls(const std::string &dir) {
  Fixture f(dir, "qwen38", "ok");
  // two tools that each define an "Item", one in the older spelling, and one whose schema refers to itself
  const std::string body = "{" + kUser + R"(,"chat_template_kwargs":{"enable_thinking":false},"tool_choice":"required","tools":[
    {"type":"function","function":{"name":"buy","parameters":{"type":"object","properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],"$defs":{"Item":{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"]}}}}},
    {"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],"$defs":{"Item":{"type":"object","properties":{"text":{"type":"integer"}},"required":["text"]}}}}},
    {"type":"function","function":{"name":"old","parameters":{"type":"object","properties":{"item":{"$ref":"#/definitions/Item"}},"required":["item"],"definitions":{"Item":{"type":"boolean"}}}}},
    {"type":"function","function":{"name":"tree","parameters":{"type":"object","properties":{"v":{"type":"integer"},"child":{"$ref":"#"}},"required":["v"]}}}]})";
  int st = 0;
  const auto p = f.submitted("/v1/chat/completions", body, st);
  expect(st == 200 && p.size() == 1 && p[0].constraint, "required: the four tools compile (" + std::to_string(st) + ")");
  if (p.size() != 1 || !p[0].constraint) return;
  const auto takes = [&](const char *doc) {
    const auto w = text::walk_constraint(*p[0].constraint, f.tok.encode(doc));
    return w.first_rejected < 0 && w.complete;
  };
  expect(takes(R"([{"name":"buy","parameters":{"item":{"sku":"a"}}}])") && !takes(R"([{"name":"buy","parameters":{"item":{"text":1}}}])"), "required: the first tool keeps its own Item");
  expect(takes(R"([{"name":"note","parameters":{"item":{"text":1}}}])") && !takes(R"([{"name":"note","parameters":{"item":{"sku":"a"}}}])"), "required: the second tool keeps its own Item");
  expect(takes(R"([{"name":"old","parameters":{"item":true}}])"), "required: definitions are found too");
  expect(takes(R"([{"name":"tree","parameters":{"v":1,"child":{"v":2}}}])"), "required: \"#\" is the tool's schema, not the list of calls");
}

void seeds(const std::string &dir) {
  Fixture f(dir, "qwen38", "ok");
  int st = 0;
  auto p = f.submitted("/v1/chat/completions", "{" + kUser + R"(,"n":3,"seed":42})", st);
  std::set<uint64_t> seen;
  for (const auto &x : p) seen.insert(x.seed);
  expect(p.size() == 3 && seen.size() == 3 && p[0].seed == 42, "n with a seed: each choice draws on its own, the first as alone");
}

// The calls and the text of a chat reply.
std::string reply_of(const json::Value &v) {
  const json::Value *c = v.get_array("choices");
  const json::Value *m = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
  if (!m) return "no message";
  std::string s;
  if (const json::Value *calls = m->get_array("tool_calls"))
    for (const auto &x : calls->arr) s += *x.get_object("function")->get_string("name") + *x.get_object("function")->get_string("arguments") + ";";
  return s + "|" + (m->get_string("content") ? *m->get_string("content") : "") + "|" + (c->arr[0].get_string("finish_reason") ? *c->arr[0].get_string("finish_reason") : "");
}

void tool_calls(const std::string &dir) {
  const std::string tools = R"(,"chat_template_kwargs":{"enable_thinking":false},"tools":[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},
    "content":{"type":"string"},"filter":{"$ref":"#/$defs/Filter"}},"required":["path","content"],"$defs":{"Filter":{"type":"object","properties":{"a":{"type":"integer"}}}}}}}])";
  const std::string user = R"("messages":[{"role":"user","content":"hi"}])";
  int st = 0;
  {
    Fixture f(dir, "qwen38", "<tool_call>\n<function=write>\n<parameter=path>\n/a\n</parameter>\n<parameter=content>\nhalf of it and a STOP here\n</parameter>\n</function>\n</tool_call>");
    const std::string cut = reply_of(f.post("/v1/chat/completions", "{" + user + tools + R"(,"max_tokens":90})", st));
    expect(cut.starts_with("|<tool_call>\n<function=write>") && cut.ends_with("|length"), "a call max_tokens cuts is text (" + cut + ")");
    const std::string stopped = reply_of(f.post("/v1/chat/completions", "{" + user + tools + R"(,"stop":["STOP"],"max_tokens":400})", st));
    expect(stopped.starts_with("|<tool_call>\n<function=write>") && stopped.ends_with("|stop"), "a call a stop string cuts is text, finish stop (" + stopped + ")");
    const std::string whole = reply_of(f.post("/v1/chat/completions", "{" + user + tools + R"(,"max_tokens":400})", st));
    expect(whole == "write{\"path\": \"/a\", \"content\": \"half of it and a STOP here\"};||tool_calls", "the whole call is a call (" + whole + ")");
  }
  Fixture f(dir, "qwen38",
            "<tool_call>\n<function=write>\n<parameter=path>\n/a\n</parameter>\n<parameter=content>\n{\"x\": 1}\n</parameter>\n<parameter=filter>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call>");
  const std::string typed = reply_of(f.post("/v1/chat/completions", "{" + user + tools + R"(,"max_tokens":400})", st));
  expect(typed == "write{\"path\": \"/a\", \"content\": \"{\\\"x\\\": 1}\", \"filter\": {\"a\": 1}};||tool_calls", "an argument behind a $ref has its schema's type (" + typed + ")");
  {  // a schema whose references multiply is looked at for a bounded time
    std::string defs;
    for (int i = 0; i < 16; ++i) {
      defs += std::string(i ? "," : "") + "\"a" + std::to_string(i) + "\":{\"anyOf\":[";
      for (int w = 0; w < 8; ++w) defs += std::string(w ? "," : "") + "{\"$ref\":\"#/$defs/a" + std::to_string((i + 1) % 16) + "\"}";
      defs += "]}";
    }
    const std::string many = R"(,"chat_template_kwargs":{"enable_thinking":false},"tools":[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"filter":{"$ref":"#/$defs/a0"}},"$defs":{)" +
                             defs + "}}}}]";
    const std::string r = reply_of(f.post("/v1/chat/completions", "{" + user + many + R"(,"max_tokens":400})", st));
    expect(st == 200 && r.starts_with("write{"), "references that multiply do not stall the reply (" + r.substr(0, 60) + ")");
  }
  // the Responses stream: the calls of response.completed carry the ids the stream sent
  const http::Response s = http::request("POST", f.base + "/v1/responses",
                                         R"({"stream":true,"input":"hi","reasoning":{"effort":"none"},"tools":[{"type":"function","name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}]})", 30);
  std::string sent, completed;
  for (size_t at = 0; (at = s.body.find("data: ", at)) != std::string::npos; at += 6) {
    json::Value e;
    if (!json::parse(s.body.substr(at + 6, s.body.find("\n\n", at) - at - 6), e)) continue;
    const std::string *type = e.get_string("type");
    const auto ids = [](const json::Value &it) { return *it.get_string("call_id") + " " + *it.get_string("id") + ";"; };
    if (type && *type == "response.output_item.done")
      if (const json::Value *it = e.get_object("item"); it && it->get_string("type") && *it->get_string("type") == "function_call") sent += ids(*it);
    if (type && *type == "response.completed")
      for (const auto &it : e.get_object("response")->get_array("output")->arr)
        if (it.get_string("type") && *it.get_string("type") == "function_call") completed += ids(it);
  }
  expect(!sent.empty() && sent == completed, "responses: response.completed repeats the streamed call ids (" + sent + " / " + completed + ")");
}

}  // namespace

int main() {
  const std::string dir = byte_tokenizer::write_tokenizer_dir("request-rules");
  effort_words(dir);
  messages_fields(dir);
  required_calls(dir);
  seeds(dir);
  tool_calls(dir);
  std::filesystem::remove_all(dir);
  std::printf("%d failures\n", g_failures);
  return g_failures ? 1 : 0;
}
