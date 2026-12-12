// Host-only gate for the per-effort thinking budgets: an example table (minimal=512 ... max=12288, default=8192), the
// request fields clients send (reasoning_effort, the reasoning.effort alias, chat_template_kwargs.reasoning_effort,
// thinking_token_budget with vLLM's rules) and the table text of --thinking-budget-table. Every expectation is a rule
// of server/thinking_budget.hpp.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// Taken from b-line (nxtlvlyt/b-line); the thinking_token_budget checks follow vLLM's validate_thinking_token_budget.
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/server/thinking_budget.hpp"
#include "xenithium/util/json.hpp"

namespace sv = xenithium::server;
namespace json = xenithium::json;
namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
const char *kTable = "minimal=512,low=512,medium=2048,high=4096,xhigh=8192,max=12288,ultra=12288,default=8192";

json::Value parse(const std::string &body) {
  json::Value v;
  std::string err;
  if (!json::parse(body, v, &err)) {
    std::printf("bad json in gate: %s\n", err.c_str());
    ++g_failures;
  }
  return v;
}
int budget(const sv::ThinkingTable &t, const std::string &body, bool thinking_off = false) {
  return sv::thinking_budget_for(t, parse(body), thinking_off);
}
bool field_ok(const std::string &body) {
  std::string err;
  return sv::check_thinking_token_budget(parse(body), err);
}
}  // namespace

int main() {
  std::printf("== thinking-effort gate ==\n");
  sv::ThinkingTable t;
  std::string err;
  expect(sv::parse_thinking_table(kTable, t, err) && t.on, "the reference table parses");
  expect(t.by_effort.size() == 7 && t.def == 8192 && t.by_effort["minimal"] == 512 && t.by_effort["max"] == 12288, "7 efforts + default 8192");
  expect(sv::thinking_table_engine_default(t) == 8192, "engine-wide default = the table's default");

  struct C {
    const char *body;
    int want;
    const char *what;
  };
  const std::vector<C> cases = {
      {R"({"messages":[]})", 8192, "no effort sent -> default 8192"},
      {R"({"reasoning_effort":"minimal"})", 512, "minimal -> 512"},
      {R"({"reasoning_effort":"low"})", 512, "low -> 512"},
      {R"({"reasoning_effort":"medium"})", 2048, "medium -> 2048"},
      {R"({"reasoning_effort":"high"})", 4096, "high -> 4096"},
      {R"({"reasoning_effort":"xhigh"})", 8192, "xhigh -> 8192"},
      {R"({"reasoning_effort":"max"})", 12288, "max -> 12288"},
      {R"({"reasoning_effort":"ultra"})", 12288, "ultra -> 12288"},
      {R"({"reasoning_effort":" HIGH "})", 4096, "case and spaces are ignored"},
      {R"({"reasoning_effort":"weird"})", 8192, "an effort the table does not name -> default"},
      {R"({"reasoning_effort":"none"})", -1, "none -> no budget"},
      {R"({"reasoning_effort":"off"})", -1, "off -> no budget"},
      {R"({"reasoning_effort":"false"})", -1, "false -> no budget"},
      {R"({"reasoning_effort":"0"})", -1, "\"0\" -> no budget"},
      {R"({"reasoning_effort":0})", -1, "0 -> no budget"},
      {R"({"reasoning_effort":"disabled"})", -1, "disabled -> no budget"},
      {R"({"reasoning_effort":"auto"})", 8192, "auto = unset -> default"},
      {R"({"reasoning_effort":null})", 8192, "null = unset -> default"},
      {R"({"reasoning":{"effort":"medium"}})", 2048, "OpenRouter-style alias reasoning.effort=medium -> 2048"},
      {R"({"reasoning":{"effort":"Max"}})", 12288, "alias is lower-cased"},
      {R"({"reasoning":{"effort":"none"}})", -1, "alias none -> no budget"},
      {R"({"reasoning":{"effort":"bogus"}})", 8192, "alias with an unknown value is ignored -> default"},
      {R"({"reasoning":{"effort":"low"},"reasoning_effort":"high"})", 4096, "the top-level field wins over the alias"},
      {R"({"chat_template_kwargs":{"reasoning_effort":"low"}})", 512, "chat_template_kwargs.reasoning_effort=low -> 512"},
      {R"({"chat_template_kwargs":{"reasoning_effort":"off"}})", -1, "chat_template_kwargs effort off -> no budget"},
      {R"({"reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"low"}})", 4096, "top level beats kwargs"},
      {R"({"reasoning_effort":"high","thinking_token_budget":300})", 300, "the request's own thinking_token_budget wins"},
      {R"({"reasoning_effort":"high","thinking_token_budget":0})", 0, "an own budget of 0 is a budget"},
      {R"({"thinking_token_budget":-1})", -1, "-1 (unlimited) is no budget, whatever the table says"},
      {R"({"thinking_token_budget":null,"reasoning_effort":"low"})", 512, "a null own budget is unset: the table decides"},
      {R"({"reasoning":{"effort":"off"}})", -1, "alias off (Qwen4's own name) -> no budget"},
      {R"({"reasoning":{"effort":" OFF "}})", -1, "alias off, any case -> no budget"},
      {R"({"reasoning_effort":false})", -1, "the JSON false -> no budget"},
      {R"({"chat_template_kwargs":{"reasoning_effort":false}})", -1, "chat_template_kwargs effort false -> no budget"},
      {R"({"reasoning_effort":true})", 8192, "the JSON true is not an effort -> default"},
  };
  for (const C &c : cases) expect(budget(t, c.body) == c.want, std::string(c.what) + " (" + c.body + ")");
  expect(budget(t, R"({"reasoning_effort":"high"})", true) == -1, "enable_thinking=false -> no budget");
  expect(budget(t, R"({"thinking_token_budget":50})", true) == 50,
         "enable_thinking=false: the request's own budget is still passed (the engine ignores it: no open block)");

  // the request field as vLLM validates it (validate_thinking_token_budget): unset, an int >= 0, or -1
  expect(field_ok(R"({"messages":[]})") && field_ok(R"({"thinking_token_budget":null})"), "field: absent or null is fine");
  expect(field_ok(R"({"thinking_token_budget":0})") && field_ok(R"({"thinking_token_budget":1024})") && field_ok(R"({"thinking_token_budget":-1})"),
         "field: 0, a positive integer and -1 are fine");
  expect(!field_ok(R"({"thinking_token_budget":-2})"), "field: an integer below -1 is refused");
  expect(!field_ok(R"({"thinking_token_budget":1.5})") && !field_ok(R"({"thinking_token_budget":10.0})"), "field: a float is refused");
  expect(!field_ok(R"({"thinking_token_budget":true})") && !field_ok(R"({"thinking_token_budget":"100"})"), "field: a boolean and a string are refused");
  std::string why;
  expect(!sv::check_thinking_token_budget(parse(R"({"thinking_token_budget":-7})"), why) && why.find("thinking_token_budget") != std::string::npos,
         "field: the refusal names the field");

  sv::ThinkingTable nodef;
  expect(sv::parse_thinking_table("low=100,high=900", nodef, err) && nodef.def == -1 && sv::thinking_table_engine_default(nodef) == 900,
         "no default entry: engine default = the largest entry");
  expect(budget(nodef, R"({"reasoning_effort":"low"})") == 100 && budget(nodef, R"({"messages":[]})") == -1 &&
             budget(nodef, R"({"reasoning_effort":"max"})") == -1,
         "no default entry: unlisted / unsent efforts get no budget");
  sv::ThinkingTable dash;
  expect(sv::parse_thinking_table("low=-1,default=64", dash, err) && budget(dash, R"({"reasoning_effort":"low"})") == -1,
         "an entry of -1 = no budget for that effort");
  sv::ThinkingTable empty;
  expect(sv::parse_thinking_table("", empty, err) && !empty.on && budget(empty, R"({"reasoning_effort":"low"})") == -1, "an empty table is off");
  sv::ThinkingTable badt;
  expect(!sv::parse_thinking_table("low", badt, err) && !err.empty(), "a malformed entry is refused");
  expect(!sv::parse_thinking_table("low=abc", badt, err), "a non-number is refused");
  expect(!sv::parse_thinking_table("low=-5", badt, err), "-5 is refused");
  expect(!sv::parse_thinking_table("=5", badt, err), "an entry without an effort name is refused");

  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
