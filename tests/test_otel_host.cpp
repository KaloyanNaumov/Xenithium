// Host-only gate for request tracing over OpenTelemetry (--otlp-traces-endpoint, server/otel.hpp).
//
//   traceparent: the W3C header's valid forms, the invalid ones (version ff, upper case, zero ids, wrong lengths, bad
//     separators), a later version with extra fields, an absent header, tracestate riding with a valid parent only;
//   span assembly from a fake request record: the attribute names and values, the parent's ids or a new trace, a
//     generator that gives zeros, what is left out, the error status; no text in a span;
//   the wire: one OTLP request with two spans against a golden of each form. The protobuf golden's bytes are what the
//     official opentelemetry-proto classes write for that message; the JSON golden parses to the same message;
//   the endpoint and protocol text: http only, a missing path gets /v1/traces, grpc refused with its reason;
//   the exporter: a full queue drops and counts without blocking the caller while a send is stuck, batches split at the
//     batch size, a failing sender counts what it lost and the thread keeps going, stop() sends what is queued;
//   the exit: stop() has one limit for all that is left, and a receiver that never answers does not hold it past it;
//   the server end to end over a socket with the stub engine: a request with a traceparent sends one span parented on it
//     (its usage, ids and times as the response says), a malformed header starts a new trace, a "not sampled" parent sends
//     none and is counted, /metrics has the exporter's counters only when it is on, protobuf is the default body, the
//     other generation endpoints send theirs, a local OTLP receiver gets a span over the default sender, and with no
//     endpoint nothing is sent.
// No GPU, no collector, no network: the sender is a function.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/request_facts.hpp"
#include "xenithium/core/stub_engine.hpp"
#include "xenithium/server/otel.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace otel = xenithium::server::otel;
namespace json = xenithium::json;
namespace core = xenithium::core;
namespace text = xenithium::text;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

std::string hex(const std::string &b) {
  static const char d[] = "0123456789abcdef";
  std::string s;
  for (const unsigned char c : b) {
    s += d[c >> 4];
    s += d[c & 15];
  }
  return s;
}

template <size_t N>
std::array<uint8_t, N> arr(const char *h) {
  std::array<uint8_t, N> a{};
  for (size_t i = 0; i < N; ++i) {
    const auto nib = [&](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    a[i] = static_cast<uint8_t>(nib(h[2 * i]) << 4 | nib(h[2 * i + 1]));
  }
  return a;
}

// ---------------------------------------------------------------- traceparent

void test_traceparent() {
  otel::TraceContext t;
  const std::string good = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
  expect(otel::parse_traceparent(good, t) && hex(std::string(t.trace_id.begin(), t.trace_id.end())) == "0af7651916cd43dd8448eb211c80319c" &&
             hex(std::string(t.parent_id.begin(), t.parent_id.end())) == "b7ad6b7169203331" && t.flags == 1 && t.sampled(),
         "traceparent: the W3C example reads to its ids, flags 01 = sampled");
  expect(otel::parse_traceparent("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-00", t) && !t.sampled(), "traceparent: flags 00 = not sampled");
  expect(otel::parse_traceparent("  " + good + " \t", t), "traceparent: surrounding blanks are trimmed");
  expect(otel::parse_traceparent("01-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01-extra-fields", t),
         "traceparent: a later version may carry more fields after the four");
  const char *bad[] = {
      "",
      "garbage",
      "ff-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",         // version ff
      "00-0AF7651916CD43DD8448EB211C80319C-b7ad6b7169203331-01",         // upper case
      "00-00000000000000000000000000000000-b7ad6b7169203331-01",         // zero trace id
      "00-0af7651916cd43dd8448eb211c80319c-0000000000000000-01",         // zero parent id
      "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331",            // no flags
      "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01-more",    // version 00 is exactly 55 bytes
      "00-0af7651916cd43dd8448eb211c80319-b7ad6b7169203331-01",          // short trace id
      "00_0af7651916cd43dd8448eb211c80319c_b7ad6b7169203331_01",         // separators
      "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-0g",         // flags not hex
      "01-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01extra",    // a later version: the fifth field starts with '-'
  };
  bool all_refused = true;
  for (const char *b : bad) {
    otel::TraceContext u;
    if (otel::parse_traceparent(b, u)) {
      all_refused = false;
      std::printf("  accepted: %s\n", b);
    }
  }
  expect(all_refused, "traceparent: version ff, upper case, zero ids, a short or long field, bad separators, bad flags and an empty header are refused");
  otel::TraceContext u;
  u.flags = 7;
  expect(!otel::parse_traceparent("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-zz", u) && u.flags == 7, "traceparent: a refused header leaves the context untouched");

  const std::string state = "vendor=x,other=y", valid = good;
  otel::TraceContext c;
  expect(otel::trace_context_of(nullptr, &state, c) == otel::ParentKind::none, "traceparent: no header = none (the request starts a trace of its own)");
  const std::string junk = "nope";
  expect(otel::trace_context_of(&junk, &state, c) == otel::ParentKind::invalid, "traceparent: an unreadable header = invalid, not an error");
  c = {};
  expect(otel::trace_context_of(&valid, &state, c) == otel::ParentKind::parent && c.state == state, "traceparent: tracestate rides with a valid parent");
  c = {};
  expect(otel::trace_context_of(&valid, nullptr, c) == otel::ParentKind::parent && c.state.empty(), "traceparent: no tracestate, none passed");
  const std::string huge(513, 'a');
  c = {};
  expect(otel::trace_context_of(&valid, &huge, c) == otel::ParentKind::parent && c.state.empty(), "traceparent: a tracestate over the spec's 512 bytes is dropped, the parent kept");
}

// ---------------------------------------------------------------- span assembly

const otel::Attr *find(const otel::Span &s, const char *key) {
  for (const otel::Attr &a : s.attrs)
    if (a.key == key) return &a;
  return nullptr;
}
double dbl(const otel::Span &s, const char *k, double missing = -1) {
  const otel::Attr *a = find(s, k);
  return a && std::holds_alternative<double>(a->value) ? std::get<double>(a->value) : missing;
}
int64_t i64(const otel::Span &s, const char *k, int64_t missing = -1) {
  const otel::Attr *a = find(s, k);
  return a && std::holds_alternative<int64_t>(a->value) ? std::get<int64_t>(a->value) : missing;
}
std::string str(const otel::Span &s, const char *k) {
  const otel::Attr *a = find(s, k);
  return a && std::holds_alternative<std::string>(a->value) ? std::get<std::string>(a->value) : std::string("<none>");
}
bool near(double a, double b) { return a - b < 1e-9 && b - a < 1e-9; }

// Submitted at an arbitrary point of the monotonic clock: queued 250 ms, first token at 750 ms, last at 2250 ms, done at 2500 ms.
xenithium::server::RequestClock::time_point at_ms(int ms) {
  return xenithium::server::RequestClock::time_point{} + std::chrono::seconds(100) + std::chrono::milliseconds(ms);
}

otel::RequestTrace fake_request() {
  otel::RequestTrace r;
  r.request_id = "chatcmpl-0123";
  r.model = "test-model";
  r.clock.submitted = at_ms(0);
  r.clock.first_token = at_ms(750);
  r.clock.last_token = at_ms(2250);
  r.clock.queue_s = 0.25;
  r.clock.prompt_tokens = 120;
  r.clock.cached_tokens = 64;
  r.clock.completion_tokens = 48;
  r.clock.steps = 20;
  r.clock.drafted_tokens = 60;
  r.clock.accepted_tokens = 28;
  r.finished = at_ms(2500);
  r.end_unix_ns = 1'700'000'002'500'000'000ull;
  r.temperature = 0.6;
  r.top_p = 0.95;
  r.max_tokens = 256;
  r.n = 1;
  r.finish = "stop";
  return r;
}

otel::RandomFill counting_fill() {
  auto n = std::make_shared<uint8_t>(0);
  return [n](uint8_t *p, size_t len) {
    for (size_t i = 0; i < len; ++i) p[i] = static_cast<uint8_t>(++*n);
  };
}

void test_span() {
  otel::RequestTrace r = fake_request();
  otel::Span s = otel::build_span(r, counting_fill());
  expect(s.name == "llm_request" && s.kind == 2 && !s.error && !s.has_parent, "span: named llm_request, kind SERVER, no parent without a traceparent");
  expect(s.trace_id[0] == 1 && s.trace_id[15] == 16 && s.span_id[0] == 17 && s.span_id[7] == 24, "span: a new trace takes its ids from the generator");
  expect(s.end_ns == r.end_unix_ns && s.start_ns == r.end_unix_ns - 2'500'000'000ull, "span: ends when the request did, starts e2e before");
  expect(near(dbl(s, "gen_ai.latency.time_to_first_token"), 0.75) && near(dbl(s, "gen_ai.latency.e2e"), 2.5) && near(dbl(s, "gen_ai.latency.time_in_queue"), 0.25),
         "span: gen_ai.latency.time_to_first_token / e2e / time_in_queue in seconds");
  expect(near(dbl(s, "gen_ai.latency.time_in_model_prefill"), 0.5) && near(dbl(s, "gen_ai.latency.time_in_model_decode"), 1.5) &&
             near(dbl(s, "gen_ai.latency.time_in_model_inference"), 2.0),
         "span: prefill = first token - admission, decode = last token - first token, inference = last token - admission");
  expect(i64(s, "gen_ai.usage.prompt_tokens") == 120 && i64(s, "gen_ai.usage.completion_tokens") == 48 && i64(s, "gen_ai.usage.input_tokens") == 120 &&
             i64(s, "gen_ai.usage.output_tokens") == 48 && str(s, "gen_ai.request.id") == "chatcmpl-0123",
         "span: the token usage under both spellings, and gen_ai.request.id");
  expect(near(dbl(s, "gen_ai.request.temperature"), 0.6) && near(dbl(s, "gen_ai.request.top_p"), 0.95) && i64(s, "gen_ai.request.max_tokens") == 256 &&
             i64(s, "gen_ai.request.n") == 1,
         "span: gen_ai.request.temperature / top_p / max_tokens / n");
  expect(str(s, "gen_ai.request.model") == "test-model" && str(s, "gen_ai.response.model") == "test-model", "span: the model's name under gen_ai.request.model and gen_ai.response.model");
  expect(str(s, "xenithium.finish_reason") == "stop" && i64(s, "xenithium.steps") == 20 && i64(s, "xenithium.prefix_cache.hit_tokens") == 64 &&
             i64(s, "xenithium.spec.drafted_tokens") == 60 && i64(s, "xenithium.spec.accepted_tokens") == 28,
         "span: xenithium.* carry the finish, the steps, the prefix-cache hit tokens and the draft counts");

  bool texty = false;
  for (const otel::Attr &a : s.attrs)
    if (const auto *v = std::get_if<std::string>(&a.value); v && v->size() > 40) texty = true;
  expect(!texty, "span: no attribute holds a body of text (strings are ids, names and a finish reason)");

  otel::RequestTrace p = fake_request();
  p.temperature = 0, p.top_p = 0, p.max_tokens = 0, p.clock.drafted_tokens = 0, p.clock.accepted_tokens = 0;
  p.clock.first_token.reset(), p.clock.last_token.reset(), p.clock.queue_s.reset();
  p.finish = "error";
  otel::TraceContext tc;
  expect(otel::parse_traceparent("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01", tc), "span: the parent used below reads");
  tc.state = "vendor=x";
  p.parent = tc;
  otel::Span q = otel::build_span(p, counting_fill());
  expect(q.has_parent && q.trace_id == tc.trace_id && q.parent_span_id == tc.parent_id && q.trace_state == "vendor=x" && q.span_id != tc.parent_id,
         "span: parented on the request's traceparent: its trace id, its parent span id, its tracestate, a span id of its own");
  expect(!find(q, "gen_ai.request.temperature") && !find(q, "gen_ai.request.top_p") && !find(q, "gen_ai.request.max_tokens") && !find(q, "gen_ai.latency.time_to_first_token") &&
             !find(q, "gen_ai.latency.time_in_queue") && !find(q, "gen_ai.latency.time_in_model_prefill") && !find(q, "xenithium.spec.drafted_tokens") && !find(q, "gen_ai.latency.time_in_model_decode") && find(q, "gen_ai.latency.e2e"),
         "span: what the request did not send or never reached is left out (sampling not set, no first token, no drafts)");
  expect(q.error && !q.status_message.empty(), "span: a request that ended in an error has the ERROR status");
  otel::Span z = otel::build_span(fake_request(), [](uint8_t *p, size_t n) { std::fill(p, p + n, uint8_t{0}); });
  const auto nonzero = [](const auto &a) { return std::any_of(a.begin(), a.end(), [](uint8_t b) { return b != 0; }); };
  expect(nonzero(z.trace_id) && nonzero(z.span_id), "span: a generator that only gives zeros still yields valid (non-zero) ids");
  otel::Span r1 = otel::build_span(fake_request()), r2 = otel::build_span(fake_request());
  expect(r1.trace_id != r2.trace_id && r1.span_id != r2.span_id && nonzero(r1.trace_id), "span: the default generator gives distinct ids");
}

// ---------------------------------------------------------------- what the engine counted for the request

core::RequestFacts fake_facts() {
  core::RequestFacts f;
  f.kv_reloads_ram = 2, f.kv_reload_ram_bytes = 3'000'000'000ull, f.kv_reload_ram_s = 0.125;
  f.kv_reloads_nvme = 1, f.kv_reload_nvme_bytes = 5'800'000'000ull, f.kv_reload_nvme_s = 1.5;
  f.save_waits = 3, f.save_wait_s = 0.0625, f.save_defers = 4;
  f.exchange_rounds = 5, f.exchange_swaps = 40, f.exchange_stall_s = 0.03125;
  f.prefill_calls = 3, f.prefill_rows = 4096, f.prefill_s = 0.5;
  f.decode_steps = 10, f.decode_rows_own = 35, f.decode_rows_batch = 90;
  f.preemptions = 1;
  return f;
}

void test_facts() {
  otel::RequestTrace r = fake_request();  // queue 0.25 s, first token 0.75 s, e2e 2.5 s
  r.spec_steps = 20, r.spec_depth_max = 5;
  r.facts = fake_facts();
  const otel::Span s = otel::build_span(r, counting_fill());
  expect(i64(s, "xenithium.kv.reload.ram.count") == 2 && i64(s, "xenithium.kv.reload.ram.bytes") == 3'000'000'000ll && near(dbl(s, "xenithium.kv.reload.ram.wait_s"), 0.125),
         "facts: KV reloads from the RAM tier: count, bytes, wait");
  expect(i64(s, "xenithium.kv.reload.nvme.count") == 1 && i64(s, "xenithium.kv.reload.nvme.bytes") == 5'800'000'000ll && near(dbl(s, "xenithium.kv.reload.nvme.wait_s"), 1.5),
         "facts: KV reloads from the NVMe tier: count, bytes, wait (bytes past 32 bits survive)");
  expect(i64(s, "xenithium.kv.save_wait.count") == 3 && near(dbl(s, "xenithium.kv.save_wait.wait_s"), 0.0625) && i64(s, "xenithium.kv.save_wait.admission_defers") == 4,
         "facts: the waits for pages a slot save held (count, seconds) and the admissions put off for them");
  expect(i64(s, "xenithium.expert_exchange.rounds") == 5 && i64(s, "xenithium.expert_exchange.swaps") == 40 && near(dbl(s, "xenithium.expert_exchange.stall_s"), 0.03125),
         "facts: the expert exchange the request ran through: rounds, swaps, host stall");
  expect(i64(s, "xenithium.prefill.calls") == 3 && i64(s, "xenithium.prefill.rows") == 4096 && near(dbl(s, "xenithium.prefill.compute_s"), 0.5),
         "facts: the prefill calls, their rows and the model's time in them");
  expect(i64(s, "xenithium.decode.steps") == 10 && near(dbl(s, "xenithium.decode.rows_mean"), 3.5) && near(dbl(s, "xenithium.decode.batch_rows_mean"), 9.0),
         "facts: the decode steps, the request's own rows per step (3.5) and the batch's rows per step (9)");
  expect(near(dbl(s, "xenithium.queue.waiting_s"), 0.25) && near(dbl(s, "xenithium.queue.prefill_stall_s"), 0.0),
         "facts: the queue split: waiting for a slot 0.25 s; the stall in the prefill is (first token - admission) - its own calls = 0.5 - 0.5 = 0");
  expect(i64(s, "xenithium.preemptions") == 1 && i64(s, "xenithium.spec.depth_max") == 5 && i64(s, "xenithium.spec.steps") == 20 && near(dbl(s, "xenithium.spec.depth_mean"), 3.0), "facts: preemptions and the deepest draft one step carried");

  otel::RequestTrace q = fake_request();  // queue 0.25 s, first token 0.75 s
  core::RequestFacts f;
  f.prefill_calls = 4, f.prefill_rows = 8000, f.prefill_s = 0.125;
  q.facts = f;
  const otel::Span t = otel::build_span(q, counting_fill());
  expect(near(dbl(t, "xenithium.queue.prefill_stall_s"), 0.375), "facts: prefill stall = (0.75 - 0.25) - 0.125 = 0.375 s: the time other requests' work took between its own calls");
  expect(!find(t, "xenithium.kv.reload.ram.count") && !find(t, "xenithium.kv.reload.nvme.count") && !find(t, "xenithium.kv.save_wait.count") &&
             !find(t, "xenithium.kv.save_wait.admission_defers") && !find(t, "xenithium.expert_exchange.rounds") && !find(t, "xenithium.preemptions") && !find(t, "xenithium.decode.rows_mean") &&
             i64(t, "xenithium.decode.steps") == 0 && find(t, "xenithium.prefill.calls"),
         "facts: what did not happen to the request is left out (no reload, no save wait, no exchange round, no preemption); the prefill and decode shape is always there");
  otel::RequestTrace u = fake_request();
  u.clock.first_token.reset();
  u.facts = f;
  expect(!find(otel::build_span(u, counting_fill()), "xenithium.queue.prefill_stall_s"), "facts: no first token, no prefill stall to state");
  otel::RequestTrace over = fake_request();
  core::RequestFacts big;
  big.prefill_s = 9.0;  // a recompute after a preemption can exceed first token - admission
  over.facts = big;
  expect(near(dbl(otel::build_span(over, counting_fill()), "xenithium.queue.prefill_stall_s"), 0.0), "facts: the stall never goes negative");

  core::RequestFacts a = fake_facts(), b = fake_facts();
  a.merge(b);
  expect(a.kv_reloads_ram == 4 && a.kv_reload_nvme_bytes == 11'600'000'000ull && near(a.exchange_stall_s, 0.0625) && a.decode_rows_batch == 180 && a.preemptions == 2,
         "facts: the choices of one request (n > 1) add up");

  otel::RequestTrace text = fake_request();
  text.facts = fake_facts();
  bool texty = false;
  for (const otel::Attr &x : otel::build_span(text, counting_fill()).attrs)
    if (const auto *v = std::get_if<std::string>(&x.value); v && v->size() > 40) texty = true;
  expect(!texty, "facts: no text rides with them");
}

// ---------------------------------------------------------------- the wire

constexpr const char *kGoldenJson =
    R"JSON({"resourceSpans":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"xenithium"}},{"key":"service.version","value":{"stringValue":"v0.1.0-1-gabc1234"}},{"key":"process.pid","value":{"intValue":"4242"}}]},"scopeSpans":[{"scope":{"name":"xenithium.server"},"spans":[{"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","traceState":"vendor=x","parentSpanId":"00f067aa0ba902b7","name":"llm_request","kind":2,"startTimeUnixNano":"1700000000000000000","endTimeUnixNano":"1700000001500000000","attributes":[{"key":"gen_ai.request.id","value":{"stringValue":"chatcmpl-abc"}},{"key":"gen_ai.usage.prompt_tokens","value":{"intValue":"12"}},{"key":"gen_ai.latency.e2e","value":{"doubleValue":1.5}},{"key":"xenithium.flag","value":{"boolValue":true}}],"status":{"message":"the request ended in an error","code":2}},{"traceId":"11111111111111111111111111111111","spanId":"2222222222222222","name":"llm_request","kind":2,"startTimeUnixNano":"5","endTimeUnixNano":"9","attributes":[{"key":"neg","value":{"intValue":"-5"}},{"key":"quarter","value":{"doubleValue":0.25}},{"key":"text","value":{"stringValue":"a\"b\\cé"}}]}]}]}]})JSON";

// the official opentelemetry-proto classes' deterministic serialization of the same message
constexpr const char *kGoldenProtobufHex =
    "0ae3030a590a1b0a0c736572766963652e6e616d65120b0a0978656e69746869756d0a260a0f736572766963652e76657273696f6e12130a1176302e312e302d312d67616263313233340a120a0b70726f636573732e70696412031892211285030a120a1078656e69746869756d2e73657276657212f2010a100af7651916cd43dd8448eb211c80319c1208b7ad6b71692033311a0876656e646f723d78220800f067aa0ba902b72a0b6c6c6d5f7265717565737430023900002a36fe9c971741002f928ffe9c97174a230a1167656e5f61692e726571756573742e6964120e0a0c63686174636d706c2d6162634a200a1a67656e5f61692e75736167652e70726f6d70745f746f6b656e731202180c4a1f0a1267656e5f61692e6c6174656e63792e653265120921000000000000f83f4a140a0e78656e69746869756d2e666c6167120210017a21121d746865207265717565737420656e64656420696e20616e206572726f721802127a0a1011111111111111111111111111111111120822222222222222222a0b6c6c6d5f7265717565737430023905000000000000004109000000000000004a120a036e6567120b18fbffffffffffffffff014a140a0771756172746572120921000000000000d03f4a110a047465787412090a076122625c63c3a9";

std::vector<otel::Span> golden_spans() {
  otel::Span a;
  a.trace_id = arr<16>("0af7651916cd43dd8448eb211c80319c");
  a.span_id = arr<8>("b7ad6b7169203331");
  a.parent_span_id = arr<8>("00f067aa0ba902b7");
  a.has_parent = true;
  a.trace_state = "vendor=x";
  a.name = "llm_request";
  a.start_ns = 1'700'000'000'000'000'000ull;
  a.end_ns = 1'700'000'001'500'000'000ull;
  a.attrs = {{"gen_ai.request.id", std::string("chatcmpl-abc")},
             {"gen_ai.usage.prompt_tokens", int64_t{12}},
             {"gen_ai.latency.e2e", 1.5},
             {"xenithium.flag", true}};
  a.error = true;
  a.status_message = "the request ended in an error";
  otel::Span b;
  b.trace_id = arr<16>("11111111111111111111111111111111");
  b.span_id = arr<8>("2222222222222222");
  b.name = "llm_request";
  b.start_ns = 5;
  b.end_ns = 9;
  b.attrs = {{"neg", int64_t{-5}}, {"quarter", 0.25}, {"text", std::string("a\"b\\c\xc3\xa9")}};
  return {a, b};
}

otel::Resource golden_resource() {
  otel::Resource r;
  r.service_name = "xenithium";
  r.service_version = "v0.1.0-1-gabc1234";
  r.pid = 4242;
  return r;
}

void test_wire() {
  const std::string pb = otel::encode_protobuf(golden_spans(), golden_resource());
  expect(hex(pb) == kGoldenProtobufHex, "wire: the protobuf body of two spans is byte-for-byte what the official opentelemetry-proto classes write");
  if (hex(pb) != kGoldenProtobufHex) std::printf("  got  %s\n  want %s\n", hex(pb).c_str(), kGoldenProtobufHex);
  const std::string js = otel::encode_json(golden_spans(), golden_resource());
  expect(js == kGoldenJson, "wire: the JSON body of the same two spans is the golden (hex ids, 64-bit integers as strings, status only on an error)");
  if (js != kGoldenJson) std::printf("  got  %s\n  want %s\n", js.c_str(), kGoldenJson);
  json::Value v;
  std::string err;
  expect(json::parse(js, v, &err), "wire: the JSON body is valid JSON (" + err + ")");
  expect(otel::encode_json({}, golden_resource()).find("\"spans\":[]") != std::string::npos, "wire: no spans is an empty list, still valid");
  otel::Span nan_span = golden_spans()[1];
  nan_span.attrs = {{"bad", std::nan("")}};
  json::Value w;
  expect(json::parse(otel::encode_json({nan_span}, golden_resource()), w), "wire: a non-finite double is written as 0, the JSON stays valid");
}

// ---------------------------------------------------------------- the endpoint and protocol text

void test_endpoint() {
  std::string out, err;
  expect(otel::normalize_endpoint("http://otel-collector.otel-collector.svc:4318/v1/traces", out, err) && out == "http://otel-collector.otel-collector.svc:4318/v1/traces",
         "endpoint: a full traces URL is used as given");
  expect(otel::normalize_endpoint("http://collector:4318", out, err) && out == "http://collector:4318/v1/traces", "endpoint: a URL with no path gets /v1/traces");
  expect(otel::normalize_endpoint("http://collector:4318/", out, err) && out == "http://collector:4318/v1/traces", "endpoint: so does one with only a slash");
  expect(otel::normalize_endpoint("http://collector:4318/custom/path", out, err) && out == "http://collector:4318/custom/path", "endpoint: a path of its own is kept");
  expect(!otel::normalize_endpoint("https://collector:4318/v1/traces", out, err) && err.find("https://") != std::string::npos, "endpoint: https is refused with its reason");
  expect(!otel::normalize_endpoint("collector:4317", out, err) && err.find("http://") != std::string::npos, "endpoint: a bare host:port (the gRPC form) is refused");
  expect(!otel::normalize_endpoint("http://", out, err) && !otel::normalize_endpoint("http:///v1/traces", out, err), "endpoint: no host is refused");
  otel::Protocol p = otel::Protocol::json;
  expect(otel::parse_protocol("", p, err) && p == otel::Protocol::protobuf && otel::parse_protocol("http/protobuf", p, err) && p == otel::Protocol::protobuf,
         "protocol: unset and http/protobuf are protobuf (the default)");
  expect(otel::parse_protocol("http/json", p, err) && p == otel::Protocol::json, "protocol: http/json is JSON");
  expect(!otel::parse_protocol("grpc", p, err) && err.find("grpc") != std::string::npos && err.find("4318") != std::string::npos, "protocol: grpc is refused, naming the HTTP port");
  expect(!otel::parse_protocol("carrier-pigeon", p, err), "protocol: any other value is refused");
}

// ---------------------------------------------------------------- the exporter

otel::Span tiny(int i) {
  otel::Span s = golden_spans()[1];
  s.attrs = {{"i", int64_t{i}}};
  return s;
}

struct Sink {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::string> bodies, types, urls;
  bool block = false, entered = false, fail = false;
  otel::Sender sender() {
    return [this](const std::string &url, const std::string &type, const std::string &body, std::chrono::milliseconds, std::string &err) {
      std::unique_lock<std::mutex> lk(mu);
      entered = true;
      cv.notify_all();
      cv.wait(lk, [this] { return !block; });
      if (fail) {
        err = "connection refused";
        return false;
      }
      urls.push_back(url);
      types.push_back(type);
      bodies.push_back(body);
      return true;
    };
  }
};

size_t spans_in(const std::vector<std::string> &json_bodies) {
  size_t n = 0;
  for (const std::string &b : json_bodies) {
    json::Value v;
    if (!json::parse(b, v)) continue;
    n += v.get_array("resourceSpans")->arr[0].get_array("scopeSpans")->arr[0].get_array("spans")->arr.size();
  }
  return n;
}

otel::ExporterOptions exporter_options(Sink &sink, size_t capacity, size_t batch) {
  otel::ExporterOptions o;
  o.url = "http://collector.invalid:4318/v1/traces";
  o.protocol = otel::Protocol::json;
  o.queue_capacity = capacity;
  o.batch_size = batch;
  o.delay = std::chrono::milliseconds(20);
  o.sender = sink.sender();
  return o;
}

void test_exporter() {
  using namespace std::chrono;
  {  // a stuck collector: the queue fills, the caller is never held, the overflow is dropped and counted
    Sink sink;
    sink.block = true;
    otel::Exporter ex(exporter_options(sink, 4, 1));
    ex.submit(tiny(0));
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, seconds(5), [&] { return sink.entered; });
    }
    const auto t0 = steady_clock::now();
    int accepted = 0;
    for (int i = 1; i <= 10; ++i) accepted += ex.submit(tiny(i)) ? 1 : 0;
    const auto took = duration_cast<milliseconds>(steady_clock::now() - t0).count();
    expect(accepted == 4 && ex.stats().dropped == 6 && ex.queued() == 4, "exporter: with one send stuck, a queue of 4 takes 4 more spans and drops 6, counted (" +
                                                                         std::to_string(accepted) + " taken, " + std::to_string(ex.stats().dropped) + " dropped)");
    expect(took < 500, "exporter: submitting 10 spans against a stuck send took " + std::to_string(took) + " ms: the caller is never blocked");
    {
      std::lock_guard<std::mutex> lk(sink.mu);
      sink.block = false;
    }
    sink.cv.notify_all();
    expect(ex.flush(seconds(5)), "exporter: when the collector answers the queue drains");
    const otel::ExporterStats st = ex.stats();
    {
      std::lock_guard<std::mutex> lk(sink.mu);
      expect(st.exported == 5 && st.dropped == 6 && st.failed == 0 && spans_in(sink.bodies) == 5, "exporter: 5 spans reached the collector, 6 were dropped, none failed (" +
                                                                                                 std::to_string(st.exported) + "/" + std::to_string(st.dropped) + ")");
    }
  }
  {  // batches split at the batch size
    Sink sink;
    sink.block = true;
    otel::Exporter ex(exporter_options(sink, 100, 2));
    for (int i = 0; i < 5; ++i) ex.submit(tiny(i));
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, seconds(5), [&] { return sink.entered; });
      sink.block = false;
    }
    sink.cv.notify_all();
    ex.flush(seconds(5));
    std::lock_guard<std::mutex> lk(sink.mu);
    bool within = true;
    for (const std::string &b : sink.bodies) {
      json::Value v;
      json::parse(b, v);
      within &= v.get_array("resourceSpans")->arr[0].get_array("scopeSpans")->arr[0].get_array("spans")->arr.size() <= 2;
    }
    expect(spans_in(sink.bodies) == 5 && sink.bodies.size() >= 3 && within, "exporter: 5 spans at batch size 2 go out in at least 3 requests of at most 2 (" + std::to_string(sink.bodies.size()) + ")");
    expect(sink.types[0] == "application/json" && sink.urls[0] == "http://collector.invalid:4318/v1/traces", "exporter: JSON goes as application/json to the endpoint");
  }
  {  // a failing collector: counted as failed, the thread goes on, a recovery is seen
    Sink sink;
    sink.fail = true;
    otel::Exporter ex(exporter_options(sink, 100, 10));
    for (int i = 0; i < 3; ++i) ex.submit(tiny(i));
    ex.flush(seconds(5));
    otel::ExporterStats st = ex.stats();
    expect(st.failed == 3 && st.exported == 0 && st.failed_batches >= 1, "exporter: a collector that refuses: 3 spans counted failed, none exported (" + std::to_string(st.failed) + ")");
    {
      std::lock_guard<std::mutex> lk(sink.mu);
      sink.fail = false;
    }
    ex.submit(tiny(9));
    ex.flush(seconds(5));
    st = ex.stats();
    expect(st.exported == 1 && st.failed == 3, "exporter: the thread survives the failure: the next span is exported");
  }
  {  // stop() sends what is queued, with a protobuf body
    Sink sink;
    otel::ExporterOptions o = exporter_options(sink, 100, 10);
    o.protocol = otel::Protocol::protobuf;
    o.delay = std::chrono::milliseconds(60'000);
    auto ex = std::make_unique<otel::Exporter>(std::move(o));
    ex->submit(tiny(1));
    ex->submit(tiny(2));
    ex->stop();
    const otel::ExporterStats st = ex->stats();
    expect(st.exported == 2 && !ex->submit(tiny(3)), "exporter: stop() sends the queued spans before it returns (the delay was 60 s) and then takes no more");
    std::lock_guard<std::mutex> lk(sink.mu);
    expect(sink.types.size() == 1 && sink.types[0] == "application/x-protobuf", "exporter: protobuf goes as application/x-protobuf");
  }
  {  // stop() against a collector that refuses: the rest is dropped, not retried
    Sink sink;
    sink.fail = true;
    otel::ExporterOptions o = exporter_options(sink, 100, 1);
    o.delay = std::chrono::milliseconds(60'000);
    otel::Exporter ex(std::move(o));
    for (int i = 0; i < 5; ++i) ex.submit(tiny(i));
    ex.stop();
    const otel::ExporterStats st = ex.stats();
    expect(st.exported == 0 && st.failed == 5, "exporter: a stop against a refusing collector counts all 5 spans failed and returns (" + std::to_string(st.failed) + ")");
  }
}

// ---------------------------------------------------------------- the real POST

// A one-connection-at-a-time HTTP listener on loopback: reads a request (head + Content-Length body), answers `status`.
struct Collector {
  int fd = -1, port = 0, status = 200;
  std::thread th;
  std::mutex mu;
  std::vector<std::string> heads, bodies;
  std::atomic<bool> stopping{false};
  Collector() {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
    ::listen(fd, 8);
    socklen_t len = sizeof a;
    ::getsockname(fd, reinterpret_cast<sockaddr *>(&a), &len);
    port = ntohs(a.sin_port);
    th = std::thread([this] {
      while (!stopping) {
        const int c = ::accept(fd, nullptr, nullptr);
        if (c < 0) return;
        std::string in;
        char buf[8192];
        size_t head_end = std::string::npos, want = 0;
        for (;;) {
          const ssize_t n = ::recv(c, buf, sizeof buf, 0);
          if (n <= 0) break;
          in.append(buf, static_cast<size_t>(n));
          if (head_end == std::string::npos && (head_end = in.find("\r\n\r\n")) != std::string::npos) {
            const size_t cl = in.find("Content-Length: ");
            want = head_end + 4 + (cl == std::string::npos ? 0 : static_cast<size_t>(std::atol(in.c_str() + cl + 16)));
          }
          if (head_end != std::string::npos && in.size() >= want) break;
        }
        if (head_end != std::string::npos) {
          std::lock_guard<std::mutex> lk(mu);
          heads.push_back(in.substr(0, head_end));
          bodies.push_back(in.substr(head_end + 4));
        }
        const std::string resp = "HTTP/1.1 " + std::to_string(status) + " X\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        ::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
        ::close(c);
      }
    });
  }
  ~Collector() {
    stopping = true;
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
    if (th.joinable()) th.join();
  }
};

void test_real_post() {
  using namespace std::chrono;
  Collector col;
  otel::ExporterOptions o;
  o.url = "http://127.0.0.1:" + std::to_string(col.port) + "/v1/traces";
  o.resource = golden_resource();
  o.delay = milliseconds(20);
  otel::Exporter ex(o);  // the default sender: util/http over a socket
  ex.submit(golden_spans()[0]);
  ex.submit(golden_spans()[1]);
  expect(ex.flush(seconds(10)) && ex.stats().exported == 2, "post: two spans go out over a real socket and the collector's 200 counts them exported");
  {
    std::lock_guard<std::mutex> lk(col.mu);
    expect(col.heads.size() == 1 && col.heads[0].rfind("POST /v1/traces HTTP/1.1", 0) == 0 && col.heads[0].find("Content-Type: application/x-protobuf") != std::string::npos,
           "post: POST /v1/traces with Content-Type application/x-protobuf");
    expect(col.bodies.size() == 1 && col.bodies[0] == otel::encode_protobuf(golden_spans(), golden_resource()) && hex(col.bodies[0]) == kGoldenProtobufHex,
           "post: the body that arrived is the golden protobuf, byte for byte");
  }
  col.status = 400;
  ex.submit(tiny(1));
  expect(ex.flush(seconds(10)) && ex.stats().failed == 1 && ex.stats().exported == 2, "post: a 400 from the collector counts the span failed");
  col.status = 200;
  std::string err;
  expect(!otel::http_send("http://127.0.0.1:1/v1/traces", "application/json", "{}", seconds(5), err) && !err.empty(),
         "post: a collector that is not there is a failure with a reason (" + err + ")");
}

// ---------------------------------------------------------------- the exit

void test_stop_bound() {
  using namespace std::chrono;
  {  // two sends could follow each other: the whole stop has one limit, not each send
    otel::ExporterOptions o;
    o.url = "http://collector.invalid:4318/v1/traces";
    o.batch_size = 1;
    o.export_timeout = milliseconds(500);
    std::atomic<int> sends{0};
    o.sender = [&sends](const std::string &, const std::string &, const std::string &, milliseconds limit, std::string &err) {
      ++sends;
      std::this_thread::sleep_for(std::min(limit, milliseconds(300)));  // a slow collector: 300 ms for one export
      if (limit >= milliseconds(300)) return true;
      err = "timeout";
      return false;
    };
    otel::Exporter ex(std::move(o));
    for (int i = 0; i < 5; ++i) ex.submit(tiny(i));
    while (sends == 0) std::this_thread::sleep_for(milliseconds(5));
    const auto t0 = steady_clock::now();
    ex.stop();
    const auto took = duration_cast<milliseconds>(steady_clock::now() - t0).count();
    const otel::ExporterStats st = ex.stats();
    expect(took < 900 && st.exported + st.failed == 5 && st.failed >= 3,
           "exit: 5 spans at 300 ms each under a 500 ms limit: stop returns in " + std::to_string(took) + " ms, " + std::to_string(st.exported) +
               " sent, " + std::to_string(st.failed) + " counted failed");
  }
  {  // a receiver that accepts and never answers, the real sender and the default limit
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
    ::listen(fd, 8);
    socklen_t len = sizeof a;
    ::getsockname(fd, reinterpret_cast<sockaddr *>(&a), &len);
    otel::ExporterOptions o;
    o.url = "http://127.0.0.1:" + std::to_string(ntohs(a.sin_port)) + "/v1/traces";
    o.delay = milliseconds(20);
    otel::Exporter ex(std::move(o));
    ex.submit(tiny(1));
    std::this_thread::sleep_for(milliseconds(300));
    const auto t0 = steady_clock::now();
    ex.stop();
    const double took = duration<double>(steady_clock::now() - t0).count();
    ::close(fd);
    expect(otel::kExportTimeout == seconds(10) && took < 11.0 && ex.stats().failed == 1,
           "exit: against a receiver that never answers stop returns within the 10 s export timeout (" + std::to_string(took) + " s)");
  }
}

// ---------------------------------------------------------------- the server end to end

std::string byte_char(int b) {  // the GPT-2 byte-level mapping, as UTF-8
  static std::vector<int> map;
  if (map.empty()) {
    map.assign(256, 0);
    int n = 0;
    for (int c = 0; c < 256; ++c) {
      const bool direct = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255);
      map[c] = direct ? c : 256 + n++;
    }
  }
  const int cp = map[b];
  std::string s;
  if (cp < 0x80) s += static_cast<char>(cp);
  else {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}

const char *kAdded[] = {"<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>"};

std::string write_tokenizer_dir() {
  const auto dir = std::filesystem::temp_directory_path() / ("xen-test-otel-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::string v = "{";
  for (int b = 0; b < 256; ++b) {
    if (b) v += ",";
    json::write_string(byte_char(b), v);
    v += ":" + std::to_string(b);
  }
  v += "}";
  std::string added = "[";
  for (int i = 0; i < static_cast<int>(std::size(kAdded)); ++i) {
    if (i) added += ",";
    added += "{\"id\":" + std::to_string(256 + i) + ",\"content\":";
    json::write_string(kAdded[i], added);
    added += std::string(",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":") + (i < 2 || i == 6 ? "true" : "false") + "}";
  }
  added += "]";
  const std::string re =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
  const std::string j = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":" + added +
                        ",\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"" + re +
                        "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]}"
                        ",\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}"
                        ",\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true}"
                        ",\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\","
                        "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":" + v + ",\"merges\":[]}}";
  std::ofstream(dir / "tokenizer.json") << j;
  return dir.string();
}

struct Reply {
  int status = 0;
  std::string body;
};

// One request on its own connection (Connection: close).
Reply call(int port, const std::string &method, const std::string &target, const std::string &headers = {}, const std::string &body = {}) {
  Reply r;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0) {
    ::close(fd);
    return r;
  }
  timeval tv{20, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  const std::string req = method + " " + target + " HTTP/1.1\r\nHost: x\r\nConnection: close\r\n" + headers + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  for (size_t off = 0; off < req.size();) {
    const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
    if (n <= 0) break;
    off += static_cast<size_t>(n);
  }
  std::string all;
  char buf[4096];
  for (ssize_t n; (n = ::recv(fd, buf, sizeof buf, 0)) > 0;) all.append(buf, static_cast<size_t>(n));
  ::close(fd);
  const size_t sep = all.find("\r\n\r\n");
  r.body = sep == std::string::npos ? std::string() : all.substr(sep + 4);
  if (all.rfind("HTTP/1.1 ", 0) == 0) r.status = std::atoi(all.c_str() + 9);
  return r;
}

struct Running {
  std::unique_ptr<xenithium::server::Server> srv;
  std::thread th;
  ~Running() {
    if (srv) srv->stop();
    if (th.joinable()) th.join();
  }
};

void start(Running &r, core::Engine &e, const text::Tokenizer &tok, const text::ChatFormat *chat, const std::function<void(xenithium::server::Config &)> &more) {
  xenithium::server::Config cfg;
  cfg.sse_keepalive_ms = 0;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  more(cfg);
  r.srv = std::make_unique<xenithium::server::Server>(cfg, e, tok, chat);
  std::string err;
  if (!r.srv->listen(err)) {
    std::printf("listen: %s\n", err.c_str());
    std::exit(1);
  }
  e.start(r.srv->sink());
  r.th = std::thread([&r] { r.srv->run(); });
}

// The spans a sink has received, decoded from JSON bodies, oldest first.
std::vector<json::Value> sent_spans(Sink &sink) {
  std::vector<json::Value> out;
  std::lock_guard<std::mutex> lk(sink.mu);
  for (const std::string &b : sink.bodies) {
    json::Value v;
    if (!json::parse(b, v)) continue;
    for (const json::Value &s : v.get_array("resourceSpans")->arr[0].get_array("scopeSpans")->arr[0].get_array("spans")->arr) out.push_back(s);
  }
  return out;
}
const json::Value *attr(const json::Value &span, const char *key) {
  for (const json::Value &a : span.get_array("attributes")->arr)
    if (const std::string *k = a.get_string("key"); k && *k == key) return a.get("value");
  return nullptr;
}
double attr_num(const json::Value &span, const char *key) {
  const json::Value *v = attr(span, key);
  if (!v) return -1;
  if (const json::Value *d = v->get("doubleValue")) return d->num;
  if (const std::string *s = v->get_string("intValue")) return std::atof(s->c_str());
  return -1;
}
std::string attr_str(const json::Value &span, const char *key) {
  const json::Value *v = attr(span, key);
  const std::string *s = v ? v->get_string("stringValue") : nullptr;
  return s ? *s : std::string("<none>");
}

bool wait_spans(Sink &sink, size_t n) {
  for (int i = 0; i < 200; ++i) {
    if (sent_spans(sink).size() >= n) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return false;
}

void test_server_end_to_end() {
  const std::string dir = write_tokenizer_dir();
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) {
    expect(false, "server: the test tokenizer loads (" + err + ")");
    return;
  }
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("The answer is 4. ");
  sc.step_ms = 1;
  sc.slots = 2;
  sc.prefix_cache = true;
  const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Tell me about tracing.\"}],\"temperature\":0.5,\"max_tokens\":6}";
  const std::string chat_headers = "Content-Type: application/json\r\n";

  {  // JSON body: every value of the span against the response of the same request
    Sink sink;
    core::StubEngine stub(sc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://collector.invalid:4318/v1/traces";
      cfg.otlp_protocol = otel::Protocol::json;
      cfg.otel_service_name = "serving-test";
      cfg.otel_flush_ms = 30;
      cfg.otel_sender = sink.sender();
      cfg.build = "v0.0.0-test";
    });
    const int port = r.srv->port();
    const std::string tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    const Reply a = call(port, "POST", "/v1/chat/completions", chat_headers + "traceparent: " + tp + "\r\ntracestate: vendor=x\r\n", body);
    json::Value ja;
    json::parse(a.body, ja);
    expect(a.status == 200 && wait_spans(sink, 1), "server: a request with a traceparent is served and its span is sent");
    const std::vector<json::Value> spans = sent_spans(sink);
    if (spans.empty()) return;
    const json::Value &s = spans[0];
    const std::string *tid = s.get_string("traceId"), *pid = s.get_string("parentSpanId"), *ts = s.get_string("traceState"), *name = s.get_string("name");
    expect(tid && *tid == "0af7651916cd43dd8448eb211c80319c" && pid && *pid == "b7ad6b7169203331" && ts && *ts == "vendor=x" && name && *name == "llm_request",
           "server: the span is parented on the request's traceparent (trace id, parent span id, tracestate), named llm_request");
    const std::string *sid = s.get_string("spanId");
    expect(sid && sid->size() == 16 && *sid != "b7ad6b7169203331", "server: the span has a span id of its own");
    const json::Value *usage = ja.get("usage");
    expect(attr_str(s, "gen_ai.request.id") == (ja.get_string("id") ? *ja.get_string("id") : "?") && attr_num(s, "gen_ai.usage.prompt_tokens") == usage->get("prompt_tokens")->num &&
               attr_num(s, "gen_ai.usage.completion_tokens") == usage->get("completion_tokens")->num && attr_num(s, "gen_ai.usage.completion_tokens") == 6,
           "server: gen_ai.request.id is the response id, the usage tokens are the response's (6 completion tokens)");
    const double e2e = attr_num(s, "gen_ai.latency.e2e"), ttft = attr_num(s, "gen_ai.latency.time_to_first_token"), q = attr_num(s, "gen_ai.latency.time_in_queue");
    expect(e2e > 0 && ttft >= 0 && e2e >= ttft && q >= 0 && ttft >= q && attr_num(s, "gen_ai.latency.time_in_model_prefill") >= 0 && attr_num(s, "gen_ai.latency.time_in_model_decode") >= 0,
           "server: gen_ai.latency.* are in seconds and ordered (queue <= first token <= e2e: " + std::to_string(q) + " <= " + std::to_string(ttft) + " <= " + std::to_string(e2e) + ")");
    expect(attr_num(s, "gen_ai.request.temperature") == 0.5 && attr_num(s, "gen_ai.request.max_tokens") == 6 && attr_num(s, "gen_ai.request.n") == 1 &&
               attr_str(s, "gen_ai.response.model") == "test-model" && attr_str(s, "xenithium.finish_reason") == "length" && attr_num(s, "xenithium.steps") > 0 &&
               attr_num(s, "xenithium.prefix_cache.hit_tokens") == 0,
           "server: the request's sampling, the model, the finish reason, the steps and the prefix-cache hit tokens");
    {
      std::lock_guard<std::mutex> lk(sink.mu);
      json::Value top;
      json::parse(sink.bodies[0], top);
      const json::Value &rattrs = *top.get_array("resourceSpans")->arr[0].get_object("resource")->get_array("attributes");
      std::string service, version;
      for (const json::Value &a2 : rattrs.arr) {
        const std::string *k = a2.get_string("key");
        const std::string *sv = a2.get("value")->get_string("stringValue");
        if (k && sv && *k == "service.name") service = *sv;
        if (k && sv && *k == "service.version") version = *sv;
      }
      expect(service == "serving-test" && version == "v0.0.0-test", "server: the resource carries service.name (the configured one) and the build as service.version");
      expect(sink.urls[0] == "http://collector.invalid:4318/v1/traces" && sink.types[0] == "application/json", "server: the body goes to the configured endpoint");
    }
    bool no_text = true;
    for (const json::Value &sp : spans)
      for (const json::Value &at : sp.get_array("attributes")->arr)
        if (const json::Value *v = at.get("value"))
          if (const std::string *sv = v->get_string("stringValue"); sv && (sv->find("tracing") != std::string::npos || sv->find("answer") != std::string::npos)) no_text = false;
    expect(no_text, "server: neither the prompt nor the completion appears in the span");

    // a malformed traceparent: a trace of its own; a header that says not sampled: none sent and counted
    const size_t before = sent_spans(sink).size();
    call(port, "POST", "/v1/chat/completions", chat_headers + "traceparent: not-a-traceparent\r\n", body);
    wait_spans(sink, before + 1);
    const std::vector<json::Value> after = sent_spans(sink);
    expect(after.size() == before + 1 && !after.back().get_string("parentSpanId") && after.back().get_string("traceId")->size() == 32 && *after.back().get_string("traceId") != "0af7651916cd43dd8448eb211c80319c",
           "server: a malformed traceparent starts a trace of its own (no parent)");
    call(port, "POST", "/v1/chat/completions", chat_headers + "traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-00\r\n", body);
    call(port, "POST", "/v1/chat/completions", chat_headers, body);
    wait_spans(sink, before + 2);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const std::vector<json::Value> fin = sent_spans(sink);
    expect(fin.size() == before + 2 && !fin.back().get_string("parentSpanId"), "server: a request whose parent is not sampled sends no span; one with no header sends its own");
    const Reply m = call(port, "GET", "/metrics");
    expect(m.body.find("xenithium:otel_spans_exported_total{model_name=\"test-model\"} 3") != std::string::npos &&
               m.body.find("xenithium:otel_spans_dropped_total{model_name=\"test-model\"} 0") != std::string::npos &&
               m.body.find("xenithium:otel_spans_failed_total{model_name=\"test-model\"} 0") != std::string::npos &&
               m.body.find("xenithium:otel_spans_unsampled_total{model_name=\"test-model\"} 1") != std::string::npos,
           "server: /metrics counts the exporter: 3 exported, 0 dropped, 0 failed, 1 unsampled");
  }
  {  // the default body is protobuf: the parent's ids are in its bytes
    Sink sink;
    core::StubEngine stub(sc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://collector.invalid:4318/v1/traces";
      cfg.otel_flush_ms = 30;
      cfg.otel_sender = sink.sender();
    });
    call(r.srv->port(), "POST", "/v1/chat/completions", chat_headers + "traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01\r\n", body);
    for (int i = 0; i < 200; ++i) {
      {
        std::lock_guard<std::mutex> lk(sink.mu);
        if (!sink.bodies.empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::lock_guard<std::mutex> lk(sink.mu);
    const bool got = !sink.bodies.empty();
    expect(got && sink.types[0] == "application/x-protobuf" && hex(sink.bodies[0]).find("0af7651916cd43dd8448eb211c80319c") != std::string::npos &&
               hex(sink.bodies[0]).find("b7ad6b7169203331") != std::string::npos && sink.bodies[0].find("xenithium") != std::string::npos,
           "server: with no protocol set the body is protobuf (application/x-protobuf) and carries the parent's ids and service.name xenithium");
  }
  {  // the other generation endpoints: a span each, with its response's id; a stream the client reads to the end too
    Sink sink;
    core::StubEngine stub(sc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://collector.invalid:4318/v1/traces";
      cfg.otlp_protocol = otel::Protocol::json;
      cfg.otel_flush_ms = 30;
      cfg.otel_sender = sink.sender();
    });
    const int port = r.srv->port();
    const Reply c = call(port, "POST", "/v1/completions", chat_headers, "{\"prompt\":\"Tracing\",\"max_tokens\":4,\"n\":2}");
    const Reply resp = call(port, "POST", "/v1/responses", chat_headers, "{\"input\":\"Tracing\",\"max_output_tokens\":4}");
    const Reply msg = call(port, "POST", "/v1/messages", chat_headers, "{\"messages\":[{\"role\":\"user\",\"content\":\"Tracing\"}],\"max_tokens\":4}");
    const Reply streamed = call(port, "POST", "/v1/chat/completions", chat_headers,
                                "{\"messages\":[{\"role\":\"user\",\"content\":\"Tracing\"}],\"max_tokens\":4,\"stream\":true}");
    expect(c.status == 200 && resp.status == 200 && msg.status == 200 && streamed.status == 200 && wait_spans(sink, 4),
           "server: completions, responses, messages and a chat stream are served and four spans are sent");
    const std::vector<json::Value> spans = sent_spans(sink);
    if (spans.size() == 4) {
      const auto id_of = [](const Reply &x) {
        json::Value v;
        json::parse(x.body, v);
        return v.get_string("id") ? *v.get_string("id") : std::string("?");
      };
      expect(attr_str(spans[0], "gen_ai.request.id") == id_of(c) && attr_num(spans[0], "gen_ai.request.n") == 2 && attr_num(spans[0], "gen_ai.usage.completion_tokens") == 8,
             "server: a completions request with n 2 sends one span with both choices' tokens");
      expect(attr_str(spans[1], "gen_ai.request.id") == id_of(resp) && attr_str(spans[2], "gen_ai.request.id") == id_of(msg) &&
                 attr_str(spans[3], "gen_ai.request.id").rfind("chatcmpl-", 0) == 0,
             "server: the responses, messages and streamed chat spans carry their response ids");
    }
  }
  {  // a local OTLP receiver over the default sender: the span leaves the server on a socket
    Collector col;
    core::StubEngine stub(sc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://127.0.0.1:" + std::to_string(col.port) + "/v1/traces";
      cfg.otel_flush_ms = 30;
    });
    call(r.srv->port(), "POST", "/v1/chat/completions", chat_headers, body);
    bool got = false;
    for (int i = 0; i < 200 && !got; ++i) {
      {
        std::lock_guard<std::mutex> lk(col.mu);
        got = !col.bodies.empty() && col.bodies[0].find("llm_request") != std::string::npos;
      }
      if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::lock_guard<std::mutex> lk(col.mu);
    expect(got && col.heads[0].rfind("POST /v1/traces HTTP/1.1", 0) == 0 && col.heads[0].find("Content-Type: application/x-protobuf") != std::string::npos,
           "server: a local receiver gets the request's span as POST /v1/traces, application/x-protobuf");
  }
  {  // off by default: no series, nothing sent, a traceparent changes nothing
    Sink sink;
    core::StubEngine stub(sc);
    {
      Running r;
      start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) { cfg.otel_sender = sink.sender(); });
      const Reply a = call(r.srv->port(), "POST", "/v1/chat/completions", chat_headers + "traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01\r\n", body);
      const Reply m = call(r.srv->port(), "GET", "/metrics");
      expect(a.status == 200 && m.status == 200 && m.body.find("otel_spans") == std::string::npos, "server: without an endpoint /metrics has no tracing series");
    }  // the server is gone: an exporter would have flushed on the way out
    std::lock_guard<std::mutex> lk(sink.mu);
    expect(!sink.entered, "server: without an endpoint nothing is ever sent");
  }
  {  // the engine's facts reach the span: on the last event, and on the cancelled event of a choice the server ended on a stop string
    core::StubConfig fc = sc;
    auto facts = std::make_shared<core::RequestFacts>(fake_facts());
    fc.request_facts = facts;
    fc.tokens_per_step = 2;
    Sink sink;
    core::StubEngine stub(fc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://collector.invalid:4318/v1/traces";
      cfg.otlp_protocol = otel::Protocol::json;
      cfg.otel_flush_ms = 30;
      cfg.otel_sender = sink.sender();
    });
    const int port = r.srv->port();
    call(port, "POST", "/v1/chat/completions", chat_headers, body);
    expect(wait_spans(sink, 1), "server facts: the span of a request that ended on its last engine event is sent");
    {
      const std::vector<json::Value> spans = sent_spans(sink);
      if (!spans.empty()) {
        const json::Value &s = spans[0];
        expect(attr_num(s, "xenithium.kv.reload.nvme.count") == 1 && attr_num(s, "xenithium.kv.reload.ram.bytes") == 3e9 && attr_num(s, "xenithium.prefill.rows") == 4096 &&
                   attr_num(s, "xenithium.decode.steps") == 10 && attr_num(s, "xenithium.expert_exchange.rounds") == 5 && attr_num(s, "xenithium.kv.save_wait.count") == 3 &&
                   attr_num(s, "gen_ai.usage.input_tokens") == attr_num(s, "gen_ai.usage.prompt_tokens") && attr_num(s, "gen_ai.usage.output_tokens") == 6,
               "server facts: the engine's counters are on the span (reloads, prefill rows, decode steps, exchange, save waits) with the usage pair");
        expect(attr_num(s, "xenithium.spec.depth_max") == 1, "server facts: the deepest draft a step carried (the stub drafts 1 of its 2 rows)");
        expect(attr_num(s, "xenithium.queue.waiting_s") >= 0 && attr_num(s, "xenithium.queue.prefill_stall_s") >= 0, "server facts: the queue split is on the span, never negative");
      }
    }
    // a stop string ends the choice at the server, which cancels the engine request; the span waits for the engine's last event
    const std::string stop_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Tell me.\"}],\"max_tokens\":400,\"stop\":[\"answer\"]}";
    call(port, "POST", "/v1/chat/completions", chat_headers, stop_body);
    expect(wait_spans(sink, 2), "server facts: a request ended on a stop string still sends its span");
    const std::vector<json::Value> spans = sent_spans(sink);
    if (spans.size() >= 2) {
      const json::Value &s = spans[1];
      expect(attr_str(s, "xenithium.finish_reason") == "stop" && attr_num(s, "xenithium.prefill.calls") == 3 && attr_num(s, "xenithium.kv.reload.nvme.bytes") == 5.8e9,
             "server facts: the span of a stop-string request carries the facts of the engine's cancelled event");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const Reply m = call(port, "GET", "/metrics");
    expect(m.body.find("xenithium:otel_spans_exported_total{model_name=\"test-model\"} 2") != std::string::npos, "server facts: two spans exported, none held back");
  }
  {  // two choices on one slot, each ended by a stop string: the first one's last engine event comes while the second still runs
    core::StubConfig fc = sc;
    fc.request_facts = std::make_shared<core::RequestFacts>(fake_facts());
    fc.slots = 1;
    fc.tokens_per_step = 1;
    Sink sink;
    core::StubEngine stub(fc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://collector.invalid:4318/v1/traces";
      cfg.otlp_protocol = otel::Protocol::json;
      cfg.otel_flush_ms = 30;
      cfg.otel_sender = sink.sender();
    });
    const Reply a = call(r.srv->port(), "POST", "/v1/chat/completions", chat_headers, "{\"messages\":[{\"role\":\"user\",\"content\":\"Tell me.\"}],\"n\":2,\"max_tokens\":400,\"stop\":[\"answer\"]}");
    expect(a.status == 200 && wait_spans(sink, 1), "server facts: several choices ended on a stop string one after the other still send their span");
    const std::vector<json::Value> spans = sent_spans(sink);
    expect(!spans.empty() && attr_num(spans[0], "xenithium.prefill.calls") == 6, "server facts: ... with the facts of both");
  }
  {  // an engine that sends no facts: the span is as before
    Sink sink;
    core::StubEngine stub(sc);
    Running r;
    start(r, stub, tok, chat.get(), [&](xenithium::server::Config &cfg) {
      cfg.otlp_traces_endpoint = "http://collector.invalid:4318/v1/traces";
      cfg.otlp_protocol = otel::Protocol::json;
      cfg.otel_flush_ms = 30;
      cfg.otel_sender = sink.sender();
    });
    call(r.srv->port(), "POST", "/v1/chat/completions", chat_headers, body);
    expect(wait_spans(sink, 1), "server facts: without facts the span is sent");
    const std::vector<json::Value> spans = sent_spans(sink);
    if (!spans.empty())
      expect(attr_num(spans[0], "xenithium.prefill.calls") < 0 && attr_num(spans[0], "xenithium.decode.steps") < 0 && attr_num(spans[0], "gen_ai.usage.output_tokens") == 6,
             "server facts: an engine without facts leaves the per-request attributes out and keeps the usage pair");
  }
  std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
  test_traceparent();
  test_span();
  test_facts();
  test_wire();
  test_endpoint();
  test_exporter();
  test_real_post();
  test_stop_bound();
  test_server_end_to_end();
  std::printf("%s (%d failures)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
