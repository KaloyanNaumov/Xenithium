#include "xenithium/server/otel.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>

#include "xenithium/util/http.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server::otel {

namespace {

constexpr char kHex[] = "0123456789abcdef";

template <size_t N>
std::string hex_of(const std::array<uint8_t, N> &a) {
  std::string s;
  s.reserve(N * 2);
  for (const uint8_t b : a) {
    s += kHex[b >> 4];
    s += kHex[b & 15];
  }
  return s;
}

int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;  // upper case is not valid in a traceparent
}

template <size_t N>
bool read_hex(std::string_view s, std::array<uint8_t, N> &out) {
  if (s.size() != N * 2) return false;
  bool any = false;
  for (size_t i = 0; i < N; ++i) {
    const int hi = hex_digit(s[2 * i]), lo = hex_digit(s[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<uint8_t>(hi << 4 | lo);
    any |= out[i] != 0;
  }
  return any;  // an id of zeros is invalid
}

template <size_t N>
void draw_nonzero(std::array<uint8_t, N> &a, const RandomFill &fill) {
  for (int tries = 0; tries < 8; ++tries) {
    fill(a.data(), N);
    if (std::any_of(a.begin(), a.end(), [](uint8_t b) { return b != 0; })) return;
  }
  a[N - 1] = 1;  // a generator that only gives zeros: still a valid id
}

void add(std::vector<Attr> &v, const char *key, AttrValue x) { v.push_back({key, std::move(x)}); }

void add_count(std::vector<Attr> &v, const char *key, uint64_t n) { add(v, key, static_cast<int64_t>(n)); }

// What the engine counted for the request alone, as xenithium.* attributes. An event that did not happen to the request is left
// out (absent = none), except the prefill and decode shape, which every request that ran has. Seconds are float seconds.
void add_facts(std::vector<Attr> &a, const RequestTrace &r, std::optional<double> ttft_s) {
  const core::RequestFacts &f = *r.facts;
  // the queue, split: the wait for a slot (submit to admission: gen_ai.latency.time_in_queue) and the stall in the prefill (admitted,
  // first token not yet: time other requests' calls and steps took between this request's own prefill calls)
  const std::optional<double> &queue_s = r.clock.queue_s;
  if (queue_s) add(a, "xenithium.queue.waiting_s", *queue_s);
  if (ttft_s && queue_s) add(a, "xenithium.queue.prefill_stall_s", std::max(0.0, *ttft_s - *queue_s - f.prefill_s));
  add_count(a, "xenithium.prefill.calls", f.prefill_calls);
  add_count(a, "xenithium.prefill.rows", f.prefill_rows);
  add(a, "xenithium.prefill.compute_s", f.prefill_s);
  add_count(a, "xenithium.decode.steps", f.decode_steps);
  if (f.decode_steps > 0) {
    const double n = static_cast<double>(f.decode_steps);
    add(a, "xenithium.decode.rows_mean", static_cast<double>(f.decode_rows_own) / n);
    add(a, "xenithium.decode.batch_rows_mean", static_cast<double>(f.decode_rows_batch) / n);
  }
  if (f.preemptions > 0) add_count(a, "xenithium.preemptions", f.preemptions);
  if (f.kv_reloads_ram > 0) {
    add_count(a, "xenithium.kv.reload.ram.count", f.kv_reloads_ram);
    add_count(a, "xenithium.kv.reload.ram.bytes", f.kv_reload_ram_bytes);
    add(a, "xenithium.kv.reload.ram.wait_s", f.kv_reload_ram_s);
  }
  if (f.kv_reloads_nvme > 0) {
    add_count(a, "xenithium.kv.reload.nvme.count", f.kv_reloads_nvme);
    add_count(a, "xenithium.kv.reload.nvme.bytes", f.kv_reload_nvme_bytes);
    add(a, "xenithium.kv.reload.nvme.wait_s", f.kv_reload_nvme_s);
  }
  if (f.save_waits > 0) {
    add_count(a, "xenithium.kv.save_wait.count", f.save_waits);
    add(a, "xenithium.kv.save_wait.wait_s", f.save_wait_s);
  }
  if (f.save_defers > 0) add_count(a, "xenithium.kv.save_wait.admission_defers", f.save_defers);
  if (f.exchange_rounds > 0) {
    add_count(a, "xenithium.expert_exchange.rounds", f.exchange_rounds);
    add_count(a, "xenithium.expert_exchange.swaps", f.exchange_swaps);
    add(a, "xenithium.expert_exchange.stall_s", f.exchange_stall_s);
  }
}

// ---- JSON ------------------------------------------------------------------------------------------------------------

void json_number(double d, std::string &out) {
  if (!std::isfinite(d)) d = 0;
  char b[40];
  const auto r = std::to_chars(b, b + sizeof b, d);  // the shortest text that reads back as d
  out.append(b, r.ptr);
}

void json_value(const AttrValue &v, std::string &out) {
  if (const auto *s = std::get_if<std::string>(&v)) {
    out += "{\"stringValue\":";
    json::write_string(*s, out);
  } else if (const auto *i = std::get_if<int64_t>(&v)) {
    out += "{\"intValue\":\"" + std::to_string(*i) + "\"";  // int64 as a decimal string, as proto3 JSON writes it
  } else if (const auto *d = std::get_if<double>(&v)) {
    out += "{\"doubleValue\":";
    json_number(*d, out);
  } else {
    out += std::get<bool>(v) ? "{\"boolValue\":true" : "{\"boolValue\":false";
  }
  out += "}";
}

void json_attrs(const std::vector<Attr> &attrs, std::string &out) {
  out += "[";
  bool first = true;
  for (const Attr &a : attrs) {
    if (!first) out += ",";
    first = false;
    out += "{\"key\":";
    json::write_string(a.key, out);
    out += ",\"value\":";
    json_value(a.value, out);
    out += "}";
  }
  out += "]";
}

std::vector<Attr> resource_attrs(const Resource &r) {
  std::vector<Attr> a;
  add(a, "service.name", r.service_name);
  if (!r.service_version.empty()) add(a, "service.version", r.service_version);
  if (r.pid > 0) add(a, "process.pid", r.pid);
  return a;
}

// ---- protobuf --------------------------------------------------------------------------------------------------------

void put_varint(std::string &o, uint64_t v) {
  while (v >= 0x80) {
    o += static_cast<char>(v | 0x80);
    v >>= 7;
  }
  o += static_cast<char>(v);
}
void put_tag(std::string &o, uint32_t field, uint32_t wire) { put_varint(o, static_cast<uint64_t>(field) << 3 | wire); }
void put_bytes(std::string &o, uint32_t field, std::string_view b) {
  put_tag(o, field, 2);
  put_varint(o, b.size());
  o.append(b);
}
void put_uvarint_field(std::string &o, uint32_t field, uint64_t v) {
  put_tag(o, field, 0);
  put_varint(o, v);
}
void put_fixed64(std::string &o, uint32_t field, uint64_t v) {
  put_tag(o, field, 1);
  for (int i = 0; i < 8; ++i) o += static_cast<char>(v >> (8 * i));  // little endian
}

std::string pb_any(const AttrValue &v) {
  std::string o;
  if (const auto *s = std::get_if<std::string>(&v)) put_bytes(o, 1, *s);
  else if (const auto *b = std::get_if<bool>(&v)) put_uvarint_field(o, 2, *b ? 1 : 0);
  else if (const auto *i = std::get_if<int64_t>(&v)) put_uvarint_field(o, 3, static_cast<uint64_t>(*i));
  else {
    const double d = std::get<double>(v);
    uint64_t bits = 0;
    const double f = std::isfinite(d) ? d : 0.0;
    static_assert(sizeof bits == sizeof f);
    std::memcpy(&bits, &f, sizeof bits);
    put_fixed64(o, 4, bits);
  }
  return o;
}

void pb_attrs(std::string &o, uint32_t field, const std::vector<Attr> &attrs) {
  for (const Attr &a : attrs) {
    std::string kv;
    put_bytes(kv, 1, a.key);
    put_bytes(kv, 2, pb_any(a.value));
    put_bytes(o, field, kv);
  }
}

std::string pb_span(const Span &s) {
  std::string o;
  put_bytes(o, 1, std::string_view(reinterpret_cast<const char *>(s.trace_id.data()), s.trace_id.size()));
  put_bytes(o, 2, std::string_view(reinterpret_cast<const char *>(s.span_id.data()), s.span_id.size()));
  if (!s.trace_state.empty()) put_bytes(o, 3, s.trace_state);
  if (s.has_parent) put_bytes(o, 4, std::string_view(reinterpret_cast<const char *>(s.parent_span_id.data()), s.parent_span_id.size()));
  put_bytes(o, 5, s.name);
  put_uvarint_field(o, 6, static_cast<uint64_t>(s.kind));
  put_fixed64(o, 7, s.start_ns);
  put_fixed64(o, 8, s.end_ns);
  pb_attrs(o, 9, s.attrs);
  if (s.error) {
    std::string st;
    if (!s.status_message.empty()) put_bytes(st, 2, s.status_message);
    put_uvarint_field(st, 3, 2);  // STATUS_CODE_ERROR
    put_bytes(o, 15, st);
  }
  return o;
}

}  // namespace

// ---- parent ----------------------------------------------------------------------------------------------------------

bool parse_traceparent(std::string_view h, TraceContext &out) {
  while (!h.empty() && (h.front() == ' ' || h.front() == '\t')) h.remove_prefix(1);
  while (!h.empty() && (h.back() == ' ' || h.back() == '\t')) h.remove_suffix(1);
  if (h.size() < 55 || h[2] != '-' || h[35] != '-' || h[52] != '-') return false;
  const int v0 = hex_digit(h[0]), v1 = hex_digit(h[1]);
  if (v0 < 0 || v1 < 0) return false;
  const int version = v0 << 4 | v1;
  if (version == 0xff) return false;
  if (version == 0) {
    if (h.size() != 55) return false;
  } else if (h.size() > 55 && h[55] != '-') {
    return false;
  }
  const int f0 = hex_digit(h[53]), f1 = hex_digit(h[54]);
  if (f0 < 0 || f1 < 0) return false;
  TraceContext t;
  if (!read_hex(h.substr(3, 32), t.trace_id) || !read_hex(h.substr(36, 16), t.parent_id)) return false;
  t.flags = static_cast<uint8_t>(f0 << 4 | f1);
  out = std::move(t);
  return true;
}

ParentKind trace_context_of(const std::string *traceparent, const std::string *tracestate, TraceContext &out) {
  if (!traceparent) return ParentKind::none;
  if (!parse_traceparent(*traceparent, out)) return ParentKind::invalid;
  if (tracestate && tracestate->size() <= 512) out.state = *tracestate;  // the spec's cap on a tracestate
  return ParentKind::parent;
}

// ---- span ------------------------------------------------------------------------------------------------------------

void random_bytes(uint8_t *p, size_t n) {
  thread_local std::mt19937_64 rng = [] {
    std::random_device rd;
    std::seed_seq seq{rd(), rd(), rd(), rd(), rd(), rd()};
    return std::mt19937_64(seq);
  }();
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(rng() >> 24);
}

Span build_span(const RequestTrace &r, const RandomFill &fill) {
  Span s;
  s.name = "llm_request";
  s.kind = 2;  // SPAN_KIND_SERVER
  if (r.parent) {
    s.trace_id = r.parent->trace_id;
    s.parent_span_id = r.parent->parent_id;
    s.has_parent = true;
    s.trace_state = r.parent->state;
  } else {
    draw_nonzero(s.trace_id, fill);
  }
  draw_nonzero(s.span_id, fill);

  const RequestClock &c = r.clock;
  const auto since_submit_s = [&](RequestClock::time_point t) { return std::max(0.0, std::chrono::duration<double>(t - c.submitted).count()); };
  const double e2e_s = since_submit_s(r.finished);
  const auto e2e_ns = static_cast<uint64_t>(std::llround(e2e_s * 1e9));
  s.end_ns = r.end_unix_ns;
  s.start_ns = r.end_unix_ns > e2e_ns ? r.end_unix_ns - e2e_ns : 0;
  std::optional<double> ttft_s, last_s;
  if (c.first_token) ttft_s = since_submit_s(*c.first_token);
  if (c.last_token) last_s = since_submit_s(*c.last_token);

  std::vector<Attr> &a = s.attrs;
  if (ttft_s) add(a, "gen_ai.latency.time_to_first_token", *ttft_s);
  add(a, "gen_ai.latency.e2e", e2e_s);
  if (c.queue_s) add(a, "gen_ai.latency.time_in_queue", *c.queue_s);
  if (ttft_s && c.queue_s) add(a, "gen_ai.latency.time_in_model_prefill", std::max(0.0, *ttft_s - *c.queue_s));
  if (ttft_s && last_s) add(a, "gen_ai.latency.time_in_model_decode", std::max(0.0, *last_s - *ttft_s));
  if (last_s && c.queue_s) add(a, "gen_ai.latency.time_in_model_inference", std::max(0.0, *last_s - *c.queue_s));
  // Both spellings of the token usage: backends read one or the other.
  const auto prompt_tokens = static_cast<int64_t>(c.prompt_tokens);
  add(a, "gen_ai.usage.prompt_tokens", prompt_tokens);
  add(a, "gen_ai.usage.completion_tokens", c.completion_tokens);
  add(a, "gen_ai.usage.input_tokens", prompt_tokens);
  add(a, "gen_ai.usage.output_tokens", c.completion_tokens);
  add(a, "gen_ai.request.id", r.request_id);
  if (r.top_p != 0) add(a, "gen_ai.request.top_p", r.top_p);
  if (r.max_tokens > 0) add(a, "gen_ai.request.max_tokens", r.max_tokens);
  if (r.temperature != 0) add(a, "gen_ai.request.temperature", r.temperature);
  if (r.n > 0) add(a, "gen_ai.request.n", static_cast<int64_t>(r.n));
  if (!r.model.empty()) {
    add(a, "gen_ai.request.model", r.model);
    add(a, "gen_ai.response.model", r.model);
  }
  // Only this engine counts these.
  add(a, "xenithium.finish_reason", r.finish);
  add(a, "xenithium.steps", c.steps);
  add(a, "xenithium.prefix_cache.hit_tokens", static_cast<int64_t>(c.cached_tokens));
  if (r.spec_steps > 0) add(a, "xenithium.spec.steps", r.spec_steps);
  if (c.drafted_tokens > 0) {
    add(a, "xenithium.spec.drafted_tokens", c.drafted_tokens);
    add(a, "xenithium.spec.accepted_tokens", c.accepted_tokens);
    if (r.spec_steps > 0) add(a, "xenithium.spec.depth_mean", static_cast<double>(c.drafted_tokens) / static_cast<double>(r.spec_steps));
    if (r.spec_depth_max > 0) add(a, "xenithium.spec.depth_max", r.spec_depth_max);
  }
  if (r.facts) add_facts(a, r, ttft_s);
  if (r.finish == "error") {
    s.error = true;
    s.status_message = "the request ended in an error";
  }
  return s;
}

// ---- wire ------------------------------------------------------------------------------------------------------------

std::string encode_json(const std::vector<Span> &spans, const Resource &res) {
  std::string o = "{\"resourceSpans\":[{\"resource\":{\"attributes\":";
  json_attrs(resource_attrs(res), o);
  o += "},\"scopeSpans\":[{\"scope\":{\"name\":";
  json::write_string(kScopeName, o);
  o += "},\"spans\":[";
  bool first = true;
  for (const Span &s : spans) {
    if (!first) o += ",";
    first = false;
    o += "{\"traceId\":\"" + hex_of(s.trace_id) + "\",\"spanId\":\"" + hex_of(s.span_id) + "\"";
    if (!s.trace_state.empty()) {
      o += ",\"traceState\":";
      json::write_string(s.trace_state, o);
    }
    if (s.has_parent) o += ",\"parentSpanId\":\"" + hex_of(s.parent_span_id) + "\"";
    o += ",\"name\":";
    json::write_string(s.name, o);
    o += ",\"kind\":" + std::to_string(s.kind) + ",\"startTimeUnixNano\":\"" + std::to_string(s.start_ns) +
         "\",\"endTimeUnixNano\":\"" + std::to_string(s.end_ns) + "\",\"attributes\":";
    json_attrs(s.attrs, o);
    if (s.error) {
      o += ",\"status\":{";
      if (!s.status_message.empty()) {
        o += "\"message\":";
        json::write_string(s.status_message, o);
        o += ",";
      }
      o += "\"code\":2}";
    }
    o += "}";
  }
  o += "]}]}]}";
  return o;
}

std::string encode_protobuf(const std::vector<Span> &spans, const Resource &res) {
  std::string resource;
  pb_attrs(resource, 1, resource_attrs(res));
  std::string scope;
  put_bytes(scope, 1, kScopeName);
  std::string scope_spans;
  put_bytes(scope_spans, 1, scope);
  for (const Span &s : spans) put_bytes(scope_spans, 2, pb_span(s));
  std::string resource_spans;
  put_bytes(resource_spans, 1, resource);
  put_bytes(resource_spans, 2, scope_spans);
  std::string req;
  put_bytes(req, 1, resource_spans);
  return req;
}

bool parse_protocol(std::string_view v, Protocol &out, std::string &err) {
  if (v.empty() || v == "http/protobuf") {
    out = Protocol::protobuf;
    return true;
  }
  if (v == "http/json") {
    out = Protocol::json;
    return true;
  }
  err = v == "grpc" ? "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL grpc is not supported: use http/protobuf (the default) or http/json, on the collector's HTTP port (4318)"
                    : "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL " + std::string(v) + " is not http/protobuf or http/json";
  return false;
}

bool normalize_endpoint(std::string_view url, std::string &out, std::string &err) {
  while (!url.empty() && url.back() == ' ') url.remove_suffix(1);
  while (!url.empty() && url.front() == ' ') url.remove_prefix(1);
  if (url.rfind("http://", 0) != 0) {
    err = url.rfind("https://", 0) == 0 ? "--otlp-traces-endpoint: https:// is not supported (plain OTLP/HTTP only): " + std::string(url)
                                        : "--otlp-traces-endpoint must be an http:// URL: " + std::string(url);
    return false;
  }
  const size_t host_end = url.find('/', 7);
  if (url.size() == 7 || host_end == 7) {
    err = "--otlp-traces-endpoint has no host: " + std::string(url);
    return false;
  }
  out.assign(url);
  if (host_end == std::string_view::npos) out += "/v1/traces";
  else if (host_end == url.size() - 1) out += "v1/traces";
  return true;
}

// ---- exporter --------------------------------------------------------------------------------------------------------

bool http_send(const std::string &url, const std::string &content_type, const std::string &body, std::chrono::milliseconds timeout,
               std::string &err) {
  try {
    const http::Response r = http::request("POST", url, body, std::chrono::duration<double>(timeout).count(), content_type);
    if (r.status >= 200 && r.status < 300) return true;
    err = "HTTP " + std::to_string(r.status);
    return false;
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
}

Exporter::Exporter(ExporterOptions o) : o_(std::move(o)) {
  o_.queue_capacity = std::max<size_t>(1, o_.queue_capacity);
  o_.batch_size = std::max<size_t>(1, o_.batch_size);
  th_ = std::thread([this] { loop(); });
}

Exporter::~Exporter() { stop(); }

bool Exporter::submit(Span s) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return false;
    if (q_.size() >= o_.queue_capacity) {
      ++st_.dropped;
      return false;
    }
    q_.push_back(std::move(s));
    if (q_.size() < o_.batch_size) return true;
  }
  cv_.notify_one();  // a full batch is ready: do not wait out the delay
  return true;
}

void Exporter::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    stop_ = true;
    stop_by_ = std::chrono::steady_clock::now() + o_.export_timeout;
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

bool Exporter::flush(std::chrono::milliseconds limit) {
  std::unique_lock<std::mutex> lk(mu_);
  kick_ = true;
  cv_.notify_all();
  return idle_cv_.wait_for(lk, limit, [this] { return q_.empty() && !sending_; });
}

ExporterStats Exporter::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return st_;
}

size_t Exporter::queued() const {
  std::lock_guard<std::mutex> lk(mu_);
  return q_.size();
}

void Exporter::loop() {
  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    cv_.wait_for(lk, o_.delay, [this] { return stop_ || kick_ || q_.size() >= o_.batch_size; });
    bool failed_at_stop = false;
    while (!q_.empty()) {
      // While stopping, a send gets what is left of the one limit the whole stop has.
      std::chrono::milliseconds limit = o_.export_timeout;
      if (stop_) {
        limit = std::min(limit, std::chrono::duration_cast<std::chrono::milliseconds>(stop_by_ - std::chrono::steady_clock::now()));
        if (limit.count() <= 0) {
          std::fprintf(stderr, "otel: shutdown: %zu span(s) not sent in time\n", q_.size());
          st_.failed += q_.size();
          q_.clear();
          break;
        }
      }
      std::vector<Span> batch;
      const size_t n = std::min(q_.size(), o_.batch_size);
      batch.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        batch.push_back(std::move(q_.front()));
        q_.pop_front();
      }
      sending_ = true;
      lk.unlock();
      const bool ok = send_batch(batch, limit);
      lk.lock();
      sending_ = false;
      if (ok) {
        st_.exported += batch.size();
      } else {
        st_.failed += batch.size();
        ++st_.failed_batches;
        if (stop_) {  // shutting down against a collector that does not answer: drop the rest, do not wait on it
          st_.failed += q_.size();
          q_.clear();
          failed_at_stop = true;
        }
      }
      ++st_.batches;
      if (q_.size() < o_.batch_size && !stop_ && !kick_) break;  // a partial batch waits for the delay again
    }
    kick_ = false;
    idle_cv_.notify_all();
    if (stop_ && (q_.empty() || failed_at_stop)) return;
  }
}

bool Exporter::send_batch(const std::vector<Span> &batch, std::chrono::milliseconds timeout) {
  const bool pb = o_.protocol == Protocol::protobuf;
  const std::string body = pb ? encode_protobuf(batch, o_.resource) : encode_json(batch, o_.resource);
  std::string err;
  const bool ok = o_.sender(o_.url, pb ? "application/x-protobuf" : "application/json", body, timeout, err);
  if (ok != last_ok_) {  // one line per change of state, not per batch
    if (ok) std::fprintf(stderr, "otel: exports to %s work again\n", o_.url.c_str());
    else std::fprintf(stderr, "otel: export to %s failed (%s): %zu span(s) dropped; further failures are counted, not logged\n", o_.url.c_str(), err.c_str(), batch.size());
    last_ok_ = ok;
  }
  return ok;
}

}  // namespace xenithium::server::otel
