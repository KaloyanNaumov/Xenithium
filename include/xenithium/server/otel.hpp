// Xenithium · request tracing as OpenTelemetry: one span per finished request, exported over OTLP/HTTP.
//
// The span is `llm_request` of kind SERVER, parented on the request's W3C `traceparent` / `tracestate` headers, with its
// attributes under `gen_ai.*` (latencies in seconds, token usage, the request id, the sampling) and what only this engine
// counts under `xenithium.*`. No prompt or completion text ever goes into a span.
//
// The wire is OTLP/HTTP with a protobuf body (the OTLP default) or a JSON body (`OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=
// http/json`), both written here, so no library is added. gRPC and https:// are not supported.
//
// The exporter never blocks the caller: submit() puts the span on a bounded queue and a thread of its own batches and
// POSTs it; a full queue drops the new span and counts it. The limits are those of OpenTelemetry's batch span processor:
// 2048 spans held, up to 512 per request, at least every 5 s, 10 s for one export; a failed export drops its batch (no
// retry) and counts it. At shutdown the same 10 s are all there is for everything still to be sent.
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

#include "xenithium/core/request_facts.hpp"
#include "xenithium/server/request_timings.hpp"

namespace xenithium::server::otel {

// ---- the parent: W3C Trace Context -------------------------------------------------------------------------------------

struct TraceContext {
  std::array<uint8_t, 16> trace_id{};
  std::array<uint8_t, 8> parent_id{};  // the caller's span: the new span's parent
  uint8_t flags = 0;                   // bit 0: sampled
  std::string state;                   // tracestate, passed on as it came
  [[nodiscard]] bool sampled() const { return (flags & 1) != 0; }
};

// `traceparent` as the W3C recommendation reads it: `00-<32 hex>-<16 hex>-<2 hex>` in lower case, neither id all zero;
// a later version may append `-...` (its first four fields are read), version `ff` is invalid. false = not a valid header
// (`out` untouched): the request then starts a trace of its own.
[[nodiscard]] bool parse_traceparent(std::string_view header, TraceContext &out);

enum class ParentKind : uint8_t { none, parent, invalid };  // no header / a valid one / one that does not parse
// The headers of a request (null = absent). `tracestate` only rides with a valid `traceparent`.
[[nodiscard]] ParentKind trace_context_of(const std::string *traceparent, const std::string *tracestate, TraceContext &out);

// ---- the span ----------------------------------------------------------------------------------------------------------

using AttrValue = std::variant<std::string, int64_t, double, bool>;
struct Attr {
  std::string key;
  AttrValue value;
};

struct Span {
  std::array<uint8_t, 16> trace_id{};
  std::array<uint8_t, 8> span_id{}, parent_span_id{};
  bool has_parent = false;
  std::string trace_state;
  std::string name;
  int kind = 2;  // SPAN_KIND_SERVER
  uint64_t start_ns = 0, end_ns = 0;  // Unix time
  std::vector<Attr> attrs;
  bool error = false;  // STATUS_CODE_ERROR
  std::string status_message;
};

// What the server knows of a finished request (a record the tests can fake).
struct RequestTrace {
  std::string request_id;  // the response id (chatcmpl-..., cmpl-..., resp_..., msg_...)
  std::string model;
  RequestClock clock;                    // the same summary the requests log and the answer's timings read
  RequestClock::time_point finished{};   // when the answer ended
  uint64_t end_unix_ns = 0;              // that moment as Unix time: the span ends here, finished - submitted after it starts
  double temperature = 0, top_p = 0;     // the sampling the request ran with; 0 = not set (left out)
  int64_t max_tokens = 0;
  int n = 1;
  int64_t spec_steps = 0;                // of its engine steps, the speculative ones
  int64_t spec_depth_max = 0;            // the most drafts one step of it carried
  // What the engine counted for the request alone (core/request_facts.hpp), summed over its choices; null when the engine sent none
  // (a request cancelled before its last event reached the server, an engine without them): the xenithium.* attributes that come
  // from them are then left out, not written as zeros.
  std::optional<core::RequestFacts> facts;
  std::string finish;                    // "stop", "length", "abort" or "error"
  std::optional<TraceContext> parent;    // the request's traceparent, when it sent a valid one
};

using RandomFill = std::function<void(uint8_t *, size_t)>;
// Random bytes from a per-thread generator seeded by the system's entropy.
void random_bytes(uint8_t *p, size_t n);

// The request's span. Ids come from `fill` (never all zero: a zero draw is redrawn). Parent: the request's traceparent
// when it sent one, else a new trace.
[[nodiscard]] Span build_span(const RequestTrace &r, const RandomFill &fill = random_bytes);

// ---- the wire ----------------------------------------------------------------------------------------------------------

struct Resource {
  std::string service_name = "xenithium";
  std::string service_version;
  int64_t pid = 0;
};
inline constexpr const char *kScopeName = "xenithium.server";

// An ExportTraceServiceRequest as OTLP/JSON (ids in hex, 64-bit integers as strings) and as protobuf.
[[nodiscard]] std::string encode_json(const std::vector<Span> &spans, const Resource &res);
[[nodiscard]] std::string encode_protobuf(const std::vector<Span> &spans, const Resource &res);

// ---- the endpoint ------------------------------------------------------------------------------------------------------

enum class Protocol : uint8_t { protobuf, json };
// `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`'s value: "" / "http/protobuf" / "http/json"; false (with `err`) for "grpc" and the rest.
[[nodiscard]] bool parse_protocol(std::string_view v, Protocol &out, std::string &err);

// The endpoint is the full URL of the traces signal, as OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is (used as given); a URL with no
// path gets `/v1/traces`. Only http:// is supported.
[[nodiscard]] bool normalize_endpoint(std::string_view url, std::string &out, std::string &err);

// ---- the exporter ------------------------------------------------------------------------------------------------------

// One export's limit, and the limit of the whole of stop(): OpenTelemetry's default export timeout.
inline constexpr std::chrono::milliseconds kExportTimeout{10'000};

// Sends one request body within `timeout`; false + `err` on a connection failure, a timeout or a status other than 2xx.
using Sender = std::function<bool(const std::string &url, const std::string &content_type, const std::string &body,
                                  std::chrono::milliseconds timeout, std::string &err)>;
// The real sender: POST over util/http (plain http://).
[[nodiscard]] bool http_send(const std::string &url, const std::string &content_type, const std::string &body, std::chrono::milliseconds timeout,
                             std::string &err);

struct ExporterOptions {
  std::string url;  // normalized
  Protocol protocol = Protocol::protobuf;
  Resource resource;
  size_t queue_capacity = 2048;
  size_t batch_size = 512;
  std::chrono::milliseconds delay{5000};  // the longest a span waits for a full batch
  std::chrono::milliseconds export_timeout = kExportTimeout;
  Sender sender = http_send;
};

struct ExporterStats {
  uint64_t exported = 0;  // spans a collector accepted
  uint64_t dropped = 0;   // spans refused by a full queue
  uint64_t failed = 0;    // spans lost with a failed export
  uint64_t batches = 0, failed_batches = 0;
};

class Exporter {
 public:
  explicit Exporter(ExporterOptions o);  // starts the thread
  ~Exporter();                           // stop()
  Exporter(const Exporter &) = delete;
  Exporter &operator=(const Exporter &) = delete;

  // Never blocks on the network or on the thread's export; false = dropped (the queue was full).
  bool submit(Span s);
  // Sends what is queued (one pass) and joins the thread; returns within export_timeout, what is not sent by then is
  // counted failed. Idempotent.
  void stop();
  // Waits until the queue is empty and no export is in flight, up to `limit`; for tests and the shutdown.
  bool flush(std::chrono::milliseconds limit);
  [[nodiscard]] ExporterStats stats() const;
  [[nodiscard]] size_t queued() const;

 private:
  void loop();
  bool send_batch(const std::vector<Span> &batch, std::chrono::milliseconds timeout);

  ExporterOptions o_;
  mutable std::mutex mu_;
  std::condition_variable cv_, idle_cv_;
  std::deque<Span> q_;
  bool stop_ = false, sending_ = false, kick_ = false;
  std::chrono::steady_clock::time_point stop_by_{};  // set with stop_
  ExporterStats st_;
  bool last_ok_ = true;  // the log line is on a change of state, not per batch
  std::thread th_;
};

}  // namespace xenithium::server::otel
