// Xenithium · the backend's one connection to the engine's event stream (engine_relay.hpp).
#include "engine_relay.hpp"

#include "api_error.hpp"
#include "json_out.hpp"
#include "sse.hpp"

namespace xenithium::launch::web {

namespace {

// Between two tries to reach a stream: soon after a server starts, slower against an engine without an event stream.
constexpr std::chrono::milliseconds kRetry{1000};
constexpr std::chrono::milliseconds kRetryNoStream{5000};
constexpr std::chrono::milliseconds kHeadTimeout{2000};
// One read waits this long, so a stop or another server is noticed.
constexpr std::chrono::milliseconds kReadStep{500};
constexpr const char *kLoopPhases[4] = {"prefill", "restore", "decode", "idle"};

}  // namespace

// ---- TickHistory

void TickHistory::add_tick(const json::Value &tick) {
  const std::optional<int64_t> t = int_at(tick, "t_ms");
  if (!t) return;
  std::lock_guard<std::mutex> g(mu_);
  const int64_t index = *t / kPointMs;
  if (buckets_.empty() || buckets_.back().index != index) {
    Bucket fresh;
    fresh.index = index;
    buckets_.push_back(fresh);
  }
  Bucket &b = buckets_.back();
  b.t_ms = *t;
  ++b.ticks;
  b.gen_tok_s_sum += number_at(tick, "gen_tok_s").value_or(0);
  if (const json::Value *step = tick.get_object("step_ms")) {
    ++b.stepped;
    b.step_p50_sum += number_at(*step, "p50").value_or(0);
  }
  b.decode_floor_ms = number_at(tick, "decode_floor_ms");
  if (const json::Value *queue = tick.get_object("queue")) b.running = int_at(*queue, "running").value_or(0);
  if (const json::Value *loop = tick.get_object("loop_s"))
    for (int i = 0; i < 4; ++i) b.loop_s[i] += number_at(*loop, kLoopPhases[i]).value_or(0);
  while (!buckets_.empty() && buckets_.front().t_ms < *t - kWindowMs) buckets_.pop_front();
}

void TickHistory::clear() {
  std::lock_guard<std::mutex> g(mu_);
  buckets_.clear();
}

json::Value TickHistory::point_of(const Bucket &b) {
  json::Value loop = json::Value::object();
  for (int i = 0; i < 4; ++i) loop.set(kLoopPhases[i], jnum(b.loop_s[i]));
  return jobj({{"t_ms", jint(b.t_ms)},
               {"gen_tok_s", jnum(b.ticks > 0 ? b.gen_tok_s_sum / b.ticks : 0)},
               {"step_ms_p50", b.stepped > 0 ? jnum(b.step_p50_sum / b.stepped) : jnull()},
               {"decode_floor_ms", jnum_or_null(b.decode_floor_ms)},
               {"running", jint(b.running)},
               {"loop_s", loop}});
}

std::vector<json::Value> TickHistory::points(int64_t since_ms) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<json::Value> out;
  for (const Bucket &b : buckets_)
    if (b.t_ms >= since_ms) out.push_back(point_of(b));
  return out;
}

// ---- EngineRelay

EngineRelay::EngineRelay(EngineClient &engine, EventHub &hub) : engine_(engine), hub_(hub) {}

EngineRelay::~EngineRelay() { stop(); }

void EngineRelay::start() {
  running_ = true;
  thread_ = std::thread([this] { run(); });
}

void EngineRelay::stop() {
  running_ = false;
  if (thread_.joinable()) thread_.join();
}

std::vector<std::string> EngineRelay::active_alerts() const {
  std::lock_guard<std::mutex> g(alerts_mu_);
  std::vector<std::string> out;
  for (const auto &[id, text] : alerts_) out.push_back(text);
  return out;
}

void EngineRelay::set_connected(bool on) {
  if (connected_.exchange(on) == on) return;
  if (!on) {
    std::lock_guard<std::mutex> g(alerts_mu_);
    alerts_.clear();  // what the engine said no longer holds; it sends its active alerts again on the next connection
  }
  hub_.publish("engine.reset", jobj({{"connected", jbool(on)}}));
}

void EngineRelay::run() {
  while (running_) {
    const std::optional<EngineEndpoint> e = engine_.endpoint();
    if (!e) {
      set_connected(false);
      std::this_thread::sleep_for(kReadStep);
      continue;
    }
    if (e->pid != history_pid_) {  // another server: its ticks start a new history
      history_.clear();
      history_pid_ = e->pid;
    }
    if (follow(*e) == StreamEnd::ended_early) wait_before_retry(kRetry);
  }
  set_connected(false);
}

void EngineRelay::wait_before_retry(std::chrono::milliseconds wait) const {
  for (auto waited = std::chrono::milliseconds(0); waited < wait && running_; waited += kReadStep) std::this_thread::sleep_for(kReadStep);
}

EngineRelay::StreamEnd EngineRelay::follow(const EngineEndpoint &e) {
  std::string error;
  const UpstreamRequest req{.method = "GET",
                            .target = "/xenithium/v1/events?interval_ms=" + std::to_string(kTickIntervalMs),
                            .headers = {{"Accept", "text/event-stream"}},
                            .body = {}};
  const std::unique_ptr<UpstreamCall> call = engine_.open(req, client::kConsole, error);
  if (!call || !call->read_head(kHeadTimeout) || call->status() != status::kOk) {
    set_connected(false);
    const bool no_stream = call && call->status() == status::kNotFound;  // an engine without the event stream
    wait_before_retry(no_stream ? kRetryNoStream : kRetry);
    return StreamEnd::refused;
  }
  set_connected(true);
  const auto opened = std::chrono::steady_clock::now();
  SseParser parser;
  std::string bytes;
  StreamEnd end = StreamEnd::server_changed;
  while (running_) {
    const std::optional<EngineEndpoint> now = engine_.endpoint();
    if (!now || now->pid != e.pid) break;  // the server stopped or another one runs
    bytes.clear();
    const UpstreamCall::Read r = call->read_body(bytes, kReadStep);
    if (r == UpstreamCall::Read::end || r == UpstreamCall::Read::failed) {
      // A stream the engine ends while it runs: retried, but not at once (an engine that ends every stream after its
      // first event would otherwise be asked again thousands of times a second, and every browser with it).
      end = std::chrono::steady_clock::now() - opened < kStreamMinLife ? StreamEnd::ended_early : StreamEnd::ended;
      break;
    }
    parser.feed(bytes, [this](std::string_view name, std::string_view data) { on_event(name, data); });
  }
  set_connected(false);
  return end;
}

void EngineRelay::on_event(std::string_view name, std::string_view data) {
  if (name == "tick" || name == "alert") {
    json::Value v;
    if (json::parse(data, v)) {
      if (name == "tick") {
        history_.add_tick(v);
      } else if (const std::optional<std::string> id = string_at(v, "id")) {
        std::lock_guard<std::mutex> g(alerts_mu_);
        if (bool_at(v, "active").value_or(false)) alerts_[*id] = std::string(data);
        else alerts_.erase(*id);
      }
    }
  }
  hub_.publish_engine(name, data);
}

}  // namespace xenithium::launch::web
