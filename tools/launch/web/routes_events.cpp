// Xenithium · the live stream and its history: GET /api/events (one server-sent stream per tab carrying everything,
// the engine's events relayed from the backend's one connection) and GET /api/history (the engine's ticks of the last
// 15 minutes, one per 5 s, for a page that just opened).
#include <chrono>

#include "clock.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "modules.hpp"
#include "sse.hpp"

namespace xenithium::launch::web {

namespace {

// A comment line this often keeps a quiet stream open through proxies and lets a dead peer show.
constexpr std::chrono::seconds kHeartbeat{15};
// One wait for frames: between two, the stream checks the peer and the session.
constexpr std::chrono::milliseconds kWaitStep{1000};

// What a new stream gets first: the server, the console's active alerts, the engine connection and its active alerts,
// then each module's snapshot.
void send_first_frames(Console &c, Subscriber &s) {
  s.push(sse_frame("server", json::dump(c.server.info())));
  for (const ConsoleAlert &a : c.alerts.active()) s.push(sse_frame("alert", json::dump(a.to_json(true))));
  const bool connected = c.relay.connected();
  s.push(sse_frame("engine.reset", json::dump(jobj({{"connected", jbool(connected)}}))));
  if (connected)
    for (const std::string &alert : c.relay.active_alerts()) s.push(sse_frame("engine.alert", alert));
  c.open_stream(s);
}

void stream_events(Console &c, Call &call) {
  if (!call.res.begin_stream(status::kOk, "text/event-stream; charset=utf-8", {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}})) return;
  if (!call.res.streaming()) return;  // HEAD: the head only
  const std::shared_ptr<Subscriber> sub = c.events.subscribe();
  send_first_frames(c, *sub);
  auto quiet_since = std::chrono::steady_clock::now();
  while (true) {
    const std::vector<std::string> frames = sub->take(kWaitStep);
    std::string out;
    for (const std::string &f : frames) out += f;
    if (out.empty() && std::chrono::steady_clock::now() - quiet_since >= kHeartbeat) out = sse_comment("hb");
    if (!out.empty()) {
      if (!call.res.write(out)) break;
      quiet_since = std::chrono::steady_clock::now();
    }
    if (sub->dropped() || call.res.peer_closed()) break;
    if (c.access.token_required() && !c.access.signed_in(call.req)) break;  // signed out, or a new token ended the session
  }
  c.events.unsubscribe(sub);
}

}  // namespace

void add_events_routes(Router &router, Console &c) {
  router.add("GET", "/api/events", [&c](Call &call) { stream_events(c, call); });

  router.add("GET", "/api/history", [&c](Call &call) {
    const int64_t since = std::atoll(call.query("since_ms").value_or("0").c_str());
    json::Value points = jarr();
    for (json::Value &p : c.relay.history().points(since)) points.push(std::move(p));
    reply_json(call.res, status::kOk, jobj({{"points", points}}));
  });
}

}  // namespace xenithium::launch::web
