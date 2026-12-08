// Xenithium · the engine proxy, /engine/<path>: forwards only the method and path pairs of engine-endpoints.md (not
// the request trace, not the event stream, which is relayed), with the browser's Authorization, Cookie and
// X-Xenithium-Client stripped and the admin token and the client name (chat@local, chat@<address>) added. The answer
// streams back as it comes; a browser that leaves closes the engine's connection, so the engine cancels the request.
// With no server it answers 502 engine_unreachable at once.
#include <algorithm>
#include <cctype>

#include "console.hpp"
#include "modules.hpp"
#include "proxy.hpp"

namespace xenithium::launch::web {

namespace {

// How long the engine may take to start its answer (a non-streamed reply comes whole at the end of its generation).
constexpr std::chrono::seconds kHeadLimit{600};
// One wait for the engine: between two, the proxy checks whether the browser left.
constexpr std::chrono::milliseconds kWaitStep{500};

[[noreturn]] void unreachable(std::string_view why) {
  throw ApiError(status::kBadGateway, "engine_unreachable", "The server is not answering (" + std::string(why) + "). Launch it in Serve, then try again.");
}

void forward(Console &c, Call &call) {
  if (!c.engine.endpoint()) unreachable("it is stopped");
  const std::string &target = call.req.target;  // "/engine/v1/models?x=1"
  UpstreamRequest up{.method = call.req.method,
                     .target = target.substr(std::string_view("/engine").size()),
                     .headers = forwarded_headers(call.req.headers),
                     .body = call.req.body};
  std::string error;
  const std::unique_ptr<UpstreamCall> engine = c.engine.open(std::move(up), client::chat_from(call.peer.address, call.peer.loopback), error);
  if (!engine) unreachable(error);
  const auto give_up = std::chrono::steady_clock::now() + kHeadLimit;
  while (!engine->read_head(kWaitStep)) {
    if (engine->connection_lost()) unreachable(engine->error());
    if (call.res.peer_closed()) return;  // the browser left before the engine answered: closing cancels it
    if (std::chrono::steady_clock::now() > give_up) unreachable("no answer within " + std::to_string(kHeadLimit.count()) + " s");
  }
  const std::string type = engine->header("Content-Type").value_or("application/octet-stream");
  if (!call.res.begin_stream(engine->status(), type, answer_headers(engine->headers()))) return;
  std::string piece;
  while (true) {
    piece.clear();
    const UpstreamCall::Read r = engine->read_body(piece, kWaitStep);
    if (r == UpstreamCall::Read::data && !call.res.write(piece)) return;  // the browser left: the engine sees the close
    if (r == UpstreamCall::Read::end || r == UpstreamCall::Read::failed) break;
    if (r == UpstreamCall::Read::timeout && call.res.peer_closed()) return;
  }
  call.res.end();
}

}  // namespace

void add_engine_proxy_routes(Router &router, Console &c) {
  for (const ProxiedEndpoint &e : kProxiedEndpoints) router.add(e.method, "/engine" + std::string(e.path), [&c](Call &call) { forward(c, call); });
  // Anything else under /engine is not forwarded, whatever its method.
  const RouteHandler refuse = [](Call &call) {
    throw ApiError(status::kNotFound, "not_found", call.req.method + " " + call.req.path + " is not an engine endpoint the console forwards.");
  };
  for (const std::string_view method : {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}) router.add(method, "/engine/{path...}", refuse);
}

}  // namespace xenithium::launch::web
