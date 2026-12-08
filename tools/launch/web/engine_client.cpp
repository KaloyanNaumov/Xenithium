// Xenithium · the console's client of the running engine (engine_client.hpp).
#include "engine_client.hpp"

namespace xenithium::launch::web {

std::string client::chat_from(std::string_view peer_address, bool loopback) {
  return loopback ? std::string("chat@local") : "chat@" + std::string(peer_address);
}

json::Value EngineReply::json() const {
  json::Value v;
  return json::parse(body, v) ? v : json::Value();
}

EngineClient::EngineClient(std::function<std::string()> admin_token) : admin_token_(std::move(admin_token)) {}

void EngineClient::set_endpoint(std::optional<EngineEndpoint> e) {
  std::lock_guard<std::mutex> g(mu_);
  endpoint_ = std::move(e);
}

std::optional<EngineEndpoint> EngineClient::endpoint() const {
  std::lock_guard<std::mutex> g(mu_);
  return endpoint_;
}

std::string EngineClient::base_url() const {
  const std::optional<EngineEndpoint> e = endpoint();
  return e ? "http://" + e->host + ":" + std::to_string(e->port) : std::string();
}

std::unique_ptr<UpstreamCall> EngineClient::open(UpstreamRequest req, std::string_view client_name, std::string &error) const {
  const std::optional<EngineEndpoint> e = endpoint();
  if (!e) {
    error = "no server is running";
    return nullptr;
  }
  if (const std::string token = admin_token_ ? admin_token_() : std::string(); !token.empty())
    req.headers.emplace_back("Authorization", "Bearer " + token);
  req.headers.emplace_back("X-Xenithium-Client", std::string(client_name));
  auto c = std::make_unique<UpstreamCall>();
  if (!c->open(e->host, e->port, req, kConnectTimeout)) {
    error = c->error();
    return nullptr;
  }
  return c;
}

EngineReply EngineClient::call(UpstreamRequest req, std::string_view client_name, std::chrono::milliseconds timeout) const {
  EngineReply r;
  const std::unique_ptr<UpstreamCall> c = open(std::move(req), client_name, r.error);
  if (!c) return r;
  if (!c->read_head(timeout)) {
    r.error = c->error();
    return r;
  }
  r.status = c->status();
  r.reachable = c->read_all(r.body, timeout);
  if (!r.reachable) r.error = c->error().empty() ? "the answer did not complete in time" : c->error();
  return r;
}

EngineReply EngineClient::get(std::string_view target, std::string_view client_name, std::chrono::milliseconds timeout) const {
  return call({.method = "GET", .target = std::string(target), .headers = {{"Accept", "application/json"}}, .body = {}}, client_name, timeout);
}

EngineReply EngineClient::post(std::string_view target, const json::Value &body, std::string_view client_name, std::chrono::milliseconds timeout) const {
  return call({.method = "POST", .target = std::string(target), .headers = {{"Content-Type", "application/json"}, {"Accept", "application/json"}}, .body = json::dump(body)},
              client_name, timeout);
}

}  // namespace xenithium::launch::web
