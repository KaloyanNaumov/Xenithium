// Xenithium · the bench library's client on the engine the console runs (bench_endpoint.hpp).
#include "bench_endpoint.hpp"

namespace xenithium::launch::web {

namespace {

// The bench tool's own limits (tools/bench/main.cpp): the model list and the capability probe, and one request (a
// 250K-token prompt on a slow endpoint still fits).
constexpr double kSetupTimeoutS = 60;
constexpr double kRequestTimeoutS = 1800;

}  // namespace

std::optional<ServedEndpoint> open_served_endpoint(const std::string &base_url, const std::string &admin_token, std::string &err) {
  if (base_url.empty()) {
    err = "no server runs";
    return std::nullopt;
  }
  std::optional<bench::Endpoint> endpoint = bench::parse_endpoint(base_url + "/v1", err);
  if (!endpoint) return std::nullopt;
  endpoint->api_key = admin_token;
  const std::optional<bench::ModelInfo> served = bench::served_model(*endpoint, "", kSetupTimeoutS, err);
  if (!served) return std::nullopt;
  bench::Capabilities caps = bench::probe_capabilities(*endpoint, served->id, kSetupTimeoutS);
  caps.max_model_len = served->max_model_len;
  caps.kv_pool_tokens = served->kv_pool_tokens;
  return ServedEndpoint{.client = bench::Client(*endpoint, served->id, caps, kRequestTimeoutS), .model = *served};
}

}  // namespace xenithium::launch::web
