// Xenithium · gate expert-exchange-metrics-host: /metrics carries the live expert exchange (server/expert_exchange_metrics.hpp).
// Written for this engine. Host only: no card, no server, no network.
// vLLM has no series for it, so every name keeps the `xenithium:` prefix. The checks: the exchange off renders nothing; on
// renders exactly the series list below with its types; counters end in _total; the bytes counter has the direction label
// in and out next to the model label; the values are the stats' fields.
#include <cstdio>
#include <map>
#include <sstream>
#include <string>

#include "xenithium/server/expert_exchange_metrics.hpp"

namespace core = xenithium::core;
namespace server = xenithium::server;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

struct Parsed {
  std::map<std::string, std::string> type;    // base name -> counter | gauge
  std::map<std::string, std::string> sample;  // "name{labels}" -> value
};

Parsed parse(const std::string &text) {
  Parsed p;
  std::istringstream in(text);
  std::string ln;
  while (std::getline(in, ln)) {
    if (ln.rfind("# TYPE ", 0) == 0) {
      std::istringstream t(ln.substr(7));
      std::string n, ty;
      t >> n >> ty;
      p.type[n] = ty;
    } else if (!ln.empty() && ln[0] != '#') {
      const size_t sp = ln.rfind(' ');
      p.sample[ln.substr(0, sp)] = ln.substr(sp + 1);
    }
  }
  return p;
}

}  // namespace

int main() {
  const std::string label = "{model_name=\"m\"}";

  {  // off: nothing
    core::Stats st;
    std::string s;
    server::append_expert_exchange_metrics(s, st, label);
    CHECK(s.empty(), "exchange off renders nothing, got %zu bytes", s.size());
  }

  core::Stats st;
  st.expert_exchange.on = true;
  st.expert_exchange.rounds = 12, st.expert_exchange.swaps = 150, st.expert_exchange.deferred = 3;
  st.expert_exchange.bytes_in = 150ull * 2 * 1769472, st.expert_exchange.bytes_out = 150ull * 2 * 1769472 + 7;
  st.expert_exchange.hot_experts = 20000, st.expert_exchange.experts = 24576;
  std::string s;
  server::append_expert_exchange_metrics(s, st, label);
  const Parsed p = parse(s);

  const std::map<std::string, std::string> want = {
      {"xenithium:expert_exchange_rounds_total", "counter"}, {"xenithium:expert_exchange_swaps_total", "counter"},
      {"xenithium:expert_exchange_deferred_total", "counter"}, {"xenithium:expert_exchange_bytes_total", "counter"},
      {"xenithium:experts_hot", "gauge"},                      {"xenithium:experts_total", "gauge"}};
  CHECK(p.type == want, "the series list and types are exactly the documented six");
  for (const auto &[n, ty] : p.type) CHECK(ty != "counter" || (n.size() > 6 && n.compare(n.size() - 6, 6, "_total") == 0), "counter %s ends in _total", n.c_str());
  CHECK(s.find("vllm:") == std::string::npos, "no vllm: name (vLLM has no such series)");

  auto val = [&](const std::string &k) { return p.sample.count(k) ? p.sample.at(k) : std::string("<absent>"); };
  CHECK(val("xenithium:expert_exchange_rounds_total{model_name=\"m\"}") == "12", "rounds");
  CHECK(val("xenithium:expert_exchange_swaps_total{model_name=\"m\"}") == "150", "swaps");
  CHECK(val("xenithium:expert_exchange_deferred_total{model_name=\"m\"}") == "3", "deferred");
  CHECK(val("xenithium:expert_exchange_bytes_total{model_name=\"m\",direction=\"in\"}") == std::to_string(150ull * 2 * 1769472), "bytes in");
  CHECK(val("xenithium:expert_exchange_bytes_total{model_name=\"m\",direction=\"out\"}") == std::to_string(150ull * 2 * 1769472 + 7), "bytes out");
  CHECK(val("xenithium:experts_hot{model_name=\"m\"}") == "20000", "hot experts");
  CHECK(val("xenithium:experts_total{model_name=\"m\"}") == "24576", "all experts");

  {  // no model label: the direction label stands alone
    std::string t;
    server::append_expert_exchange_metrics(t, st, "");
    const Parsed q = parse(t);
    CHECK(q.sample.count("xenithium:expert_exchange_bytes_total{direction=\"in\"}") == 1, "empty label: direction alone");
    CHECK(q.sample.count("xenithium:experts_hot") == 1, "empty label: bare gauge");
  }

  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
