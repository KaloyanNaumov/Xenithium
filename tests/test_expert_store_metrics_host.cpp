// Xenithium · gate expert-store-metrics-host: /metrics carries the expert store's drives (server/expert_store_metrics.hpp).
// Written for this engine. Host only: no card, no server, no network.
// vLLM has no series with these names, so each keeps the `xenithium:` prefix. The checks: no store renders nothing; two drives
// render exactly the series list below, each with its type, one sample for each drive, the dir label next to the model label
// (and alone without one), a path's quote and backslash escaped; the histogram's buckets are cumulative and end at the count;
// the placement series (placed bytes, weight) appear for stripes only; counters end in _total.
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>

#include "xenithium/server/expert_store_metrics.hpp"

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
  std::map<std::string, std::string> type;    // base name -> counter | gauge | histogram
  std::map<std::string, std::string> sample;  // "name{labels}" -> value
};

Parsed parse(const std::string &text) {
  Parsed p;
  std::istringstream in(text);
  std::string ln;
  while (std::getline(in, ln)) {
    if (ln.rfind("# TYPE ", 0) == 0) {
      std::istringstream t(ln.substr(7));
      std::string name, type;
      t >> name >> type;
      p.type[name] = type;
    } else if (!ln.empty() && ln[0] != '#') {
      const size_t sp = ln.rfind(' ');
      p.sample[ln.substr(0, sp)] = ln.substr(sp + 1);
    }
  }
  return p;
}

core::Stats stats(bool striped) {
  core::Stats st;
  auto i = std::make_shared<core::ExpertStoreInfo>();
  i->striped = striped;
  i->bounds = {0.001, 0.01};
  core::ExpertStoreDir a, b;
  a.path = "/mnt/nvme0/x", a.weight = 4, a.placed_bytes = 4096, a.experts = 2, a.readers = 2, a.read_bytes = 8192, a.reads = 5, a.read_s = 0.25, a.max_read_ms = 12.5;
  a.buckets = {1, 3, 1}, a.buffered = 1, a.inflight = 2, a.queued = 7;
  b.path = "/mnt/with \"quote\"\\slash", b.weight = 1, b.placed_bytes = 1024, b.experts = 1, b.readers = 1, b.read_bytes = 100, b.reads = 1, b.read_s = 0.001, b.max_read_ms = 1;
  b.buckets = {1, 0, 0};
  i->dirs = {a, b};
  st.expert_store = i;
  return st;
}

}  // namespace

int main() {
  std::string s;
  server::append_expert_store_metrics(s, core::Stats{}, "");
  CHECK(s.empty(), "no store, nothing rendered");

  const char *names[] = {"xenithium:expert_store_read_bytes_total", "xenithium:expert_store_reads_total", "xenithium:expert_store_read_seconds",
                         "xenithium:expert_store_read_max_seconds", "xenithium:expert_store_buffered_reads_total", "xenithium:expert_store_inflight_reads",
                         "xenithium:expert_store_queued_reads", "xenithium:expert_store_readers"};
  const char *types[] = {"counter", "counter", "histogram", "gauge", "counter", "gauge", "gauge", "gauge"};
  s.clear();
  server::append_expert_store_metrics(s, stats(true), "{model_name=\"m\"}");
  Parsed p = parse(s);
  for (size_t i = 0; i < sizeof names / sizeof *names; ++i) CHECK(p.type.count(names[i]) && p.type[names[i]] == types[i], "%s is a %s", names[i], types[i]);
  CHECK(p.type.count("xenithium:expert_store_placed_bytes") && p.type.count("xenithium:expert_store_weight"), "stripes: placed bytes and weight");
  CHECK(p.type.size() == 10, "exactly the 10 series (%zu)", p.type.size());
  for (const auto &t : p.type)
    if (t.second == "counter") CHECK(t.first.size() > 6 && t.first.substr(t.first.size() - 6) == "_total", "%s is a counter and ends in _total", t.first.c_str());
  const std::string a = "{model_name=\"m\",dir=\"/mnt/nvme0/x\"}", b = "{model_name=\"m\",dir=\"/mnt/with \\\"quote\\\"\\\\slash\"}";
  CHECK(p.sample["xenithium:expert_store_read_bytes_total" + a] == "8192" && p.sample["xenithium:expert_store_reads_total" + a] == "5" &&
            p.sample["xenithium:expert_store_read_bytes_total" + b] == "100", "bytes and reads by dir (the second path's quote and backslash escaped)");
  CHECK(p.sample["xenithium:expert_store_inflight_reads" + a] == "2" && p.sample["xenithium:expert_store_queued_reads" + a] == "7" && p.sample["xenithium:expert_store_readers" + a] == "2",
        "inflight, queued, readers");
  CHECK(p.sample["xenithium:expert_store_read_max_seconds" + a] == "0.0125" && p.sample["xenithium:expert_store_placed_bytes" + a] == "4096" && p.sample["xenithium:expert_store_weight" + a] == "4",
        "max read in seconds, placed bytes, weight");
  const std::string h = "xenithium:expert_store_read_seconds";
  CHECK(p.sample[h + "_bucket{model_name=\"m\",dir=\"/mnt/nvme0/x\",le=\"0.001\"}"] == "1" && p.sample[h + "_bucket{model_name=\"m\",dir=\"/mnt/nvme0/x\",le=\"0.01\"}"] == "4" &&
            p.sample[h + "_bucket{model_name=\"m\",dir=\"/mnt/nvme0/x\",le=\"+Inf\"}"] == "5" && p.sample[h + "_count" + a] == "5" && p.sample[h + "_sum" + a] == "0.25",
        "the buckets are cumulative and the +Inf bucket is the count: %s", p.sample[h + "_bucket{model_name=\"m\",dir=\"/mnt/nvme0/x\",le=\"0.01\"}"].c_str());

  s.clear();
  server::append_expert_store_metrics(s, stats(false), "");
  p = parse(s);
  CHECK(p.type.size() == 8 && !p.type.count("xenithium:expert_store_weight"), "the GGUF in place: no placement series (%zu series)", p.type.size());
  CHECK(p.sample.count("xenithium:expert_store_reads_total{dir=\"/mnt/nvme0/x\"}") == 1, "without a model label the dir label stands alone");
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
