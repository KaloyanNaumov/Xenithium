// Xenithium · the usual step-time band per stream count, learned while a benchmark runs (bench_bands.hpp).
#include "bench_bands.hpp"

#include <algorithm>

#include "json_out.hpp"
#include "stats.hpp"

namespace xenithium::launch::web {

namespace {

// The band's edges: the 10th and 90th percentile of the ratios, so a stray tick does not widen it.
constexpr double kLowShare = 0.10;
constexpr double kHighShare = 0.90;

}  // namespace

BandRecorder::BandRecorder(EventHub &hub)
    : listening_(hub.on_engine_event([this](std::string_view name, std::string_view data) {
        if (name == "tick") on_tick(data);
      })) {}

void BandRecorder::on_tick(std::string_view json_text) {
  json::Value tick;
  if (!json::parse(json_text, tick) || !tick.is_object()) return;
  const json::Value *step = tick.get_object("step_ms");
  const json::Value *queue = tick.get_object("queue");
  const std::optional<double> p50 = step ? number_at(*step, "p50") : std::nullopt;
  const std::optional<double> floor = number_at(tick, "decode_floor_ms");
  const int64_t running = queue ? int_at(*queue, "running").value_or(0) : 0;
  if (!p50 || !floor || *floor <= 0 || running <= 0) return;
  std::lock_guard<std::mutex> g(mu_);
  ratios_[running].push_back(*p50 / *floor);
}

json::Value BandRecorder::bands() const {
  std::lock_guard<std::mutex> g(mu_);
  json::Value out = jarr();
  for (auto [streams, ratios] : ratios_) {
    if (ratios.size() < kMinTicks) continue;
    std::ranges::sort(ratios);
    out.push(jobj({{"streams", jint(streams)}, {"low_ratio", jround(bench::percentile(ratios, kLowShare), 2)}, {"high_ratio", jround(bench::percentile(ratios, kHighShare), 2)}}));
  }
  return out;
}

}  // namespace xenithium::launch::web
