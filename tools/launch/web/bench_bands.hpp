// Xenithium · a model's usual step-time band per stream count (GET /api/bands), learned while a benchmark runs: each
// engine tick (the event stream) with decode steps gives its median step over the decode floor, at the stream count
// running then. The band is the middle 80 % of those ratios. Serve marks a step time outside the band of its stream count. An engine
// that does not compute the decode floor yet teaches nothing: the bands stay empty, as the contract has it without
// a benchmark.
#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string_view>
#include <vector>

#include "events.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

class BandRecorder {
 public:
  // Fewer ticks than this at one stream count say nothing about its spread: no band for it.
  static constexpr size_t kMinTicks = 4;

  explicit BandRecorder(EventHub &hub);  // listens from now until destroyed

  // [{streams, low_ratio, high_ratio}], by stream count.
  [[nodiscard]] json::Value bands() const;

 private:
  void on_tick(std::string_view json_text);

  mutable std::mutex mu_;
  std::map<int64_t, std::vector<double>> ratios_{};  // by streams running
  EventHub::Subscription listening_{};  // last: ends the callbacks before the members above go
};

}  // namespace xenithium::launch::web
