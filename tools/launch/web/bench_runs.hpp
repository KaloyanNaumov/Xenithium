// Xenithium · the benchmark runs this console keeps: models/console/bench/runs/<id>/results.json (bench_record.hpp),
// with ids counting up from 1 over measured and imported runs. And what the runs teach: a model's usual step-time
// bands (GET /api/bands) and its speed for the estimates, both from its newest run measured on this machine.
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "bench_spec.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

class BenchRunStore {
 public:
  explicit BenchRunStore(std::string dir);

  // The API's Runs, newest first; of one model when model_id is given.
  [[nodiscard]] std::vector<json::Value> summaries(const std::optional<std::string> &model_id) const;
  // The stored file of run `id`; nullopt when there is none.
  [[nodiscard]] std::optional<json::Value> record(int64_t id) const;
  // A new run's id. Its folder is made at once, so two runs never share one; release_id() takes back one whose run
  // ended without a record (cancelled, failed).
  [[nodiscard]] int64_t reserve_id();
  void release_id(int64_t id);
  // Writes a record under its id. Throws std::runtime_error naming the path.
  void save(const json::Value &record);
  // Stores an imported file under a new id and returns its summary; ApiError 400 invalid when it is no result.
  [[nodiscard]] json::Value import(const json::Value &content, std::string_view file_name);
  // GET /api/bands: {model_id, run_id, bands} of the newest run measured here that learned bands; none: run_id null.
  [[nodiscard]] json::Value bands(const std::string &model_id) const;
  // The model's speed from its newest run measured here; assumed_speed() without one.
  [[nodiscard]] ModelSpeed speed_of(const std::string &model_id) const;

 private:
  [[nodiscard]] std::vector<json::Value> records() const;  // every readable record, newest (highest id) first
  [[nodiscard]] std::string file_of(int64_t id) const;
  [[nodiscard]] int64_t next_id() const;

  std::string dir_;
  mutable std::mutex mu_;
};

}  // namespace xenithium::launch::web
