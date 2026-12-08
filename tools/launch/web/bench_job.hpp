// Xenithium · one benchmark run (POST /api/bench/runs), the body of its job: the server made to serve the model with
// the chosen settings preset (JobServer: on the running server as it is for the saved settings), the benchmark preset's
// phases run through the bench library one scenario at a time with the engine's status, settings and counters read
// around them, the run stored as xenithium.bench/1 (bench_record.hpp), and the server put back as it was.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "bench_presets.hpp"
#include "bench_runs.hpp"
#include "console.hpp"
#include "job_runner.hpp"

namespace xenithium::launch::web {

struct BenchRunRequest {
  int64_t run_id = 0;
  std::string model_id{};
  std::optional<PresetSettings> preset{};  // nullopt = the model's saved settings
  BenchPreset bench{};
};

void run_benchmark(Console &c, BenchRunStore &runs, const BenchRunRequest &r, Job &job, const ServerControl::Lease &lease);

}  // namespace xenithium::launch::web
