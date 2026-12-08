// Xenithium · one Lab experiment (POST /api/lab/experiments), the body of its job: one setting at two values, each on
// a freshly started server over the model's saved settings. Both arms answer the same short prompts greedily at a
// fixed length (bench::Session::greedy), so their replies compare token for token; the engine's counters (the stats
// endpoint) give the step time, tokens per step and acceptance by draft position, the bench library's decode at depth
// the speed by context. The verdict says whether the output changed, on how many prompts, and lists them: a setting never
// changes output silently. The server is put back as it was afterwards.
#pragma once

#include <string>
#include <vector>

#include "console.hpp"
#include "job_runner.hpp"
#include "lab_store.hpp"

namespace xenithium::launch::web {

// A setting the Lab varies (GET /api/lab/options): one with a closed list of values that the server reads and that
// changes speed, memory or output (capacity, drafting, prompt processing, numerics).
struct LabDimension {
  std::string key{};
  std::string name{};
  std::vector<std::string> values{};
};
// For a model's arch ("" = not known: every setting applies); never the settings that emulate other cards.
[[nodiscard]] std::vector<LabDimension> lab_dimensions(const Catalog &catalog, std::string_view arch);

struct LabRequest {
  std::string experiment_id{};
  std::string model_id{};
  LabDimension dimension{};
  std::string baseline{};
  std::string candidate{};
  std::string corpus_id{};
};

void run_experiment(Console &c, LabStore &store, const LabRequest &r, Job &job, const ServerControl::Lease &lease);

}  // namespace xenithium::launch::web
