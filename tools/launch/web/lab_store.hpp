// Xenithium · the Lab's experiments as the console keeps them: models/console/lab/<id>.json, each the API's
// LabExperiment (dashboard/console/src/lib/api/types.ts), ids `exp-<n>` counting up from 1.
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

class LabStore {
 public:
  explicit LabStore(std::string dir);

  // Newest first; of one model when model_id is given.
  [[nodiscard]] std::vector<json::Value> experiments(const std::optional<std::string> &model_id) const;
  // A new experiment's id (`exp-<n>`, one past the highest kept).
  [[nodiscard]] std::string next_id() const;
  // Writes an experiment under its id. Throws std::runtime_error naming the path.
  void save(const json::Value &experiment);
  // An id that is not kept is no error (it is gone already).
  void remove(std::string_view id);

 private:
  [[nodiscard]] std::string file_of(std::string_view id) const;

  std::string dir_;
  mutable std::mutex mu_;
};

// The number of an id `exp-<n>`; nullopt for any other text (never a path).
[[nodiscard]] std::optional<int64_t> experiment_number(std::string_view id);

}  // namespace xenithium::launch::web
