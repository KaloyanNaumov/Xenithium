// Xenithium · benchmark presets: what a run measures. The built-in `builtin:quick` and
// `builtin:full` are read only; the operator's own are models/console/bench/presets/<name>.json, each
// {"format": "xenithium.bench-preset/1", "name", "spec"}, with the id `user:<name>` from its file. Names are unique
// over all of them.
#pragma once

#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "bench_spec.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct BenchPreset {
  std::string id{};
  std::string name{};
  bool builtin = false;
  BenchSpec spec{};
  // The API's BenchPreset: {id, source, name, spec, minutes, unestimated}.
  [[nodiscard]] json::Value to_json(const Estimate &estimate) const;
};

class BenchPresetStore {
 public:
  explicit BenchPresetStore(std::string dir);

  // Built-in first, then the operator's by name. A file that does not read as a preset is left out.
  [[nodiscard]] std::vector<BenchPreset> all() const;
  [[nodiscard]] std::optional<BenchPreset> find(std::string_view id) const;
  // ApiError 400 invalid for an empty name, 409 exists for a name in use.
  BenchPreset create(std::string name, const BenchSpec &spec);
  // ApiError 404 not_found, 409 read_only (built-in), 409 exists (the new name is another's).
  BenchPreset update(std::string_view id, std::string name, const BenchSpec &spec);
  // ApiError 409 read_only for a built-in one; an id that is gone already is no error.
  void remove(std::string_view id);

 private:
  [[nodiscard]] std::vector<BenchPreset> user_presets() const;
  void check_name_free(const std::string &name, std::string_view except_id) const;
  void write(const std::string &stem, const BenchPreset &p) const;

  std::string dir_;
  mutable std::mutex mu_;
};

}  // namespace xenithium::launch::web
