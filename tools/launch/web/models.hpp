// Xenithium · the checkpoints the console can serve: every folder of the models directory with a config.json, as the
// launcher's model list scans it, MTP and block drafters left out. A model's id is its folder name.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "settings.hpp"

namespace xenithium::launch::web {

class ModelShelf {
 public:
  explicit ModelShelf(std::string models_dir);

  [[nodiscard]] std::vector<ModelInfo> scan() const;
  // The block drafters (DFlash 2, DSpine) beside the models: a setting offers them, the model list leaves them out.
  [[nodiscard]] std::vector<ModelInfo> block_drafters() const;
  [[nodiscard]] std::optional<ModelInfo> find(std::string_view id) const;
  [[nodiscard]] const std::string &dir() const { return dir_; }
  [[nodiscard]] static std::string id_of(const ModelInfo &m) { return m.name; }
  // The id of the checkpoint at `path` (a server's --model): its folder name.
  [[nodiscard]] static std::string id_of_path(std::string_view path);

 private:
  std::string dir_;
};

// The models folder the console scans: --models when given, else the XEN_MODELS_DIR of <root>/server.env, else
// <root>/models (the launcher's rule).
[[nodiscard]] std::string resolve_models_dir(const std::string &root, const std::string &cli_dir);

// The MTP drafter folders that fit a target checkpoint (the launcher's list for XEN_MTP): the same list the terminal
// launcher's popup shows.
[[nodiscard]] std::vector<ModelInfo> mtp_drafters_of(const std::string &target);

}  // namespace xenithium::launch::web
