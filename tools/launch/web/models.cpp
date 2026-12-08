// Xenithium · the checkpoints the console can serve (models.hpp).
#include "models.hpp"

namespace xenithium::launch::web {

ModelShelf::ModelShelf(std::string models_dir) : dir_(std::move(models_dir)) {}

std::vector<ModelInfo> ModelShelf::scan() const {
  std::vector<ModelInfo> out;
  for (ModelInfo &m : scan_models(dir_))
    if (!m.drafter && !m.dflash) out.push_back(std::move(m));
  return out;
}

std::vector<ModelInfo> ModelShelf::block_drafters() const { return dflash_drafters(dir_); }

std::optional<ModelInfo> ModelShelf::find(std::string_view id) const {
  for (ModelInfo &m : scan())
    if (id_of(m) == id) return std::move(m);
  return std::nullopt;
}

std::string ModelShelf::id_of_path(std::string_view path) {
  while (path.size() > 1 && path.back() == '/') path.remove_suffix(1);
  const size_t slash = path.find_last_of('/');
  return std::string(slash == std::string_view::npos ? path : path.substr(slash + 1));
}

std::string resolve_models_dir(const std::string &root, const std::string &cli_dir) {
  if (!cli_dir.empty()) return cli_dir;
  std::string text;
  std::string dir;
  if (read_text(join_path(root, "server.env"), text)) {
    const Values v = EnvFile::parse(text).values();
    if (const auto it = v.find("XEN_MODELS_DIR"); it != v.end()) dir = expand_home(it->second);
  }
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  return dir.empty() ? join_path(root, "models") : dir;
}

std::vector<ModelInfo> mtp_drafters_of(const std::string &target) {
  std::vector<ModelInfo> out;
  for (const std::string &dir : drafters_for(target)) out.push_back(probe_model(dir));
  return out;
}

}  // namespace xenithium::launch::web
