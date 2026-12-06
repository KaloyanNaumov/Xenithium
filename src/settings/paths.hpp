// Xenithium · the settings library's look at the disk (private to src/settings): whether a path is a file or a folder,
// and a value's path against the project folder.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace xenithium::settings::paths {

[[nodiscard]] inline bool is_file(const std::string &p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

[[nodiscard]] inline bool is_dir(const std::string &p) {
  std::error_code ec;
  return std::filesystem::is_directory(p, ec);
}

// A relative value against `root` (empty root: as given, against the working directory).
[[nodiscard]] inline std::string absolute(const std::string &root, std::string_view v) {
  if (v.starts_with('/') || root.empty()) return std::string(v);
  return root + (root.ends_with('/') ? "" : "/") + std::string(v);
}

}  // namespace xenithium::settings::paths
