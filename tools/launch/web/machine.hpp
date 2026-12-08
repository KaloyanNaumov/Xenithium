// Xenithium · this machine as the console shows it (GET /api/machine, the card under the side menu): its cards from
// sysfs and the xe driver's hwmon with the engine's card table (no driver call, so it runs beside a live server), the
// host RAM, the hostname and the engine's version; and where the console keeps things (GET /api/storage).
#pragma once

#include <string>
#include <string_view>

#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct ConsolePaths;

// `git describe --always --dirty` of the build, split: "v0.9.0-5-g9e542a1" -> {"0.9.0", "9e542a1"}; a release tag
// "v0.9.0" -> {"0.9.0", "v0.9.0"}; a bare hash "9e542a1-dirty" -> {"9e542a1-dirty", "9e542a1"}.
struct EngineVersion {
  std::string version{};
  std::string commit{};
};
[[nodiscard]] EngineVersion engine_version_of(std::string_view describe);

// The GET /api/machine body. drm_root: /sys/class/drm (tests give a fake tree).
[[nodiscard]] json::Value machine_info(std::string_view build_describe, const std::string &drm_root = "/sys/class/drm");

// The GET /api/storage items: what the console, the engine and the operator keep, with real paths (relative to the
// repo where they are under it) and sizes; never contents.
[[nodiscard]] json::Value storage_items(const ConsolePaths &paths);

}  // namespace xenithium::launch::web
