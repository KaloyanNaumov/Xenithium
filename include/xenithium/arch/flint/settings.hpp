// Xenithium · the flint arch (Recursive Flint INT4 on the qwen35 runtime): its settings profile.
#pragma once

#include "xenithium/model/config.hpp"
#include "xenithium/settings/profile.hpp"

namespace xenithium::arch::flint {

// cfg = nullptr: the arch without a checkpoint (tests, a model not chosen yet).
[[nodiscard]] settings::Profile settings_profile(const model::ModelConfig *cfg);

}  // namespace xenithium::arch::flint
