// Xenithium · the llama arch (Nanbeige4.3 on the qwen35 runtime): its settings profile.
#pragma once

#include "xenithium/model/config.hpp"
#include "xenithium/settings/profile.hpp"

namespace xenithium::arch::llama {

// cfg = nullptr: the arch without a checkpoint (tests, a model not chosen yet).
[[nodiscard]] settings::Profile settings_profile(const model::ModelConfig *cfg);

}  // namespace xenithium::arch::llama
