// Xenithium · the qwen3_tts arch's settings profile.
#pragma once

#include "xenithium/model/config.hpp"
#include "xenithium/settings/profile.hpp"

namespace xenithium::arch::qwen3_tts {

// cfg = nullptr: the arch without a checkpoint (tests, a model not chosen yet).
[[nodiscard]] settings::Profile settings_profile(const model::ModelConfig *cfg);

}  // namespace xenithium::arch::qwen3_tts
