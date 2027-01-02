// Xenithium · the qwen3_tts serving backend's registration (POST /v1/audio/speech).
#pragma once

#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::qwen3_tts {

serve::BackendEntry serve_entry();

}  // namespace xenithium::arch::qwen3_tts
