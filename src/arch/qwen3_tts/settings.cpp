// Xenithium · the qwen3_tts arch's settings profile. The arch has no serving runtime yet (its server opens no backend
// and says so), so the profile claims no capability: every setting is reported as not read. Its limit is the talker's
// trained positions.
#include "xenithium/arch/qwen3_tts/settings.hpp"

#include "xenithium/arch/qwen3_tts/arch.hpp"

namespace xenithium::arch::qwen3_tts {

settings::Profile settings_profile(const model::ModelConfig *cfg) {
  settings::Profile p;
  p.arch = "qwen3_tts";
  if (cfg) {
    const int64_t positions = Config::parse(*cfg).talker.max_positions;
    p.max_context = positions;
    p.trained_positions = positions;
  }
  return p;
}

}  // namespace xenithium::arch::qwen3_tts
