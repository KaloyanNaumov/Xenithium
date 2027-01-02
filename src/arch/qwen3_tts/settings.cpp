// Xenithium · the qwen3_tts arch's settings profile. The runtime (serve.cpp) runs on one card, XEN_CARD's (card 0 by
// default), and reads the generic capacity settings: the slots (at most kMaxSlots) and the max context, which the
// talker's trained positions bound. It claims no capability, so the multi-card, KV, graph and drafter settings are
// reported as not read.
#include "xenithium/arch/qwen3_tts/settings.hpp"

#include "xenithium/arch/qwen3_tts/arch.hpp"

namespace xenithium::arch::qwen3_tts {

settings::Profile settings_profile(const model::ModelConfig *cfg) {
  settings::Profile p;
  p.arch = "qwen3_tts";
  p.reads = {"XEN_CARD", "XEN_CODEC_CONV"};
  p.narrow = {{.key = "XEN_SLOTS", .lo = 1, .hi = kMaxSlots}};
  if (cfg) {
    const int64_t positions = Config::parse(*cfg).talker.max_positions;
    p.max_context = positions;
    p.trained_positions = positions;
  }
  return p;
}

}  // namespace xenithium::arch::qwen3_tts
