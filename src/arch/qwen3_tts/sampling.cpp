// Xenithium · the Qwen3-TTS code rules and the host reference of the card's code pick (sampling.hpp).
// No contraction, before the shared pick arithmetic: `(v - top) * inv_t + g` rounds twice here as on the card.
#pragma clang fp contract(off)

#include "xenithium/arch/qwen3_tts/sampling.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "pick_math.hpp"

namespace xenithium::arch::qwen3_tts {

void refuse_code0(const Config &c, std::span<float> logits, int64_t frames, int min_frames) {
  if (static_cast<int64_t>(logits.size()) != c.talker.vocab)
    throw std::invalid_argument("code 0 rules: a logits row of " + std::to_string(logits.size()) + " values (the talker scores " + std::to_string(c.talker.vocab) + ")");
  constexpr float kRefused = -std::numeric_limits<float>::infinity();
  for (int64_t i = c.predictor.vocab; i < c.talker.vocab; ++i)
    if (i != c.codec.eos) logits[static_cast<size_t>(i)] = kRefused;
  if (frames < min_frames) logits[static_cast<size_t>(c.codec.eos)] = kRefused;
}

CodeDraw code_draw(const CodeSampling &s) {
  if (!(s.top_p > 0 && s.top_p <= 1)) throw std::invalid_argument("code sampling: top_p " + std::to_string(s.top_p) + " outside (0, 1]");
  if (s.top_k < 0) throw std::invalid_argument("code sampling: top_k " + std::to_string(s.top_k) + " below 0");
  return CodeDraw{.key = util::mix64(s.seed), .draw = 0, .inv_t = s.temperature > 0 ? 1.f / s.temperature : 0.f, .top_k = s.top_k, .top_p = s.top_p};
}

int32_t pick_code_ref(const CodeDraw &d, int group, std::span<const float> logits) {
  if (logits.empty()) throw std::invalid_argument("code pick: an empty logits row");
  const int n = static_cast<int>(logits.size());
  std::vector<uint64_t> keys(logits.size());
  for (int i = 0; i < n; ++i) keys[static_cast<size_t>(i)] = pickmath::key(logits[static_cast<size_t>(i)], i);
  if (d.inv_t == 0) return pickmath::key_id(*std::ranges::max_element(keys));
  std::ranges::sort(keys, std::greater<>());
  int kept = d.top_k > 0 ? std::min(d.top_k, n) : n;
  if (d.top_p < 1) kept = pickmath::nucleus(keys.data(), kept, d.inv_t, d.top_p);
  const float top = pickmath::key_value(keys[0]);
  uint64_t best = 0;
  for (int i = 0; i < kept; ++i) {
    const uint64_t k = keys[static_cast<size_t>(i)];
    const int32_t id = pickmath::key_id(k);
    best = std::max(best, pickmath::key(pickmath::score(pickmath::key_value(k), top, d.inv_t, pickmath::noise(d.key, d.draw + static_cast<uint64_t>(group), id)), id));
  }
  return pickmath::key_id(best);
}

}  // namespace xenithium::arch::qwen3_tts
