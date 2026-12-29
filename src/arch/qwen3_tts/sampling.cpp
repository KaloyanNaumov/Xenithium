// Xenithium · the Qwen3-TTS code rules and the code predictor's sampler (sampling.hpp).
#include "xenithium/arch/qwen3_tts/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen3_tts {

void refuse_code0(const Config &c, std::span<float> logits, int64_t frames, int min_frames) {
  if (static_cast<int64_t>(logits.size()) != c.talker.vocab)
    throw std::invalid_argument("code 0 rules: a logits row of " + std::to_string(logits.size()) + " values (the talker scores " + std::to_string(c.talker.vocab) + ")");
  constexpr float kRefused = -std::numeric_limits<float>::infinity();
  for (int64_t i = c.predictor.vocab; i < c.talker.vocab; ++i)
    if (i != c.codec.eos) logits[static_cast<size_t>(i)] = kRefused;
  if (frames < min_frames) logits[static_cast<size_t>(c.codec.eos)] = kRefused;
}

CodeSampler::CodeSampler(const CodeSampling &s) : s_(s), rng_(s.seed) {
  if (!(s.top_p > 0 && s.top_p <= 1)) throw std::invalid_argument("code sampler: top_p " + std::to_string(s.top_p) + " outside (0, 1]");
  if (s.top_k < 0) throw std::invalid_argument("code sampler: top_k " + std::to_string(s.top_k) + " below 0");
}

int32_t CodeSampler::pick(std::span<const float> logits) {
  if (logits.empty()) throw std::invalid_argument("code sampler: an empty logits row");
  if (s_.temperature <= 0) return static_cast<int32_t>(std::ranges::max_element(logits, std::ranges::less{}) - logits.begin());
  order_.clear();
  for (size_t i = 0; i < logits.size(); ++i) order_.emplace_back(logits[i], static_cast<int32_t>(i));
  // the most likely first, the lower id first among equals (a fixed order: the draw below walks it)
  const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
  const size_t keep = s_.top_k > 0 ? std::min(order_.size(), static_cast<size_t>(s_.top_k)) : order_.size();
  std::partial_sort(order_.begin(), order_.begin() + static_cast<long>(keep), order_.end(), better);
  order_.resize(keep);
  const double top = order_.front().first, inv_t = 1.0 / s_.temperature;
  prob_.resize(keep);
  double total = 0;
  for (size_t i = 0; i < keep; ++i) total += prob_[i] = std::exp((order_[i].first - top) * inv_t);
  size_t kept = keep;
  if (s_.top_p < 1) {  // the shortest prefix whose share reaches top_p
    double cum = 0;
    for (size_t i = 0; i < keep; ++i)
      if ((cum += prob_[i] / total) >= s_.top_p) {
        kept = i + 1;
        break;
      }
    total = 0;
    for (size_t i = 0; i < kept; ++i) total += prob_[i];
  }
  const double u = std::uniform_real_distribution<double>(0.0, total)(rng_);
  double cum = 0;
  for (size_t i = 0; i < kept; ++i)
    if (u < (cum += prob_[i])) return order_[i].second;
  return order_[kept - 1].second;
}

}  // namespace xenithium::arch::qwen3_tts
