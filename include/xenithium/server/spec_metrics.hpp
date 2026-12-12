// Xenithium · /metrics series of speculative decoding by draft position (header only: the server's metrics_body appends
// them, and tests/test_spec_metrics_host.cpp checks the render).
//
// vllm:spec_decode_num_accepted_tokens_per_pos_total is vLLM's series (label position, 0-based: position 0 is the first
// draft token). vLLM drafts the same depth at every step, so it divides a position by spec_decode_num_drafts_total.
// This engine's depth varies from step to step (adaptive depth, fewer drafts for more streams), so a position's
// acceptance is its accepted count over the steps whose draft reached it: xenithium:spec_decode_num_drafted_tokens_per_pos_total
// (engine only, no vLLM counterpart). Both series list every position up to the configured depth, zeros where no draft
// reached it, so a Prometheus query for a deep position finds a series whatever the mean depth is now.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

// How many positions to list: the drafter's configured depth, and past it any position a draft has reached (a lookup
// draft can be deeper than the drafter's). 0 for an engine with no drafter that has drafted nothing.
inline int spec_position_count(const core::Stats &st) {
  int n = std::clamp(st.spec_depth_max, 0, core::Stats::kSpecPositions);
  for (int i = core::Stats::kSpecPositions; i > n; --i)
    if (st.spec_drafted_at[i - 1] > 0) {
      n = i;
      break;
    }
  return n;
}

// One sample per position of `counts`, in `label`'s set ({model_name="m"}) plus position="i".
inline void append_spec_position_samples(std::string &s, const char *name, const std::string &label, const core::Stats &st, const uint64_t *counts) {
  const int npos = spec_position_count(st);
  for (int i = 0; i < npos; ++i) {
    s += name;
    s += label.substr(0, label.size() - 1);
    s += ",position=\"";
    s += std::to_string(i);
    s += "\"}";
    char b[48];
    std::snprintf(b, sizeof(b), " %.17g\n", static_cast<double>(counts[i]));
    s += b;
  }
}

}  // namespace xenithium::server
