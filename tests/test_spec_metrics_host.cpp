// Host-only gate: the per-position speculative-decoding series of /metrics (vllm:spec_decode_num_accepted_tokens_per_pos_total
// and the engine's drafted-by-position companion).
//   1. mean depth 2, configured depth 7: positions 0-6 are all listed, the deep ones as zeros (they vanished before: the
//      export stopped at the lifetime mean depth).
//   2. a position's rate is accepted / drafted at that position: steps of depth 2 and steps of depth 7 mixed, so the
//      deep positions' denominator is the steps that reached them, not every step.
//   3. no drafter, nothing drafted (the stub engine): no samples. A lookup draft deeper than the drafter's still shows.
// No GPU, no server, no network.
#include <cstdio>
#include <map>
#include <sstream>
#include <string>

#include "xenithium/server/spec_metrics.hpp"

namespace core = xenithium::core;
namespace server = xenithium::server;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// The two series as the server writes them (the same calls, the same label).
std::string render(const core::Stats &st) {
  const std::string label = "{model_name=\"m\"}";
  std::string s;
  server::append_spec_position_samples(s, "vllm:spec_decode_num_accepted_tokens_per_pos_total", label, st, st.spec_accepted_at);
  server::append_spec_position_samples(s, "xenithium:spec_decode_num_drafted_tokens_per_pos_total", label, st, st.spec_drafted_at);
  return s;
}

// position -> value of one series
std::map<int, double> positions_of(const std::string &text, const std::string &series) {
  std::map<int, double> out;
  std::istringstream in(text);
  std::string line;
  const std::string head = series + "{model_name=\"m\",position=\"";
  while (std::getline(in, line)) {
    if (line.rfind(head, 0) != 0) continue;
    const size_t q = line.find('"', head.size());
    out[std::stoi(line.substr(head.size(), q - head.size()))] = std::stod(line.substr(line.rfind(' ') + 1));
  }
  return out;
}

const char *kAccepted = "vllm:spec_decode_num_accepted_tokens_per_pos_total";
const char *kDrafted = "xenithium:spec_decode_num_drafted_tokens_per_pos_total";

}  // namespace

int main() {
  {  // 1. mean depth 2 of a depth-7 drafter
    core::Stats st;
    st.spec_depth_max = 7;
    st.spec_drafts = 100;
    st.spec_draft_tokens = 200;  // mean depth 2
    st.spec_drafted_at[0] = 100;
    st.spec_drafted_at[1] = 100;
    st.spec_accepted_at[0] = 60;
    st.spec_accepted_at[1] = 30;
    const std::string text = render(st);
    const auto acc = positions_of(text, kAccepted);
    const auto dr = positions_of(text, kDrafted);
    expect(acc.size() == 7 && dr.size() == 7 && acc.begin()->first == 0 && acc.rbegin()->first == 6,
           "mean depth 2, depth 7: accepted and drafted list positions 0-6 (" + std::to_string(acc.size()) + " / " + std::to_string(dr.size()) + ")");
    expect(acc.at(0) == 60 && acc.at(1) == 30 && acc.at(2) == 0 && acc.at(6) == 0 && dr.at(1) == 100 && dr.at(2) == 0 && dr.at(6) == 0,
           "mean depth 2: positions 3-7 are zeros, 1-2 carry their counts");
  }
  {  // 2. mixed depths: the deep positions' denominator is the steps that reached them
    core::Stats st;
    st.spec_depth_max = 7;
    st.spec_drafts = 100;  // 90 steps of depth 2, 10 of depth 7
    st.spec_draft_tokens = 90 * 2 + 10 * 7;
    for (int i = 0; i < 7; ++i) st.spec_drafted_at[i] = i < 2 ? 100 : 10;
    st.spec_accepted_at[0] = 80;
    st.spec_accepted_at[1] = 60;
    st.spec_accepted_at[2] = 8;
    st.spec_accepted_at[3] = 6;
    const std::string text = render(st);
    const auto acc = positions_of(text, kAccepted);
    const auto dr = positions_of(text, kDrafted);
    expect(dr.at(2) == 10 && dr.at(6) == 10 && dr.at(2) != static_cast<double>(st.spec_drafts), "mixed depths: drafted at position 3 is the 10 deep steps, not all 100");
    expect(acc.at(2) / dr.at(2) == 0.8 && acc.at(3) / dr.at(3) == 0.6 && acc.at(0) / dr.at(0) == 0.8,
           "mixed depths: a position's rate = accepted / drafted at it (0.8, 0.8, 0.8, 0.6)");
  }
  {  // 3. no drafter: nothing; a draft deeper than the configured depth: still listed
    core::Stats none;
    expect(render(none).empty(), "no drafter, nothing drafted: no samples");
    core::Stats lookup;
    lookup.spec_depth_max = 0;
    lookup.spec_drafted_at[0] = lookup.spec_drafted_at[1] = lookup.spec_drafted_at[2] = 5;
    const auto dr = positions_of(render(lookup), kDrafted);
    expect(dr.size() == 3 && dr.at(2) == 5, "a lookup draft reached position 3 with no drafter set up: positions 0-2 listed");
    core::Stats beyond;
    beyond.spec_depth_max = 99;
    expect(positions_of(render(beyond), kAccepted).size() == static_cast<size_t>(core::Stats::kSpecPositions), "a depth past the table is cut to the table's positions");
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
