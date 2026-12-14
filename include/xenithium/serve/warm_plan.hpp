// Xenithium · the warm-up's request plan (header-only: the host tests run it without the GPU engine library).
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace xenithium::serve {

// The warm-up: scratch requests run through the engine before the server listens, so the first user
// request does not pay the first prefill call or the step / drafter graph recording. Wave 1: a whole prefill chunk + 16
// greedy tokens (the 1-row step graphs at every parity, the drafter's MTP-3 passes); wave 2: the same again (the
// drafter's pass graphs alternate parities per request); wave 3: four requests at once with staggered lengths (2-4-row
// steps, MTP-1, a short prompt split in parts beside decoding, sampling, logprobs, prompt logprobs), plus one more
// short request per slot past 4 (the 5-8-segment step graphs). Prompts are cut to fit `cap` tokens.
// `ladder_hold` > 0 adds the coverage waves: a step graph's key is (rows, rows per segment, three parities, QSA bound
// bucket), and the three waves reach a few stream counts for a step or two each. The ladder holds every stream count from
// `slots` down to 1 for at least `ladder_hold` generated tokens, so each row count (and with it either side of the
// by-owner threshold) runs several steps, at the parities the steps in between leave; it runs twice, the second pass
// shifted by 5 tokens so its steps start on the other parities. Then decoding streams beside prompts longer than `chunk`
// (a prompt runs in parts between decode steps), and prompt calls of 16-127 rows twice each (a prompt call under 128
// rows records its graph on its second run, the rows are in its key). 0 = the three waves only.
inline std::vector<std::vector<core::WarmRequest>> warm_plan(const text::Tokenizer &tok, int chunk, int64_t cap, bool prompt_lps, int slots = 4,
                                                             int ladder_hold = 0) {
  const auto para = tok.encode(
      "The river runs past the old mill, where the miller kept a ledger of every sack of grain that came in from "
      "the farms. In the winter of the long frost the wheel froze solid, and the village ground its flour by hand "
      "for six weeks. ");
  auto text = [&](int n) {
    std::vector<int32_t> t;
    while (static_cast<int>(t.size()) < n) t.insert(t.end(), para.begin(), para.end());
    t.resize(static_cast<size_t>(std::max(n, 1)));
    return t;
  };
  auto req = [&](int len, int max_tokens) {
    core::WarmRequest r;
    max_tokens = static_cast<int>(std::min<int64_t>(max_tokens, std::max<int64_t>(cap / 2, 1)));
    r.prompt = text(static_cast<int>(std::min<int64_t>(len, cap - max_tokens - 1)));
    r.params.temperature = 0;
    r.params.max_tokens = max_tokens;
    r.params.ignore_eos = true;
    return r;
  };
  std::vector<std::vector<core::WarmRequest>> w(3);
  w[0].push_back(req(chunk, 16));
  w[1].push_back(req(chunk, 16));
  w[2].push_back(req(24, 28));
  auto s = req(std::min(300, chunk), 20);  // sampled, with logprobs
  s.params.temperature = 0.7f;
  s.params.top_p = 0.9f;
  s.params.has_seed = true;
  s.params.seed = 1;
  s.params.logprobs = 2;
  w[2].push_back(s);
  auto l = req(std::min(100, chunk), 16);  // greedy with logprobs and prompt logprobs
  l.params.logprobs = 1;
  if (prompt_lps) l.params.prompt_logprobs = 1;
  w[2].push_back(l);
  w[2].push_back(req(40, 12));
  for (int i = 4; i < slots; ++i) w[2].push_back(req(32 + 4 * i, 10 + i));
  if (ladder_hold <= 0) return w;
  for (const int shift : {0, 5}) {
    std::vector<core::WarmRequest> lad;
    for (int i = 0; i < slots; ++i) lad.push_back(req(24, ladder_hold * (i + 1) + shift));
    w.push_back(std::move(lad));
  }
  {
    std::vector<core::WarmRequest> mix;
    for (int i = 0; i < std::max(1, slots - 1); ++i) mix.push_back(req(24, 3 * ladder_hold));
    mix.push_back(req(2 * chunk + 37, 8));
    mix.push_back(req(chunk + 5, 8));
    w.push_back(std::move(mix));
  }
  for (const int rows : {16, 32, 64, 96, 127})
    for (int pass = 0; pass < 2; ++pass) w.push_back({req(rows, 2)});
  return w;
}

}  // namespace xenithium::serve
