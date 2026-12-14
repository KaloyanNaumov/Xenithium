// Xenithium · arch "inkling2": the visit schedule of one token (Inkling 2 Mini, model_type inkling2_loop).
//
// A token passes the prelude (layers [0, core_begin)), the core (layers [core_begin, core_end)) `passes` times, then the
// coda (layers [core_end, layers)): 6 + 12 x 3 + 6 = 48 visits over 24 physical layers. The weights belong to the
// physical layer. The KV cache and the short-convolution histories belong to the cache slot: the layer for the prelude,
// the first core pass and the coda, layers + (pass - 1) x core + (layer - core_begin) for core passes 1 and 2. Visit
// number, physical layer and cache slot are three different identifiers.
#pragma once

#include <vector>

namespace xenithium::arch::inkling2 {

struct Visit {
  int visit = 0;   // 0 .. 47, walk order
  int layer = 0;   // physical layer (weights)
  int slot = 0;    // cache slot (KV, convolution histories)
  int pass = 0;    // core pass 0 .. passes - 1; 0 for the prelude and the coda
  int core = -1;   // layer - core_begin for a core layer, else -1
  bool global = false;    // full attention: the last layer of each block (5, 11, 17, 23). The pack's
                          // attention.sliding_window_pattern is the authority; this is its value in the release.
  bool boundary = false;  // the first layer of a block (0, 6, 12, 18): its input joins the finished blocks
  bool messages = false;  // a core layer on pass > 0: the loop controllers blend the previous pass's messages in
};

// The DSpark taps: the inputs of these visits (layer 5; layer 11 on pass 1; layer 17 on pass 2) and the final normed
// hidden state.
inline constexpr int kTapVisits[3] = {5, 23, 41};

inline std::vector<Visit> walk(int layers = 24, int core_begin = 6, int core_end = 18, int passes = 3, int block = 6) {
  std::vector<Visit> v;
  const int core = core_end - core_begin;
  auto add = [&](int layer, int pass) {
    Visit s;
    s.visit = static_cast<int>(v.size());
    s.layer = layer;
    s.pass = pass;
    const bool in_core = layer >= core_begin && layer < core_end;
    s.core = in_core ? layer - core_begin : -1;
    s.slot = pass == 0 ? layer : layers + (pass - 1) * core + (layer - core_begin);
    s.global = layer % block == block - 1;
    s.boundary = layer % block == 0;
    s.messages = in_core && pass > 0;
    v.push_back(s);
  };
  for (int l = 0; l < core_begin; ++l) add(l, 0);
  for (int p = 0; p < passes; ++p)
    for (int l = core_begin; l < core_end; ++l) add(l, p);
  for (int l = core_end; l < layers; ++l) add(l, 0);
  return v;
}

// Cache slots of a walk: layers + (passes - 1) x core.
inline int walk_slots(int layers = 24, int core_begin = 6, int core_end = 18, int passes = 3) {
  return layers + (passes - 1) * (core_end - core_begin);
}

}  // namespace xenithium::arch::inkling2
