// Host-only gate: the graph cache's room policy and the recording fallback, without a card.
//   graphs_to_drop_for_room: below the room one held graph is replaced, above it or unknown none;
//   record_with_room: a failed recording drops every held graph and retries once, a second failure reports and returns
//   nothing (the caller runs the pass without a graph), a first-try success touches nothing.
// No GPU, no checkpoint, no network.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "xenithium/core/graph_cache.hpp"

namespace core = xenithium::core;

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
}  // namespace

int main() {
  expect(core::graphs_to_drop_for_room(29, 64, 96) == 1, "29 MiB free, room 64: one graph replaced");
  expect(core::graphs_to_drop_for_room(63.9, 64, 5) == 1, "just under the room: one graph replaced");
  expect(core::graphs_to_drop_for_room(64, 64, 96) == 0, "at the room: none");
  expect(core::graphs_to_drop_for_room(4096, 64, 96) == 0, "plenty free: none");
  expect(core::graphs_to_drop_for_room(-1, 64, 96) == 0, "free VRAM unknown: none");
  expect(core::graphs_to_drop_for_room(10, 64, 0) == 0, "nothing held: nothing to drop");

  {  // first try
    int calls = 0, drops = 0, fails = 0;
    auto r = core::record_with_room<int>([&] { ++calls; return 7; }, [&] { ++drops; }, [&](const char *) { ++fails; });
    expect(r && *r == 7 && calls == 1 && drops == 0 && fails == 0, "recording succeeds first time: no drop, no report");
  }
  {  // out of resources once: all dropped, the retry gets the room
    int calls = 0, drops = 0, fails = 0;
    auto r = core::record_with_room<int>(
        [&]() -> int {
          if (++calls == 1) throw std::runtime_error("level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)");
          return 9;
        },
        [&] { ++drops; }, [&](const char *) { ++fails; });
    expect(r && *r == 9 && calls == 2 && drops == 1 && fails == 0, "one failure: every graph dropped once, the retry recorded");
  }
  {  // out of resources twice: reported, no graph, the caller goes eager
    int calls = 0, drops = 0, fails = 0;
    std::string what;
    auto r = core::record_with_room<int>(
        [&]() -> int {
          ++calls;
          throw std::runtime_error("UR_RESULT_ERROR_OUT_OF_RESOURCES");
        },
        [&] { ++drops; }, [&](const char *w) { ++fails, what = w; });
    expect(!r && calls == 2 && drops == 1 && fails == 1 && what.find("OUT_OF_RESOURCES") != std::string::npos,
           "two failures: dropped once, reported with the driver's text, empty result");
  }
  std::printf("%s\n", g_failures ? "FAILED" : "ALL PASSED");
  return g_failures ? 1 : 0;
}
