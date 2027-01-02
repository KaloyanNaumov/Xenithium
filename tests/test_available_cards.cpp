// Xenithium · gate available-cards: which card's free VRAM read_available reports (memory/available.hpp). Host only: the
// Level Zero entry points are tests/fake_ze_loader.cpp's (four B70, cards 1 and 2 held). With a device list narrowed as
// ZE_AFFINITY_MASK narrows it, a setup's card must read its own device, not sysman's device of the same index.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "xenithium/memory/available.hpp"

namespace {

namespace mem = xenithium::memory;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

// card_spec: XEN_CARD's value, card numbers of the narrowed list.
mem::Available read(const char *affinity, int cards, std::string_view card_spec = {}) {
  setenv("XEN_FAKE_AFFINITY", affinity, 1);
  return mem::read_available({.cards = cards, .card_spec = card_spec});
}

std::string addresses(const mem::Available &a) {
  std::string s;
  for (const mem::CardMemory &c : a.cards) s += (s.empty() ? "" : " ") + (c.source == mem::Source::measured ? c.pci : std::string("table"));
  return s;
}

}  // namespace

int main() {
  {  // every card visible: index and address agree
    const mem::Available a = read("0,1,2,3", 2);
    CHECK(addresses(a) == "0000:0a:00.0 0000:0b:00.0", "all visible: %s", addresses(a).c_str());
  }
  {  // cards 0 and 3, both idle, beside a process holding 1 and 2
    const mem::Available a = read("0,3", 2);
    CHECK(addresses(a) == "0000:0a:00.0 0000:0d:00.0", "cards 0,3: %s", addresses(a).c_str());
    CHECK(a.tightest_free_gib() > 31.0, "cards 0,3 are idle, read %.2f GiB", a.tightest_free_gib());
  }
  {  // the loader's order is the server's card order
    const mem::Available a = read("2,1", 2);
    CHECK(addresses(a) == "0000:0c:00.0 0000:0b:00.0", "cards 2,1: %s", addresses(a).c_str());
  }
  {  // --card 1 of a narrowed list
    const mem::Available a = read("0,3", 1, "1");
    CHECK(addresses(a) == "0000:0d:00.0", "--card 1 of 0,3: %s", addresses(a).c_str());
  }
  {  // --card names both, in rank order
    const mem::Available a = read("0,3", 2, "1,0");
    CHECK(addresses(a) == "0000:0d:00.0 0000:0a:00.0", "--card 1,0 of 0,3: %s", addresses(a).c_str());
  }
  {  // fewer devices visible than the setup names: the card table's figure, not another process's card
    const mem::Available a = read("3", 2);
    CHECK(addresses(a) == "0000:0d:00.0 table", "one card visible: %s", addresses(a).c_str());
  }
  {  // the loader lists none: by sysman's index, as without a loader list
    const mem::Available a = read("", 2);
    CHECK(addresses(a) == "0000:0a:00.0 0000:0b:00.0", "no list: %s", addresses(a).c_str());
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
