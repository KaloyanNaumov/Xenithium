// Xenithium · gate available-pick-host: which sysman device a setup's card reads (memory/available.hpp, available_from).
// Written for this engine. Host only (no GPU, no driver): the readings are fed in. A TP2 engine on the cards 0 and 3 of
// four (ZE_AFFINITY_MASK=0,3) beside another engine holding cards 1 and 2 must read the free memory of cards 0 and 3, not
// of sysman's first two (0 and 1), which is the other engine's card.
#include <cstdio>
#include <string>
#include <vector>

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

constexpr uint32_t kB70 = 0xe223;

// Four cards in PCI order at 0a, 0b, 0c, 0d; the pair on 0b and 0c is held (0.08 GiB free), the pair on 0a and 0d is idle.
std::vector<mem::DeviceReading> four_cards() {
  const double free_gib[4] = {31.85, 0.08, 0.09, 31.80};
  std::vector<mem::DeviceReading> out;
  for (int i = 0; i < 4; ++i) out.push_back({.bus = static_cast<uint32_t>(0x0a + i), .pci_id = kB70, .size_gib = 32.0, .free_gib = free_gib[i]});
  return out;
}

}  // namespace

int main() {
  const auto found = four_cards();

  {  // by index (--plan, no addresses): sysman's first two cards, as before
    const mem::Available a = mem::available_from(found, {.cards = 2});
    CHECK(a.cards.size() == 2, "two cards, got %zu", a.cards.size());
    CHECK(a.cards[0].pci == "0000:0a:00.0" && a.cards[1].pci == "0000:0b:00.0", "by index: %s %s", a.cards[0].pci.c_str(), a.cards[1].pci.c_str());
    CHECK(a.tightest_free_gib() < 0.1, "the second card is held: %.2f", a.tightest_free_gib());
  }
  {  // the engine on cards 0 and 3: its devices are 0a and 0d, both idle
    const mem::Available a = mem::available_from(found, {.cards = 2, .pci = {"0000:0a:00.0", "0000:0d:00.0"}});
    CHECK(a.cards.size() == 2, "two cards");
    CHECK(a.cards[0].pci == "0000:0a:00.0" && a.cards[1].pci == "0000:0d:00.0", "by address: %s %s", a.cards[0].pci.c_str(), a.cards[1].pci.c_str());
    CHECK(a.cards[0].source == mem::Source::measured && a.cards[1].source == mem::Source::measured, "both measured");
    CHECK(a.tightest_free_gib() > 31.0, "the pair on 0 and 3 is idle: %.2f", a.tightest_free_gib());
  }
  {  // the engine on cards 1 and 2 reads its own held pair, in the loader's order
    const mem::Available a = mem::available_from(found, {.cards = 2, .pci = {"0000:0c:00.0", "0000:0b:00.0"}});
    CHECK(a.cards[0].pci == "0000:0c:00.0" && a.cards[1].pci == "0000:0b:00.0", "loader order kept: %s %s", a.cards[0].pci.c_str(), a.cards[1].pci.c_str());
    CHECK(a.tightest_free_gib() < 0.1, "the pair on 1 and 2 is held: %.2f", a.tightest_free_gib());
  }
  {  // TP1 on one named device
    const mem::Available a = mem::available_from(found, {.cards = 1, .first_card = 3, .pci = {"0000:0d:00.0"}});
    CHECK(a.cards.size() == 1 && a.cards[0].pci == "0000:0d:00.0" && a.cards[0].free_gib > 31.0, "TP1 by address");
  }
  {  // an address sysman does not list takes the card table's figure, marked so
    const mem::Available a = mem::available_from(found, {.cards = 2, .pci = {"0000:0a:00.0", "0000:ff:00.0"}});
    CHECK(a.cards[0].source == mem::Source::measured, "the listed one is measured");
    CHECK(a.cards[1].source == mem::Source::card_table && a.cards[1].pci.empty(), "the unlisted one is a table figure");
  }
  {  // no sysman at all: table figures for every card, by address or not
    const mem::Available a = mem::available_from({}, {.cards = 2, .pci = {"0000:0a:00.0", "0000:0d:00.0"}});
    CHECK(a.cards.size() == 2 && a.cards[0].source == mem::Source::card_table && a.cards[1].source == mem::Source::card_table, "table figures");
  }

  std::printf("available-pick-host: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
