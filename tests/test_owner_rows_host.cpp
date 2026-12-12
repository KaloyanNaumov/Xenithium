// Xenithium · gate owner-rows-host: a decode step's rows by owner over C cards (comm/row_sum.hpp: owner_rows, row_owner,
// owner_rows_cap, owner_sum_slot), the arithmetic the owner sums, the shares and qwen38's mixers all read. Written for
// this engine. Host only. C = 2 must give what the every-card path gives, so the partition is checked for every C the
// wire takes (and the odd ones, so nothing hangs on a power of two): the cards' rows tile the step, row_owner is their
// inverse, no card owns more than owner_rows_cap, the owner sums' slots never collide and fit the inbox, and the sum's
// operand order for two cards equals the pair wire's bit for bit.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "xenithium/kernels/comm/row_sum.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

namespace k = xenithium::kernels;

void partition() {
  for (int C = 1; C <= 8; ++C)
    for (int rows = C; rows <= k::kPairRows; ++rows) {
      int next = 0;
      bool tiles = true, inverse = true, within_cap = true;
      for (int c = 0; c < C; ++c) {
        const k::RowRange own = k::owner_rows(c, rows, C);
        tiles = tiles && own.lo == next && own.rows() >= 1;
        next = own.hi;
        within_cap = within_cap && own.rows() <= k::owner_rows_cap(C);
        for (int r = own.lo; r < own.hi; ++r) inverse = inverse && k::row_owner(r, rows, C) == c;
      }
      CHECK(tiles && next == rows, "C=%d rows=%d: the cards' rows tile the step", C, rows);
      CHECK(inverse, "C=%d rows=%d: row_owner is the inverse of owner_rows", C, rows);
      CHECK(within_cap, "C=%d rows=%d: no card owns more than owner_rows_cap (%d)", C, rows, k::owner_rows_cap(C));
    }
  // the defaults are the four-card wire's, as before the arithmetic took the card count
  CHECK(k::kWireCardsMax == 4 && k::owner_rows(1, 24).lo == 6 && k::owner_rows(1, 24).hi == 12 && k::row_owner(11, 24) == 1, "four cards by default");
  // two cards: halves, the first card the smaller on an odd step
  CHECK(k::owner_rows(0, 7, 2).hi == 3 && k::owner_rows(1, 7, 2).lo == 3 && k::owner_rows(1, 7, 2).hi == 7, "two cards: 7 rows split 3 + 4");
  CHECK(k::owner_rows_cap(4) == 32 && k::owner_rows_cap(2) == 64, "a step of kPairRows rows: 32 rows a card at four cards, 64 at two");
}

void slots() {
  for (const int C : {2, 4})
    for (int rows = C; rows <= k::kPairRows; ++rows) {
      const int n = 256;
      std::set<size_t> used;
      bool fit = true, unique = true;
      for (int parity = 0; parity < 2; ++parity)
        for (int r = 0; r < rows; ++r) {
          const int owner = k::row_owner(r, rows, C), own_row = r - k::owner_rows(owner, rows, C).lo;
          for (int src = 0; src < C; ++src) {
            if (src == owner) continue;
            const size_t at = k::owner_sum_slot(C, parity, src, own_row, n);
            fit = fit && at + n <= k::owner_sum_words_of(n, C);
            // a slot is (owner's inbox, at): the owner is part of the key
            unique = unique && used.insert(at + static_cast<size_t>(owner) * k::owner_sum_words_of(n, C)).second;
          }
        }
      CHECK(fit, "C=%d rows=%d: every owner-sum slot fits the inbox of owner_sum_words_of", C, rows);
      CHECK(unique, "C=%d rows=%d: no two sources of one owner share a slot", C, rows);
    }
  CHECK(k::owner_sum_words_of(2560, 2) == k::owner_sum_words_of(2560, 4), "two cards' inbox is the same size as four cards' (twice the rows, half the sources)");
}

// The sum the owner writes: two cards p0 + p1 (the pair wire's fp32 add, whichever card's the first operand), four cards
// (p0 + p1) + (p2 + p3). The two-card owner sum has no other operand order to differ by, and an fp32 add commutes.
float bits_to_f(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint32_t f_to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
void sum_order() {
  uint32_t x = 12345u;
  auto next = [&] { return x = x * 1664525u + 1013904223u; };
  int differ = 0;
  for (int i = 0; i < 200000; ++i) {
    const float p0 = bits_to_f((next() & 0x807fffffu) | ((120u + next() % 16u) << 23)), p1 = bits_to_f((next() & 0x807fffffu) | ((120u + next() % 16u) << 23));
    const volatile float a = p0 + p1;   // card 0's pair-wire sum: own + peer
    const volatile float b = p1 + p0;   // card 1's: own + peer
    const float o = p0 + p1;            // the owner's: by card index
    differ += f_to_bits(a) != f_to_bits(o) || f_to_bits(b) != f_to_bits(o);
  }
  CHECK(differ == 0, "two cards: the owner's p0 + p1 equals the pair wire's sum on either card (%d differ)", differ);
}

}  // namespace

int main() {
  partition();
  slots();
  sum_order();
  std::printf("owner-rows-host: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
