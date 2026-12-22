// Host-only gate for util::gumbel (include/xenithium/util/gumbel.hpp), the noise of every sampled draw and of coupled
// drafting: the top 24-bit code (h >> 40 == 2^24 - 1) used to round u to exactly 1 and give +inf noise, a token that wins
// regardless of its logit. Ported from b-line's ds41_gumbel_host top-code case (glorysdj, b-line c72bcca8). No GPU.
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "xenithium/util/gumbel.hpp"

static int fails = 0, checks = 0;
#define CHECK(c, name) do { ++checks; if (!(c)) { ++fails; std::printf("FAIL %s\n", name); } } while (0)

// Tokens whose hash draws the top code: the noise is finite there and the largest any code gives (-log(-log(1 - 2^-24))
// ~ 16.6).
static void test_top_code() {
  int found = 0;
  for (uint32_t t = 0; t < (1u << 28) && found < 3; ++t) {
    const uint64_t h = xenithium::util::mix64(7 ^ xenithium::util::mix64(0 * 0x9e3779b97f4a7c15ull ^ t));
    if ((h >> 40) != 0xFFFFFFu) continue;
    ++found;
    const float g = xenithium::util::gumbel(7, 0, static_cast<int32_t>(t));
    std::printf("top code at token %u: gumbel %.4f\n", t, g);
    CHECK(std::isfinite(g) && g > 16.f && g < 17.f, "top code: finite noise in (16, 17)");
  }
  CHECK(found > 0, "a token drawing the top code was found");
}

// Every other code keeps its bits: a sweep of tokens gives finite noise below the top code's.
static void test_sweep_finite() {
  const float top = -std::log(-std::log(0x1.fffffep-1f));
  bool ok = true;
  for (uint32_t t = 0; t < (1u << 20); ++t) {
    const float g = xenithium::util::gumbel(0x5eedULL, 12345, static_cast<int32_t>(t));
    if (!std::isfinite(g) || g > top) { ok = false; break; }
  }
  CHECK(ok, "2^20 tokens: finite noise, none above the top code's");
}

int main() {
  test_top_code();
  test_sweep_finite();
  std::printf("gumbel-host: %d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
