// Host-only gate for the kernel guard of XEN_UNCOMPRESSED=all (include/xenithium/rt/kernel_guard.hpp; bodogfoo's commit
// ced688b, issue #15): kernel release parsing, the 7.2 threshold, the override, unparsable text. No GPU.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <cstdio>

#include "xenithium/rt/kernel_guard.hpp"

using namespace xenithium::l0;
static int fails = 0, checks = 0;
#define CHECK(c, name) do { ++checks; if (!(c)) { ++fails; std::printf("FAIL %s\n", name); } } while (0)

int main() {
  int a = 0, b = 0;
  CHECK(parse_kernel_release("7.0.0-34-generic", a, b) && a == 7 && b == 0, "parse 7.0.0-34-generic");
  CHECK(parse_kernel_release("7.2.15-1-omarchy", a, b) && a == 7 && b == 2, "parse 7.2.15-1-omarchy");
  CHECK(parse_kernel_release("6.17.0", a, b) && a == 6 && b == 17, "parse 6.17.0");
  CHECK(!parse_kernel_release("garbage", a, b) && !parse_kernel_release("", a, b) && !parse_kernel_release(nullptr, a, b), "parse: no version");
  CHECK(!kernel_release_has_uncompressed_all("7.0.0-34-generic"), "7.0 is too old");
  CHECK(!kernel_release_has_uncompressed_all("7.1.9"), "7.1 is too old");
  CHECK(!kernel_release_has_uncompressed_all("6.17.0"), "6.17 is too old");
  CHECK(kernel_release_has_uncompressed_all("7.2.0"), "7.2.0 is enough");
  CHECK(kernel_release_has_uncompressed_all("7.2.15-1-omarchy"), "7.2.15 is enough");
  CHECK(kernel_release_has_uncompressed_all("7.10.1"), "7.10 is enough (minor compared as a number)");
  CHECK(kernel_release_has_uncompressed_all("8.0.0"), "8.0 is enough");
  CHECK(kernel_release_has_uncompressed_all("unknown"), "an unparsable release is not blocked");
  CHECK(!uncompressed_all_allowed("7.0.0-34-generic", nullptr), "old kernel, no override: not allowed");
  CHECK(!uncompressed_all_allowed("7.0.0-34-generic", ""), "old kernel, empty override: not allowed");
  CHECK(!uncompressed_all_allowed("7.0.0-34-generic", "0"), "old kernel, override 0: not allowed");
  CHECK(uncompressed_all_allowed("7.0.0-34-generic", "1"), "old kernel, override 1: allowed");
  CHECK(uncompressed_all_allowed("7.3.7", nullptr), "new kernel: allowed");
  std::printf("kernel-guard-host: %d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
