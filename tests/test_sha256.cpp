// Host-only gate for util/sha256: the FIPS 180-4 example digests (one block, two blocks, a million bytes), the same
// digest whatever the pieces the bytes arrive in, every padding boundary against a one-piece digest, and the
// constant-time comparison.
#include <cstdio>
#include <string>

#include "xenithium/util/sha256.hpp"

using namespace xenithium::util;

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
}  // namespace

int main() {
  // FIPS 180-2 appendix B / the NIST example values.
  expect(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty input");
  expect(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "one block: abc");
  expect(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
         "two blocks: the 56-byte message");
  expect(sha256_hex(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "a million a's");

  // Fed byte by byte or in uneven pieces: the same digest.
  const std::string text = "The quick brown fox jumps over the lazy dog, again and again, past one block and into the next.";
  Sha256 bytes;
  for (const char c : text) bytes.update(std::string_view(&c, 1));
  Sha256 pieces;
  pieces.update(std::string_view(text).substr(0, 7));
  pieces.update(std::string_view(text).substr(7, 60));
  pieces.update(std::string_view(text).substr(67));
  const std::string whole = sha256_hex(text);
  expect(hex(bytes.finish()) == whole, "byte-by-byte feed equals one piece");
  expect(hex(pieces.finish()) == whole, "uneven pieces equal one piece");

  // Lengths around the padding boundary (55, 56, 63, 64, 65 bytes): split feeds agree with one piece.
  bool boundaries_ok = true;
  for (size_t n = 50; n <= 130; ++n) {
    const std::string s(n, static_cast<char>('a' + n % 26));
    Sha256 split;
    split.update(std::string_view(s).substr(0, n / 3));
    split.update(std::string_view(s).substr(n / 3));
    boundaries_ok = boundaries_ok && hex(split.finish()) == sha256_hex(s);
  }
  expect(boundaries_ok, "lengths 50..130: split feed equals one piece");

  expect(equal_constant_time("token-a", "token-a"), "equal strings compare equal");
  expect(!equal_constant_time("token-a", "token-b"), "a different last byte compares unequal");
  expect(!equal_constant_time("token", "token-a"), "different lengths compare unequal");

  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
