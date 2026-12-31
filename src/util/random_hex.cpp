// Xenithium · random hex ids from the kernel.
#include "xenithium/util/random_hex.hpp"

#include <sys/random.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace xenithium::util {

std::string random_hex(size_t n) {
  static constexpr std::string_view kHex = "0123456789abcdef";
  std::string bytes((n + 1) / 2, '\0');
  for (size_t got = 0; got < bytes.size();) {
    const ssize_t r = ::getrandom(bytes.data() + got, bytes.size() - got, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) throw std::runtime_error(std::string("getrandom failed: ") + std::strerror(errno));
    got += static_cast<size_t>(r);
  }
  std::string s(n, '0');
  for (size_t i = 0; i < n; ++i) s[i] = kHex[(static_cast<unsigned char>(bytes[i / 2]) >> (i % 2 ? 4 : 0)) & 15];
  return s;
}

}  // namespace xenithium::util
