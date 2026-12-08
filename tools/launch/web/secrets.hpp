// Xenithium · the console's secrets on disk and their making: files only the user that wrote them may read
// (console.json, keys.json: mode 0600 from creation, written beside and renamed over, so never readable by others nor
// half written), and random bytes from the kernel's pool (getrandom(2), the source of /dev/urandom) for salts,
// sessions and API keys.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace xenithium::launch::web {

// Writes `text` to `path` atomically with mode 0600, creating the folder. Throws std::runtime_error naming the path.
void write_private_file(const std::string &path, std::string_view text);

[[nodiscard]] std::string random_bytes(size_t n);
// URL-safe base64 without padding (RFC 4648 section 5), as the app's makeToken writes a token.
[[nodiscard]] std::string base64url(std::string_view bytes);

}  // namespace xenithium::launch::web
