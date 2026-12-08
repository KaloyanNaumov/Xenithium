// Xenithium · wall-clock time as the console's API states it: Unix milliseconds (`*_at_ms`, `t_ms`).
#pragma once

#include <chrono>
#include <cstdint>

namespace xenithium::launch::web {

[[nodiscard]] inline int64_t unix_now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace xenithium::launch::web
