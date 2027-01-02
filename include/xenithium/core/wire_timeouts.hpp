// Xenithium · how often the waits between the cards expired, by wire (StepModel::wire_timeouts, /metrics).
#pragma once

#include <cstdint>

namespace xenithium::core {

struct WireTimeouts {
  const char *wire = "";  // the wire's name (static)
  uint64_t n = 0;
};

}  // namespace xenithium::core
