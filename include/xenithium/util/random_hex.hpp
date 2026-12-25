// Xenithium · random hex ids (requests, response items, tool calls).
#pragma once

#include <cstddef>
#include <string>

namespace xenithium::util {

// `n` random lower-case hex digits from the kernel (getrandom). The ids name requests and tool calls; a seeded
// mt19937_64 can be reconstructed from 312 of its outputs, so ids drawn from one would let a client predict the next ones.
[[nodiscard]] std::string random_hex(size_t n);

}  // namespace xenithium::util
