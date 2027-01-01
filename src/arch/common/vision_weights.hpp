// Xenithium · one vision tensor off the checkpoint, for the towers on the cards and on the CPU. Not a public header.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch {

// `name`'s `expect` bf16 values into `out`; throws for another dtype or size, or a failed read.
void read_vision_tensor(const model::Checkpoint &ck, const std::string &name, std::vector<uint16_t> &out, int64_t expect);

}  // namespace xenithium::arch
