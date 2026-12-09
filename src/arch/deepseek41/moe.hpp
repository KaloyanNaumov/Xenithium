// Xenithium · deepseek41 MoE layers' dense weights (router, selection bias, shared expert) and the kernel shape.
// Every layer is MoE: slot m = layer. The routed experts (GGUF IQ card blobs) come from the IqExpertStore: the model sets
// MoeWeights::blobs, ::iq and ::cold per slot.
#pragma once

#include <vector>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::deepseek41 {

struct MoeSet {
  kernels::MoeShape shape;                          // card = 0; use shape_of(c)
  std::vector<std::vector<kernels::MoeWeights>> w;  // [card][slot]
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

}  // namespace xenithium::arch::deepseek41
