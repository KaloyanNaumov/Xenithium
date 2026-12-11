// Xenithium · glm53 per-layer weight sets on the cards: the mHC mixers, the KDA and MLA attention blocks.
// Each set reads the dense store (the arch's dense plan, arch.cpp) and fills the kernels' weight structs per card and
// layer. Two kernel inputs are not one store tensor: KDA's lr matrix (f_a | g_a replicated + this card's beta rows) and
// its conv taps (q, k, v), so KdaSet joins them in new device buffers (alloc gives them; the model frees them).
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/kernels/attention/mla.hpp"
#include "xenithium/kernels/linear_attention/kda.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::glm53 {

// Device memory for a set's own buffers: (card, bytes) -> pointer; the caller owns and frees it.
using SetAlloc = std::function<void *(int card, size_t bytes)>;

struct MhcSet {
  kernels::MhcShape shape;
  std::vector<std::vector<kernels::MhcWeights>> attn, ffn;  // [card][layer]: hc_attn_*, hc_ffn_*
  std::vector<std::vector<const float *>> attn_norm, ffn_norm;  // [card][layer]: fp32 [hidden]
  static MhcSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

struct KdaSet {
  kernels::KdaShape shape;                           // card = 0; use shape_of(c)
  std::vector<int> layers;                           // the KDA layers
  std::vector<std::vector<kernels::KdaWeights>> w;   // [card][layer], set at KDA layers only
  kernels::KdaShape shape_of(int card) const {
    kernels::KdaShape s = shape;
    s.card = card;
    return s;
  }
  static KdaSet from(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int cards, const SetAlloc &alloc);
};

struct MlaSet {
  kernels::MlaShape shape;
  std::vector<int> layers;                           // the MLA layers
  std::vector<std::vector<kernels::MlaWeights>> w;   // [card][layer], set at MLA layers only
  kernels::MlaShape shape_of(int card) const {
    kernels::MlaShape s = shape;
    s.card = card;
    return s;
  }
  static MlaSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

}  // namespace xenithium::arch::glm53
