// Xenithium · deepseek41 attention on the host: the fp32 reference csa_ref (kernels/attention/csa_ref.hpp) of every
// layer for one sequence, for the whole-model check before the device kernels exist (brief ds/01, package 3).
//
// Weights: each layer's tensors are read from the trunk safetensors and widened to fp32 at the layer's first use, then
// kept (about 0.5 GB per layer, about 20 GB for 40 layers). Slow but exact to the reference: one position at a time.
// The caller calls step() for layer 0 .. layers - 1 at each position, in order (csa_ref's rule).
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::deepseek41 {

class HostAttn {
 public:
  HostAttn(const model::Checkpoint &ck, const Config &cfg, int threads);
  // A fresh sequence: empty windows, compressed rows and selections.
  void reset();
  // One position of `layer`: x fp32 [hidden] (the block input, attn_norm applied) -> out fp32 [hidden] (before the
  // residual).
  void step(int layer, const float *x, float *out);
  const kernels::CsaShape &shape() const { return shape_; }
  double load_s() const { return load_s_; }       // reading + widening the weights so far
  size_t weight_bytes() const { return bytes_; }  // fp32 weights held

 private:
  void load_layer(int layer);
  const float *tensor(int layer, const std::string &rest, size_t numel, bool optional);

  const model::Checkpoint &ck_;
  Config cfg_;
  kernels::CsaShape shape_;
  int threads_ = 8;
  std::vector<std::vector<std::vector<float>>> buf_;  // [layer][tensor]
  std::vector<kernels::CsaRefWeights> w_;             // [layer]
  std::vector<bool> loaded_;
  kernels::CsaRefSeq seq_;
  double load_s_ = 0;
  size_t bytes_ = 0;
};

}  // namespace xenithium::arch::deepseek41
