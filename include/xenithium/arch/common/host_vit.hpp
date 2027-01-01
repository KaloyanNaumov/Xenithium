// Xenithium · a Qwen3-VL-family vision tower computed on the host CPU (kernels/encoder/vit_host.hpp): weights and an
// encode, no card. HostVisionTower (host_vision_tower.hpp) serves it.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "xenithium/kernels/encoder/vit_host.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/workers.hpp"

namespace xenithium::arch {

class HostVit {
 public:
  // The tower's tensor `name` (without the `model.visual.` prefix), `n` bf16 values; valid until the next call.
  using Read = std::function<std::span<const uint16_t>(const std::string &name, int64_t n)>;
  HostVit(const model::VisionConfig &vc, const Read &read, kernels::VitHostIsa isa = kernels::vit_host_isa());

  // One image -> rows [tokens][out_hidden] bf16. The rows' bits depend on the image alone, not on the workers. False
  // when `cancel` was set (looked at between the blocks; the rows are then unfinished).
  bool encode(const model::VisionInput &in, uint16_t *rows, util::Workers &workers, const std::atomic<bool> &cancel);

  // Host RAM of the weights and of the buffers for images of up to max_patches patches.
  [[nodiscard]] static size_t bytes(const model::VisionConfig &vc, int max_patches);

 private:
  struct Block {
    std::vector<float> n1g, n1b, n2g, n2b;
    kernels::VitHostLinear qkv, proj, fc1, fc2;
  };
  void linear(util::Workers &w, const kernels::VitHostLinear &l, kernels::VitHostAct act, int rows, const float *a, const float *residual, float *out) const;
  void norm(util::Workers &w, int rows, const float *x, const std::vector<float> &gamma, const std::vector<float> &beta, float *y) const;
  void embed(util::Workers &w, const model::VisionInput &in);
  void rotate(util::Workers &w, const model::VisionInput &in);

  model::VisionConfig vc_;
  kernels::VitHostIsa isa_;
  kernels::VitHostLinear patch_, m1_, m2_;
  std::vector<float> pos_, mn_g_, mn_b_;
  std::vector<Block> blocks_;
  // An image's rows on their way, sized to the largest seen: x / y the hidden state before / after the attention
  util::UninitVector<float> x_, y_, xn_, o_, qkv_, h_;
  kernels::VitHostAttention attention_;
};

}  // namespace xenithium::arch
