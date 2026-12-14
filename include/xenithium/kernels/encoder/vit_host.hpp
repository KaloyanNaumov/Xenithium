// Xenithium · the vision tower on the host CPU (--vision-tower host; vLLM's tower policy `host`).
//
// The same tower as the cards run (kernels/encoder/vit.hpp, arch/common/vision.hpp): patch embedding, the learned position
// grid, `depth` pre-norm blocks of bidirectional attention + gelu-tanh MLP, then the 2 x 2 merger into the language
// model's hidden size, over one image's patches in merge order. Computed in fp32 on oneDNN's CPU engine:
//   * the matrix products (the linears, the attention's q . k^T and p . v) are oneDNN matmul primitives, the softmax a
//     oneDNN softmax; bias, gelu (tanh in the blocks, erf in the merger) and the residual add are post-ops of the
//     matmul, so each linear is one call;
//   * the norms, the rope and the position grid are plain loops over the rows in a TBB arena of `threads` threads;
//   * fp32 and not bf16, because a CPU without the bf16 instructions (AVX-512 BF16 / AMX; a Zen 2 EPYC and a Comet Lake
//     core have AVX2 + FMA only) has no bf16 matmul in oneDNN that is not a reference loop: measured by
//     tests/test_vision_tower_cpu.cpp (XEN_VIT_HOST_BENCH). fp32 is also the more exact arithmetic: the rows differ
//     from the cards' (bf16 between the ops, fp32 sums) by the cards' own rounding error against the fp32 tower.
// The weights are read through a callback (the tower's pinned host copy: bf16 as stored, the norms' gamma / beta in fp32) and
// widened to fp32 once, at construction: 4 bytes per parameter (1.8 GB for the 446 M parameters of the QFN lines).
//
// oneDNN here is built with the SYCL CPU runtime (DNNL_CPU_RUNTIME=SYCL): its CPU engine is made on a SYCL CPU device,
// which the OpenCL CPU runtime of the oneAPI compiler (libintelocl.so) provides. probe() says whether the process has one.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace xenithium::kernels {

struct VitHostShape {
  int depth = 0, hidden = 0, heads = 0, inter = 0, out_hidden = 0;
  int patch_dim = 0, merge = 2, num_pos = 0;
  [[nodiscard]] int head_dim() const { return hidden / heads; }
  [[nodiscard]] int merged_dim() const { return hidden * merge * merge; }
};

// One checkpoint tensor as the host holds it: bf16 bits as stored, or fp32 (the norms' gamma and beta). Exactly one pointer set.
struct VitHostTensor {
  const uint16_t *bf16 = nullptr;
  const float *f32 = nullptr;
};
// The tensor `name` (the checkpoint's, without the `model.visual.` prefix) of `n` elements.
using VitHostWeights = std::function<VitHostTensor(const std::string &name, int64_t n)>;

// One image, as model::VisionInput holds it (patches in merge order).
struct VitHostInput {
  int n = 0;                      // patches (a multiple of merge^2)
  const uint16_t *patches = nullptr;   // bf16 [n][patch_dim]
  const int32_t *pos_idx = nullptr;    // [n][4]
  const uint16_t *pos_w = nullptr;     // bf16 [n][4]
  const float *rope_cos = nullptr, *rope_sin = nullptr;  // [n][head_dim / 2]
};

struct VitHostTimes {
  double total_ms = 0;  // the encode's wall time
  double build_ms = 0;  // of it, oneDNN building primitives for shapes not seen before
  // where the wall time went (host clock; the ops run one after another): the matmul primitives of the linears, the attention (its matmuls and softmax), the
  // norms + rope + position grid + conversions
  double linear_ms = 0, attention_ms = 0, other_ms = 0;
  int threads = 0;
};

class VitHostTower {
 public:
  // "" when oneDNN's CPU engine can be made in this process, else why not.
  [[nodiscard]] static std::string probe();
  // The weights widened to fp32 (the time is last_weights_ms()). threads >= 1. Throws std::runtime_error when the CPU engine cannot be made.
  VitHostTower(const VitHostShape &shape, int threads, VitHostWeights weights);
  ~VitHostTower();
  VitHostTower(const VitHostTower &) = delete;
  VitHostTower &operator=(const VitHostTower &) = delete;

  // One image -> out [n / merge^2][out_hidden] bf16. `cancel` (optional): checked between blocks; set, the encode returns early with
  // out unspecified and false.
  bool encode(const VitHostInput &in, uint16_t *out, const std::atomic<bool> *cancel = nullptr);
  // The same, the merged rows as fp32 (the test's view of the tower before the final rounding).
  bool encode_f32(const VitHostInput &in, float *out, const std::atomic<bool> *cancel = nullptr);

  // The query rows the attention takes per block (its scores are [heads][rows][patches] fp32); 0 = by the image's size (about 32 MB of scores).
  void set_attention_rows(int rows);
  [[nodiscard]] const VitHostTimes &last() const;
  [[nodiscard]] size_t weight_bytes() const;
  [[nodiscard]] double weights_ms() const;  // the widening at construction
  [[nodiscard]] int threads() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xenithium::kernels
