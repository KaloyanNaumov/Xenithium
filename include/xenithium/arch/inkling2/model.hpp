// Xenithium · arch module "inkling2": the Inkling 2 Mini target model (`inkling2_loop`) on one card, from a `.basalt` pack.
//
// 24 physical layers, 48 visits per token (walk.hpp). Weights belong to a physical layer. KV, shortconv history and
// positions belong to a visit. All state is indexed by absolute position: a forward call at position p overwrites the
// state of every position >= p. A verify window (T = 2..8 rows) that is partly rejected needs no explicit rollback: the
// caller calls forward again at the first rejected position.
//
// Two backends with one interface:
//   device (default)   the ESIMD kernels (kernels/{moe,attention,residual,head}/inkling2.hpp, gemm/block_scaled.hpp)
//   host_reference     the exact FP32 CPU reference (kernels/moe/inkling2_ref.hpp). Slow. It is the ground truth for
//                      the device kernels: tools/inkling2_quality --backend host gives the taps to compare against.
//
// Activations are FP32 in both backends. Basalt's sm86 decode rounds the product inputs and the SiTU output to Q8_1.
// This model does not. Its KLD is a separate result from Basalt's saved 0.00256.
//
// Step 4 (TP2 / hybrid) hooks: weights.hpp keeps the three split points as row ranges (attention heads 24/8 -> 12/4,
// expert intermediate 1152 -> 576, head 200,058 rows -> 2 shards). This file serves the single-card range only.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "xenithium/model/basalt.hpp"

namespace xenithium::arch::inkling2 {

struct ModelOptions {
  int card = 0;          // Level Zero card index
  int context = 16384;   // positions of the global KV caches (8 visits x 32,768 B per position)
  int max_rows = 64;     // most rows per forward call (prefill chunk). The window KV rings have 1024 + max_rows cells.
  bool host_reference = false;
  int host_threads = 0;  // host_reference only: 0 = all cores
};

// The DSpark taps of one forward call: host FP32 [rows][2304] each, valid until the next forward call.
// visit5 / visit23 / visit41 are the hidden INPUTS of those visits (walk order, zero-based). final_norm is the
// normalized head input (after the output mix and output_norm).
struct Taps {
  const float *visit5 = nullptr, *visit23 = nullptr, *visit41 = nullptr, *final_norm = nullptr;
  int rows = 0;
};

class Model {
 public:
  static std::unique_ptr<Model> open(const std::string &basalt_path, const ModelOptions &opt);
  virtual ~Model() = default;

  virtual int vocab() const = 0;  // the working vocabulary (200,058): padded rows are not served
  virtual int32_t eos() const = 0;
  virtual int32_t pad() const = 0;
  virtual int context() const = 0;
  virtual int max_rows() const = 0;
  virtual const model::BasaltFile &pack() const = 0;

  // An empty sequence: clears the KV caches and the shortconv histories of all 48 visits.
  virtual void reset() = 0;

  // Causal rows ids[0..T) at absolute positions pos..pos+T-1, 1 <= T <= max_rows(), pos + T <= context().
  // Every position < pos must hold committed state. State at positions >= pos is overwritten.
  // logits: FP32 softcapped [n_out][vocab] for the LAST n_out rows (0 <= n_out <= T). taps receives all T rows.
  virtual void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps = nullptr) = 0;

  // Waits for all device work. The stop path calls it before memory release.
  virtual void drain() = 0;
};

}  // namespace xenithium::arch::inkling2
