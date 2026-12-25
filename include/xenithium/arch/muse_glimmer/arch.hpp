// Xenithium · arch module "muse_glimmer": Meta Muse Glimmer 1.5 30B (dense trunk + vision tower).
//
// Phase 1 (host) reads config.json into a typed Config: the 52-layer dense trunk (32 q / 2 kv heads x
// 128, sliding window 2048 with every 4th layer full / NoPE), the weightless q / k norms with a
// query-only scale, the four-norm sandwich, the soft-capped head, and the 50-block vision tower.
// The DEVICE / SERVE sources arrive with the kernel phases; the runtime configuration is a
// qwen35::Config filled with the Muse semantics (see docs/muse-glimmer-port.md in the project).
#pragma once

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/model/arch.hpp"

namespace xenithium::arch::muse_glimmer {

struct Config {
  qwen35::Config runtime;  // the dense runtime's typed configuration (filled for phases 3-4)

  // Muse-specific trunk semantics not expressible in qwen35::Config today.
  double qk_scale_factor = 0;  // query-only prescale (3.87 in the released config)
  double final_logit_softcapping = 0;  // 20 * tanh(logits / cap)
  double output_multiplier = 1;  // applied to the logits before the cap
  double post_norm_eps = 0;  // norms on the branch outputs (1e-8)
  int sliding_window = 0;
  std::vector<bool> sliding;  // true = sliding attention, false = full / NoPE
  std::vector<double> layer_rope_theta;  // 500000 on sliding layers, 0 on full layers

  // Vision tower (phase 4). The typed Muse-specific config (all exact config.json keys) lives in
  // `vision`; the flat fields below stay as the phase-1 contract used by the existing gates.
  MuseVisionConfig vision;
  int vision_layers = 0, vision_hidden = 0, vision_heads = 0, vision_inter = 0;
  int vision_patch = 0, vision_temporal = 0, vision_merge = 0, vision_full_layers = 0;
  int vision_out_hidden = 0, projector_hidden = 0;
  int image_token = -1, video_token = -1;

  // Checkpoint format. Phase 1 accepts both the BF16 source (quantized = false) and a plain GPTQ
  // int4 g128 symmetric export; validate() refuses a checkpoint that is still unquantized.
  bool quantized = false;
  int w_bits = 0, w_group = 0;
  bool w_sym = false;
  std::string w_method, w_format;
  int64_t bos = -1;
  std::vector<int64_t> eos;

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
};

inline constexpr const char *kPrefix = "model.language_model.";

model::ArchEntry entry();

}  // namespace xenithium::arch::muse_glimmer
