// Xenithium · NemoChonk's Pixtral vision input on the host: the config in params.json `vision_encoder` and
// the image processor that matches mistral_common's ImageEncoder (longest side capped, ceil grid of
// patch x merge cells, float INTER_AREA resize, CLIP mean/std, [C][P][P] patches, axial RoPE tables).
// Kept beside the NemoChonk runtime (like Muse's own vision path) so the Qwen3-VL image processor is untouched.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/util/workers.hpp"

namespace xenithium::arch::nemochonk {

struct VisionConfig {
  bool present = false;
  int depth = 0, hidden = 0, heads = 0, inter = 0, out_hidden = 0;
  int patch = 14, merge = 2, in_ch = 3;
  int max_image_size = 1540;
  int image_token = -1, image_break = -1, image_end = -1;
  double rope_theta = 10000.0;
  bool projector_gelu_tanh = true;

  int head_dim() const { return hidden / heads; }
  int patch_dim() const { return in_ch * patch * patch; }
  int merged_dim() const { return hidden * merge * merge; }
  // params.json `vision_encoder`; present = false without it. Throws on an unsupported tower.
  static VisionConfig parse(const model::ModelConfig &cfg);
};

// One preprocessed image.
struct VisionInput {
  int gh = 0, gw = 0;  // patch rows / columns
  int height = 0, width = 0;  // resized pixels
  std::vector<uint16_t> patches;  // bf16 [gh * gw][patch_dim], row-major patches, [C][P][P] values
  std::vector<float> rope_cos, rope_sin;  // [gh * gw][head_dim / 2] in the half-split layout
  int patches_n() const { return gh * gw; }
  int tokens(int merge) const { return gh * gw / (merge * merge); }
  // model::content_hash of the patches and grid: the same pixels at the same size give the same key.
  [[nodiscard]] uint64_t content_key() const;
};

// Float RGB resized image (mistral_common resizes before normalising; no uint8 intermediate).
struct ResizedImage {
  int w = 0, h = 0;
  std::vector<float> rgb;  // h x w x 3, 0..255 float32
};

// mistral_common sizing plus Xenithium's optional server pixel cap. oh/ow are the resized pixels;
// th/tw are the merged token grid dimensions.
bool image_size(const VisionConfig &vc, int height, int width, int64_t max_pixels, int &oh, int &ow,
                int &th, int &tw, std::string &err);
// Resize only (cv2.INTER_AREA on float RGB). max_pixels > 0 is the server's cap.
bool resize_image(const VisionConfig &vc, const util::Image &img, int64_t max_pixels, ResizedImage &out,
                  std::string &err, util::Workers &workers = util::media_workers());
// Normalise and patchify a resized image, and build its axial RoPE tables.
void patchify_image(const VisionConfig &vc, const ResizedImage &resized, VisionInput &out,
                    util::Workers &workers = util::media_workers());
bool preprocess(const VisionConfig &vc, const util::Image &img, int64_t max_pixels, VisionInput &out,
                std::string &err, util::Workers &workers = util::media_workers());
// The merged token grid dimensions for an image; -1 + err on failure.
int vision_tokens(const VisionConfig &vc, int height, int width, int64_t max_pixels, std::string &err);
// Prompt ids for a merged grid: [IMG] * grid_w + [IMG_BREAK] per row, final marker [IMG_END].
std::vector<int32_t> image_tokens(int64_t base, int grid_h, int grid_w, int image_break, int image_end);

}  // namespace xenithium::arch::nemochonk