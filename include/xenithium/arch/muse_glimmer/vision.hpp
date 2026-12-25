// Muse Glimmer vision tower, host side only (no SYCL). Two pieces:
//   1. MuseVisionConfig: the exact keys of config.json's vision_config (and its top-level siblings), parsed
//      without disturbing the Qwen vision config in model/vision.hpp.
//   2. The preprocessing tables the vision tower consumes: smart resize, bilinear grid embedding, window /
//      frame permutation, 2-D I/J rotary tables and the 2x2 merge scatter. These are the CPU contract for
//      the device path and are exercised by tests/test_muse_vision.cpp against Python goldens.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::arch::muse_glimmer {

inline constexpr int kMuseVisionGrid = 32;          // pos_emb_height / pos_emb_width, also patches per window side
inline constexpr int kMuseVisionWindow = 32;        // 32 patches x patch_size 14 = 448 px
inline constexpr int kMuseVisionDim = 1536;         // vision hidden_size
inline constexpr int kMuseVisionHeadDim = 96;       // hidden_size / num_attention_heads
inline constexpr int kMuseMaxMergedTokens = 4096;   // merged-token cap of the smart resize

// config.json `vision_config` (Muse's own keys; the Qwen vision config lives in model/vision.hpp).
struct MuseVisionConfig {
  int layers = 0, hidden = 0, heads = 0, inter = 0;
  int patch = 0, temporal = 0, merge = 0;
  int pos_height = 0, pos_width = 0;
  double layer_norm_eps = 0.0, rope_theta = 0.0;
  std::string hidden_act;
  bool use_ij_pos_encoding = false;
  int video_compression_ratio = 0;
  std::vector<bool> full;  // per layer: true = full_attention, false = window_attention
  int out_hidden = 0, projector_hidden = 0;
  int image_token = -1, video_token = -1;

  int head_dim() const { return heads ? hidden / heads : 0; }
  int merged_dim() const { return hidden * merge * merge; }
  static MuseVisionConfig parse(const model::ModelConfig &mc);
};

// Aspect-preserving resize to pixel sides that are multiples of patch * merge (28 here). The merged grid
// gh = H / 28, gw = W / 28 is rounded to nearest (ties to even) and, when its token count exceeds cap,
// re-chosen from the floor / ceil combinations of sqrt(cap / ratio) and ratio * that; the candidate
// whose gw / gh is closest to the source aspect wins (ties: larger area, then smaller gh).
struct MuseGrid {
  int height = 0, width = 0;  // target pixels, both multiples of patch * merge
};
bool muse_smart_resize(int height, int width, MuseGrid &out, std::string &err,
                       int patch = 14, int merge = 2, int cap = kMuseMaxMergedTokens);

// Pack one resized temporal group in raster order, each patch [time][RGB][y][x].
// A single still is repeated across the temporal dimension.
std::vector<uint16_t> muse_pack_patches(std::span<const util::Image> frames, int patch, int temporal);

// One axis of the bilinear sample of the 32 x 32 position table at half-pixel centres:
//   src = (i + 0.5) * side / size - 0.5, floor / ceil taps with linear-hat weights.
// A tap whose *unclamped* index is outside [0, side - 1] has weight 0; its index is clamped only for
// addressing. Result[i] = {floor tap, ceil tap} of the i-th destination element.
struct MuseTap {
  int index = 0;
  float weight = 0.0f;
};
std::vector<std::array<MuseTap, 2>> muse_grid_axis(int size, int side = kMuseVisionGrid);

// out[gh * gw][dim] = four f32 taps TL, TR, BL, BR of table[side * side][dim].
void muse_grid_embed(int gh, int gw, std::span<const float> table, int side, int dim, std::span<float> out);

// Window permutation for the per-frame patch grid. Slots are window-row-major (windows of `window` patches
// per side, ragged at right / bottom edges), patches raster-ordered inside a window, frames never mixed.
// idx[slot] = source patch (frame * gh * gw + row * gw + col), inv[source] = slot,
// pos[slot] = {col + 1, row + 1}, cuw = exclusive cumulative window boundaries (starts at 0).
// full_layers = true treats each whole frame as one window (full layers use frame boundaries).
struct MusePermute {
  std::vector<int> idx, inv, cuw;
  std::vector<std::array<int, 2>> pos;  // {col + 1, row + 1} per slot
};
MusePermute muse_window_permute(int frames, int gh, int gw, int window = kMuseVisionWindow,
                                bool full_layers = false);

// The 2-D I/J rope of the permuted patches. inv_freq[j] = theta^(-j/24); dims 0..23 read the width
// position (col + 1), dims 24..47 the height position (row + 1), dims i and i + 48 share an angle;
// rotate_half pairs (i, i + 48) over all 96 dims. cos / sin are [pos.size()][dim] f32.
struct MuseRope {
  std::vector<float> cos, sin;
};
MuseRope muse_rope(std::span<const std::array<int, 2>> pos, double theta = 10000.0,
                   int dim = kMuseVisionHeadDim);

// arange(gh * gw).view(gh/2, 2, gw/2, 2).permute(0, 2, 1, 3).reshape(-1): for merged token n at grid
// cell (r, c), source patch (dy, dx) is (r*2+dy)*gw + c*2 + dx. idx has R * 4 entries, R = gh*gw/4.
std::vector<int> muse_merge_indices(int gh, int gw);
// out[n][d*4 + dy*2+dx] = patches[idx[n*4 + dy*2+dx]][d]; out has R*4*hidden entries.
void muse_merge(std::span<const float> patches, int hidden, const std::vector<int> &idx,
                std::span<float> out);

}  // namespace xenithium::arch::muse_glimmer
