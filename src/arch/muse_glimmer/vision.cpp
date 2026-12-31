// Host-only preprocessing tables of the Muse vision tower. Standard C++20, no SYCL: this file is part of the
// HOST list in src/arch/muse_glimmer/sources.cmake (xenithium_model) and is linked by the host gates.
#include "xenithium/arch/muse_glimmer/vision.hpp"

#include "xenithium/kernels/pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace xenithium::arch::muse_glimmer {

namespace {

[[noreturn]] void bad(const std::string &what) { throw std::runtime_error("muse vision config: " + what); }

int checked_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) bad(std::string(key) + " out of range");
  return static_cast<int>(v);
}

int need_i(const json::Value &v, const char *key) {
  return checked_int(model::ModelConfig::need_int(v, key), key);
}

double need_n(const json::Value &v, const char *key) { return model::ModelConfig::need_num(v, key); }

std::string need_s(const json::Value &v, const char *key) { return model::ModelConfig::need_str(v, key); }

bool need_b(const json::Value &v, const char *key) { return model::ModelConfig::need_bool(v, key); }

}  // namespace

MuseVisionConfig MuseVisionConfig::parse(const model::ModelConfig &mc) {
  const json::Value *v = mc.root().get("vision_config");
  if (!v || !v->is_object()) bad("vision_config object missing");
  MuseVisionConfig c;
  c.layers = need_i(*v, "num_hidden_layers");
  c.hidden = need_i(*v, "hidden_size");
  c.heads = need_i(*v, "num_attention_heads");
  c.inter = need_i(*v, "intermediate_size");
  c.patch = need_i(*v, "patch_size");
  c.temporal = need_i(*v, "patch_temporal");
  c.merge = need_i(*v, "merge_size");
  c.pos_height = need_i(*v, "pos_emb_height");
  c.pos_width = need_i(*v, "pos_emb_width");
  c.layer_norm_eps = need_n(*v, "layer_norm_eps");
  c.hidden_act = need_s(*v, "hidden_act");
  c.use_ij_pos_encoding = need_b(*v, "use_ij_pos_encoding");
  c.video_compression_ratio = need_i(*v, "video_compression_ratio");
  const json::Value *rp = v->get("rope_parameters");
  if (!rp || !rp->is_object()) bad("vision_config.rope_parameters object missing");
  c.rope_theta = need_n(*rp, "rope_theta");

  const json::Value *types = v->get("layer_types");
  if (!types || !types->is_array() || static_cast<int>(types->arr.size()) != c.layers)
    bad("vision_config.layer_types length differs from num_hidden_layers");
  c.full.resize(static_cast<size_t>(c.layers), false);
  for (int l = 0; l < c.layers; ++l) {
    const json::Value &kind = types->arr[static_cast<size_t>(l)];
    if (!kind.is_string()) bad("vision_config.layer_types[" + std::to_string(l) + "]");
    if (kind.str == "full_attention") c.full[static_cast<size_t>(l)] = true;
    else if (kind.str != "window_attention")
      bad("vision_config.layer_types[" + std::to_string(l) + "] is '" + kind.str + "'");
  }

  c.out_hidden = need_i(mc.root(), "out_hidden_size");
  c.projector_hidden = need_i(mc.root(), "projector_hidden_size");
  c.image_token = need_i(mc.root(), "image_token_id");
  c.video_token = need_i(mc.root(), "video_token_id");

  if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || c.inter <= 0 || c.hidden % c.heads ||
      c.patch <= 0 || c.temporal <= 0 || c.merge <= 0 || c.pos_height <= 0 || c.pos_width <= 0 ||
      c.layer_norm_eps <= 0 || c.rope_theta <= 0 || c.out_hidden <= 0 || c.projector_hidden <= 0)
    bad("invalid vision geometry / epsilon / theta");
  if (c.hidden_act != "gelu") bad("hidden_act '" + c.hidden_act + "' (want gelu)");
  if (!c.use_ij_pos_encoding) bad("use_ij_pos_encoding false (want true)");
  if (c.video_compression_ratio <= 0) bad("invalid video_compression_ratio");
  if (c.head_dim() != kMuseVisionHeadDim) bad("head_dim " + std::to_string(c.head_dim()) + " (want 96)");
  return c;
}

bool muse_smart_resize(int height, int width, MuseGrid &out, std::string &err,
                       int patch, int merge, int cap) {
  if (height <= 0 || width <= 0 || patch <= 0 || merge <= 0 || cap <= 0) {
    err = "muse_smart_resize: empty image or invalid factor / cap";
    return false;
  }
  const int factor = patch * merge;
  const double ratio = static_cast<double>(width) / static_cast<double>(height);
  int gh = std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(height) / factor)));
  int gw = std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(width) / factor)));
  if (static_cast<int64_t>(gh) * gw <= cap) {
    out.height = gh * factor;
    out.width = gw * factor;
    return true;
  }
  // Ideal merged grid for the cap: gh = sqrt(cap / ratio), gw = ratio * gh. Try floor and ceil of both,
  // keep the grids that fit the cap, and pick the one whose gw / gh is closest to the source aspect
  // ratio (ties: larger area, then smaller gh).
  const double a = std::sqrt(static_cast<double>(cap) / ratio);
  const double b = ratio * a;
  const int lo_a = std::max(1, static_cast<int>(std::floor(a)));
  const int hi_a = std::max(1, static_cast<int>(std::ceil(a)));
  const int lo_b = std::max(1, static_cast<int>(std::floor(b)));
  const int hi_b = std::max(1, static_cast<int>(std::ceil(b)));
  // The floor / ceil pair above collapses to a single clamp when the aspect ratio is extreme
  // (ratio > cap or ratio < 1/cap): every candidate then exceeds the cap. Always consider a
  // one-axis-at-the-limit grid as well, so a valid grid still exists (e.g. 1 x 4096).
  const int cap_i = std::max(1, cap);
  const int one_w = std::min(cap_i, std::max(1, static_cast<int>(std::nearbyint(ratio))));
  const int one_h = std::min(cap_i, std::max(1, static_cast<int>(std::nearbyint(1.0 / ratio))));
  bool have = false;
  double best_err = 0;
  int64_t best_area = 0;
  int best_h = 0, best_w = 0;
  for (const auto &cand : {std::array<int, 2>{lo_a, lo_b}, {lo_a, hi_b}, {hi_a, lo_b}, {hi_a, hi_b}, {1, one_w}, {one_h, 1}}) {
    const int ch = cand[0], cw = cand[1];
    const int64_t area = static_cast<int64_t>(ch) * cw;
    if (area > cap) continue;
    const double e = std::fabs(static_cast<double>(cw) / ch - ratio);
    const bool better = !have || e < best_err - 1e-12 ||
                        (std::fabs(e - best_err) <= 1e-12 &&
                         (area > best_area || (area == best_area && ch < best_h)));
    if (better) {
      have = true;
      best_err = e;
      best_area = area;
      best_h = ch;
      best_w = cw;
    }
  }
  if (!have) {
    err = "muse_smart_resize: no grid fits the cap";
    return false;
  }
  out.height = best_h * factor;
  out.width = best_w * factor;
  return true;
}

std::vector<uint16_t> muse_pack_patches(std::span<const util::Image> frames, int patch, int temporal) {
  if (patch <= 0 || temporal <= 0 || (frames.size() != 1 && frames.size() != static_cast<size_t>(temporal)))
    throw std::invalid_argument("muse vision: incomplete temporal group");
  const int w = frames.front().w, h = frames.front().h;
  if (w <= 0 || h <= 0 || w % patch || h % patch)
    throw std::invalid_argument("muse vision: incomplete patch grid");
  for (const auto &frame : frames)
    if (frame.w != w || frame.h != h || frame.rgb.size() != static_cast<size_t>(w) * h * 3)
      throw std::invalid_argument("muse vision: inconsistent RGB frames");

  std::vector<uint16_t> out(frames.front().rgb.size() * temporal);
  size_t at = 0;
  for (int y = 0; y < h; y += patch)
    for (int x = 0; x < w; x += patch)
      for (int t = 0; t < temporal; ++t) {
        const auto &rgb = frames[frames.size() == 1 ? 0 : t].rgb;
        for (int c = 0; c < 3; ++c)
          for (int dy = 0; dy < patch; ++dy)
            for (int dx = 0; dx < patch; ++dx) {
              const size_t i = (static_cast<size_t>(y + dy) * w + x + dx) * 3 + c;
              out[at++] = kernels::bf16_bits((static_cast<float>(rgb[i]) - 127.5f) / 127.5f);
            }
      }
  return out;
}

std::vector<std::array<MuseTap, 2>> muse_grid_axis(int size, int side) {
  std::vector<std::array<MuseTap, 2>> taps;
  if (size <= 0 || side <= 0) return taps;
  taps.reserve(static_cast<size_t>(size));
  for (int i = 0; i < size; ++i) {
    const double s = (static_cast<double>(i) + 0.5) * static_cast<double>(side) / static_cast<double>(size) - 0.5;
    const auto lo = static_cast<int64_t>(std::floor(s));
    const auto hi = static_cast<int64_t>(std::ceil(s));
    const double frac = s - static_cast<double>(lo);
    std::array<MuseTap, 2> t{};
    for (int k = 0; k < 2; ++k) {
      const int64_t raw = k == 0 ? lo : hi;
      const bool inside = raw >= 0 && raw < side;
      t[static_cast<size_t>(k)].index = static_cast<int>(std::clamp<int64_t>(raw, 0, side - 1));
      // The weight is zero for a tap whose unclamped index is outside the table; addressing still clamps.
      t[static_cast<size_t>(k)].weight = inside ? static_cast<float>(k == 0 ? 1.0 - frac : frac) : 0.0f;
    }
    taps.push_back(t);
  }
  return taps;
}

void muse_grid_embed(int gh, int gw, std::span<const float> table, int side, int dim, std::span<float> out) {
  if (gh <= 0 || gw <= 0 || side <= 0 || dim <= 0 || table.size() < static_cast<size_t>(side) * side * dim ||
      out.size() < static_cast<size_t>(gh) * gw * dim)
    return;
  const auto rows = muse_grid_axis(gh, side), cols = muse_grid_axis(gw, side);
  for (int r = 0; r < gh; ++r) {
    for (int c = 0; c < gw; ++c) {
      const MuseTap &rt0 = rows[static_cast<size_t>(r)][0], &rt1 = rows[static_cast<size_t>(r)][1];
      const MuseTap &ct0 = cols[static_cast<size_t>(c)][0], &ct1 = cols[static_cast<size_t>(c)][1];
      const float tl = rt0.weight * ct0.weight, tr = rt0.weight * ct1.weight;
      const float bl = rt1.weight * ct0.weight, br = rt1.weight * ct1.weight;
      const size_t o = (static_cast<size_t>(r) * gw + c) * static_cast<size_t>(dim);
      const size_t a = static_cast<size_t>(rt0.index) * side + ct0.index;
      const size_t b = static_cast<size_t>(rt0.index) * side + ct1.index;
      const size_t d0 = static_cast<size_t>(rt1.index) * side + ct0.index;
      const size_t e = static_cast<size_t>(rt1.index) * side + ct1.index;
      for (int j = 0; j < dim; ++j) {
        float acc = 0.0f;
        acc += tl * table[a * static_cast<size_t>(dim) + j];
        acc += tr * table[b * static_cast<size_t>(dim) + j];
        acc += bl * table[d0 * static_cast<size_t>(dim) + j];
        acc += br * table[e * static_cast<size_t>(dim) + j];
        out[o + static_cast<size_t>(j)] = acc;
      }
    }
  }
}

MusePermute muse_window_permute(int frames, int gh, int gw, int window, bool full_layers) {
  MusePermute p;
  if (frames <= 0 || gh <= 0 || gw <= 0 || window <= 0) return p;
  const size_t per_frame = static_cast<size_t>(gh) * gw;
  p.idx.reserve(per_frame * static_cast<size_t>(frames));
  p.pos.reserve(per_frame * static_cast<size_t>(frames));
  p.cuw.push_back(0);
  for (int f = 0; f < frames; ++f) {
    const size_t base = static_cast<size_t>(f) * per_frame;
    if (full_layers) {
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c) {
          p.idx.push_back(static_cast<int>(base + r * gw + c));
          p.pos.push_back({c + 1, r + 1});
        }
      p.cuw.push_back(static_cast<int>(p.idx.size()));
      continue;
    }
    const int nwr = (gh + window - 1) / window, nwc = (gw + window - 1) / window;
    for (int wr = 0; wr < nwr; ++wr) {
      for (int wc = 0; wc < nwc; ++wc) {
        const int r1 = std::min((wr + 1) * window, gh), c1 = std::min((wc + 1) * window, gw);
        for (int r = wr * window; r < r1; ++r)
          for (int c = wc * window; c < c1; ++c) {
            p.idx.push_back(static_cast<int>(base + r * gw + c));
            p.pos.push_back({c + 1, r + 1});
          }
        p.cuw.push_back(static_cast<int>(p.idx.size()));
      }
    }
  }
  p.inv.assign(p.idx.size(), -1);
  for (size_t slot = 0; slot < p.idx.size(); ++slot) p.inv[static_cast<size_t>(p.idx[slot])] = static_cast<int>(slot);
  return p;
}

MuseRope muse_rope(std::span<const std::array<int, 2>> pos, double theta, int dim) {
  MuseRope r;
  if (dim <= 0 || pos.empty()) return r;
  r.cos.assign(pos.size() * static_cast<size_t>(dim), 0.0f);
  r.sin.assign(pos.size() * static_cast<size_t>(dim), 0.0f);
  const int freq_n = dim / 4;  // width and height each consume dim / 4 frequencies, duplicated once
  for (size_t p = 0; p < pos.size(); ++p) {
    const int col = pos[p][0], row = pos[p][1];
    const size_t o = p * static_cast<size_t>(dim);
    for (int j = 0; j < freq_n; ++j) {
      const double inv = std::pow(theta, -static_cast<double>(j) / static_cast<double>(freq_n));
      // f32 results; the libm transcendental is evaluated in f64 and rounded once to f32 so the
      // tables are bit-identical to the Python reference on the same platform.
      const float cw = static_cast<float>(std::cos(static_cast<double>(col) * inv));
      const float sw = static_cast<float>(std::sin(static_cast<double>(col) * inv));
      const float ch = static_cast<float>(std::cos(static_cast<double>(row) * inv));
      const float sh = static_cast<float>(std::sin(static_cast<double>(row) * inv));
      for (int i : {j, j + 2 * freq_n}) {
        r.cos[o + static_cast<size_t>(i)] = cw;
        r.sin[o + static_cast<size_t>(i)] = sw;
      }
      for (int i : {j + freq_n, j + 3 * freq_n}) {
        r.cos[o + static_cast<size_t>(i)] = ch;
        r.sin[o + static_cast<size_t>(i)] = sh;
      }
    }
  }
  return r;
}

std::vector<int> muse_merge_indices(int gh, int gw) {
  std::vector<int> idx;
  if (gh < 2 || gw < 2 || (gh % 2) || (gw % 2)) return idx;
  idx.reserve(static_cast<size_t>(gh) * gw);
  // arange(gh*gw).view(gh/2,2,gw/2,2).permute(0,2,1,3).reshape(-1)
  for (int r = 0; r < gh / 2; ++r)
    for (int c = 0; c < gw / 2; ++c)
      for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx)
          idx.push_back((r * 2 + dy) * gw + c * 2 + dx);
  return idx;
}

void muse_merge(std::span<const float> patches, int hidden, const std::vector<int> &idx,
                std::span<float> out) {
  const int max_src = idx.empty() ? 0 : *std::max_element(idx.begin(), idx.end());
  if (hidden <= 0 || idx.empty() || max_src < 0 || idx.size() % 4 ||
      patches.size() < static_cast<size_t>(max_src) * static_cast<size_t>(hidden) + static_cast<size_t>(hidden) ||
      out.size() < idx.size() * static_cast<size_t>(hidden))
    return;
  const size_t h = static_cast<size_t>(hidden);
  for (size_t n = 0; n < idx.size() / 4; ++n)
    for (size_t j = 0; j < 4; ++j) {
      const size_t src = static_cast<size_t>(idx[n * 4 + j]) * h;
      const size_t dst = n * 4 * h + j;
      for (size_t d = 0; d < h; ++d) out[dst + 4 * d] = patches[src + d];
    }
}

}  // namespace xenithium::arch::muse_glimmer
