// Xenithium · NemoChonk Pixtral image preprocessing on the host.
#include "xenithium/arch/nemochonk/vision.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <span>
#include <string>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/vision.hpp"

#pragma clang fp contract(off)

namespace xenithium::arch::nemochonk {

namespace {

using kernels::bf16_bits;

void bad(const std::string &m) { throw std::runtime_error("params.json vision_encoder: " + m); }

bool get_bool(const json::Value &v, const char *key, bool fallback) {
  const json::Value *b = v.get(key);
  if (!b) return fallback;
  if (!b->is_bool()) bad(std::string(key) + " is not a bool");
  return b->b;
}

// cv2.INTER_AREA's DecimateAlpha tabs (modules/imgproc/src/resize.cpp, computeResizeAreaTab / UpTab).
struct Tap {
  int si = 0;
  float alpha = 0;
};

struct AxisTaps {
  std::vector<int> off;  // [out + 1] into taps
  std::vector<Tap> taps;
};

AxisTaps area_down(int ssize, int dsize, double scale) {
  AxisTaps t;
  t.off.resize(static_cast<size_t>(dsize) + 1);
  for (int dx = 0; dx < dsize; ++dx) {
    const double fsx1 = dx * scale, fsx2 = fsx1 + scale;
    const double cell = std::min(scale, ssize - fsx1);
    int sx1 = static_cast<int>(std::ceil(fsx1)), sx2 = static_cast<int>(std::floor(fsx2));
    sx2 = std::min(sx2, ssize - 1);
    sx1 = std::min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) t.taps.push_back({sx1 - 1, static_cast<float>((sx1 - fsx1) / cell)});
    for (int sx = sx1; sx < sx2; ++sx) t.taps.push_back({sx, static_cast<float>(1.0 / cell)});
    if (fsx2 - sx2 > 1e-3)
      t.taps.push_back({sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell)});
    t.off[static_cast<size_t>(dx) + 1] = static_cast<int>(t.taps.size());
  }
  return t;
}

AxisTaps area_up(int ssize, int dsize, double scale, double inv_scale) {
  AxisTaps t;
  t.off.resize(static_cast<size_t>(dsize) + 1);
  for (int dx = 0; dx < dsize; ++dx) {
    int sx = static_cast<int>(std::floor(dx * scale));
    float fx = static_cast<float>((dx + 1) - (sx + 1) * inv_scale);
    fx = fx <= 0 ? 0.f : fx - std::floor(fx);
    if (sx >= ssize - 1) fx = 0.f, sx = ssize - 1;
    t.taps.push_back({sx, 1.f - fx});
    if (fx > 0.f) t.taps.push_back({sx + 1, fx});
    t.off[static_cast<size_t>(dx) + 1] = static_cast<int>(t.taps.size());
  }
  return t;
}

// Horizontal pass over source rows [y0, y1); `src` is float RGB HWC, output is float RGB HWC.
void resize_rows_x(const ResizedImage &src, const AxisTaps &xt, int ow, ResizedImage &tmp, int64_t y0, int64_t y1) {
  const int iw = src.w, cn = 3;
  for (int64_t y = y0; y < y1; ++y) {
    const float *s = src.rgb.data() + static_cast<size_t>(y) * iw * cn;
    float *d = tmp.rgb.data() + static_cast<size_t>(y) * ow * cn;
    for (int x = 0; x < ow; ++x) {
      const int b = xt.off[static_cast<size_t>(x)], e = xt.off[static_cast<size_t>(x) + 1];
      for (int c = 0; c < cn; ++c) {
        float sum = 0.f;
        for (int k = b; k < e; ++k) {
          const Tap &t = xt.taps[static_cast<size_t>(k)];
          sum += s[static_cast<size_t>(t.si) * cn + c] * t.alpha;
        }
        d[x * cn + c] = sum;
      }
    }
  }
}

// Vertical pass, output rows [y0, y1): each sums its taps' rows of src.
void resize_rows_y(const ResizedImage &src, const AxisTaps &yt, ResizedImage &out, int64_t y0, int64_t y1) {
  const int w = src.w, cn = 3;
  const size_t row = static_cast<size_t>(w) * cn;
  for (int64_t y = y0; y < y1; ++y) {
    const int b = yt.off[static_cast<size_t>(y)], e = yt.off[static_cast<size_t>(y) + 1];
    float *d = out.rgb.data() + static_cast<size_t>(y) * row;
    for (size_t i = 0; i < row; ++i) d[i] = 0.f;
    for (int k = b; k < e; ++k) {
      const Tap &t = yt.taps[static_cast<size_t>(k)];
      const float *s = src.rgb.data() + static_cast<size_t>(t.si) * row;
      for (size_t i = 0; i < row; ++i) d[i] += s[i] * t.alpha;
    }
  }
}

void resize_area_fast(const ResizedImage &in, int ow, int oh, ResizedImage &out, int ax, int ay) {
  const int iw = in.w, cn = 3;
  const float scale = 1.f / static_cast<float>(ax * ay);
  out.w = ow, out.h = oh;
  out.rgb.resize(static_cast<size_t>(ow) * oh * cn);
  for (int dy = 0; dy < oh; ++dy) {
    for (int dx = 0; dx < ow; ++dx) {
      for (int c = 0; c < cn; ++c) {
        float sum = 0.f;
        for (int sy = 0; sy < ay; ++sy)
          for (int sx = 0; sx < ax; ++sx)
            sum += in.rgb[(static_cast<size_t>(dy * ay + sy) * iw + dx * ax + sx) * cn + c];
        out.rgb[(static_cast<size_t>(dy) * ow + dx) * cn + c] = sum * scale;
      }
    }
  }
}

}  // namespace

VisionConfig VisionConfig::parse(const model::ModelConfig &cfg) {
  VisionConfig c;
  const json::Value &root = cfg.root();
  const json::Value *v = root.get_object("vision_encoder");
  if (!v) return c;
  c.present = true;
  c.depth = static_cast<int>(model::ModelConfig::need_int(*v, "num_hidden_layers"));
  c.hidden = static_cast<int>(model::ModelConfig::need_int(*v, "hidden_size"));
  c.heads = static_cast<int>(model::ModelConfig::need_int(*v, "num_attention_heads"));
  c.inter = static_cast<int>(model::ModelConfig::need_int(*v, "intermediate_size"));
  c.out_hidden = static_cast<int>(model::ModelConfig::need_int(root, "dim"));
  c.patch = static_cast<int>(model::ModelConfig::int_or(*v, "patch_size", 14));
  c.merge = static_cast<int>(model::ModelConfig::int_or(*v, "spatial_merge_size", 2));
  c.in_ch = static_cast<int>(model::ModelConfig::int_or(*v, "num_channels", 3));
  c.max_image_size = static_cast<int>(model::ModelConfig::int_or(*v, "max_image_size",
                                                                model::ModelConfig::int_or(*v, "image_size", 1540)));
  c.image_token = static_cast<int>(model::ModelConfig::need_int(*v, "image_token_id"));
  c.image_break = static_cast<int>(model::ModelConfig::need_int(*v, "image_break_token_id"));
  c.image_end = static_cast<int>(model::ModelConfig::need_int(*v, "image_end_token_id"));
  c.rope_theta = model::ModelConfig::num_or(*v, "rope_theta", 10000.0);
  if (model::ModelConfig::str_or(*v, "mm_projector_id", "patch_merge") != "patch_merge")
    bad("only the patch_merge projector is served");
  if (get_bool(*v, "adapter_bias", false)) bad("adapter bias is not present in this checkpoint");
  if (!get_bool(*v, "add_pre_mm_projector_layer_norm", true)) bad("the pre-projector norm is required");
  c.projector_gelu_tanh = get_bool(*v, "projector_gelu_tanh_approximate", true);
  if (c.depth <= 0 || c.hidden <= 0 || c.heads <= 0 || c.hidden % c.heads || c.head_dim() % 4)
    bad("hidden_size / num_attention_heads must give a head_dim divisible by 4");
  if (c.inter <= 0 || c.out_hidden <= 0 || c.patch <= 0 || c.merge <= 0 || c.in_ch != 3 || c.max_image_size <= 0 ||
      c.rope_theta <= 0)
    bad("unsupported tower dimensions");
  if (c.image_token < 0 || c.image_break < 0 || c.image_end < 0) bad("image marker token ids missing");
  return c;
}

bool image_size(const VisionConfig &vc, int height, int width, int64_t max_pixels, int &oh, int &ow, int &th, int &tw,
                std::string &err) {
  if (height <= 0 || width <= 0) return err = "empty image", false;
  double h = height, w = width;
  const double ratio = std::max(h / vc.max_image_size, w / vc.max_image_size);
  if (ratio > 1.0) {
    // Python round(): half to even.
    h = std::max(std::nearbyint(h / ratio), 1.0);
    w = std::max(std::nearbyint(w / ratio), 1.0);
  }
  const int factor = vc.patch * vc.merge;
  int64_t gh = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(h / factor)));
  int64_t gw = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(w / factor)));
  const int64_t natural_cap = static_cast<int64_t>(vc.max_image_size) * vc.max_image_size;
  const int64_t cap = max_pixels > 0 ? std::min(natural_cap, max_pixels) : natural_cap;
  if (gh * gw * factor * factor > cap) {
    const double beta = std::sqrt(static_cast<double>(gh * gw * factor * factor) / static_cast<double>(cap));
    gh = std::max<int64_t>(1, static_cast<int64_t>(std::floor(gh / beta)));
    gw = std::max<int64_t>(1, static_cast<int64_t>(std::floor(gw / beta)));
    while (gh * gw * factor * factor > cap) {
      if (gh >= gw && gh > 1) --gh;
      else if (gw > 1) --gw;
      else break;
    }
  }
  th = static_cast<int>(gh), tw = static_cast<int>(gw);
  oh = th * factor, ow = tw * factor;
  return true;
}

int vision_tokens(const VisionConfig &vc, int height, int width, int64_t max_pixels, std::string &err) {
  int h, w, th, tw;
  if (!image_size(vc, height, width, max_pixels, h, w, th, tw, err)) return -1;
  return th * tw;
}

std::vector<int32_t> image_tokens(int64_t base, int grid_h, int grid_w, int image_break, int image_end) {
  std::vector<int32_t> out;
  if (grid_h <= 0 || grid_w <= 0) return out;
  out.reserve(static_cast<size_t>(grid_h) * grid_w + grid_h);
  for (int r = 0; r < grid_h; ++r) {
    for (int c = 0; c < grid_w; ++c) out.push_back(static_cast<int32_t>(base + r * grid_w + c));
    out.push_back(r + 1 == grid_h ? image_end : image_break);
  }
  return out;
}

bool resize_image(const VisionConfig &vc, const util::Image &img, int64_t max_pixels, ResizedImage &out, std::string &err,
                  util::Workers &workers) {
  int oh, ow, th, tw;
  if (!image_size(vc, img.h, img.w, max_pixels, oh, ow, th, tw, err)) return false;
  const int iw = img.w, ih = img.h, cn = 3;
  ResizedImage src;
  src.w = iw, src.h = ih;
  src.rgb.resize(static_cast<size_t>(iw) * ih * cn);
  for (size_t i = 0; i < src.rgb.size(); ++i) src.rgb[i] = static_cast<float>(img.rgb[i]);

  const double inv_scale_x = static_cast<double>(ow) / iw, inv_scale_y = static_cast<double>(oh) / ih;
  const double scale_x = 1.0 / inv_scale_x, scale_y = 1.0 / inv_scale_y;
  const int iscale_x = static_cast<int>(scale_x), iscale_y = static_cast<int>(scale_y);
  if (std::abs(scale_x - iscale_x) < DBL_EPSILON && std::abs(scale_y - iscale_y) < DBL_EPSILON) {
    resize_area_fast(src, ow, oh, out, iscale_x, iscale_y);
    return true;
  }
  // OpenCV 5's INTER_AREA: area weights when both axes shrink; if either grows, its generic area-mode two-tap
  // fallback on both axes (the same weights as the enlargement path on a growing axis).
  const bool both_shrink = scale_x >= 1.0 && scale_y >= 1.0;
  auto axis = [&](int ssize, int dsize, double scale, double inv_scale) {
    return both_shrink ? area_down(ssize, dsize, scale) : area_up(ssize, dsize, scale, inv_scale);
  };
  const AxisTaps xt = axis(iw, ow, scale_x, inv_scale_x), yt = axis(ih, oh, scale_y, inv_scale_y);
  ResizedImage tmp;
  tmp.w = ow, tmp.h = ih;
  tmp.rgb.resize(static_cast<size_t>(ow) * ih * cn);
  workers.for_ranges(ih, util::kImageRowsPerRangeMin, [&](int64_t y0, int64_t y1) { resize_rows_x(src, xt, ow, tmp, y0, y1); });
  out.w = ow, out.h = oh;
  out.rgb.resize(static_cast<size_t>(ow) * oh * cn);
  workers.for_ranges(oh, util::kImageRowsPerRangeMin, [&](int64_t y0, int64_t y1) { resize_rows_y(tmp, yt, out, y0, y1); });
  return true;
}

void patchify_image(const VisionConfig &vc, const ResizedImage &resized, VisionInput &out, util::Workers &workers) {
  const int H = resized.h, W = resized.w, P = vc.patch, C = vc.in_ch;
  const int gh = H / P, gw = W / P, n = gh * gw, pd = vc.patch_dim();
  const int hd = vc.head_dim(), nf = hd / 4, half = hd / 2;
  out.gh = gh, out.gw = gw, out.height = H, out.width = W;
  out.patches.assign(static_cast<size_t>(n) * pd, 0);
  out.rope_cos.assign(static_cast<size_t>(n) * half, 0.f);
  out.rope_sin.assign(static_cast<size_t>(n) * half, 0.f);

  static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  static constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  std::vector<float> inv_freq(static_cast<size_t>(hd / 2));
  for (int i = 0; i < hd / 2; ++i)
    inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(vc.rope_theta), static_cast<float>(2 * i) / hd);

  workers.for_ranges(gh, std::max<int64_t>(1, util::kImageRowsPerRangeMin / P), [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      for (int col = 0; col < gw; ++col) {
        const size_t p = static_cast<size_t>(r) * gw + col;
        uint16_t *dst = out.patches.data() + p * pd;
        for (int c = 0; c < C; ++c)
          for (int y = 0; y < P; ++y)
            for (int x = 0; x < P; ++x) {
              const float px = resized.rgb[(static_cast<size_t>(r * P + y) * W + col * P + x) * 3 + c];
              float v = px / 255.0f;
              v -= kMean[c];
              v /= kStd[c];
              dst[(c * P + y) * P + x] = bf16_bits(v);
            }
        float *rc = out.rope_cos.data() + p * half, *rs = out.rope_sin.data() + p * half;
        for (int f = 0; f < nf; ++f) {
          const float ar = static_cast<float>(r) * inv_freq[static_cast<size_t>(2 * f)];
          const float ac = static_cast<float>(col) * inv_freq[static_cast<size_t>(2 * f + 1)];
          rc[f] = std::cos(ar), rs[f] = std::sin(ar);
          rc[nf + f] = std::cos(ac), rs[nf + f] = std::sin(ac);
        }
      }
    }
  });
}

bool preprocess(const VisionConfig &vc, const util::Image &img, int64_t max_pixels, VisionInput &out, std::string &err,
                util::Workers &workers) {
  ResizedImage rs;
  if (!resize_image(vc, img, max_pixels, rs, err, workers)) return false;
  patchify_image(vc, rs, out, workers);
  return true;
}

uint64_t VisionInput::content_key() const {
  return model::content_hash(std::span<const uint16_t>(patches.data(), patches.size()), gh, gw, /*video=*/false);
}

}  // namespace xenithium::arch::nemochonk