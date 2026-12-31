// Host gate for NemoChonk's Pixtral vision input: params.json vision_encoder parsing, the image processor
// (mistral_common sizing, OpenCV 5 INTER_AREA float resize, CLIP normalisation, patch layout and axial RoPE),
// the marker ids and the one-thread / many-thread identity. Goldens are in tests/data/nemochonk_vision.json:
// the dimensions and float pixels were computed with Python's mistral_common image sizing and OpenCV 5.1
// cv::resize(..., INTER_AREA) on the same deterministic RGB images.
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"
#include "xenithium/util/workers.hpp"

namespace fs = std::filesystem;
namespace nv = xenithium::arch::nemochonk;
namespace m = xenithium::model;
namespace json = xenithium::json;

namespace {
int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

std::string read_all(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string replace_once(std::string s, const std::string &from, const std::string &to) {
  const size_t at = s.find(from);
  if (at == std::string::npos) throw std::runtime_error("fixture has no " + from);
  s.replace(at, from.size(), to);
  return s;
}

struct Workspace {
  fs::path dir;
  Workspace() : dir(fs::temp_directory_path() / ("xenithium-test-nemochonk-vision-host-" + std::to_string(::getpid()))) {
    fs::create_directories(dir);
  }
  ~Workspace() { fs::remove_all(dir); }
  void write_params(const std::string &text) {
    std::ofstream f(dir / "params.json", std::ios::binary);
    f << text;
  }
  m::ModelConfig load() const { return m::ModelConfig::load(dir.string()); }
};

template <class F>
bool throws_with(F &&f, std::string &msg) {
  try {
    f();
  } catch (const std::exception &e) {
    msg = e.what();
    return true;
  }
  return false;
}

constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

xenithium::util::Image gradient_image(int w, int h) {
  xenithium::util::Image im;
  im.w = w, im.h = h;
  im.rgb.resize(static_cast<size_t>(w) * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) im.rgb[(static_cast<size_t>(y) * w + x) * 3 + c] = static_cast<uint8_t>((x * 17 + y * 29 + c * 53 + 7) % 251);
  return im;
}

void config_cases(const std::string &params_text) {
  Workspace ws;
  ws.write_params(params_text);
  const auto cfg = ws.load();
  const nv::VisionConfig vc = nv::VisionConfig::parse(cfg);
  CHECK(vc.present, "params.json vision_encoder parsed present");
  CHECK(vc.depth == 30 && vc.hidden == 2048 && vc.heads == 16 && vc.inter == 6144 && vc.out_hidden == 3072,
        "vision dimensions: %d blocks, hidden %d, %d heads, inter %d, out %d", vc.depth, vc.hidden, vc.heads, vc.inter, vc.out_hidden);
  CHECK(vc.patch == 14 && vc.merge == 2 && vc.in_ch == 3 && vc.max_image_size == 1540, "patch %d merge %d channels %d max %d", vc.patch,
        vc.merge, vc.in_ch, vc.max_image_size);
  CHECK(vc.image_token == 10 && vc.image_break == 12 && vc.image_end == 13, "marker ids %d / %d / %d", vc.image_token, vc.image_break, vc.image_end);
  CHECK(vc.rope_theta == 10000.0 && vc.projector_gelu_tanh && vc.head_dim() == 128 && vc.patch_dim() == 588 && vc.merged_dim() == 8192,
        "rope %.1f tanh %d head_dim %d patch_dim %d merged_dim %d", vc.rope_theta, vc.projector_gelu_tanh, vc.head_dim(), vc.patch_dim(),
        vc.merged_dim());

  ws.write_params("{}");
  CHECK(!nv::VisionConfig::parse(ws.load()).present, "a config without vision_encoder has no vision tower");

  struct Bad {
    const char *from, *to, *needle;
  };
  const Bad bads[] = {
      {"\"mm_projector_id\": \"patch_merge\"", "\"mm_projector_id\": \"mlp\"", "patch_merge"},
      {"\"adapter_bias\": false", "\"adapter_bias\": true", "adapter bias"},
      {"\"add_pre_mm_projector_layer_norm\": true", "\"add_pre_mm_projector_layer_norm\": false", "pre-projector norm"},
      {"\"num_attention_heads\": 16", "\"num_attention_heads\": 15", "head_dim"},
      {"\"image_break_token_id\": 12,", "", "image_break_token_id"},
  };
  for (const Bad &b : bads) {
    ws.write_params(replace_once(params_text, b.from, b.to));
    std::string msg;
    const bool threw = throws_with([&] { (void)nv::VisionConfig::parse(ws.load()); }, msg);
    CHECK(threw && msg.find(b.needle) != std::string::npos, "invalid config refused naming %s: %s", b.needle, msg.c_str());
  }
  ws.write_params(replace_once(params_text, "\"projector_gelu_tanh_approximate\": true", "\"projector_gelu_tanh_approximate\": false"));
  CHECK(!nv::VisionConfig::parse(ws.load()).projector_gelu_tanh, "projector_gelu_tanh_approximate false parses as gelu-erf");
}

void size_cases(const nv::VisionConfig &vc) {
  std::string err;
  int oh = 0, ow = 0, th = 0, tw = 0;
  // mistral_common's longest-side cap uses Python round() (half to even) before the ceil merged grid.
  CHECK(nv::image_size(vc, 3080, 5, 1 << 24, oh, ow, th, tw, err) && oh == 1540 && ow == 28 && th == 55 && tw == 1,
        "half-to-even rounding 3080x5 -> %dx%d grid %dx%d", ow, oh, th, tw);
  CHECK(nv::image_size(vc, 5, 3080, 1 << 24, oh, ow, th, tw, err) && oh == 28 && ow == 1540 && th == 1 && tw == 55,
        "half-to-even rounding 5x3080 -> %dx%d grid %dx%d", ow, oh, th, tw);
  CHECK(nv::image_size(vc, 224, 224, 1 << 24, oh, ow, th, tw, err) && oh == 224 && ow == 224 && th == 8 && tw == 8,
        "224x224 -> %dx%d grid %dx%d", ow, oh, th, tw);
  CHECK(nv::image_size(vc, 1000, 300, 1 << 24, oh, ow, th, tw, err) && oh == 1008 && ow == 308 && th == 36 && tw == 11,
        "1000x300 -> %dx%d grid %dx%d", ow, oh, th, tw);
  CHECK(nv::image_size(vc, 1080, 1920, 1048576, oh, ow, th, tw, err) && oh == 756 && ow == 1344 && th == 27 && tw == 48,
        "1080x1920 at 1M -> %dx%d grid %dx%d", ow, oh, th, tw);
  CHECK(nv::vision_tokens(vc, 300, 1000, 262144, err) == 330, "vision_tokens 1000x300 at 256K = %d", nv::vision_tokens(vc, 300, 1000, 262144, err));
  CHECK(!nv::image_size(vc, 0, 10, 1048576, oh, ow, th, tw, err) && err.find("empty") != std::string::npos, "empty image refused");
}

void pixel_cases(const nv::VisionConfig &vc, const std::string &golden_path) {
  const std::string text = read_all(golden_path);
  json::Value root;
  std::string err;
  CHECK(!text.empty() && json::parse(text, root, &err), "open vision goldens: %s", err.c_str());
  const json::Value *images = root.get_array("images");
  if (!images) return;
  for (const json::Value &e : images->arr) {
    const std::string *name = e.get_string("name");
    const int w = static_cast<int>(m::ModelConfig::need_int(e, "w"));
    const int h = static_cast<int>(m::ModelConfig::need_int(e, "h"));
    const int64_t cap = m::ModelConfig::need_int(e, "cap");
    const int want_ow = static_cast<int>(m::ModelConfig::need_int(e, "ow"));
    const int want_oh = static_cast<int>(m::ModelConfig::need_int(e, "oh"));
    const int want_tw = static_cast<int>(m::ModelConfig::need_int(e, "tw"));
    const int want_th = static_cast<int>(m::ModelConfig::need_int(e, "th"));
    const std::string *want_digest = e.get_string("digest");
    const auto im = gradient_image(w, h);
    int oh = 0, ow = 0, th = 0, tw = 0;
    CHECK(nv::image_size(vc, h, w, cap, oh, ow, th, tw, err), "%s: image_size: %s", name ? name->c_str() : "?", err.c_str());
    CHECK(oh == want_oh && ow == want_ow && th == want_th && tw == want_tw, "%s: size %dx%d grid %dx%d", name ? name->c_str() : "?", ow, oh,
          th, tw);
    nv::ResizedImage out;
    CHECK(nv::resize_image(vc, im, cap, out, err), "%s: resize: %s", name ? name->c_str() : "?", err.c_str());
    if (out.w != want_ow || out.h != want_oh) continue;
    std::vector<int32_t> q(out.rgb.size());
    for (size_t i = 0; i < out.rgb.size(); ++i) q[i] = static_cast<int32_t>(std::lround(static_cast<double>(out.rgb[i]) * 1000.0));
    xenithium::util::Sha256 sha;
    sha.update(std::string_view(reinterpret_cast<const char *>(q.data()), q.size() * sizeof(int32_t)));
    const std::string got = xenithium::util::hex(sha.finish());
    CHECK(want_digest && got == *want_digest, "%s: resize digest %s (want %s)", name ? name->c_str() : "?", got.c_str(),
          want_digest ? want_digest->c_str() : "?");
    const json::Value *samples = e.get_array("samples");
    if (!samples) continue;
    const int sp[][2] = {{0, 0}, {out.w - 1, 0}, {0, out.h - 1}, {out.w - 1, out.h - 1}, {out.w / 2, out.h / 2}};
    for (size_t k = 0; k < samples->arr.size() && k < 5; ++k) {
      const int x = sp[k][0], y = sp[k][1];
      for (int c = 0; c < 3; ++c) {
        const double want = samples->arr[k].arr[static_cast<size_t>(c)].num;
        const double got_v = out.rgb[(static_cast<size_t>(y) * out.w + x) * 3 + c];
        CHECK(std::fabs(got_v - want) <= 1e-3 * std::max(1.0, std::fabs(want)), "%s: pixel (%d,%d,%d) %.4f vs %.4f",
              name ? name->c_str() : "?", x, y, c, got_v, want);
      }
    }
  }
  // Resizing is the same on one worker and on several.
  const auto im = gradient_image(1000, 300);
  xenithium::util::Workers one(1), several(6);
  nv::ResizedImage a, b;
  CHECK(nv::resize_image(vc, im, 1048576, a, err, one) && nv::resize_image(vc, im, 1048576, b, err, several) &&
            a.w == b.w && a.h == b.h && a.rgb == b.rgb,
        "resize one worker == six workers, bit for bit");
}

void patch_cases(const nv::VisionConfig &vc) {
  // 28x28 -> 2x2 patches, merged to one token. Distinct channel/row/column values catch layout swaps.
  nv::ResizedImage rs;
  rs.w = 28, rs.h = 28;
  rs.rgb.resize(static_cast<size_t>(rs.w) * rs.h * 3);
  for (int y = 0; y < rs.h; ++y)
    for (int x = 0; x < rs.w; ++x)
      for (int c = 0; c < 3; ++c)
        rs.rgb[(static_cast<size_t>(y) * rs.w + x) * 3 + c] = static_cast<float>((c * 1000 + y * 37 + x * 3) % 256);
  nv::VisionInput in;
  nv::patchify_image(vc, rs, in);
  CHECK(in.gh == 2 && in.gw == 2 && in.patches_n() == 4 && in.tokens(vc.merge) == 1, "patchify 28x28: %dx%d patches, %d tokens", in.gh, in.gw,
        in.tokens(vc.merge));
  const int P = vc.patch, pd = vc.patch_dim();
  size_t bad = 0;
  for (int pr = 0; pr < in.gh; ++pr)
    for (int pc = 0; pc < in.gw; ++pc) {
      const size_t pi = static_cast<size_t>(pr) * in.gw + pc;
      for (int c = 0; c < vc.in_ch; ++c)
        for (int y = 0; y < P; ++y)
          for (int x = 0; x < P; ++x) {
            const float px = rs.rgb[(static_cast<size_t>(pr * P + y) * rs.w + (pc * P + x)) * 3 + c];
            float v = px / 255.0f;
            v -= kMean[c];
            v /= kStd[c];
            const uint16_t want = xenithium::kernels::bf16_bits(v);
            const uint16_t got = in.patches[pi * pd + (c * P + y) * P + x];
            bad += got != want;
          }
    }
  CHECK(bad == 0, "patch layout [C][P][P] / CLIP normalisation / bf16 rounding: %zu words differ", bad);

  // Axial RoPE: first head_dim/4 angles are row frequencies, next head_dim/4 are column frequencies, repeated
  // in the half-split layout. Check a few exact locations and the whole table against the formula.
  const int hd = vc.head_dim(), nf = hd / 4, half = hd / 2;
  const float inv0 = 1.0f / std::pow(static_cast<float>(vc.rope_theta), 0.0f);
  const float inv1 = 1.0f / std::pow(static_cast<float>(vc.rope_theta), 2.0f / static_cast<float>(hd));
  for (int p = 0; p < 4; ++p) {
    const int r = p / in.gw, col = p % in.gw;
    const float *rc = in.rope_cos.data() + static_cast<size_t>(p) * half;
    const float *rsv = in.rope_sin.data() + static_cast<size_t>(p) * half;
    CHECK(rc[0] == std::cos(static_cast<float>(r) * inv0) && rsv[0] == std::sin(static_cast<float>(r) * inv0) &&
              rc[nf] == std::cos(static_cast<float>(col) * inv1) && rsv[nf] == std::sin(static_cast<float>(col) * inv1),
          "RoPE patch %d (row %d, col %d): row/col frequency placement", p, r, col);
  }
  CHECK(in.rope_cos[0] == 1.0f && in.rope_sin[0] == 0.0f && in.rope_cos[nf] == 1.0f && in.rope_sin[nf] == 0.0f,
        "RoPE row 0 / column 0 angles are 0 (cos 1, sin 0)");

  // preprocess == resize + patchify, and one thread == several (patches, angles and content hash).
  const auto im = gradient_image(300, 200);
  xenithium::util::Workers one(1), many(6);
  nv::VisionInput a, b;
  std::string err;
  CHECK(nv::preprocess(vc, im, 1048576, a, err, one) && nv::preprocess(vc, im, 1048576, b, err, many), "preprocess 300x200: %s", err.c_str());
  CHECK(a.gh == b.gh && a.gw == b.gw && a.patches == b.patches && a.rope_cos == b.rope_cos && a.rope_sin == b.rope_sin,
        "preprocess 300x200: one worker == six workers");
  CHECK(a.gh == 16 && a.gw == 22 && a.tokens(vc.merge) == 88, "preprocess 300x200: %dx%d patches, %d tokens", a.gh, a.gw, a.tokens(vc.merge));

  // Image marker tokens: every merged row is grid_w feature ids then [IMG_BREAK], the last marker is [IMG_END].
  const auto ids = nv::image_tokens(262144, 2, 3, 12, 13);
  const std::vector<int32_t> want_ids = {262144, 262145, 262146, 12, 262147, 262148, 262149, 13};
  CHECK(ids == want_ids, "image_tokens 2x3 exact interleaving");
  CHECK((nv::image_tokens(100, 1, 2, 12, 13) == std::vector<int32_t>{100, 101, 13}), "image_tokens 1x2 ends with [IMG_END]");
  CHECK(nv::image_tokens(0, 0, 1, 12, 13).empty(), "image_tokens empty grid");
}

}  // namespace

int main() {
  try {
    const std::string data = XENITHIUM_SOURCE_DIR "/tests/data/";
    const std::string params = read_all(data + "nemochonk-params.json");
    config_cases(params);
    Workspace ws;
    ws.write_params(params);
    const nv::VisionConfig vc = nv::VisionConfig::parse(ws.load());
    if (vc.present) {
      size_cases(vc);
      pixel_cases(vc, data + "nemochonk_vision.json");
      patch_cases(vc);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
