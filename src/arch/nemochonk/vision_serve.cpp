// Xenithium · NemoChonk's image input for the serving backend (vision_serve.hpp).
#include "xenithium/arch/nemochonk/vision_serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>

#include "xenithium/arch/nemochonk/vision_device.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/settings/rule.hpp"

namespace xenithium::arch::nemochonk {

namespace {

constexpr double kBytesPerGib = 1073741824.0;

class PixtralHook final : public server::MediaHook {
 public:
  explicit PixtralHook(NemoVisionStore &st) : st_(st) {}

  bool add_image(const util::Image &img, const util::ImageHostMs &host, Tokens &out, int &status, std::string &err) override {
    status = 400;
    util::ImageHostMs spent = host;
    const auto resize_t0 = std::chrono::steady_clock::now();
    ResizedImage resized;
    if (!resize_image(st_.config(), img, st_.max_pixels, resized, err)) return false;
    const auto patchify_t0 = std::chrono::steady_clock::now();
    VisionInput in;
    patchify_image(st_.config(), resized, in);
    spent.resize_ms = std::chrono::duration<double, std::milli>(patchify_t0 - resize_t0).count();
    spent.patchify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - patchify_t0).count();
    const int grid_h = in.gh / st_.config().merge, grid_w = in.gw / st_.config().merge;
    arch::ImageAddError refused;
    auto lease = st_.add(std::move(in), refused, spent);
    if (!lease) {
      status = serve::image_refusal_status(refused.why), err = std::move(refused.message);
      return false;
    }
    out.base = lease->base;
    out.ids = image_tokens(lease->base, grid_h, grid_w, st_.config().image_break, st_.config().image_end);
    out.count = static_cast<int>(out.ids.size());
    out.lease = std::move(lease);
    return true;
  }

  bool add_video(const std::string &, std::chrono::steady_clock::time_point, std::vector<Tokens> &, std::vector<std::string> &,
                 int &status, std::string &err) override {
    status = 400;
    err = "video input is not supported by the NemoChonk Pixtral tower (images only)";
    return false;
  }

  int32_t image_token() const override { return st_.image_token(); }
  int32_t pad_token(int64_t id) const override { return st_.pad_token(id); }
  int64_t max_pixels() const override { return st_.max_pixels; }
  std::optional<Stats> stats() const override {
    const NemoVisionStore::Stats s = st_.stats();
    return Stats{.images = s.images, .hits = s.hits, .encoded = s.encoded, .evicted = s.evicted, .encode_ms = s.encode_ms, .build_ms = s.build_ms,
                 .host = s.host};
  }

 private:
  NemoVisionStore &st_;
};

void log_pixtral(const NemoVisionStore &store, const std::vector<double> &gib_per_card, double load_s) {
  const auto &vc = store.config();
  const int64_t px =
      std::min<int64_t>(store.max_pixels, static_cast<int64_t>(vc.max_image_size) * vc.max_image_size);
  const int64_t max_tokens = px / (static_cast<int64_t>(vc.patch) * vc.patch * vc.merge * vc.merge);
  std::string gib;
  for (const double g : gib_per_card) {
    char b[32];
    std::snprintf(b, sizeof b, "%s%.3f", gib.empty() ? "" : " / ", g);
    gib += b;
  }
  std::fprintf(stderr,
               "server: vision on: NemoChonk Pixtral tower %d blocks (hidden %d, %d heads) loaded in %.1f s; images up to %lld pixels "
               "(~%lld tokens each), %lld image rows on each of %d cards (%s GiB per card); image_url / input_image parts take PNG / JPEG "
               "(video is not supported)\n",
               vc.depth, vc.hidden, vc.heads, load_s, static_cast<long long>(px), static_cast<long long>(max_tokens),
               static_cast<long long>(store.rows()), store.cards(), gib.c_str());
}

}  // namespace

double PixtralPlan::max_gib() const { return gib.empty() ? 0.0 : *std::max_element(gib.begin(), gib.end()); }

PixtralPlan pixtral_plan(const serve::Options &o, const model::ModelConfig &cfg, int cards) {
  PixtralPlan v;
  if (!o.vision) return v;
  v.vc = VisionConfig::parse(cfg);
  if (!v.vc.present)
    throw serve::OptionError(settings::engine_rule(settings::EngineRule::no_vision_tower),
                             "--vision 1: " + o.model_dir + " has no vision tower (params.json vision_encoder)");
  v.on = true;
  const int64_t pp = static_cast<int64_t>(v.vc.patch) * v.vc.patch, mm = static_cast<int64_t>(v.vc.merge) * v.vc.merge;
  const int64_t cap = std::min<int64_t>(o.vision_max_pixels, static_cast<int64_t>(v.vc.max_image_size) * v.vc.max_image_size);
  v.max_patches = static_cast<int>(cap / pp / mm * mm);
  v.rows = static_cast<int64_t>(o.vision_images) * (v.max_patches / mm);
  for (int c = 0; c < cards; ++c) {
    v.bytes.push_back(NemoVisionTower::bytes_on(v.vc, v.max_patches, cards, c) + NemoVisionStore::pool_bytes(v.rows, v.vc.out_hidden));
    v.gib.push_back(static_cast<double>(v.bytes.back()) / kBytesPerGib);
  }
  return v;
}

std::unique_ptr<NemoVisionStore> load_pixtral(Fabric &fab, const serve::Options &o, const PixtralPlan &vp, int64_t vocab) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto ck = model::Checkpoint::open(o.model_dir);
  auto tower = std::make_unique<NemoVisionTower>(fab, ck, vp.vc, vp.max_patches);
  auto store = std::make_unique<NemoVisionStore>(fab, std::move(tower), vp.vc, vocab, vp.rows);
  store->max_pixels = o.vision_max_pixels;
  log_pixtral(*store, vp.gib, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return store;
}

std::unique_ptr<server::MediaHook> make_pixtral_hook(NemoVisionStore &store) { return std::make_unique<PixtralHook>(store); }

}  // namespace xenithium::arch::nemochonk