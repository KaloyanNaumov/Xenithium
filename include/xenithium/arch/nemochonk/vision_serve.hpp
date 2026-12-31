// Xenithium · NemoChonk's image input as the serving backend sees it: the memory plan of the Pixtral tower and its
// image rows (booked in the reserve before the hot experts are sized), their load, and the server's media hook.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "xenithium/arch/common/image_store_fwd.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::nemochonk {

class NemoVisionTower;
using NemoVisionStore = ImageStore<NemoVisionTower>;

struct PixtralPlan {
  bool on = false;
  VisionConfig vc{};
  int max_patches = 0;
  int64_t rows = 0;  // image rows per card: --vision-images images of the largest size
  std::vector<size_t> bytes{};  // tower + rows per card
  std::vector<double> gib{};
  [[nodiscard]] double max_gib() const;
};

// --vision 1: the plan for `cards` cards; off: on = false and nothing booked. Refuses a checkpoint without a tower.
[[nodiscard]] PixtralPlan pixtral_plan(const serve::Options &o, const model::ModelConfig &cfg, int cards);
[[nodiscard]] std::unique_ptr<NemoVisionStore> load_pixtral(Fabric &fab, const serve::Options &o, const PixtralPlan &vp, int64_t vocab);
[[nodiscard]] std::unique_ptr<server::MediaHook> make_pixtral_hook(NemoVisionStore &store);

}  // namespace xenithium::arch::nemochonk