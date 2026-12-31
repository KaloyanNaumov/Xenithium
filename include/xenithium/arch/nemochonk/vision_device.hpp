// Xenithium · NemoChonk Pixtral vision tower and image-row store on the cards.
// The tower shards whole transformer layers over the fabric (card weights ~1/TP) and encodes one image
// at a time; encode_advance runs it in budgeted stages between other requests' steps. Its image rows are
// arch/common's ImageStore (NemoVisionStore).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/common/encode_times.hpp"
#include "xenithium/arch/common/image_store.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::arch::nemochonk {

using kBf16 = kernels::vit_bf16;

class NemoVisionTower {
 public:
  using Input = VisionInput;
  using Config = VisionConfig;

  NemoVisionTower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches);
  NemoVisionTower(const NemoVisionTower &) = delete;
  NemoVisionTower &operator=(const NemoVisionTower &) = delete;
  ~NemoVisionTower();

  static size_t bytes_on(const VisionConfig &vc, int max_patches, int cards, int c);
  size_t bytes(int c) const { return bytes_on(vc_, max_patches_, static_cast<int>(fab_.size()), c); }
  int max_patches() const { return max_patches_; }
  size_t values_per_patch() const { return static_cast<size_t>(vc_.patch_dim()); }
  const VisionConfig &config() const { return vc_; }
  int out_dim() const { return vc_.out_hidden; }

  // One encode at a time (can_begin: none under way), in parts of about budget_ms (encode_advance: true once it ended).
  [[nodiscard]] bool can_begin(int /*patches*/) const { return !job_; }
  void encode_begin(const VisionInput &in, const std::vector<void *> &dst, uint64_t tag);
  [[nodiscard]] bool encode_advance(double budget_ms);
  struct Finished {
    uint64_t tag = 0;
    EncodeTimes times{};
  };
  [[nodiscard]] std::vector<Finished> take_finished();
  void encode_drop();
  [[nodiscard]] bool encoding() const { return job_ != nullptr; }
  [[nodiscard]] int encodes_under_way() const { return job_ ? 1 : 0; }

 private:
  struct Card;
  struct Job;
  void load_weights(const model::Checkpoint &ck);
  void alloc_scratch();
  void prepare_linears();
  void *device_alloc(int c, size_t bytes);
  void wait(int c) const;
  void wait_all() const;
  void transfer(int from, int to, int src_idx, Job &j, double &exchange_ms);
  void run_unit(Job &j);

  Fabric &fab_;
  VisionConfig vc_;
  int max_patches_ = 0;
  std::vector<std::unique_ptr<Card>> cards_;
  std::vector<void *> owned_;
  std::unique_ptr<Job> job_;
  std::vector<Finished> finished_;
};

// The image rows of this tower's images (arch/common/image_store.hpp).
using NemoVisionStore = ImageStore<NemoVisionTower>;

}  // namespace xenithium::arch::nemochonk