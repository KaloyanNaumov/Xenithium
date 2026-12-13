// Xenithium · DSpark on the target's card as the StepAdapter's DraftHook, and the binder of the pack's dspark.* tensors.
#pragma once

#include <string>
#include <vector>

#include "dspark.hpp"
#include "xenithium/arch/inkling2/step_model.hpp"

namespace xenithium::arch::inkling2 {

// Host views of the pack's dspark.* tensors, with the target's head as Q8_0 rows `head_q8` [vocab][2304] and its BF16
// embedding. Throws std::runtime_error naming a missing or misshapen tensor.
DsparkWeightsDesc bind_dspark(const model::BasaltFile &pack, const void *head_q8, int64_t vocab);

// The drafter's config for `target`: its context and working vocabulary.
DsparkConfig dspark_config(const Model &target, DsparkBlockQuant quant, DsparkHeadMode head);

// What the device drafter reads from the target (Model::draft_share).
DsparkDeviceShared dspark_shared(const Model::DraftShare &s);

#if defined(SYCL_LANGUAGE_VERSION)
// commit() reads the taps of the target's last forward on the card (Model::DraftShare::taps): no host copy. It must
// follow the forward that made them, before the next one.
class DsparkHook final : public DraftHook {
 public:
  DsparkHook(Model &target, DsparkBlockQuant quant, DsparkHeadMode head);
  ~DsparkHook() override;
  DsparkHook(const DsparkHook &) = delete;
  DsparkHook &operator=(const DsparkHook &) = delete;

  int depth() const override { return ds::kMaxDrafts; }
  void reset() override { drafter_.rollback(0); }
  void commit(int64_t pos, const Taps &taps, int rows) override;
  // With adaptive depth on, the drafts are cut to the depth DsparkDepthPolicy chooses from their confidences.
  std::vector<int32_t> draft(int32_t anchor, int64_t pos, int depth) override;
  void verified(int T, double seconds, int accepted) override;

  // The server's adaptive depth (as --bench-draft's): times the verify windows T = 1..8 on `target` (state at position
  // 0 is overwritten: call it before the first sequence), then draft() returns the policy's depth.
  void adapt_depth(Model &target);

  const DsparkDraftResult &last() const { return last_; }

 private:
  sycl::queue *q_ = nullptr;
  DsparkWeightsDesc w_;
  DsparkDeviceDrafter drafter_;
  const float *taps_ = nullptr;
  int64_t tap_stride_ = 0;
  int rows_max_ = 0;
  DsparkDraftResult last_;
  bool adaptive_ = false;
  DsparkDepthPolicy policy_;
  int used_ = 0;  // drafts the last draft() returned
};
#endif

}  // namespace xenithium::arch::inkling2
