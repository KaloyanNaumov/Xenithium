// Xenithium · image input whose tower runs on the host CPU (--vision-tower host): the cards hold the image rows and
// nothing of the tower. One image at a time on threads of its own, beside the cards' work: the engine goes on with the
// other requests, and the prompt that names the image waits (VisionEncoder::beside).
#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "xenithium/arch/common/host_vit.hpp"
#include "xenithium/arch/common/vision.hpp"

namespace xenithium::arch {

class HostVisionTower final : public VisionEncoder {
 public:
  // threads: at least 1. They run at a lower priority than the server's other threads (kNice), so where cores are
  // short the decode loop gets them first. Throws when this CPU has neither AVX2 with FMA nor AVX-512.
  HostVisionTower(Fabric &fab, const model::Checkpoint &ck, const model::VisionConfig &vc, int max_patches, int threads);
  ~HostVisionTower() override;
  HostVisionTower(const HostVisionTower &) = delete;
  HostVisionTower &operator=(const HostVisionTower &) = delete;

  static constexpr int kNice = 10;

  int max_patches() const override { return max_patches_; }
  size_t values_per_patch() const override { return static_cast<size_t>(vc_.patch_dim()); }
  int out_dim() const override { return vc_.out_hidden; }
  bool beside() const override { return true; }
  bool can_begin(int patches) const override { return (void)patches, !job_; }
  void encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) override;
  bool encode_advance(double budget_ms) override;  // waits for the CPU up to budget_ms (<= 0: to the end)
  std::vector<Finished> take_finished() override { return std::exchange(finished_, {}); }
  void encode_drop() override;
  bool encoding() const override { return job_.has_value(); }
  int encodes_under_way() const override { return job_ ? 1 : 0; }

 private:
  struct Job {
    uint64_t tag = 0;
    const model::VisionInput *in = nullptr;
    std::vector<void *> dst;
    std::vector<uint16_t> rows;
    double ms = 0;
    bool taken = false, done = false;  // under mu_
    std::exception_ptr error;
  };
  void run(const std::stop_token &stop);

  Fabric &fab_;
  model::VisionConfig vc_;
  int max_patches_ = 0, threads_ = 1;
  HostVit vit_;
  std::vector<Finished> finished_;
  std::mutex mu_;
  std::condition_variable_any cv_;
  std::optional<Job> job_;  // the scheduler thread makes and ends it; run() works on it between `taken` and `done`
  std::atomic<bool> cancel_{false};
  std::jthread runner_;  // last: it ends before anything it uses
};

// The threads of --vision-tower-threads 0: half the host's hardware threads (one per core where a core has two) less two
// for the decode loop and the server.
[[nodiscard]] int host_vision_threads(int asked);

}  // namespace xenithium::arch
