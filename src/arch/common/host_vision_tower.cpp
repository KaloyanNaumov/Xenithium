// Xenithium · HostVisionTower (arch/common/host_vision_tower.hpp).
#include "xenithium/arch/common/host_vision_tower.hpp"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "vision_weights.hpp"

namespace xenithium::arch {

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

kernels::VitHostIsa serving_isa() {
  const kernels::VitHostIsa isa = kernels::vit_host_isa();
  if (isa == kernels::VitHostIsa::scalar) throw std::runtime_error("--vision-tower host: this CPU has neither AVX2 with FMA nor AVX-512: use --vision-tower card");
  return isa;
}
}  // namespace

int host_vision_threads(int asked) {
  constexpr int kLeftToTheServer = 2;
  return asked > 0 ? asked : std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2 - kLeftToTheServer);
}

HostVisionTower::HostVisionTower(Fabric &fab, const model::Checkpoint &ck, const model::VisionConfig &vc, int max_patches, int threads)
    : fab_(fab), vc_(vc), max_patches_(max_patches), threads_(threads),
      vit_(vc,
           [&ck, buf = std::vector<uint16_t>()](const std::string &name, int64_t n) mutable {
             read_vision_tensor(ck, "model.visual." + name, buf, n);
             return std::span<const uint16_t>(buf);
           },
           serving_isa()),
      runner_([this](const std::stop_token &stop) { run(stop); }) {
  std::fprintf(stderr, "vision: the tower runs on the host CPU: %s, %d threads at nice %d\n", kernels::vit_host_isa_name(kernels::vit_host_isa()), threads_, kNice);
}

HostVisionTower::~HostVisionTower() { cancel_ = true; }

void HostVisionTower::run(const std::stop_token &stop) {
  setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), kNice);  // this thread's, and so that of the workers it starts
  util::Workers workers(threads_);
  std::unique_lock lk(mu_);
  while (cv_.wait(lk, stop, [&] { return job_ && !job_->taken; })) {
    Job &j = *job_;
    j.taken = true;
    lk.unlock();
    const auto t0 = Clock::now();
    try {
      j.rows.resize(static_cast<size_t>(j.in->tokens(vc_.merge)) * static_cast<size_t>(vc_.out_hidden));
      vit_.encode(*j.in, j.rows.data(), workers, cancel_);
    } catch (...) {
      j.error = std::current_exception();
    }
    j.ms = ms_since(t0);
    lk.lock();
    j.done = true;
    cv_.notify_all();
  }
}

void HostVisionTower::encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  if (job_) throw std::logic_error("vision tower on the CPU: one image at a time (check can_begin first)");
  if (in.patches_n() > max_patches_) throw std::invalid_argument("vision tower on the CPU: " + std::to_string(in.patches_n()) + " patches (at most " + std::to_string(max_patches_) + ")");
  {
    const std::lock_guard lk(mu_);
    job_.emplace();
    job_->tag = tag, job_->in = &in, job_->dst = dst;
  }
  cv_.notify_all();
}

bool HostVisionTower::encode_advance(double budget_ms) {
  if (!job_) throw std::logic_error("vision tower on the CPU: encode_advance without an encode under way");
  {
    std::unique_lock lk(mu_);
    const auto done = [&] { return job_->done; };
    if (budget_ms <= 0) cv_.wait(lk, done);
    else if (!cv_.wait_for(lk, std::chrono::duration<double, std::milli>(budget_ms), done)) return false;
  }
  const Job j = std::move(*job_);  // (run() is done with it)
  {
    const std::lock_guard lk(mu_);
    job_.reset();
  }
  if (j.error) std::rethrow_exception(j.error);
  for (size_t c = 0; c < j.dst.size(); ++c) fab_.compute(c).memcpy(j.dst[c], j.rows.data(), j.rows.size() * sizeof(uint16_t));
  for (size_t c = 0; c < j.dst.size(); ++c) fab_.compute(c).wait();
  finished_.push_back({.tag = j.tag, .times = {.total_ms = j.ms, .parts = 1, .cpu_threads = threads_}});
  return true;
}

void HostVisionTower::encode_drop() {
  if (!job_) return;
  cancel_ = true;
  std::unique_lock lk(mu_);
  if (job_->taken) cv_.wait(lk, [&] { return job_->done; });  // (within a block of the tower)
  job_.reset();
  cancel_ = false;
}

}  // namespace xenithium::arch
