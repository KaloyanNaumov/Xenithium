#include "attn_host.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

namespace {

// Reads `bytes` at `offset` of `path` into dst (whole or throws).
void read_at(const std::string &path, uint64_t offset, size_t bytes, void *dst) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("deepseek41 host attention: cannot open " + path);
  auto *p = static_cast<uint8_t *>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
    if (n <= 0) {
      ::close(fd);
      throw std::runtime_error("deepseek41 host attention: short read of " + path);
    }
    done += static_cast<size_t>(n);
  }
  ::close(fd);
}

}  // namespace

HostAttn::HostAttn(const model::Checkpoint &ck, const Config &cfg, int threads)
    : ck_(ck), cfg_(cfg), shape_(cfg.csa_shape()), threads_(std::clamp(threads, 1, 64)), seq_(cfg.layers) {
  buf_.resize(static_cast<size_t>(cfg.layers));
  w_.resize(static_cast<size_t>(cfg.layers));
  loaded_.assign(static_cast<size_t>(cfg.layers), false);
}

void HostAttn::reset() { seq_ = k::CsaRefSeq(cfg_.layers); }

// One tensor of the layer as fp32 values (BF16 widened, F32 as is); null when optional and absent.
const float *HostAttn::tensor(int layer, const std::string &rest, size_t numel, bool optional) {
  const std::string name = block_name(layer, rest);
  const model::TensorInfo *t = ck_.find(name);
  if (!t) {
    if (optional) return nullptr;
    throw std::runtime_error("deepseek41 host attention: missing " + name);
  }
  if (static_cast<size_t>(t->numel()) != numel || (t->dtype != model::DType::bf16 && t->dtype != model::DType::f32))
    throw std::runtime_error("deepseek41 host attention: " + name + " is not BF16 or F32 of " + std::to_string(numel) + " values");
  auto &v = buf_[static_cast<size_t>(layer)].emplace_back(numel);
  const std::string &path = ck_.shards().at(t->shard).path;
  if (t->dtype == model::DType::f32) {
    read_at(path, t->offset, numel * 4, v.data());
  } else {
    // read and widen in slices on threads_ threads (the big matrices hold 42 M values)
    const size_t per = (numel + static_cast<size_t>(threads_) - 1) / static_cast<size_t>(threads_);
    std::vector<std::thread> th;
    std::vector<std::exception_ptr> err(static_cast<size_t>(threads_));
    for (int i = 0; i < threads_; ++i) {
      const size_t a = std::min(numel, per * static_cast<size_t>(i)), b = std::min(numel, a + per);
      if (a == b) break;
      th.emplace_back([&, i, a, b] {
        try {
          std::vector<uint16_t> raw(b - a);
          read_at(path, t->offset + a * 2, (b - a) * 2, raw.data());
          for (size_t j = 0; j < b - a; ++j) {
            const uint32_t u = static_cast<uint32_t>(raw[j]) << 16;
            std::memcpy(&v[a + j], &u, 4);
          }
        } catch (...) {
          err[static_cast<size_t>(i)] = std::current_exception();
        }
      });
    }
    for (auto &x : th) x.join();
    for (auto &e : err)
      if (e) std::rethrow_exception(e);
  }
  bytes_ += numel * 4;
  return v.data();
}

void HostAttn::load_layer(int l) {
  const auto t0 = std::chrono::steady_clock::now();
  const size_t H = static_cast<size_t>(cfg_.hidden), D = static_cast<size_t>(k::kCsaLat), R = static_cast<size_t>(cfg_.q_rank);
  const size_t QW = static_cast<size_t>(cfg_.q_width()), OW = static_cast<size_t>(cfg_.o_width());
  const size_t IK = static_cast<size_t>(k::kCsaIdxDim), IH = static_cast<size_t>(k::kCsaIdxHeads);
  k::CsaRefWeights &w = w_[static_cast<size_t>(l)];
  w.q_a = tensor(l, "attn_q_a.weight", R * H, false);
  w.q_norm = tensor(l, "attn_q_a_norm.weight", R, false);
  w.q_b = tensor(l, "attn_q_b.weight", QW * R, false);
  w.kv = tensor(l, "attn_kv.weight", D * H, false);
  w.kv_norm = tensor(l, "attn_kv_a_norm.weight", D, false);
  w.sinks = tensor(l, "attn_sinks.weight", static_cast<size_t>(cfg_.heads), false);
  w.o_a = tensor(l, "attn_output_a.weight", OW * k::kCsaHeadGroup * D, false);
  w.o_b = tensor(l, "attn_output_b.weight", H * OW, false);
  if (cfg_.is_kv_source(l)) {
    w.c_kv = tensor(l, "attn_compressor_kv.weight", D * H, false);
    w.c_gate = tensor(l, "attn_compressor_gate.weight", D * H, cfg_.ratios[static_cast<size_t>(l)] < 2);
    w.c_norm = tensor(l, "attn_compressor_norm.weight", D, false);
    w.ik = tensor(l, "indexer.attn_k.weight", IK * D, false);
    w.ik_norm = tensor(l, "indexer.k_norm.weight", IK, false);
  }
  if (cfg_.is_index_source(l)) {
    w.iq_b = tensor(l, "indexer.attn_q_b.weight", IH * IK * R, false);
    w.proj = tensor(l, "indexer.proj.weight", IH * H, false);
  }
  loaded_[static_cast<size_t>(l)] = true;
  load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void HostAttn::step(int layer, const float *x, float *out) {
  if (layer < 0 || layer >= cfg_.layers) throw std::invalid_argument("deepseek41 host attention: layer");
  if (!loaded_[static_cast<size_t>(layer)]) load_layer(layer);
  k::csa_ref_step(shape_, layer, w_[static_cast<size_t>(layer)], x, seq_, out);
}

}  // namespace xenithium::arch::deepseek41
