// The Inkling 2 Mini target model on one card: weights from the pack, per-visit state, the 48-visit step.
//
// DeviceModel::forward is the device twin of kernels::RefModel::forward_row (kernels/moe/inkling2_ref.cpp): the same
// order of operations, on T rows at a time. A difference between the two backends is located with
// `xenithium-inkling2-quality --compare-host`.
//
// Eager execution: every launch goes to the card's in-order queue and forward waits once at its end. No Level Zero
// graph capture yet (Step 4).
#include "xenithium/arch/inkling2/model.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>

#include "weights.hpp"
#include "xenithium/arch/inkling2/walk.hpp"
#include "xenithium/kernels/attention/inkling2.hpp"
#include "xenithium/kernels/gemm/block_scaled.hpp"
#include "xenithium/kernels/head/inkling2.hpp"
#include "xenithium/kernels/moe/inkling2.hpp"
#include "xenithium/kernels/residual/inkling2.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"
#include "xenithium/rt/device.hpp"

namespace xenithium::arch::inkling2 {
namespace {

using kernels::RefDims;
using kernels::RefLayerWeights;

void check_call(const Model &m, int T, int64_t pos, int n_out) {
  if (T < 1 || T > m.max_rows()) throw std::runtime_error("inkling2: forward takes 1 .. " + std::to_string(m.max_rows()) + " rows, not " + std::to_string(T));
  if (n_out < 0 || n_out > T) throw std::runtime_error("inkling2: forward gives at most T rows of logits");
  if (pos < 0 || pos + T > m.context())
    throw std::runtime_error("inkling2: positions " + std::to_string(pos) + " .. " + std::to_string(pos + T - 1) + " are outside the context of " +
                             std::to_string(m.context()));
}

// ---- the host reference backend --------------------------------------------------------------------------------------
class HostModel final : public Model {
 public:
  HostModel(const std::string &path, const ModelOptions &opt) : opt_(opt), pack_(model::BasaltFile::open(path)) {
    kernels::i2_set_threads(opt.host_threads);
    w_ = bind_weights(pack_, opt.host_threads);
    w_->dims.ring_margin = std::max(w_->dims.ring_margin, opt.max_rows);
    ref_ = std::make_unique<kernels::RefModel>(w_->dims, w_->ref);
  }
  int vocab() const override { return w_->dims.vocab; }
  int32_t eos() const override { return static_cast<int32_t>(pack_.eos()); }
  int32_t pad() const override { return static_cast<int32_t>(pack_.pad()); }
  int context() const override { return opt_.context; }
  int max_rows() const override { return opt_.max_rows; }
  const model::BasaltFile &pack() const override { return pack_; }
  void reset() override { ref_->reset(); }
  void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) override {
    check_call(*this, T, pos, n_out);
    ref_->forward(ids, T, pos, logits, n_out, taps ? &taps_ : nullptr);
    if (taps) *taps = {taps_.visit_in[0].data(), taps_.visit_in[1].data(), taps_.visit_in[2].data(), taps_.final_norm.data(), T};
  }
  void drain() override {}

 private:
  ModelOptions opt_;
  model::BasaltFile pack_;
  std::unique_ptr<BoundWeights> w_;
  std::unique_ptr<kernels::RefModel> ref_;
  kernels::RefTaps taps_;
};

// ---- the device backend ----------------------------------------------------------------------------------------------
// One physical layer's weights on the card.
struct LayerDev {
  bool global = false;
  int type = 0;                    // the experts' type: kI2PackNvfp4 or kI2PackQ8
  const uint8_t *wq = nullptr;     // packed Q8_0 [Hq D + Hq R + Hq D + Hq][E]: Q | R | gate | sink
  const uint8_t *wk = nullptr;     // packed Q8_0 [Hkv D (+ Hkv 4 on a global layer)][E]: K | dynamic taps
  const uint8_t *wv = nullptr;
  const uint8_t *wo = nullptr;     // packed Q8_0 [E][Hq D]
  const uint8_t *experts = nullptr;
  size_t expert_stride = 0;
  const float *attn_query = nullptr, *attn_norm[3] = {}, *q_clip = nullptr, *rel_clip = nullptr, *rel_table = nullptr;
  const float *k_conv = nullptr, *v_conv = nullptr, *attn_post_conv = nullptr, *ffn_post_conv = nullptr;
  const float *ffn_query = nullptr, *ffn_norm = nullptr, *router = nullptr, *router_bias = nullptr, *msg_query = nullptr;
  const float *ctrl_down[kernels::kI2Streams] = {}, *ctrl_gain[kernels::kI2Streams] = {}, *ctrl_forget[kernels::kI2Streams] = {};
};

// One cache slot's state on the card.
struct SlotDev {
  sycl::half *k = nullptr, *v = nullptr;  // FP16 [cells][Hkv][D]
  int cells = 0;                          // window: window + max_rows (a ring); global: the context
  float *hist_k = nullptr, *hist_v = nullptr, *hist_a = nullptr, *hist_m = nullptr;  // raw rings [16][C]
};

class DeviceModel final : public Model {
 public:
  DeviceModel(const std::string &path, const ModelOptions &opt)
      : opt_(opt), pack_(model::BasaltFile::open(path)), loader_(l0::Loader::open()), dev_(Device::open(loader_, static_cast<size_t>(opt.card))) {
    if (opt.max_rows < 8 || opt.max_rows > 128) throw std::runtime_error("inkling2: max_rows takes 8 .. 128");
    w_ = bind_weights(pack_);
    d_ = w_->dims;
    check_kernel_constants();
    visits_ = walk(d_.layers, d_.core_begin, d_.core_end, d_.passes, d_.block);
    try {
      upload_weights();
      alloc_state();
    } catch (...) {
      release();
      throw;
    }
    std::vector<uint8_t>().swap(w_->head_q8);  // the card has the packed head
    reset();
  }
  ~DeviceModel() override {
    drain();
    release();
  }

  int vocab() const override { return d_.vocab; }
  int32_t eos() const override { return static_cast<int32_t>(pack_.eos()); }
  int32_t pad() const override { return static_cast<int32_t>(pack_.pad()); }
  int context() const override { return opt_.context; }
  int max_rows() const override { return opt_.max_rows; }
  const model::BasaltFile &pack() const override { return pack_; }

  // Positions index all state and a row before position 0 reads as zero, so an empty sequence needs no cleared cache.
  void reset() override { drain(); }

  void drain() override { dev_.compute().wait_and_throw(); }

  void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) override;

 private:
  // The kernels fix these constants. A pack with other values needs kernel changes, not a silent mismatch.
  void check_kernel_constants() const {
    const bool ok = d_.expert_scale == static_cast<float>(d_.topk) && d_.gate_cap == 4.f && d_.up_cap == 25.f && d_.logit_cap == 30.f &&
                    d_.qk_clip == kernels::kI2QkClip && d_.rel_clip == kernels::kI2RelClip && d_.log_floor == 8192.f && d_.log_alpha == 0.1f &&
                    d_.eps == kernels::kI2RmsEps && d_.rank <= 64 && d_.layers / d_.block + 1 <= kernels::kI2MixMaxStates;
    if (!ok)
      throw std::runtime_error(pack_.path() + ": the pack's softcaps, clips, expert weight scale or epsilon differ from the constants of the "
                                              "device kernels (4, 25, 30, 22.62741661, 8, scale = expert_used_count, 1e-6)");
  }

  template <typename T>
  T *alloc(size_t count) {
    T *p = dev_.alloc<T>(count, l0::MemKind::Device);
    if (!p) throw std::runtime_error("inkling2: out of device memory (" + std::to_string(count * sizeof(T) >> 20) + " MiB more)");
    allocs_.push_back(p);
    return p;
  }
  template <typename T>
  const T *upload(const T *host, size_t count) {
    T *p = alloc<T>(count);
    dev_.compute().memcpy(p, host, count * sizeof(T)).wait();
    return p;
  }
  const float *up(const float *host, int64_t count) { return host ? upload(host, static_cast<size_t>(count)) : nullptr; }
  float *rows(int64_t cols) { return alloc<float>(static_cast<size_t>(opt_.max_rows) * static_cast<size_t>(cols)); }
  void release() {
    for (void *p : allocs_) dev_.release(p);
    allocs_.clear();
  }

  // Native Q8_0 tensors of `cols` columns, one after the other, as one packed matrix.
  const uint8_t *upload_q8(std::initializer_list<std::pair<const uint8_t *, int64_t>> parts, int cols) {
    int64_t total = 0;
    for (const auto &p : parts) total += p.first ? p.second : 0;
    const size_t rb = kernels::i2_q8_packed_row_bytes(cols);
    std::vector<uint8_t> host(static_cast<size_t>(total) * rb);
    int64_t row = 0;
    for (const auto &p : parts) {
      if (!p.first) continue;
      kernels::i2_q8_pack(p.first, static_cast<int>(p.second), cols, host.data() + static_cast<size_t>(row) * rb);
      row += p.second;
    }
    return upload(host.data(), host.size());
  }

  const uint8_t *upload_experts(const RefLayerWeights &lw, size_t stride) {
    std::vector<uint8_t> host(static_cast<size_t>(d_.experts) * stride);
    const int n = static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    for (int t = 0; t < n; ++t)
      pool.emplace_back([&, t] {
        for (int e = t; e < d_.experts; e += n)
          kernels::i2_expert_pack(lw.gu_type, lw.experts + static_cast<size_t>(e) * lw.blob_bytes, d_.F, d_.E, host.data() + static_cast<size_t>(e) * stride);
      });
    for (std::thread &t : pool) t.join();
    return upload(host.data(), host.size());
  }

  void upload_weights() {
    const int64_t E = d_.E, QD = int64_t{d_.Hq} * d_.D, QR = int64_t{d_.Hq} * d_.R, KV = int64_t{d_.Hkv} * d_.D, TAPS = int64_t{d_.Hkv} * kernels::kI2Conv;
    const kernels::RefWeights &r = w_->ref;
    embd_ = reinterpret_cast<const kernels::I2Bf16 *>(upload(r.token_embd, static_cast<size_t>(d_.vocab) * static_cast<size_t>(E)));
    embd_norm_ = up(r.token_embd_norm, E);
    out_norm_ = up(r.output_norm, E);
    out_query_ = up(r.output_query, E);
    head_ = upload_q8({{r.head, d_.vocab}}, d_.E);
    layers_.resize(static_cast<size_t>(d_.layers));
    for (int l = 0; l < d_.layers; ++l) {
      const RefLayerWeights &s = r.layers[static_cast<size_t>(l)];
      LayerDev &L = layers_[static_cast<size_t>(l)];
      if (s.gu_type != s.d_type) throw std::runtime_error(pack_.path() + ": layer " + std::to_string(l) + " mixes two expert types");
      L.global = s.global;
      L.type = s.gu_type;
      L.wq = upload_q8({{s.wq, QD}, {s.wrel, QR}, {s.wgate, QD}, {s.wsink, d_.Hq}}, d_.E);
      L.wk = upload_q8({{s.wk, KV}, {s.wk_taps, TAPS}}, d_.E);
      L.wv = upload_q8({{s.wv, KV}, {s.wv_taps, TAPS}}, d_.E);
      L.wo = upload_q8({{s.wo, E}}, static_cast<int>(QD));
      L.attn_query = up(s.attn_query, (s.global ? 3 : 1) * E);
      for (int j = 0; j < 3; ++j) L.attn_norm[j] = !s.global && j > 0 ? L.attn_norm[0] : up(s.attn_norm[j], E);
      L.q_clip = up(s.q_clip, QD);
      L.rel_clip = up(s.rel_clip, QR);
      L.rel_table = up(s.rel_table, int64_t{d_.R} * d_.rel);
      L.k_conv = up(s.k_conv, KV * kernels::kI2Conv);
      L.v_conv = up(s.v_conv, KV * kernels::kI2Conv);
      L.attn_post_conv = up(s.attn_post_conv, E * kernels::kI2Conv);
      L.ffn_post_conv = up(s.ffn_post_conv, E * kernels::kI2Conv);
      L.ffn_query = up(s.ffn_query, E);
      L.ffn_norm = up(s.ffn_norm, E);
      L.router = up(s.router, int64_t{d_.experts} * E);
      L.router_bias = up(s.router_bias, d_.experts);
      L.msg_query = up(s.msg_query, kernels::kI2Streams * E);
      for (int k = 0; k < kernels::kI2Streams; ++k) {
        L.ctrl_down[k] = up(s.ctrl_down[k], int64_t{d_.rank} * 2 * E);
        L.ctrl_gain[k] = up(s.ctrl_gain[k], E * d_.rank);
        L.ctrl_forget[k] = up(s.ctrl_forget[k], E * d_.rank);
      }
      L.expert_stride = kernels::i2_expert_packed_bytes(L.type, d_.F, d_.E);
      L.experts = upload_experts(s, L.expert_stride);
    }
    std::vector<std::vector<float>>().swap(w_->widened);  // the card has the controllers
  }

  void alloc_state() {
    const int64_t E = d_.E, QD = int64_t{d_.Hq} * d_.D, KV = int64_t{d_.Hkv} * d_.D;
    slots_.resize(static_cast<size_t>(walk_slots(d_.layers, d_.core_begin, d_.core_end, d_.passes)));
    for (const Visit &v : visits_) {
      SlotDev &s = slots_[static_cast<size_t>(v.slot)];
      s.cells = layers_[static_cast<size_t>(v.layer)].global ? opt_.context : d_.window + opt_.max_rows;
      s.k = alloc<sycl::half>(static_cast<size_t>(s.cells) * static_cast<size_t>(KV));
      s.v = alloc<sycl::half>(static_cast<size_t>(s.cells) * static_cast<size_t>(KV));
      s.hist_k = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(KV));
      s.hist_v = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(KV));
      s.hist_a = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(E));
      s.hist_m = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(E));
    }
    const int R = opt_.max_rows, core = d_.core_end - d_.core_begin;
    ids_ = alloc<int32_t>(static_cast<size_t>(R));
    h_[0] = rows(E), h_[1] = rows(E), hn_ = rows(E), prelude_ = rows(E), blend_ = rows(E);
    blocks_.resize(static_cast<size_t>(d_.layers / d_.block));
    for (float *&b : blocks_) b = rows(E);
    bank_[0] = rows(E), bank_[1] = rows(E);
    msgs_.resize(static_cast<size_t>(core) * kernels::kI2Streams);
    for (float *&m : msgs_) m = rows(E);
    for (int j = 0; j < 3; ++j) mix_[j] = rows(E), xin_[j] = rows(E);
    kernels::I2AttnShape sh;
    qproj_ = rows(sh.q_cols()), kproj_ = rows(sh.kv_cols()), vproj_ = rows(sh.kv_cols());
    qout_ = rows(QD), rout_ = rows(int64_t{d_.Hq} * d_.R), att_ = rows(QD);
    oraw_ = rows(E), res_ = rows(E), resn_ = rows(E), u_ = rows(E), x_ = rows(E), msum_ = rows(E), xfin_ = rows(E);
    route_ids_ = alloc<int32_t>(static_cast<size_t>(R) * static_cast<size_t>(d_.topk));
    route_w_ = alloc<float>(static_cast<size_t>(R) * static_cast<size_t>(d_.topk));
    route_scratch_ = alloc<float>(kernels::i2_route_scratch_floats(R, d_.experts, d_.topk));
    expert_scratch_ = alloc<float>(kernels::i2_experts_scratch_floats(R, d_.topk, d_.F));
    ctrl_scratch_ = alloc<float>(kernels::i2_ctrl_scratch_floats(R, d_.rank));
    sh.global = true, sh.ring = opt_.context;
    size_t attn = kernels::i2_attn_scratch_floats(sh, R);
    sh.global = false, sh.ring = d_.window + opt_.max_rows;
    attn = std::max(attn, kernels::i2_attn_scratch_floats(sh, R));
    attn_scratch_ = alloc<float>(attn);
    logits_ = alloc<float>(static_cast<size_t>(R) * static_cast<size_t>(d_.vocab));
    for (std::vector<float> &t : taps_) t.resize(static_cast<size_t>(R) * static_cast<size_t>(E));
  }

  // One visit of T rows: reads h, writes out. `nb`: the finished blocks before the visit; a boundary visit adds one.
  void run_visit(const Visit &v, int T, int64_t pos, const float *h, float *out, int &nb);

  ModelOptions opt_;
  model::BasaltFile pack_;
  l0::Loader loader_;
  Device dev_;
  std::unique_ptr<BoundWeights> w_;
  RefDims d_;
  std::vector<Visit> visits_;
  std::vector<void *> allocs_;

  const kernels::I2Bf16 *embd_ = nullptr;
  const float *embd_norm_ = nullptr, *out_norm_ = nullptr, *out_query_ = nullptr;
  const uint8_t *head_ = nullptr;
  std::vector<LayerDev> layers_;
  std::vector<SlotDev> slots_;

  // the step's rows, [max_rows][cols] each
  int32_t *ids_ = nullptr, *route_ids_ = nullptr;
  float *h_[2] = {}, *hn_ = nullptr, *prelude_ = nullptr, *blend_ = nullptr, *bank_[2] = {}, *mix_[3] = {}, *xin_[3] = {};
  std::vector<float *> blocks_;  // the finished blocks, RMS-normalized
  std::vector<float *> msgs_;    // [core layer][stream]: the pass's messages
  float *qproj_ = nullptr, *kproj_ = nullptr, *vproj_ = nullptr, *qout_ = nullptr, *rout_ = nullptr, *att_ = nullptr;
  float *oraw_ = nullptr, *res_ = nullptr, *resn_ = nullptr, *u_ = nullptr, *x_ = nullptr, *msum_ = nullptr, *xfin_ = nullptr;
  float *route_w_ = nullptr, *route_scratch_ = nullptr, *expert_scratch_ = nullptr, *ctrl_scratch_ = nullptr, *attn_scratch_ = nullptr;
  float *logits_ = nullptr;
  std::vector<float> taps_[4];  // host: visit 5, 23, 41 inputs, the head input
};

void DeviceModel::run_visit(const Visit &v, int T, int64_t pos, const float *h, float *out, int &nb) {
  sycl::queue &q = dev_.compute();
  const LayerDev &L = layers_[static_cast<size_t>(v.layer)];
  SlotDev &S = slots_[static_cast<size_t>(v.slot)];
  const int E = d_.E, QD = d_.Hq * d_.D;
  const size_t row_bytes = static_cast<size_t>(T) * static_cast<size_t>(E) * sizeof(float);
  const int n_in = L.global ? 3 : 1;

  // The attention's inputs. The current state's RMS joins the finished blocks after the attention of a boundary visit.
  float *cur = v.boundary ? blocks_[static_cast<size_t>(nb)] : hn_;
  kernels::i2_rms(q, T, h, E, cur);
  const float *states[kernels::kI2MixMaxStates];
  for (int i = 0; i < nb; ++i) states[i] = blocks_[static_cast<size_t>(i)];
  states[nb] = cur;
  const float *mixed[3] = {h, h, h};  // layer 0 has no query: its attention reads the row as it is
  if (L.attn_query) {
    float *const outs[3] = {mix_[0], mix_[1], mix_[2]};
    kernels::i2_mix(q, T, E, n_in, L.attn_query, states, nb + 1, outs);
    for (int j = 0; j < 3; ++j) mixed[j] = mix_[L.global ? j : 0];
  }
  const float *x_in[3];
  if (!v.messages) {
    for (int j = 0; j < n_in; ++j) kernels::i2_norm(q, T, E, mixed[j], L.attn_norm[j], xin_[j]);
    for (int s = 0; s < 3; ++s) x_in[s] = xin_[L.global ? s : 0];
  } else {
    for (int s = 0; s < 3; ++s) {
      q.memcpy(blend_, mixed[s], row_bytes);
      kernels::i2_ctrl(q, T, E, d_.rank, blend_, msgs_[static_cast<size_t>(v.core) * kernels::kI2Streams + s], L.ctrl_down[s], L.ctrl_gain[s],
                       L.ctrl_forget[s], ctrl_scratch_);
      kernels::i2_norm(q, T, E, blend_, L.attn_norm[s], xin_[s]);
      x_in[s] = xin_[s];
    }
  }

  // the projections, the convolutions and clips, the cache, the attention
  kernels::I2AttnShape sh;
  sh.Hq = d_.Hq, sh.Hkv = d_.Hkv, sh.D = d_.D, sh.R = d_.R, sh.rel = d_.rel, sh.window = d_.window;
  sh.global = L.global, sh.ring = S.cells;
  const int kv_rows = d_.Hkv * d_.D + (L.global ? d_.Hkv * kernels::kI2Conv : 0);
  kernels::i2_q8_gemv(q, T, x_in[0], static_cast<size_t>(E), L.wq, 0, sh.q_cols(), E, qproj_, static_cast<size_t>(sh.q_cols()), 0);
  kernels::i2_q8_gemv(q, T, x_in[1], static_cast<size_t>(E), L.wk, 0, kv_rows, E, kproj_, static_cast<size_t>(sh.kv_cols()), 0);
  kernels::i2_q8_gemv(q, T, x_in[2], static_cast<size_t>(E), L.wv, 0, kv_rows, E, vproj_, static_cast<size_t>(sh.kv_cols()), 0);
  kernels::i2_attn_prep(q, sh, T, pos, qproj_, kproj_, vproj_, L.q_clip, L.rel_clip, L.k_conv, L.v_conv, S.hist_k, S.hist_v, S.k, S.v, qout_, rout_);
  kernels::i2_attn(q, sh, T, pos, qout_, rout_, qproj_, L.rel_table, S.k, S.v, att_, attn_scratch_);
  kernels::i2_q8_gemv(q, T, att_, static_cast<size_t>(QD), L.wo, 0, E, QD, oraw_, static_cast<size_t>(E), 0);
  kernels::i2_conv_fixed(q, T, pos, E, oraw_, L.attn_post_conv, S.hist_a, v.boundary ? nullptr : h, res_);
  kernels::i2_conv_store(q, T, pos, E, oraw_, S.hist_a);

  // the MLP's input
  if (v.boundary) ++nb;
  kernels::i2_rms(q, T, res_, E, resn_);
  for (int i = 0; i < nb; ++i) states[i] = blocks_[static_cast<size_t>(i)];
  states[nb] = resn_;
  float *const u_out[1] = {u_};
  kernels::i2_mix(q, T, E, 1, L.ffn_query, states, nb + 1, u_out);
  if (v.messages)
    kernels::i2_ctrl(q, T, E, d_.rank, u_, msgs_[static_cast<size_t>(v.core) * kernels::kI2Streams + 3], L.ctrl_down[3], L.ctrl_gain[3],
                     L.ctrl_forget[3], ctrl_scratch_);
  kernels::i2_norm(q, T, E, u_, L.ffn_norm, x_);

  // the router and the experts, then the residual
  kernels::i2_route(q, T, x_, L.router, L.router_bias, d_.experts, E, d_.topk, route_ids_, route_w_, route_scratch_);
  kernels::i2_experts(q, T, x_, route_ids_, route_w_, L.experts, L.expert_stride, L.type, E, d_.F, d_.topk, msum_, expert_scratch_);
  kernels::i2_conv_fixed(q, T, pos, E, msum_, L.ffn_post_conv, S.hist_m, res_, out);
  kernels::i2_conv_store(q, T, pos, E, msum_, S.hist_m);
}

void DeviceModel::forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) {
  check_call(*this, T, pos, n_out);
  for (int r = 0; r < T; ++r)
    if (ids[r] < 0 || ids[r] >= d_.vocab) throw std::runtime_error("inkling2: token id " + std::to_string(ids[r]) + " is outside the vocabulary");
  sycl::queue &q = dev_.compute();
  const int E = d_.E, mid_layer = d_.core_begin + d_.block, core = d_.core_end - d_.core_begin;
  const size_t row_bytes = static_cast<size_t>(T) * static_cast<size_t>(E) * sizeof(float);

  q.memcpy(ids_, ids, static_cast<size_t>(T) * sizeof(int32_t));
  int cur = 0, nb = 0, pre_nb = 0, mid_block = 0;
  kernels::i2_embed(q, T, ids_, embd_, embd_norm_, E, h_[cur]);
  for (const Visit &v : visits_) {
    if (v.layer == d_.core_begin) {
      if (v.pass == 0) {  // every pass starts from the prelude's output and its blocks
        q.memcpy(prelude_, h_[cur], row_bytes);
        pre_nb = nb;
      } else {
        // the pass's messages: every core layer's four streams from the previous pass's bank
        const float *const bank[2] = {bank_[0], bank_[1]};
        for (int c = 0; c < core; ++c)
          kernels::i2_mix(q, T, E, kernels::kI2Streams, layers_[static_cast<size_t>(d_.core_begin + c)].msg_query, bank, 2,
                          &msgs_[static_cast<size_t>(c) * kernels::kI2Streams]);
        q.memcpy(h_[cur], prelude_, row_bytes);
        nb = pre_nb;
      }
    }
    if (v.layer == mid_layer) mid_block = nb;  // this boundary visit puts RMS(its input) in blocks_[nb]
    if (taps)
      for (int k = 0; k < 3; ++k)
        if (v.visit == kTapVisits[k]) q.memcpy(taps_[k].data(), h_[cur], row_bytes);
    run_visit(v, T, pos, h_[cur], h_[cur ^ 1], nb);
    cur ^= 1;
    if (v.layer == d_.core_end - 1 && v.pass + 1 < d_.passes) {  // the bank of the next pass: layer 12's input, layer 17's output
      q.memcpy(bank_[0], blocks_[static_cast<size_t>(mid_block)], row_bytes);
      kernels::i2_rms(q, T, h_[cur], E, bank_[1]);
    }
  }

  // the head
  kernels::i2_rms(q, T, h_[cur], E, hn_);
  const float *states[kernels::kI2MixMaxStates];
  for (int i = 0; i < nb; ++i) states[i] = blocks_[static_cast<size_t>(i)];
  states[nb] = hn_;
  float *const u_out[1] = {u_};
  kernels::i2_mix(q, T, E, 1, out_query_, states, nb + 1, u_out);
  kernels::i2_norm(q, T, E, u_, out_norm_, xfin_);
  if (taps) q.memcpy(taps_[3].data(), xfin_, row_bytes);
  if (n_out > 0) {
    kernels::i2_head(q, n_out, xfin_ + static_cast<size_t>(T - n_out) * static_cast<size_t>(E), head_, d_.vocab, E, logits_);
    q.memcpy(logits, logits_, static_cast<size_t>(n_out) * static_cast<size_t>(d_.vocab) * sizeof(float));
  }
  q.wait_and_throw();
  if (taps) *taps = {taps_[0].data(), taps_[1].data(), taps_[2].data(), taps_[3].data(), T};
}

}  // namespace

std::unique_ptr<Model> Model::open(const std::string &basalt_path, const ModelOptions &opt) {
  if (opt.context < 1024) throw std::runtime_error("inkling2: the context takes 1,024 positions or more");
  if (opt.host_reference) return std::make_unique<HostModel>(basalt_path, opt);
  return std::make_unique<DeviceModel>(basalt_path, opt);
}

}  // namespace xenithium::arch::inkling2
