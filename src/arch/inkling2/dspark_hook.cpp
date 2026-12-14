// Xenithium · DSpark on the target's card (src/arch/inkling2/dspark_hook.hpp).
#include "dspark_hook.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

namespace xenithium::arch::inkling2 {
namespace {

// A tensor of `type` with GGUF dims {cols, rows} (rows = 1: a vector of cols).
const model::BasaltTensor &need(const model::BasaltFile &pack, const std::string &name, int type, int64_t rows, int64_t cols) {
  const model::BasaltTensor *t = pack.tensor(name);
  if (!t) throw std::runtime_error(pack.path() + ": no tensor " + name + " (DSpark)");
  if (t->type != type || t->row_elems() != cols || t->rows() != rows)
    throw std::runtime_error(pack.path() + ": " + name + " is not type " + std::to_string(type) + " [" + std::to_string(rows) + "][" +
                             std::to_string(cols) + "]");
  return *t;
}

DsparkTensorView bf16(const model::BasaltFile &pack, const std::string &name, int64_t rows, int64_t cols) {
  return {pack.tensor_data(need(pack, name, model::kBasaltTypeBf16, rows, cols)), ds::DType::BF16, rows, cols};
}

const float *f32(const model::BasaltFile &pack, const std::string &name, int64_t rows, int64_t cols) {
  return reinterpret_cast<const float *>(pack.tensor_data(need(pack, name, model::kBasaltTypeF32, rows, cols)));
}

}  // namespace

DsparkWeightsDesc bind_dspark(const model::BasaltFile &pack, const void *head_q8, int64_t vocab) {
  constexpr int64_t E = ds::kWidth;
  DsparkWeightsDesc w;
  w.fuse_weight = f32(pack, "dspark.fuse_weight", ds::kMixes, ds::kTaps);
  for (int l = 0; l < ds::kLayers; ++l) {
    const std::string b = "dspark.blk." + std::to_string(l) + ".";
    DsparkLayerDesc &L = w.layer[static_cast<size_t>(l)];
    L.wq = bf16(pack, b + "attn_q.weight", ds::kQ, E);
    L.wk = bf16(pack, b + "attn_k.weight", ds::kKV, E);
    L.wv = bf16(pack, b + "attn_v.weight", ds::kKV, E);
    L.wo = bf16(pack, b + "attn_output.weight", E, ds::kQ);
    L.gate = bf16(pack, b + "ffn_gate.weight", ds::kFfn, E);
    L.up = bf16(pack, b + "ffn_up.weight", ds::kFfn, E);
    L.down = bf16(pack, b + "ffn_down.weight", E, ds::kFfn);
    L.k_ctx = bf16(pack, b + "attn_k_ctx.weight", ds::kKV, E);
    L.v_ctx = bf16(pack, b + "attn_v_ctx.weight", ds::kKV, E);
    L.attn_norm = f32(pack, b + "attn_norm.weight", 1, E);
    L.post_norm = f32(pack, b + "post_attention_norm.weight", 1, E);
    L.dflare_norm = f32(pack, b + "dflare_norm.weight", 1, E);
    L.q_norm = f32(pack, b + "attn_q_norm.weight", 1, ds::kHeadDim);
    L.k_norm = f32(pack, b + "attn_k_norm.weight", 1, ds::kHeadDim);
    L.k_ctx_norm = f32(pack, b + "attn_k_ctx_norm.weight", 1, ds::kHeadDim);
  }
  w.norm = f32(pack, "dspark.norm.weight", 1, E);
  w.mask_embed = f32(pack, "dspark.mask_embed", 1, E);
  w.markov_dflare_norm = f32(pack, "dspark.markov.dflare_norm.weight", 1, E);
  w.rnn_w = bf16(pack, "dspark.markov.rnn.weight", ds::kRnn, ds::kRnnIn);
  w.rnn_b = f32(pack, "dspark.markov.rnn.bias", 1, ds::kRnn);
  w.out_w = bf16(pack, "dspark.markov.out.weight", E, ds::kRank);
  w.out_b = f32(pack, "dspark.markov.out.bias", 1, E);
  w.w1 = bf16(pack, "dspark.markov.w1.weight", vocab, ds::kRank);
  w.head = {head_q8, ds::DType::Q8_0, vocab, E};
  w.token_embd = bf16(pack, "token_embd.weight", vocab, E);
  w.token_embd_norm = f32(pack, "token_embd_norm.weight", 1, E);
  return w;
}

DsparkConfig dspark_config(const Model &target, DsparkBlockQuant quant, DsparkHeadMode head) {
  DsparkConfig c;
  c.context = target.context();
  c.n_vocab = target.vocab();
  c.block_quant = quant;
  c.head_mode = head;
  return c;
}

DsparkDeviceShared dspark_shared(const Model::DraftShare &s) {
  DsparkDeviceShared d;
  d.head = s.head_q8;
  d.head_type = ds::DType::Q8_0;
  d.token_embd = s.token_embd;
  d.token_embd_norm = s.token_embd_norm;
  return d;
}

DsparkHook::DsparkHook(Model &target, DsparkBlockQuant quant, DsparkHeadMode head) {
  const Model::DraftShare s = target.draft_share();
  q_ = static_cast<sycl::queue *>(s.queue);
  w_ = bind_dspark(target.pack(), s.host_head_q8, target.vocab());
  std::string err;
  if (!drafter_.init(*q_, w_, dspark_shared(s), dspark_config(target, quant, head), err)) throw std::runtime_error(err);
  rows_max_ = target.max_rows();
  taps_ = s.taps;
  tap_stride_ = s.tap_stride;
}

DsparkHook::~DsparkHook() = default;

void DsparkHook::commit(int64_t pos, const Taps &taps, int rows) {
  if (rows < 1 || rows > rows_max_ || taps.rows < rows) throw std::runtime_error("dspark: a commit of " + std::to_string(rows) + " rows");
  drafter_.rollback(pos);
  drafter_.commit(taps_, tap_stride_, rows, pos);
}

std::vector<int32_t> DsparkHook::draft(int32_t anchor, int64_t pos, int depth) {
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  if (!drafter_.draft(anchor, pos, std::clamp(depth, 1, ds::kMaxDrafts), last_, err)) {
    last_.n = 0;
    used_ = 0;
    return {};
  }
  used_ = last_.n;
  if (adaptive_) {
    policy_.observe_draft(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    used_ = policy_.choose(last_.conf.data(), last_.n, depth);
  }
  return {last_.ids.begin(), last_.ids.begin() + used_};
}

void DsparkHook::verified(int T, double seconds, int accepted) {
  if (!adaptive_) return;
  policy_.observe_verify(T, seconds);
  policy_.observe_accept(last_.conf.data(), std::min(used_, T - 1), accepted);
}

void DsparkHook::adapt_depth(Model &target) {
  const std::array<int32_t, kVerifyRowsMax> warm{};
  Taps taps;
  for (int T = 1; T <= kVerifyRowsMax; ++T) target.forward_retained(warm.data(), T, 0, T, &taps);  // records the graphs
  for (int T = 1; T <= kVerifyRowsMax; ++T) {
    const auto t0 = std::chrono::steady_clock::now();
    target.forward_retained(warm.data(), T, 0, T, &taps);
    policy_.observe_verify(T, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  target.reset();
  adaptive_ = true;
}

}  // namespace xenithium::arch::inkling2
