#include "layers.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;
using Store = model::DenseSpec::Store;

namespace {

// A raw tensor (bytes as stored) of exactly `bytes` bytes on card c.
const load::DeviceTensor &raw(const load::DenseStore &d, int c, const std::string &name, size_t bytes) {
  const auto &t = d.at(c, name);
  if (t.store != Store::raw) throw std::runtime_error("glm53: " + name + " must be raw (row-major) in the dense plan: the kernel reads it as stored");
  if (t.bytes != bytes)
    throw std::runtime_error("glm53: " + name + " holds " + std::to_string(t.bytes) + " bytes on card " + std::to_string(c) + ", want " + std::to_string(bytes));
  return t;
}
template <typename T>
const T *as(const load::DeviceTensor &t) {
  return reinterpret_cast<const T *>(t.ptr);
}
const float *f32(const load::DenseStore &d, int c, const std::string &name, size_t n) { return as<float>(raw(d, c, name, n * 4)); }

// A packed matrix (i8 or bf16) of n rows (padded to 16) and k columns on card c.
k::DenseWeights mat(const load::DenseStore &d, int c, const std::string &name, int n, int k) {
  const auto w = d.at(c, name).dense();
  if (w.n != n || w.k != k)
    throw std::runtime_error("glm53: " + name + " is " + std::to_string(w.n) + " x " + std::to_string(w.k) + " on card " + std::to_string(c) + ", want " +
                             std::to_string(n) + " x " + std::to_string(k));
  return w;
}

// KDA's lr matrix: a = [f_a | g_a] and b = this card's beta rows, both packed bf16, into one packed bf16 matrix of n rows
// at dst. The packed layout (pack.hpp dense_offset) is group-major: block (128-k group g, 16-row tile t) at
// (g x tiles + t) x 4096 bytes. So per group: a's tiles, then b's tiles, then zero tiles up to n.
k::DenseWeights join_lr(sycl::queue &q, const k::DenseWeights &a, const k::DenseWeights &b, int n, void *dst) {
  constexpr size_t kBlock = static_cast<size_t>(k::kDenseCalls) * k::kDenseCallElems * 2;
  if (a.kind != k::DenseKind::bf16 || b.kind != k::DenseKind::bf16 || a.k != b.k || a.k % 128 || a.n + b.n > n || n % 16)
    throw std::runtime_error("glm53 kda: f_a | g_a and beta must be bf16 matrices over the same whole 128-k groups, at most lr_n rows together");
  const int ta = a.n / 16, tb = b.n / 16, td = n / 16, groups = a.k / 128;
  auto *out = static_cast<uint8_t *>(dst);
  const auto *pa = static_cast<const uint8_t *>(a.w);
  const auto *pb = static_cast<const uint8_t *>(b.w);
  q.memset(out, 0, static_cast<size_t>(td) * groups * kBlock);
  for (int g = 0; g < groups; ++g) {
    q.memcpy(out + static_cast<size_t>(g) * td * kBlock, pa + static_cast<size_t>(g) * ta * kBlock, static_cast<size_t>(ta) * kBlock);
    q.memcpy(out + (static_cast<size_t>(g) * td + ta) * kBlock, pb + static_cast<size_t>(g) * tb * kBlock, static_cast<size_t>(tb) * kBlock);
  }
  k::DenseWeights w;
  w.w = dst;
  w.kind = k::DenseKind::bf16;
  w.n = n;
  w.k = a.k;
  return w;
}

}  // namespace

MhcSet MhcSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MhcSet m;
  m.shape.hidden = cfg.hidden;
  m.shape.streams = cfg.hc;
  m.shape.sinkhorn = cfg.hc_sinkhorn;
  m.shape.eps = static_cast<float>(cfg.hc_eps);
  m.shape.norm_eps = static_cast<float>(cfg.rms_eps);
  m.shape.rows_cap = k::kStepRows32;
  if (cfg.hc != k::kMhcStreams || cfg.hc_mixes() != k::kMhcMixes || m.shape.width() % k::kMhcKChunk)
    throw std::runtime_error("glm53 mhc: the kernel runs 4 streams (24 mixes) of a width that is a multiple of 512");
  const size_t fn_bytes = static_cast<size_t>(k::kMhcMixes) * m.shape.width() * 2;
  for (auto *v : {&m.attn, &m.ffn}) v->assign(static_cast<size_t>(cards), std::vector<k::MhcWeights>(static_cast<size_t>(cfg.layers)));
  for (auto *v : {&m.attn_norm, &m.ffn_norm}) v->assign(static_cast<size_t>(cards), std::vector<const float *>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c)
    for (int l = 0; l < cfg.layers; ++l) {
      auto weights = [&](const std::string &p) {
        k::MhcWeights w;
        w.fn = as<k::mhc_bf16>(raw(dense, c, block_name(l, p + "fn.weight"), fn_bytes));
        w.base = f32(dense, c, block_name(l, p + "base.weight"), k::kMhcMixes);
        w.scale = f32(dense, c, block_name(l, p + "scale.weight"), 3);
        return w;
      };
      const size_t C = static_cast<size_t>(c), L = static_cast<size_t>(l);
      m.attn[C][L] = weights("hc_attn_");
      m.ffn[C][L] = weights("hc_ffn_");
      m.attn_norm[C][L] = f32(dense, c, block_name(l, "attn_norm.weight"), static_cast<size_t>(cfg.hidden));
      m.ffn_norm[C][L] = f32(dense, c, block_name(l, "ffn_norm.weight"), static_cast<size_t>(cfg.hidden));
    }
  return m;
}

KdaSet KdaSet::from(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int cards, const SetAlloc &alloc) {
  KdaSet s;
  const KdaDims d = cfg.kda_dims();
  s.shape.hidden = d.hidden;
  s.shape.heads = d.heads;
  s.shape.dim = d.dim;
  s.shape.taps = d.taps;
  s.shape.rank = d.rank;
  s.shape.gate_lower_bound = d.gate_lower_bound;
  s.shape.cards = cards;
  s.shape.rows_cap = k::kStepRows32;
  for (int l = 0; l < cfg.layers; ++l)
    if (!cfg.is_mla(l)) s.layers.push_back(l);
  s.w.assign(static_cast<size_t>(cards), std::vector<k::KdaWeights>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c) {
    const k::KdaShape sh = s.shape_of(c);
    const int H = sh.hidden, W = sh.width();
    auto &q = fab.compute(static_cast<size_t>(c));
    for (int l : s.layers) {
      auto B = [&](const char *rest) { return block_name(l, rest); };
      k::KdaWeights w;
      w.qkv = mat(dense, c, B("attn_q.weight"), sh.qkv_n(), H);
      const k::DenseWeights fg = mat(dense, c, B("ssm_f_a.weight"), 2 * sh.rank, H);
      const k::DenseWeights beta = mat(dense, c, B("ssm_beta.weight"), (sh.hc() + 15) / 16 * 16, H);
      w.lr = join_lr(q, fg, beta, sh.lr_n(), alloc(c, static_cast<size_t>(sh.lr_n()) * H * 2));
      const size_t fb_bytes = static_cast<size_t>(W) * sh.rank * 2;
      w.fb = as<k::kda_bf16>(raw(dense, c, B("ssm_f_b.weight"), fb_bytes));
      w.gb = as<k::kda_bf16>(raw(dense, c, B("ssm_g_b.weight"), fb_bytes));
      w.out = mat(dense, c, B("attn_output.weight"), H, W);
      // conv q | k | v of this card, each [width][taps] fp32, into one [3 width][taps]
      const size_t conv_bytes = static_cast<size_t>(W) * sh.taps * 4;
      auto *conv = static_cast<uint8_t *>(alloc(c, 3 * conv_bytes));
      int part = 0;
      for (const char *n : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"})
        q.memcpy(conv + conv_bytes * part++, raw(dense, c, B(n), conv_bytes).ptr, conv_bytes);
      w.conv = reinterpret_cast<const float *>(conv);
      w.a = f32(dense, c, B("ssm_a"), static_cast<size_t>(sh.hc()));
      w.dt_bias = f32(dense, c, B("ssm_dt.bias"), static_cast<size_t>(W));
      w.norm = f32(dense, c, B("ssm_norm.weight"), static_cast<size_t>(sh.dim));
      s.w[static_cast<size_t>(c)][static_cast<size_t>(l)] = w;
    }
    q.wait();
  }
  return s;
}

MlaSet MlaSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MlaSet s;
  const MlaDims d = cfg.mla_dims();
  s.shape.hidden = d.hidden;
  s.shape.heads = d.heads;
  s.shape.q_rank = d.q_rank;
  s.shape.latent = d.latent;
  s.shape.qk_dim = d.qk_dim;
  s.shape.idx_heads = d.idx_heads;
  s.shape.idx_dim = d.idx_dim;
  s.shape.idx_topk = d.idx_topk;
  s.shape.idx_pool = d.idx_pool;
  s.shape.cards = cards;
  s.shape.rows_cap = k::kStepRows32;
  s.shape.eps = static_cast<float>(cfg.rms_eps);
  for (int l = 0; l < cfg.layers; ++l)
    if (cfg.is_mla(l)) s.layers.push_back(l);
  s.w.assign(static_cast<size_t>(cards), std::vector<k::MlaWeights>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c) {
    const k::MlaShape sh = s.shape_of(c);
    const int H = sh.hidden, hq = sh.hq(), K = sh.latent, D = sh.qk_dim;
    for (int l : s.layers) {
      auto B = [&](const char *rest) { return block_name(l, rest); };
      k::MlaWeights w;
      w.a = mat(dense, c, B("attn_q_a.weight"), sh.a_n(), H);
      w.ia = mat(dense, c, B("indexer.attn_k.weight"), sh.ia_n(), H);
      w.qb = mat(dense, c, B("attn_q_b.weight"), sh.q_n(), sh.q_rank);
      w.iqb = mat(dense, c, B("indexer.attn_q_b.weight"), sh.iq_n(), sh.q_rank);
      // attn_k_b / attn_v_b: raw bf16 [hq][..][..] (header: bf16 = scale null)
      const size_t head_bytes = static_cast<size_t>(hq) * K * D * 2;
      w.kb = {raw(dense, c, B("attn_k_b.weight"), head_bytes).ptr, nullptr, k::DenseKind::bf16, K, D};
      w.vb = {raw(dense, c, B("attn_v_b.weight"), head_bytes).ptr, nullptr, k::DenseKind::bf16, D, K};
      w.o = mat(dense, c, B("attn_output.weight"), H, sh.o_k());
      w.q_norm = f32(dense, c, B("attn_q_a_norm.weight"), static_cast<size_t>(sh.q_rank));
      w.kv_norm = f32(dense, c, B("attn_kv_a_norm.weight"), static_cast<size_t>(K));
      w.ik_w = f32(dense, c, B("indexer.k_norm.weight"), static_cast<size_t>(sh.idx_dim));
      w.ik_b = f32(dense, c, B("indexer.k_norm.bias"), static_cast<size_t>(sh.idx_dim));
      w.ape = f32(dense, c, B("indexer_compressor_ape.weight"), static_cast<size_t>(sh.idx_pool) * sh.idx_dim);
      s.w[static_cast<size_t>(c)][static_cast<size_t>(l)] = w;
    }
  }
  return s;
}

}  // namespace xenithium::arch::glm53
