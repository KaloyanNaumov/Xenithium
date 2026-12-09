// Xenithium · glm53 MTP drafter on the cards (block 45, one residual stream). Semantics, the sidecar and the API:
// xenithium/arch/glm53/mtp_drafter.hpp. The MLA and MoE launches are the trunk's kernels (mla_decode, moe_decode) on a
// one-layer MlaSet / MoeSet built from the sidecar's dense store; the norms, the e | h join and the residual adds are the
// small launches below.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include <sycl/sycl.hpp>

#include "head.hpp"
#include "layers.hpp"
#include "moe.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/kernels/attention/mla.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kRows = k::kStepRows32;  // rows of every step buffer (the kernels' row shapes read up to that many)
constexpr int kMaxRows = kMtpStepRows;  // rows of one drafter step

// s = x (+ y, rounded to bf16 as the stored stream); sum (may be null) = s; out = bf16(rmsnorm(s) x w), row r at
// out + r x out_ld. One work-group per row.
sycl::event add_norm(sycl::queue &q, int rows, int hidden, const bf16 *x, const bf16 *y, bf16 *sum, const float *w, float eps, bf16 *out, int out_ld) {
  constexpr int kWg = 256;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
    const size_t base = static_cast<size_t>(r) * hidden;
    auto val = [&](int i) {
      float s = static_cast<float>(x[base + i]);
      if (y) s = static_cast<float>(bf16(s + static_cast<float>(y[base + i])));
      return s;
    };
    float ss = 0.f;
    for (int i = t; i < hidden; i += kWg) {
      const float v = val(i);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float scale = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int i = t; i < hidden; i += kWg) {
      const float v = val(i);
      if (sum) sum[base + i] = bf16(v);
      out[static_cast<size_t>(r) * out_ld + i] = bf16(v * scale * w[i]);
    }
  });
}

sycl::event to_bf16(sycl::queue &q, size_t n, const float *f, bf16 *x) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] = bf16(f[i]); });
}

// The sidecar's dense tensors, placed as the trunk places an MLA + MoE layer (arch.cpp dense_plan); the nextn tensors
// on every card.
std::vector<model::DenseSpec> sidecar_plan(const model::Checkpoint &ck) {
  using S = model::DenseSpec;
  using model::Component;
  const S::Store mat = model::DeployParams{}.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  const auto R = S::Split::replicate, ROWS = S::Split::rows, COLS = S::Split::cols;
  const auto RAW = S::Store::raw, BF = S::Store::bf16;
  std::vector<S> out;
  auto B = [](const char *rest) { return block_name(kMtpLayer, rest); };
  auto need = [&](const std::string &name) {
    if (!ck.find(name)) throw std::runtime_error("glm53 mtp: the sidecar has no " + name);
    return name;
  };
  auto add = [&](const char *rest, S::Split split, S::Store store, Component comp, std::initializer_list<const char *> append = {}) {
    S sp;
    sp.name = need(B(rest));
    sp.split = split;
    sp.store = store;
    sp.comp = comp;
    sp.layer = kMtpLayer;
    for (const char *a : append) sp.append.push_back(need(B(a)));
    out.push_back(std::move(sp));
  };
  const auto A = Component::attention;
  add("nextn.eh_proj.weight", R, mat, Component::other);
  for (const char *n : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight", "attn_norm.weight", "ffn_norm.weight"})
    add(n, R, RAW, Component::norm);
  add("attn_q_a.weight", R, mat, A, {"attn_kv_a_mqa.weight"});
  add("attn_q_a_norm.weight", R, RAW, A);
  add("attn_kv_a_norm.weight", R, RAW, A);
  add("attn_q_b.weight", ROWS, mat, A);
  add("attn_k_b.weight", ROWS, RAW, A);
  add("attn_v_b.weight", ROWS, RAW, A);
  add("attn_output.weight", COLS, mat, A);
  add("indexer.attn_q_b.weight", R, BF, A);
  add("indexer.attn_k.weight", R, BF, A, {"indexer_compressor_gate.weight", "indexer.proj.weight"});
  add("indexer.k_norm.weight", R, RAW, A);
  add("indexer.k_norm.bias", R, RAW, A);
  add("indexer_compressor_ape.weight", R, RAW, A);
  add("ffn_gate_inp.weight", R, BF, Component::router);
  add("exp_probs_b.bias", R, RAW, Component::router);
  add("ffn_gate_shexp.weight", R, mat, Component::shared_expert, {"ffn_up_shexp.weight"});
  add("ffn_down_shexp.weight", R, mat, Component::shared_expert);
  return out;
}

// The trunk's config with block 45 as its one layer that the sets read: an MLA layer, MoE slot 0.
Config block_config(const Config &trunk) {
  Config c = trunk;
  c.layers = kMtpLayer + 1;
  c.dense_layers = kMtpLayer;
  c.mla.assign(static_cast<size_t>(c.layers), false);
  c.mla[static_cast<size_t>(kMtpLayer)] = true;
  return c;
}

}  // namespace

struct GlmMtpDrafter::Impl {
  struct Card {
    std::vector<void *> mem;
    size_t bytes = 0;
    bf16 *e = nullptr, *h = nullptr;      // [kRows][hidden]: the pass's embedding and hidden rows
    bf16 *eh = nullptr;                   // [kRows][2 hidden]: enorm(e) | hnorm(h)
    float *f = nullptr;                   // [kRows][hidden]: eh_proj's output
    bf16 *x0 = nullptr, *x1 = nullptr, *x2 = nullptr;  // [kRows][hidden]: the stream after eh_proj, the attention, the MoE
    bf16 *xn = nullptr, *y = nullptr;     // [kRows][hidden]: a block's normed input, its output
    int32_t *posw = nullptr;              // the position of row 0
    uint32_t *err = nullptr;              // the wires' error words: [0] pw, [16] mw
    const float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    k::DenseWeights ehw;
    k::PairWire pw;
    k::MoeWire mw;
    k::MlaScratch lsc;
    k::MlaCache lc;
    k::MoeScratch msc;
    const uint8_t **tab = nullptr;
    uint8_t *cold = nullptr;
  };

  Fabric &fab;
  Head &head;
  Config cfg;  // block_config
  int nc = 0, H = 0;
  int64_t cap = 0, vocab = 0;
  float eps = 0;
  model::Checkpoint ck;
  load::DenseStore dense;
  std::unique_ptr<common::IqExpertStore> experts;
  MlaSet mla;
  MoeSet moe;
  const uint16_t *embed = nullptr;  // the trunk's host table [vocab][hidden] bf16
  std::vector<Card> cards;
  uint16_t *pin_e = nullptr, *pin_h = nullptr;  // pinned host [kMaxRows][hidden]
  int32_t *pin_pos = nullptr;
  int64_t pos = 0;   // the next pass's position
  int64_t ring_pos[k::kMlaRing];  // the position whose index row each ring row holds (position % kMlaRing); -1 = none
  int pair_parity = 0, moe_parity = 0, last_rows = 1;
  int32_t last_draft = -1;  // the last pass's last pick; -1 before the first pass and after reset / rollback

  Impl(Fabric &fab_, const load::DenseStore &trunk, Head &head_, const Config &trunk_cfg, const std::string &dir, const MtpDrafterOptions &opt);
  ~Impl();
  void release_all();
  void set_token(int row, int32_t id) const {
    if (id < 0 || id >= vocab) throw std::invalid_argument("glm53 mtp: token id " + std::to_string(id));
    std::memcpy(pin_e + static_cast<size_t>(row) * H, embed + static_cast<size_t>(id) * H, static_cast<size_t>(H) * 2);
  }
  std::vector<int32_t> pass(int rows, int head_row, bool pick = true);
};

GlmMtpDrafter::Impl::Impl(Fabric &fab_, const load::DenseStore &trunk, Head &head_, const Config &trunk_cfg, const std::string &dir, const MtpDrafterOptions &opt)
    : fab(fab_), head(head_), cfg(block_config(trunk_cfg)), ck(model::Checkpoint::open(dir, false)), dense(fab_) {
  struct Guard {  // a throw below: the buffers taken so far go back
    Impl *p;
    ~Guard() {
      if (p) p->release_all();
    }
  } guard{this};
  std::fill(std::begin(ring_pos), std::end(ring_pos), int64_t{-1});
  if (trunk_cfg.layers != kMtpLayer) throw std::runtime_error("glm53 mtp: the MTP block is block " + std::to_string(kMtpLayer) + ", the trunk has " + std::to_string(trunk_cfg.layers) + " layers");
  nc = static_cast<int>(fab.size());
  H = cfg.hidden;
  vocab = cfg.vocab;
  eps = static_cast<float>(cfg.rms_eps);
  cap = std::max<int64_t>(k::kMlaPage, (static_cast<int64_t>(opt.context) + k::kMlaPage - 1) / k::kMlaPage * k::kMlaPage);
  const auto &emb = trunk.at(0, "token_embd.weight");
  if (emb.bytes != static_cast<size_t>(vocab) * H * 2) throw std::runtime_error("glm53 mtp: the trunk's token_embd must be bf16 [vocab][hidden] on the host");
  embed = reinterpret_cast<const uint16_t *>(emb.ptr);

  dense.load(ck, sidecar_plan(ck), opt.threads);
  mla = MlaSet::from(dense, cfg, nc);
  moe = MoeSet::from(dense, cfg, nc);
  const int E = cfg.experts;
  common::IqStoreConfig sc;
  sc.first_layer = kMtpLayer, sc.layers = 1, sc.experts = E, sc.hidden = H, sc.inter = cfg.moe_inter, sc.cards = nc;
  experts = std::make_unique<common::IqExpertStore>(fab, sc);
  common::IqStoreOptions so;
  so.model_dir = dir;
  so.threads = opt.threads;
  so.populate = false;
  experts->load(so);
  if (experts->hot_count(0) != E)
    throw std::runtime_error("glm53 mtp: " + std::to_string(experts->hot_count(0)) + " of " + std::to_string(E) + " routed experts fit in VRAM; the drafter needs all");
  if (experts->layout(0).inter_c() != moe.shape.inter_local()) throw std::runtime_error("glm53 mtp: the XIQ card blobs do not split the inner size as the MoE shape does");

  pin_e = static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(kMaxRows) * H * 2));
  pin_h = static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(kMaxRows) * H * 2));
  pin_pos = static_cast<int32_t *>(fab.alloc_host(4096));
  const size_t R = static_cast<size_t>(kRows), Hs = static_cast<size_t>(H), P = static_cast<size_t>(cap / k::kMlaPage);
  cards.resize(static_cast<size_t>(nc));
  for (int c = 0; c < nc; ++c) {
    Card &K = cards[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    auto dev = [&](size_t bytes) {
      bytes = std::max<size_t>(bytes, 64);
      void *ptr = fab.alloc(static_cast<size_t>(c), bytes);
      q.memset(ptr, 0, bytes);
      K.mem.push_back(ptr);
      K.bytes += bytes;
      return ptr;
    };
    auto vec = [&](const char *rest) {
      const auto &t = dense.at(c, block_name(kMtpLayer, rest));
      if (t.bytes != Hs * 4) throw std::runtime_error(std::string("glm53 mtp: ") + rest + " must be fp32 [hidden]");
      return reinterpret_cast<const float *>(t.ptr);
    };
    K.enorm = vec("nextn.enorm.weight"), K.hnorm = vec("nextn.hnorm.weight"), K.head_norm = vec("nextn.shared_head_norm.weight");
    K.attn_norm = vec("attn_norm.weight"), K.ffn_norm = vec("ffn_norm.weight");
    K.ehw = dense.at(c, block_name(kMtpLayer, "nextn.eh_proj.weight")).dense();
    if (K.ehw.n != H || K.ehw.k != 2 * H) throw std::runtime_error("glm53 mtp: nextn.eh_proj must be [hidden][2 hidden]");
    K.e = static_cast<bf16 *>(dev(R * Hs * 2)), K.h = static_cast<bf16 *>(dev(R * Hs * 2)), K.eh = static_cast<bf16 *>(dev(R * Hs * 4));
    K.f = static_cast<float *>(dev(R * Hs * 4));
    K.x0 = static_cast<bf16 *>(dev(R * Hs * 2)), K.x1 = static_cast<bf16 *>(dev(R * Hs * 2)), K.x2 = static_cast<bf16 *>(dev(R * Hs * 2));
    K.xn = static_cast<bf16 *>(dev(R * Hs * 2)), K.y = static_cast<bf16 *>(dev(R * Hs * 2));
    K.posw = static_cast<int32_t *>(dev(64));
    K.err = static_cast<uint32_t *>(dev(256));
    K.pw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_wire_words(H, nc) * 4));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;
    // the MLA cache of one sequence (the identity page table) and the scratch, as the trunk's (model.cpp)
    const auto lsh = mla.shape_of(c);
    {
      std::vector<int32_t> ident(P);
      for (size_t i = 0; i < P; ++i) ident[i] = static_cast<int32_t>(i);
      auto *pages = static_cast<int32_t *>(dev(P * 4));
      q.memcpy(pages, ident.data(), P * 4).wait();
      K.lc.pages = pages;
    }
    K.lc.lat = static_cast<bf16 *>(dev(P * k::mla_page_lat_elems() * 2));
    K.lc.kc = static_cast<bf16 *>(dev(P * k::mla_page_kc_elems() * 2));
    K.lc.ring = static_cast<bf16 *>(dev(16 * 256 * 2));
    K.lc.max_tokens = static_cast<int>(cap);
    K.lc.slot_pages = 0;
    auto &ls = K.lsc;
    ls.ya = static_cast<float *>(dev(R * lsh.a_n() * 4));
    ls.yi = static_cast<float *>(dev(R * lsh.ia_n() * 4));
    ls.qr = static_cast<bf16 *>(dev(R * lsh.q_rank * 2));
    ls.yq = static_cast<float *>(dev(R * lsh.q_n() * 4));
    ls.yiq = static_cast<float *>(dev(R * lsh.iq_n() * 4));
    ls.qabs = static_cast<bf16 *>(dev(R * lsh.hq() * lsh.latent * 2));
    ls.kg = static_cast<bf16 *>(dev(R * 2 * lsh.idx_dim * 2));
    ls.iw = static_cast<float *>(dev(R * lsh.idx_heads * 4));
    ls.nblk = static_cast<int32_t *>(dev(R * 4));
    ls.score = static_cast<uint32_t *>(dev(k::mla_score_words(static_cast<int>(cap), kRows) * 4));
    ls.cand_key = static_cast<uint32_t *>(dev(R * 16 * 512 * 4));
    ls.cand_id = static_cast<int32_t *>(dev(R * 16 * 512 * 4));
    ls.cand_n = static_cast<int32_t *>(dev(R * 16 * 4));
    ls.sel = static_cast<int32_t *>(dev(R * 512 * 4));
    ls.sel_n = static_cast<int32_t *>(dev(R * 4));
    ls.part = static_cast<float *>(dev(k::mla_part_floats(lsh, kRows) * 4));
    ls.ol = static_cast<bf16 *>(dev(R * lsh.hq() * lsh.latent * 2));
    ls.attn = static_cast<bf16 *>(dev(R * lsh.o_k() * 2));
    ls.partial = static_cast<float *>(dev(R * Hs * 4));
    // MoE: every expert hot
    const auto msh = moe.shape_of(c);
    k::MoeWeights &mw = moe.w[static_cast<size_t>(c)][0];
    K.msc.logits = static_cast<float *>(dev(R * mw.router.n * 4));
    K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
    K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
    K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
    K.mw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::moe_wire_words(msh) * 4));
    K.mem.push_back(K.mw.inbox);
    K.mw.error = K.err + 16;
    std::vector<const uint8_t *> t(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) t[static_cast<size_t>(e)] = experts->card_blob(0, e, c);
    K.tab = static_cast<const uint8_t **>(dev(t.size() * 8));
    K.cold = static_cast<uint8_t *>(dev(std::max<size_t>(t.size(), 4096)));
    q.memcpy(K.tab, t.data(), t.size() * 8).wait();
    mw.blobs = K.tab;
    mw.cold = K.cold;
    mw.iq = experts->layout(0);
    q.wait();
  }
  k::WireQuad pq, mq;  // TP4: the four-card wires name every card's inbox (comm/wire.hpp)
  for (int c = 0; c < nc && nc == 4; ++c) pq.inbox[static_cast<size_t>(c)] = cards[static_cast<size_t>(c)].pw.inbox, mq.inbox[static_cast<size_t>(c)] = cards[static_cast<size_t>(c)].mw.inbox;
  for (int c = 0; c < nc; ++c) {
    Card &K = cards[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    if (nc == 4) {
      K.pw.quad = pq, K.mw.quad = mq;
      K.pw.quad.card = K.mw.quad.card = c;
    } else {
      K.pw.peer_inbox = cards[static_cast<size_t>(c ^ 1)].pw.inbox;
      K.mw.peer_inbox = cards[static_cast<size_t>(c ^ 1)].mw.inbox;
    }
    k::pair_wire_init(q, H, K.pw.inbox, nc).wait();
    k::moe_wire_init(q, moe.shape_of(c), K.mw.inbox).wait();
  }
  guard.p = nullptr;
}

void GlmMtpDrafter::Impl::release_all() {
  for (size_t c = 0; c < cards.size(); ++c) {
    try {
      fab.compute(c).wait();
    } catch (...) {
    }
  }
  experts.reset();
  for (Card &K : cards) {
    for (void *ptr : K.mem) fab.release(ptr);
    K.mem.clear();
  }
  for (void *ptr : {static_cast<void *>(pin_e), static_cast<void *>(pin_h), static_cast<void *>(pin_pos)})
    if (ptr) fab.release(ptr);
  pin_e = pin_h = nullptr, pin_pos = nullptr;
}

GlmMtpDrafter::Impl::~Impl() { release_all(); }

// One step of `rows` rows at positions pos .. pos + rows - 1. pin_e holds the rows' embeddings; the hidden rows come from
// pin_h (head_row < 0), or from the rows head_row .. head_row + rows - 1 of the head's `out` on each card (the trunk's
// normed hidden, or the last pass's). Every card's launches of a block are queued before the next block's (the wires'
// mailbox waits find the partner's launch queued). Waits for the picks. pick false: no lm_head and no picks (a pass that
// only fills the cache); it waits for the cards and returns no tokens.
std::vector<int32_t> GlmMtpDrafter::Impl::pass(int rows, int head_row, bool pick) {
  if (pos + rows > cap) throw std::runtime_error("glm53 mtp: position " + std::to_string(pos + rows) + " is past the drafter's context " + std::to_string(cap));
  const size_t row_bytes = static_cast<size_t>(H) * 2, cs_rows = static_cast<size_t>(rows);
  pin_pos[0] = static_cast<int32_t>(pos);
  if (pos == 0) std::memset(pin_e, 0, row_bytes);  // position 0 has no token input (the reference masks its embedding)
  k::MlaStep st;
  st.pos_bound = static_cast<int>(std::min<int64_t>(cap, (pos + rows + k::kMlaPage - 1) / k::kMlaPage * k::kMlaPage));
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    q.memcpy(K.e, pin_e, cs_rows * row_bytes);
    if (head_row >= 0) q.memcpy(K.h, head.card(c).out + static_cast<size_t>(head_row) * H, cs_rows * row_bytes);
    else q.memcpy(K.h, pin_h, cs_rows * row_bytes);
    q.memcpy(K.posw, pin_pos, 4);
    add_norm(q, rows, H, K.e, nullptr, nullptr, K.enorm, eps, K.eh, 2 * H);
    add_norm(q, rows, H, K.h, nullptr, nullptr, K.hnorm, eps, K.eh + H, 2 * H);
    k::dense_gemm(q, rows, K.eh, K.ehw, K.f);
    to_bf16(q, cs_rows * H, K.f, K.x0);
    add_norm(q, rows, H, K.x0, nullptr, nullptr, K.attn_norm, eps, K.xn, H);
    st.pos = K.posw;
    k::mla_decode(q, mla.shape_of(c), rows, K.xn, mla.w[static_cast<size_t>(c)][static_cast<size_t>(kMtpLayer)], K.lc, st, K.lsc, &K.pw, pair_parity, K.y);
  }
  pair_parity ^= 1;
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    add_norm(q, rows, H, K.x0, K.y, K.x1, K.ffn_norm, eps, K.xn, H);
    k::moe_decode(q, moe.shape_of(c), rows, K.xn, moe.w[static_cast<size_t>(c)][0], K.msc, &K.mw, moe_parity, K.y);
  }
  moe_parity ^= 1;
  for (int c = 0; c < nc; ++c) {
    Card &K = cards[static_cast<size_t>(c)];
    add_norm(fab.compute(static_cast<size_t>(c)), rows, H, K.x1, K.y, K.x2, K.head_norm, eps, head.card(c).out, H);
  }
  if (pick) head.lm_pick(rows);
  head.wait();
  for (int c = 0; c < nc; ++c) {
    uint32_t e[17] = {};
    fab.compute(static_cast<size_t>(c)).memcpy(e, cards[static_cast<size_t>(c)].err, sizeof e).wait();
    if (e[0] | e[16] | head.wire_error(c)) throw std::runtime_error("glm53 mtp: a mailbox wait timed out on card " + std::to_string(c));
  }
  for (int r = 0; r < rows; ++r) ring_pos[(pos + r) % k::kMlaRing] = pos + r;
  pos += rows;
  last_rows = rows;
  last_draft = -1;
  if (!pick) return {};
  std::vector<int32_t> picks = head.tokens(0, rows);
  last_draft = picks.back();
  return picks;
}

GlmMtpDrafter::GlmMtpDrafter(Fabric &fab, const load::DenseStore &trunk, Head &head, const Config &cfg, const std::string &sidecar_dir, const MtpDrafterOptions &opt)
    : p_(std::make_unique<Impl>(fab, trunk, head, cfg, sidecar_dir, opt)) {}

GlmMtpDrafter::~GlmMtpDrafter() = default;

void GlmMtpDrafter::reset() {
  p_->pos = 0, p_->last_draft = -1;
  std::fill(std::begin(p_->ring_pos), std::end(p_->ring_pos), int64_t{-1});
}

int64_t GlmMtpDrafter::position() const { return p_->pos; }

void GlmMtpDrafter::rollback(int64_t pos) {
  if (pos < 0 || pos > p_->pos) throw std::invalid_argument("glm53 mtp: rollback to " + std::to_string(pos) + " outside [0, " + std::to_string(p_->pos) + "]");
  // mla.hpp: the ring holds the raw index rows of a slot's last 16 positions. A restart inside a pool reads the pool's
  // earlier rows from it: each must still be the row of its position.
  for (int64_t t = pos / k::kMlaPool * k::kMlaPool; t < pos; ++t)
    if (p_->ring_pos[t % k::kMlaRing] != t)
      throw std::invalid_argument("glm53 mtp: rollback to " + std::to_string(pos) + ": the index row of position " + std::to_string(t) +
                                  " is no longer in the ring; go back to position " + std::to_string(pos / k::kMlaPool * k::kMlaPool) + " and run its passes again");
  p_->pos = pos, p_->last_draft = -1;
}

std::vector<int32_t> GlmMtpDrafter::draft_rows(const uint16_t *hidden, const int32_t *token_ids, int64_t pos, int rows) {
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("glm53 mtp: rows 1.." + std::to_string(kMaxRows));
  if (pos != p_->pos) throw std::invalid_argument("glm53 mtp: a pass at position " + std::to_string(pos) + ", the cache is at " + std::to_string(p_->pos) + " (rollback first)");
  for (int r = 0; r < rows; ++r) p_->set_token(r, token_ids[r]);
  std::memcpy(p_->pin_h, hidden, static_cast<size_t>(rows) * p_->H * 2);
  return p_->pass(rows, -1);
}

std::vector<int32_t> GlmMtpDrafter::draft_rows_head(int first_row, const int32_t *token_ids, int64_t pos, int rows, bool pick) {
  if (rows < 1 || rows > kMaxRows || first_row < 0 || first_row + rows > kRows)
    throw std::invalid_argument("glm53 mtp: 1.." + std::to_string(kMaxRows) + " head rows inside 0.." + std::to_string(kRows - 1));
  if (pos != p_->pos) throw std::invalid_argument("glm53 mtp: a pass at position " + std::to_string(pos) + ", the cache is at " + std::to_string(p_->pos) + " (rollback first)");
  for (int r = 0; r < rows; ++r) p_->set_token(r, token_ids[r]);
  return p_->pass(rows, first_row, pick);
}

std::vector<int32_t> GlmMtpDrafter::draft_chain(int k_) {
  std::vector<int32_t> out;
  int32_t tok = p_->last_draft;
  if (k_ > 0 && tok < 0) throw std::invalid_argument("glm53 mtp: draft_chain needs a pass before it");
  while (static_cast<int>(out.size()) < k_) {
    p_->set_token(0, tok);
    out.push_back(tok = p_->pass(1, p_->last_rows - 1)[0]);
  }
  return out;
}

int32_t GlmMtpDrafter::draft_step(const uint16_t *hidden, int32_t token_id, int64_t pos) { return draft_rows(hidden, &token_id, pos, 1)[0]; }

std::vector<int32_t> GlmMtpDrafter::draft_k(const uint16_t *hidden, int32_t token_id, int64_t pos, int k_) {
  if (k_ < 1) throw std::invalid_argument("glm53 mtp: draft_k needs k >= 1");
  std::vector<int32_t> out{draft_step(hidden, token_id, pos)};
  const std::vector<int32_t> more = draft_chain(k_ - 1);
  out.insert(out.end(), more.begin(), more.end());
  return out;
}

void GlmMtpDrafter::last_hidden(uint16_t *dst) const {
  p_->fab.compute(0).memcpy(dst, p_->head.card(0).out + static_cast<size_t>(p_->last_rows - 1) * p_->H, static_cast<size_t>(p_->H) * 2).wait();
}

int64_t GlmMtpDrafter::vram_bytes(int card) const {
  const size_t c = static_cast<size_t>(card);
  return static_cast<int64_t>(p_->dense.stats().card_alloc.at(c)) + p_->experts->hot_bytes(card) + static_cast<int64_t>(p_->cards.at(c).bytes);
}

}  // namespace xenithium::arch::glm53
