#include "head.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"  // kWireCapAt

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

namespace {

// out[r] = bf16(rmsnorm(m) x w), m = (((s0 + s1) + s2) + s3) x 0.25 (llama.cpp's hc mean), all in fp32. One work-group
// per row; the mean is computed again in the second pass instead of being kept.
sycl::event mean_norm(sycl::queue &q, int rows, int hidden, int streams, const Head::bf16 *res, const float *w, float eps, Head::bf16 *out) {
  constexpr int kWg = 256;
  const float inv_s = 1.0f / static_cast<float>(streams);
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
    const Head::bf16 *row = res + static_cast<size_t>(r) * streams * hidden;
    auto mean = [&](int i) {
      float s = static_cast<float>(row[i]);
      for (int j = 1; j < streams; ++j) s += static_cast<float>(row[static_cast<size_t>(j) * hidden + i]);
      return s * inv_s;
    };
    float ss = 0.f;
    for (int i = t; i < hidden; i += kWg) {
      const float m = mean(i);
      ss += m * m;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float scale = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int i = t; i < hidden; i += kWg) out[static_cast<size_t>(r) * hidden + i] = Head::bf16(mean(i) * scale * w[i]);
  });
}

}  // namespace

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc), eps_(static_cast<float>(cfg.rms_eps)) {
  const int C = static_cast<int>(fab.size());
  if (C != 2 && C != 4) throw std::runtime_error("glm53 head: runs on two cards or four");  // 4 cards: the pick's two hops
  if (cfg.vocab % (16 * C)) throw std::runtime_error("glm53 head: vocab does not split into 16-row tiles per card");
  vpc_ = static_cast<int>(cfg.vocab / C);
  const size_t H = static_cast<size_t>(hidden_), R = static_cast<size_t>(kRows);
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    const auto &emb = dense.at(c, "token_embd.weight");
    const auto &norm = dense.at(c, "output_norm.weight");
    if (emb.bytes != static_cast<size_t>(cfg.vocab) * H * 2 || norm.bytes != H * 4)
      throw std::runtime_error("glm53 head: token_embd must be bf16 [vocab][hidden] and output_norm fp32 [hidden] (raw)");
    embed_.push_back(reinterpret_cast<const bf16 *>(emb.ptr));
    norm_.push_back(reinterpret_cast<const float *>(norm.ptr));
    lm_.push_back(dense.at(c, "output.weight").dense());
    if (lm_.back().n != vpc_ || lm_.back().k != hidden_) throw std::runtime_error("glm53 head: output.weight must hold vocab / cards rows per card");

    Card &K = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    K.res = static_cast<bf16 *>(dev(R * streams_ * H * 2));
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * vpc_ * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    K.scratch = dev(k::pick_scratch_bytes(vpc_));
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 4096));
    K.wire.step = static_cast<int32_t *>(dev(4));
    K.wire.error = static_cast<uint32_t *>(dev(64));  // the error word and the capture record (16 words)
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(ids_host_, 0, 4096);
  static_assert(k::kPickWireWords4 * 4 <= 4096, "the pick inbox holds both hops' regions");
  const std::vector<uint32_t> empty(1024, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    // Rows past a step's live rows are read by the GEMMs (row_shape): zero them once, so they stay finite.
    q.memset(K.res, 0, R * streams_ * H * 2);
    q.memset(K.out, 0, R * H * 2);
    K.wire.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
    if (C == 4) K.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;  // the second hop
    q.memcpy(K.wire.inbox, empty.data(), 4096);
    q.memset(K.wire.step, 0, 4);
    q.memset(K.wire.error, 0, 64);
    q.fill(K.wire.error + k::kWireCapAt, k::kWireCapArmed, 1);  // the first timed-out pick's record (comm/wire.hpp)
    q.wait();
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &K : cards_)
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("glm53 head: rows");
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hidden_, streams_, cards_[c].res);
}

void Head::final_norm(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].norm = mean_norm(fab_.compute(c), rows, hidden_, streams_, cards_[c].res, norm_[c], eps_, cards_[c].out);
}

void Head::lm_pick(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens, &ev_[c].chunks);
}

// The 1-row GEMM reads row_shape(1) = 4 rows from `row`: they must be rows of `out`.
void Head::lm_pick_row(int row, int tok) {
  if (row < 0 || row + k::row_shape(1) > kRows || tok < 0 || tok >= k::kPickMaxRows) throw std::invalid_argument("glm53 head: lm_pick_row row / tok");
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].lm = k::dense_gemm(fab_.compute(c), 1, cards_[c].out + static_cast<size_t>(row) * hidden_, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, 1, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens + tok, &ev_[c].chunks);
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t Head::wire_error(int c, uint32_t *capture) {
  uint32_t e = 0;
  fab_.compute(static_cast<size_t>(c)).memcpy(&e, cards_[static_cast<size_t>(c)].wire.error, 4).wait();
  if (capture)
    fab_.compute(static_cast<size_t>(c)).memcpy(capture, cards_[static_cast<size_t>(c)].wire.error + k::kWireCapAt, k::kWireCapWords * 4).wait();
  return e;
}

}  // namespace xenithium::arch::glm53
