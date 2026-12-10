// Xenithium · glm53 ends of a decode step on each card: the embedding into the 4 residual streams, and the head
// (mean of the streams -> output_norm -> lm_head -> greedy pick over both cards' vocabulary halves).
#pragma once

#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::glm53 {

class Head {
 public:
  static constexpr int kRows = kernels::kStepRows32;  // rows of every per-step buffer
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    bf16 *res = nullptr;      // [kRows][streams][hidden]: the residual streams (the model's mHC state)
    bf16 *out = nullptr;      // [kRows][hidden]: the normed mean, lm_head's input
    float *logits = nullptr;  // [kRows][vocab / cards]
    int32_t *tokens = nullptr;
    void *scratch = nullptr;
    kernels::PickWire wire;
  };
  struct Events {  // the last launch of each stage, per card (profiling)
    sycl::event embed, norm, lm, chunks, pick;
  };

  Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg);
  Head(const Head &) = delete;
  Head &operator=(const Head &) = delete;
  ~Head();

  // ids: `rows` token ids for the next embed, written into the pinned host buffer the embed reads. Waits for the queues
  // first (an earlier embed may still be queued).
  void set_ids(const int32_t *ids, int rows);
  // Each stage submits on both cards and returns without waiting.
  void embed(int rows);
  void final_norm(int rows);  // out = rmsnorm(mean of the streams) x output_norm
  // Card c: mhc_post(res, block, mix) then final_norm's launch, as one launch with the same bits. Only when fuse().
  void post_norm(int c, int rows, const bf16 *block, const kernels::MhcMix *mix);
  bool fuse() const { return fuse_; }  // XEN_HEAD_FUSE (head.cpp)
  void lm_pick(int rows);
  // The lm_head and the pick of row `row` of `out` alone (the MTP drafter's passes): the logits go to row 0, the pick
  // to tokens[tok] on every card. The pick is lm_pick's pick of that row (dense_gemm: a row's bits do not depend on
  // the call's rows).
  void lm_pick_row(int row, int tok);
  void wait();
  std::vector<int32_t> tokens(int card, int rows);
  // The pick wire's error word (one 4-byte read). capture: also the first timed-out pick's record (comm/wire.hpp,
  // kWireCapWords words) in a second read; pass it only after an error word was seen.
  uint32_t wire_error(int c, uint32_t *capture = nullptr);

  bf16 *res(int c) const { return cards_[static_cast<size_t>(c)].res; }
  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  int vocab_per_card() const { return vpc_; }
  const bf16 *embed_table(int c) const { return embed_[static_cast<size_t>(c)]; }  // card c's view of token_embd [vocab][hidden]
  const Events &events(int c) const { return ev_[static_cast<size_t>(c)]; }

 private:
  Fabric &fab_;
  int hidden_ = 0, streams_ = 0, vpc_ = 0;
  float eps_ = 0;
  bool fuse_ = false;
  std::vector<const bf16 *> embed_;   // [card]: the host table (pinned)
  std::vector<const float *> norm_;   // [card]: output_norm fp32 [hidden]
  std::vector<kernels::DenseWeights> lm_;  // [card]: this card's vocabulary rows
  std::vector<Card> cards_;
  std::vector<Events> ev_;
  int32_t *ids_host_ = nullptr;
};

}  // namespace xenithium::arch::glm53
