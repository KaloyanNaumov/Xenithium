// Xenithium · qwen38 step ends on the cards: embedding in, final mixer + lm_head + greedy out.
//
// Per card (TP over the vocabulary, everything else replicated):
//   embed:     res[row][s] = embed_tokens[id]     (table in pinned host, read over PCIe)
//   final mix: combine (optional pending block) + norm, down, silu, up, gate mix -> out[row]
//   head:      logits = out . lm_head_slice^T (int8 W8A16), greedy pick across both cards
// Both cards compute the replicated parts on their own copy, so they end with identical
// residuals and the same tokens without any exchange except the pick's two words per row.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/arch/common/lm_mat.hpp"
#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/residual/hc_steer_data.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen38 {

class Head {
 public:
  // The most rows a step's per-row arrays hold (kernels::kMaxRows). The head's buffers hold buf_rows() of them; what a
  // step may carry is the model's step_rows_cap() (32 unless ModelOptions::step_rows_cap).
  static constexpr int kRows = kernels::kMaxRows;
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    kernels::HcState st;     // residual + down output, double-buffered (res[i]: [buf_rows][hc * hidden])
    bf16 *xn = nullptr;      // [buf_rows][hc * hidden]
    bf16 *s = nullptr;       // [buf_rows][lowrank]
    float *gate = nullptr;   // [buf_rows][hc * hidden]
    bf16 *out = nullptr;     // [buf_rows][hidden]
    float *logits = nullptr; // [buf_rows][vocab / cards]
    int32_t *tokens = nullptr;
    void *scratch = nullptr;
    void *sel_scratch = nullptr;  // the two-stage head (rescore > 0): head_select_tiles' scratch
    int32_t *tiles = nullptr;     // [buf_rows][parts x kHeadTilesMax] selected tiles
    kernels::PickWire wire;
    uint64_t *han_bits = nullptr;  // the Han mask's denied ids (set_han_mask), the whole vocabulary
  };
  struct Events {  // the last launch of each stage, per card (profiling)
    sycl::event embed, norm, down, mix, lm, chunks, pick;  // mix = the mixer's last launch
  };

  // buf_rows: the rows its buffers hold, 1..kRows (the model's widest step; a caller's own arrays stay kRows long)
  // rescore > 0: the two-stage lm_head of lm_pick(rows) (the decode steps): the int4 RTN copy (store key kHeadW4Key) scores
  // the slice, head_select_tiles takes each row's top `rescore` 16-column tiles (per 8,192-tile part) and the int8 rows
  // rescore them (dense_gemm_tiles: the int8 head's bits there), so the greedy pick equals the int8 head's whenever the
  // int8 best token lies in a selected tile. Logits outside the tiles keep the int4 values.
  static constexpr const char *kHeadW4Key = "lm_head.weight#w4";
  // The tiles --lm-head int4-rescore rescores per row (Qwen4-35B-A3B: greedy picks byte-identical to the int8 head at 16
  // and 32; 16 is the faster).
  static constexpr int kRescoreTiles = 16;
  Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int buf_rows = kRows, int rescore = 0);
  Head(const Head &) = delete;
  Head &operator=(const Head &) = delete;
  ~Head();

  // One card's buffers (the constructor allocates each floored to kPageFloorBytes, runtime_vram.hpp; the memory plan
  // sums them): the residual and down output (each double-buffered), the final mixer's scratch and output, the logits,
  // the picks, the pick's scratch, and with more than one card the pick wire's inbox (a mailbox) and step word.
  struct Bytes {
    static constexpr int kStateBuffers = 2;  // res and lora, double-buffered
    size_t res{}, lora{}, xn{}, s{}, gate{}, out{}, logits{}, tokens{}, scratch{};
    size_t sel_scratch{}, tiles{};  // the two-stage head (rescore > 0); 0 otherwise
    size_t wire_inbox{}, wire_step{};  // 0: one card
    [[nodiscard]] size_t card_bytes() const;
  };
  [[nodiscard]] static Bytes bytes_of(const Config &cfg, int cards, int buf_rows, int rescore = 0);
  // The width of a mixer's down output row (room for a layer mixer's down | inject output), and the vocabulary rows a
  // card's lm_head slice holds.
  [[nodiscard]] static int lora_ld_of(const Config &cfg);
  [[nodiscard]] static int vocab_per_card_of(const Config &cfg, int cards);

  // ids: host array of `rows` token ids for the next embed (written into a pinned host buffer
  // that the embed launches read over PCIe, as the PLE rows: no copy, no wait; call it only while no
  // embed of an earlier step is still queued, i.e. after that step's wait).
  void set_ids(const int32_t *ids, int rows);
  // Each stage submits on both cards and returns without waiting.
  void embed(int rows);
  // Final mixer. block (per card, empty = none pending) is the last block's output, combined
  // with the injection logits the last layer mixer left in the card's state.
  void final_mix(int rows, const std::vector<bf16 *> &block = {}, kernels::HcPath path = kernels::HcPath::three);
  // A step's rows by owner (kernels/comm/wire.hpp; four cards): the final mixer on each card's own rows
  // (kernels::owner_rows) of the state, block and out. The caller shares out (lm_pick reads every row on every card) and
  // the residual (kernels::owner_share).
  void final_mix_own(int rows, const std::vector<bf16 *> &block);
  kernels::HcState &state(int c) { return cards_[static_cast<size_t>(c)].st; }
  bf16 *residual(int c) const { return cards_[static_cast<size_t>(c)].st.residual(); }
  // bias: null, or each row's addition to one token's logit before the pick (device memory, one card; steering).
  void lm_pick(int rows, const kernels::SteerRowBias *bias = nullptr);
  // The Han mask (text/han_mask). set_han_mask: the denied ids' bits (bit t of word t / 64, the whole vocabulary: cards x
  // vocab_per_card ids) go to every card; from then lm_pick(rows) sets the denied ids of every flagged row to -inf in place on
  // the card's logits, between the lm_head and the pick (kernels::han_mask), so the pick, the host's copy of the rows, the
  // candidates and the logprobs all see the masked row. Empty bits = off (no launch, no buffer). The drafter's lm_pick
  // (the overload below) is not masked. set_han_rows(flags, rows): row r's flag for the next lm_pick(rows) (pinned memory
  // the kernel reads at run time; written after the cards' earlier work, and only when a flag changed); call it for the rows
  // of every lm_pick, next to set_ids. Both are no-ops while the mask is off.
  void set_han_mask(const std::vector<uint64_t> &bits);
  bool han_mask_on() const { return han_host_ != nullptr; }
  void set_han_rows(const uint8_t *flags, int rows);
  // lm_head + pick on other inputs (the MTP drafter's final mixer output): in[c] bf16 [buf_rows][hidden]
  // (all rows finite), tokens[c] device int32 [rows], logits[c] fp32 [buf_rows][logits_floats() / buf_rows]
  // (the caller's: the target's logits stay readable for host sampling).
  // w: other lm_head weights per card (the same vocab slice; the drafter's int2 draft head); null = lm_head.
  void lm_pick(int rows, const std::vector<const bf16 *> &in, const std::vector<int32_t *> &tokens, const std::vector<float *> &logits,
               const std::vector<kernels::DenseWeights> *w = nullptr);
  size_t logits_floats() const { return static_cast<size_t>(buf_rows_) * vpc_; }
  int buf_rows() const { return buf_rows_; }  // rows of every per-row buffer (Card)
  // The embedding table card c gathers from (pinned host).
  const bf16 *embed_table(int c) const { return embed_[static_cast<size_t>(c)]; }
  void wait();
  std::vector<int32_t> tokens(int card, int rows);

  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  // The final mixer's and lm_head's weights on card c (the many-row head of prompt logprobs).
  const kernels::HcWeights &final_weights(int c) const { return mix_[static_cast<size_t>(c)]; }
  const kernels::DenseWeights &lm_weights(int c) const { return lm_[static_cast<size_t>(c)]; }
  const Events &events(int c) const { return ev_[static_cast<size_t>(c)]; }
  const kernels::HcShape &hc_shape() const { return hc_; }
  int vocab_per_card() const { return vpc_; }
  int lora_ld() const { return lora_ld_; }
  kernels::HcScratch scratch(int c) const {
    const Card &k = cards_[static_cast<size_t>(c)];
    return {k.xn, k.s, k.gate, buf_rows_};
  }
  uint32_t wire_error(int c) const;
  // The pick wire's error word on card c (host memory the card can write): the caller's instead of the head's own.
  void set_wire_error(int c, uint32_t *word);
  // After an expired wait, the cards idle: the pick wire and every row of the inputs as the constructor leaves them.
  void reset();

 private:
  Fabric &fab_;
  kernels::HcShape hc_;
  int vpc_ = 0, lora_ld_ = 0;
  int buf_rows_ = kRows;
  std::vector<Card> cards_;
  Bytes bytes_;                     // one card's buffers
  uint32_t *wire_words_ = nullptr;  // the pick wire's error words, pinned host
  int32_t *ids_host_ = nullptr;  // the next embed's token ids, pinned host [kPickMaxRows]
  uint8_t *han_host_ = nullptr;  // the Han mask's row flags, pinned host [kPickMaxRows] (null: the mask is off)
  std::vector<uint8_t> han_shadow_;  // what han_host_ holds
  std::vector<Events> ev_;
  // weights per card
  std::vector<const bf16 *> embed_;
  std::vector<kernels::HcWeights> mix_;
  std::vector<kernels::DenseWeights> lm_;
  std::vector<LmMat> lm4_;  // rescore > 0: the int4 copy
  int rescore_ = 0;
};

}  // namespace xenithium::arch::qwen38
