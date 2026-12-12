// Xenithium · the inkling2 adapter: core::StepModel over inkling2::Model (one card, one sequence).
//
// Position rule. The adapter holds the sequence position `pos`: the number of committed rows. Model::forward at
// position p overwrites the state of every position >= p, so no call rolls anything back explicitly.
//   prefill(n tokens)   forward in chunks of Model::max_rows() at pos, logits for the last row only; pos += n
//   step(token)         forward of 1 row at pos with logits; pos += 1
//
// The drafter seam (Session 3B, DSpark). A DraftHook set with set_draft_hook turns on the engine's verify + accept path:
//   prefill             each chunk's taps go to DraftHook::commit(position, taps, rows)
//   first_drafts        DraftHook::draft(anchor = the first output token, pos, depth)
//   verify(segment)     forward of T = 1 + drafts rows (T <= kVerifyRowsMax) at pos with logits and taps for all T rows.
//                       pos does not move: the rows are speculative
//   accept(n, next)     the first n rows are committed: DraftHook::commit(pos, taps, n), pos += n. The rejected rows
//                       pos + n .. are overwritten by the next forward at the new pos (the rollback by position).
//                       Then DraftHook::draft(next[n - 1], pos, depth) gives the next drafts
// Without a hook the adapter reports draft_depth 0 and the engine runs plain one-row steps.
//
// Logits are the model's FP32 softcapped rows over the working vocabulary. The PAD id gets -inf: it is never picked or
// sampled. The greedy pick is the first maximum (lowest id).
#pragma once

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/inkling2/model.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::inkling2 {

inline constexpr int kVerifyRowsMax = 8;  // the anchor + 7 drafts: the model's verify window

// What a drafter gives the adapter. Session 3B's DSpark implements it over Model::pack()'s dspark.* tensors.
class DraftHook {
 public:
  virtual ~DraftHook() = default;
  virtual int depth() const = 0;  // most drafts per verify step, 1..kVerifyRowsMax - 1
  virtual void reset() = 0;       // an empty sequence
  // The target committed rows [pos, pos + rows): the first `rows` rows of `taps` (prompt rows and accepted rows).
  virtual void commit(int64_t pos, const Taps &taps, int rows) = 0;
  // Up to `depth` drafts that follow `anchor`, the unconsumed token of position pos.
  virtual std::vector<int32_t> draft(int32_t anchor, int64_t pos, int depth) = 0;
};

class StepAdapter final : public core::StepModel {
 public:
  StepAdapter(Model &m, int prefill_chunk) : m_(m), chunk_(std::max(1, prefill_chunk)), vocab_(m.vocab()), pad_(m.pad()) {
    logits_.resize(static_cast<size_t>(kVerifyRowsMax) * static_cast<size_t>(vocab_));
  }
  void on_begin(std::function<void()> fn) { on_begin_ = std::move(fn); }
  void set_draft_hook(DraftHook *hook) { hook_ = hook; }
  int64_t position() const { return pos_; }

  int slots() const override { return 1; }
  int64_t capacity() const override { return m_.context(); }
  int64_t vocab() const override { return vocab_; }
  int max_rows() const override { return hook_ ? kVerifyRowsMax : 1; }
  int seg_rows_max() const override { return max_rows(); }
  int prefill_chunk() const override { return chunk_; }

  void begin(int slot) override {
    check_slot(slot);
    m_.reset();
    if (hook_) hook_->reset();
    pos_ = 0, rows_ = 0;
    if (on_begin_) on_begin_();
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    (void)next;
    check_slot(slot);
    if (n < 1) throw std::runtime_error("inkling2: a prefill call of no tokens");
    const int rows_max = m_.max_rows();
    for (int i = 0; i < n;) {
      const int t = std::min(n - i, rows_max);
      const bool last = i + t == n;
      Taps taps;
      m_.forward(tokens + i, t, pos_, last ? logits_.data() : nullptr, last ? 1 : 0, hook_ ? &taps : nullptr);
      if (hook_) hook_->commit(pos_, taps, t);
      pos_ += t, i += t;
    }
    rows_ = 1;
    mask(1);
  }
  int32_t prefill_pick() override { return pick(0); }
  void prefill_logits(std::vector<float> &row) override { row.assign(logits_.begin(), logits_.begin() + vocab_); }

  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    if (slots.size() != 1) throw std::runtime_error("inkling2: a decode step carries one sequence");
    check_slot(slots[0]);
    m_.forward(tokens, 1, pos_, logits_.data(), 1, nullptr);
    ++pos_;
    rows_ = 1;
    mask(1);
  }
  void picks(int rows, int32_t *out) override {
    check_rows(rows);
    for (int r = 0; r < rows; ++r) out[r] = pick(r);
  }
  void logits(int rows, std::vector<float> &out) override {
    check_rows(rows);
    out.assign(logits_.begin(), logits_.begin() + static_cast<ptrdiff_t>(rows) * vocab_);
  }

  // ---- the drafter seam ----
  int draft_depth(int sequences) const override { return hook_ && sequences == 1 ? std::min(hook_->depth(), kVerifyRowsMax - 1) : 0; }
  int64_t kv_ahead(int depth) const override { return 1 + depth; }  // the verify rows: a draft writes no target position
  bool prefix_strict() const override { return false; }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    (void)sequences;
    check_slot(slot);
    return hook_ && depth > 0 ? hook_->draft(first, pos_, depth) : std::vector<int32_t>{};
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    if (segs.size() != 1) throw std::runtime_error("inkling2: a verify step carries one sequence");
    const SpecSeg &s = segs[0];
    check_slot(s.slot);
    if (s.parent) throw std::runtime_error("inkling2: a verify segment is a chain, not a tree");
    if (s.rows < 1 || s.rows > kVerifyRowsMax) throw std::runtime_error("inkling2: a verify segment carries 1.." + std::to_string(kVerifyRowsMax) + " rows");
    m_.forward(s.tokens, s.rows, pos_, logits_.data(), s.rows, &verify_taps_);
    rows_ = s.rows;
    mask(s.rows);
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    if (a.size() != 1) throw std::runtime_error("inkling2: an accept carries one sequence");
    const SpecAccept &x = a[0];
    if (x.n < 1 || x.n > rows_) throw std::runtime_error("inkling2: accept keeps 1.." + std::to_string(rows_) + " rows of the last verify");
    if (hook_) hook_->commit(pos_, verify_taps_, x.n);
    pos_ += x.n;
    std::vector<std::vector<int32_t>> out(1);
    if (hook_ && x.depth > 0 && x.next) out[0] = hook_->draft(x.next[x.n - 1], pos_, x.depth);
    return out;
  }

 private:
  void check_slot(int slot) const {
    if (slot != 0) throw std::runtime_error("inkling2: slot " + std::to_string(slot) + " (the model holds one sequence)");
  }
  void check_rows(int rows) const {
    if (rows < 0 || rows > rows_) throw std::runtime_error("inkling2: " + std::to_string(rows) + " rows asked, the last call has " + std::to_string(rows_));
  }
  void mask(int rows) {
    if (pad_ < 0 || pad_ >= vocab_) return;
    for (int r = 0; r < rows; ++r) logits_[static_cast<size_t>(r) * static_cast<size_t>(vocab_) + static_cast<size_t>(pad_)] = -std::numeric_limits<float>::infinity();
  }
  int32_t pick(int row) const {
    const float *l = logits_.data() + static_cast<size_t>(row) * static_cast<size_t>(vocab_);
    return static_cast<int32_t>(std::max_element(l, l + vocab_) - l);  // the first maximum: the lowest id
  }

  Model &m_;
  int chunk_;
  int64_t vocab_;
  int32_t pad_;
  int64_t pos_ = 0;
  int rows_ = 0;               // rows of the last call that logits_ holds
  std::vector<float> logits_;  // [kVerifyRowsMax][vocab]
  Taps verify_taps_;           // the last verify's taps (valid until the next forward)
  DraftHook *hook_ = nullptr;
  std::function<void()> on_begin_;
};

// The server's adapter over the model (step_model.cpp). on_begin (optional): called at every fresh sequence.
std::unique_ptr<StepAdapter> make_step_model(Model &m, int prefill_chunk, std::function<void()> on_begin = {});

}  // namespace xenithium::arch::inkling2
