// Xenithium · core::StepModel over the glm53 Model: the serving engine's view of GLM-5.3-Flash.
//
// Model::slots() slots (1 by default; a host test's fake model: one). A decode step carries one row of each sequence
// that decodes (Model::step_slots). Every row goes through Model::step / step_slots, the decode entries:
//   prompt   each prefill call runs in steps of up to Model::step_rows_cap rows (32) at consecutive positions; with
//            XEN_PROMPT_GROUP on (Model::prompt_group_rows > 0), a call of more rows runs as prompt groups
//            (Model::prefill_group: layer-major, one CPU-pool request per layer); the many-row prompt kernels come later
//   decode   one row per step
// No KV pool (the slot owns the whole context). Greedy requests read the device picks. Sampling, penalties, logprobs and
// prompt logprobs read the logits on the host (core::Sampler).
// The prefix cache (a model with snap_capacity() > 0: glm53::Model with ModelOptions::snap_gib and no MTP drafter; else
// off): the engine's snapshot calls go to the model's (model.hpp: the KDA states, the MLA rings and the position; a fork
// copies the source's MLA pages). Snapshots sit at multiples of 64 positions (snap_align: an MLA page, and two steps of
// 32 rows, so a continued prompt runs the steps a cold prefill runs).
// Speculative decoding (a model with spec_rows() > 1; else off): while one sequence decodes, a step verifies its token
// and up to spec_rows() - 1 drafts as consecutive rows (verify), after the model saved the sequence's state. When the
// engine keeps fewer rows than the step ran (accept), the model's spec_recover makes the state what one-row steps of
// the kept tokens leave: a reply is the same with and without drafts. The drafts come from the model's draft(). While
// more sequences decode, every one runs one row per step and none drafts.
//
// StepAdapter is a template so that a host test can drive it with a fake model (tests/test_glm53_serve.cpp). M has
// these members, as glm53::Model has them:
//   int64_t capacity() const;  const Config &config() const;  int step_rows_cap() const;
//   void begin_sequence();  void step(const int32_t *tokens, int rows);
//   std::vector<int32_t> tokens(int rows);  void logits(int rows, std::vector<float> &out);   // [rows][vocab]
// Optional, for speculative decoding (with step_slots and the slot arguments, as glm53::Model has them):
//   int spec_rows() const;  void spec_save(int slot);  void spec_recover(int slot, int kept);
//   std::vector<int32_t> draft(int slot, int row, int32_t next, int depth);   // model.hpp
// Optional, for the prefix cache (with step_slots):
//   int snap_capacity() const;  int snap_save(int slot);  void snap_restore(int slot, int id);
//   void snap_fork(int dst, int src, int id);  void snap_free(int id);  bool snap_live(int slot) const;
// Optional: bool recover_after_pool_timeout(int wait_ms): after a call threw on a CPU-pool timeout, true = the model is
// idle and ready for a fresh sequence. The engine then ends the request with an error and the server goes on.
// The server makes its adapter with make_step_model (step_model.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::glm53 {

class Model;

constexpr int kRecoverWaitMs = 10000;  // the most a recovery waits for the CPU pools' late jobs

template <class M>
class StepAdapter final : public core::StepModel {
 public:
  // prefill_chunk: the most prompt tokens one prefill call takes; rounded up to whole steps.
  StepAdapter(M &m, int prefill_chunk) : m_(m) {
    const int cap = std::max(1, m_.step_rows_cap());
    chunk_ = std::max(cap, (prefill_chunk + cap - 1) / cap * cap);
  }
  int slots() const override {
    if constexpr (kMulti) return m_.slots();
    return 1;
  }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return std::max(slots(), spec_rows()); }
  int prefill_chunk() const override { return chunk_; }
  // Called at the start of each sequence, before the model's begin_sequence (the server's per-request counts).
  void on_begin(std::function<void()> f) { on_begin_ = std::move(f); }
  void begin(int slot) override {
    check_slot(slot);
    if (on_begin_) on_begin_();
    if constexpr (kMulti) m_.begin_sequence(slot);
    else m_.begin_sequence();
  }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    (void)next;
    run_prompt(slot, tokens, n, nullptr);
  }
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override {
    (void)next;
    run_prompt(slot, tokens, n, &on_rows);
  }
  int32_t prefill_pick() override { return m_.tokens(last_ + 1)[static_cast<size_t>(last_)]; }
  void prefill_logits(std::vector<float> &row) override {
    m_.logits(last_ + 1, all_);
    const auto v = static_cast<size_t>(m_.config().vocab);
    row.assign(all_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_) * v),
               all_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_ + 1) * v));
  }
  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    if constexpr (kMulti) {
      for (const int sl : slots) check_slot(sl);
      m_.step_slots(slots.data(), tokens, static_cast<int>(slots.size()));
    } else {
      if (slots.size() != 1) throw std::invalid_argument("glm53 adapter: a decode step carries one sequence, not " + std::to_string(slots.size()));
      check_slot(slots[0]);
      m_.step(tokens, 1);
    }
  }
  int snap_capacity() const override {
    if constexpr (kSnap) return m_.snap_capacity();
    return 0;
  }
  int snap_save(int slot) override {
    if constexpr (kSnap) {
      check_slot(slot);
      return m_.snap_save(slot);
    }
    return -1;
  }
  // A sequence continued in place starts a request as begin() does (no begin_sequence: the slot keeps its state).
  void snap_restore(int slot, int id) override {
    if constexpr (kSnap) {
      check_slot(slot);
      if (on_begin_) on_begin_();
      m_.snap_restore(slot, id);
    }
    (void)slot, (void)id;
  }
  void snap_fork(int dst, int src, int id) override {  // after the engine's begin(dst)
    if constexpr (kSnap) {
      check_slot(dst), check_slot(src);
      m_.snap_fork(dst, src, id);
    }
    (void)dst, (void)src, (void)id;
  }
  void snap_free(int id) override {
    if constexpr (kSnap) m_.snap_free(id);
    (void)id;
  }
  bool snap_live(int slot) const override {
    if constexpr (kSnap) return m_.snap_live(slot);
    return false;
  }
  void resume(int slot) override {
    check_slot(slot);
    if (on_begin_) on_begin_();
  }
  int snap_align() const override { return snap_capacity() > 0 ? 64 : 1; }
  int draft_depth(int sequences) const override { return sequences == 1 ? std::max(0, spec_rows() - 1) : 0; }
  int64_t kv_ahead(int depth) const override { return 1 + depth; }  // the verify step's rows; draft() writes no position
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    if constexpr (kSpec) {
      if (depth > 0 && sequences == 1) return m_.draft(slot, last_, first, depth);
    }
    (void)slot, (void)first, (void)depth, (void)sequences;
    return {};
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    if constexpr (kSpec) {
      vtok_.clear();
      if (segs.size() == 1) {
        const SpecSeg &s = segs[0];
        check_slot(s.slot);
        if (s.rows < 1 || s.rows > std::max(1, spec_rows())) throw std::invalid_argument("glm53 adapter: a verify segment of " + std::to_string(s.rows) + " rows");
        vslot_ = s.slot;
        vtok_.assign(s.tokens, s.tokens + s.rows);
        if (s.rows > 1) m_.spec_save(s.slot);  // accept recovers from it when the engine keeps fewer rows
        m_.step(s.tokens, s.rows, s.slot);
        return;
      }
      std::vector<int> sl;
      std::vector<int32_t> tk;
      for (const SpecSeg &s : segs) {
        if (s.rows != 1) throw std::invalid_argument("glm53 adapter: a verify of several sequences carries one row of each");
        sl.push_back(s.slot);
        tk.push_back(s.tokens[0]);
      }
      step(sl, tk.data());
    }
    (void)segs;
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    std::vector<std::vector<int32_t>> out(a.size());
    if constexpr (kSpec) {
      if (a.size() != 1 || vtok_.empty()) return out;  // several sequences: one row each, all kept, no drafts
      const int rows = static_cast<int>(vtok_.size()), n = a[0].n;
      if (n < 1 || n > rows) throw std::invalid_argument("glm53 adapter: accept keeps " + std::to_string(n) + " of " + std::to_string(rows) + " rows");
      if (n < rows) m_.spec_recover(vslot_, n);  // rejected drafts: the state after the kept rows
      if (a[0].depth > 0) out[0] = m_.draft(vslot_, n - 1, a[0].next[n - 1], a[0].depth);
      vtok_.clear();
    }
    return out;
  }
  void picks(int rows, int32_t *out) override {
    const auto t = m_.tokens(rows);
    std::copy(t.begin(), t.begin() + rows, out);
  }
  void logits(int rows, std::vector<float> &out) override { m_.logits(rows, out); }
  // A CPU-pool timeout ends the request, not the server: the model waits for the pools' late jobs (they write only
  // before this returns) and drops the sequence; the engine ends the running request with Finish::error.
  bool recover(const std::exception &e) override {
    if constexpr (requires { m_.recover_after_pool_timeout(0); }) {
      if (!m_.recover_after_pool_timeout(kRecoverWaitMs)) return false;
      std::fprintf(stderr, "server: the request ends with an error, the server goes on: %s\n", e.what());
      return true;
    }
    (void)e;
    return false;
  }

 private:
  // The model holds several sequences (glm53::Model); a fake model with the one-sequence members holds one.
  static constexpr bool kMulti = requires(M &m, const int *sl, const int32_t *t) { m.step_slots(sl, t, 1); };
  static constexpr bool kSpec = kMulti && requires(M &m) {
    m.spec_save(0);
    m.spec_recover(0, 1);
    m.draft(0, 0, int32_t{0}, 1);
  };
  static constexpr bool kSnap = kMulti && requires(M &m) {
    m.snap_capacity();
    m.snap_save(0);
    m.snap_restore(0, 0);
    m.snap_fork(0, 0, 0);
    m.snap_free(0);
    m.snap_live(0);
  };
  int spec_rows() const {
    if constexpr (kSpec) return m_.spec_rows();
    return 0;
  }
  void check_slot(int slot) const {
    if (slot < 0 || slot >= slots()) throw std::invalid_argument("glm53 adapter: slot " + std::to_string(slot) + " (the model holds " + std::to_string(slots()) + ")");
  }
  // n prompt tokens after the sequence's position, in steps of up to step_rows_cap rows. on_rows (prompt logprobs) gets
  // each step's logits, rows counted from tokens[0].
  void run_prompt(int slot, const int32_t *tokens, int n, const RowsFn *on_rows) {
    check_slot(slot);
    if (n < 1 || n > chunk_) throw std::invalid_argument("glm53 adapter: a prefill call takes 1.." + std::to_string(chunk_) + " tokens, not " + std::to_string(n));
    const int cap = m_.step_rows_cap();
    if constexpr (requires(M &m) { m.prompt_group_rows(); }) {  // the prompt group pass (XEN_PROMPT_GROUP; a fake model has none)
      const int g = m_.prompt_group_rows();
      if (g > 0 && n > cap) {
        for (int i = 0; i < n; i += g) {
          const int rows = std::min(g, n - i);
          const auto each = [&](int r0, int r) {
            last_ = r - 1;
            if (on_rows) {
              m_.logits(r, all_);
              (*on_rows)(i + r0, r, all_.data());
            }
          };
          if constexpr (kMulti) m_.prefill_group(tokens + i, rows, on_rows != nullptr, each, slot);
          else m_.prefill_group(tokens + i, rows, on_rows != nullptr, each);
        }
        return;
      }
    }
    for (int i = 0; i < n; i += cap) {
      const int rows = std::min(cap, n - i);
      if constexpr (kMulti) m_.step(tokens + i, rows, slot);
      else m_.step(tokens + i, rows);
      last_ = rows - 1;
      if (on_rows) {
        m_.logits(rows, all_);
        (*on_rows)(i, rows, all_.data());
      }
    }
  }

  M &m_;
  int chunk_ = 0;
  int last_ = 0;            // row of the last prompt token in the last step of the last prefill call
  std::vector<float> all_;  // logits of one step [rows][vocab]
  std::vector<int32_t> vtok_;  // the last verify's rows of one sequence (empty: one row of each of several, or none)
  int vslot_ = 0;              // their slot
  std::function<void()> on_begin_;
};

// The server's warm-up (serve.cpp start): be.warm_up(waves). A warm-up request that ended with an error is not fatal
// when the model recovered from a CPU-pool timeout during it (m.pool_recoveries() grew; a cold page cache can stall the
// first requests): logs it and returns -1. Any other error throws as before (the server stops).
template <class M>
double warm_up_or_recover(core::BatchEngine &be, M &m, const std::vector<std::vector<core::WarmRequest>> &waves) {
  const uint64_t r0 = m.pool_recoveries();
  try {
    return be.warm_up(waves);
  } catch (const std::exception &e) {
    if (m.pool_recoveries() == r0) throw;
    std::fprintf(stderr, "server: warm-up: %s; the model recovered, the server goes on\n", e.what());
    return -1;
  }
}

// The server's adapter over the device model (step_model.cpp). on_begin (optional): StepAdapter::on_begin.
std::unique_ptr<core::StepModel> make_step_model(Model &m, int prefill_chunk, std::function<void()> on_begin = {});

}  // namespace xenithium::arch::glm53
