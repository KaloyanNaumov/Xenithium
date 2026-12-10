// Xenithium · glm53: which trunk rows of each slot the MTP drafter has run, and the drafter passes that follow them.
//
// A drafter pass at position p takes the trunk's normed hidden of row p (a row of the head's `out`) and the token at
// p + 1. So the pass of a step's last row waits until the next token is known. Per slot the tracker holds a cursor
// `fed` (the drafter's cache holds the passes of positions [0, fed)) and the rows after it whose passes wait: rows of
// the head, or one row copied to the drafter state's kept row (D::keep) before a step or a pass of other sequences
// overwrites the head. The waiting row of a sequence is the boundary where the next token is unknown: a prefix-cache
// snapshot holds the cursor, the kept row and the drafter's ring there (Model::snap_save).
//
// States: one drafter state per slot, or one state for the model (`shared`: one slot, or batched drafting off). With
// the shared state the drafter follows the sequence that started last, and a step of several sequences ends that.
//
// The passes of one call run as few drafter calls as their rows allow:
//   one sequence with rows of the head   the one-sequence calls, kMtpStepRows rows each (D::draft_rows_head, and
//                                        D::draft_head_chain for the drafts): the path of a model with one slot
//   more sequences, or a kept row        one D::draft_segs call: a segment per sequence, the drafts of all of them
//                                        from one first pass and depth - 1 chain passes
// A template over the drafter so that a host test drives it with a fake (tests/test_glm53_serve.cpp). D has, as
// GlmMtpDrafter has them: use(state), reset(), rollback(pos), draft_rows_head, draft_head_chain, draft_segs, keep.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "xenithium/arch/glm53/mtp_drafter.hpp"

namespace xenithium::arch::glm53 {

template <class D>
class MtpTrack {
 public:
  // What a snapshot keeps of a slot's cursor. gen: the drafter state's sequence count (a state that another sequence
  // took since no longer holds the snapshot's rows).
  struct Snap {
    bool on = false;
    int64_t fed = 0;
    uint64_t gen = 0;
  };

  MtpTrack(D &d, int slots, bool shared) : d_(d), shared_(shared), s_(static_cast<size_t>(slots)), gen_(shared ? 1u : static_cast<size_t>(slots), 0) {}

  int state(int slot) const { return shared_ ? 0 : slot; }
  bool on(int slot) const { return s_[static_cast<size_t>(slot)].on; }
  // The slot's sequence at `pos` can go on with any next token: the drafter does not follow it, or the pass of row
  // pos - 1 has not run.
  bool open(int slot, int64_t pos) const {
    const Slot &s = s_[static_cast<size_t>(slot)];
    return !s.on || (!s.tok.empty() && s.fed + static_cast<int64_t>(s.tok.size()) == pos);
  }
  uint64_t calls() const { return calls_; }  // drafter calls so far (each ends with one wait)

  // The slot's sequence is another one now.
  void drop(int slot) { s_[static_cast<size_t>(slot)] = Slot{}; }

  // Before a step of n sequences overwrites the head: first[g] = the first token of slot[g]'s rows, the token after
  // its waiting rows. The other sequences' waiting rows of the head run but the last, which goes to its kept row.
  void before(const int *slot, const int32_t *first, int n) {
    if (shared_ && n > 1) {
      for (Slot &s : s_) s.on = false;
      return;
    }
    std::vector<Job> jobs;
    for (int i = 0; i < static_cast<int>(s_.size()); ++i) {
      const int *g = std::find(slot, slot + n, i);
      if (g != slot + n) add_known(jobs, i, first[g - slot], false);
      else add_parked(jobs, i);
    }
    run(jobs, 0);
  }

  // The head's rows [g x seg_rows, + seg_rows) now hold slot[g]'s rows from pos[g], of tokens [g x seg_rows ..]. A
  // sequence that starts (position 0) takes its drafter state.
  void after(const int *slot, const int64_t *pos, const int32_t *tokens, int n, int seg_rows) {
    if (shared_ && n > 1) return;
    for (int g = 0; g < n; ++g) {
      Slot &s = s_[static_cast<size_t>(slot[g])];
      if (pos[g] == 0) {
        if (shared_)
          for (Slot &o : s_) o.on = false;
        d_.use(state(slot[g]));
        d_.reset();
        gen_[static_cast<size_t>(state(slot[g]))] = ++gens_;
        s = Slot{};
        s.on = true;
      }
      if (!s.on) continue;
      if (!s.tok.empty() || s.fed != pos[g]) {  // rows of the sequence ran without their passes
        s.on = false;
        continue;
      }
      s.row = g * seg_rows;
      s.tok.assign(tokens + static_cast<size_t>(g) * seg_rows, tokens + static_cast<size_t>(g + 1) * seg_rows);
    }
  }

  // The slot's last step keeps its first `kept` rows.
  void recover(int slot, int kept) {
    Slot &s = s_[static_cast<size_t>(slot)];
    if (s.on && s.row >= 0 && static_cast<int>(s.tok.size()) > kept) s.tok.resize(static_cast<size_t>(kept));
  }

  // The passes of the slot's waiting rows, `next` after the last one (a prompt group's chunk: the next chunk's first token).
  void feed(int slot, int32_t next) {
    std::vector<Job> jobs;
    add_known(jobs, slot, next, false);
    run(jobs, 0);
  }

  // Drafts for n sequences: out[g] = `depth` drafts for slot[g] where want[g] (next[g] = the token after its last
  // waiting row, row[g] = that row in the head), else none. A sequence gets none when the drafter does not follow it
  // or the head lost its rows. With a draft, the waiting head rows of every other sequence run but the last (as before():
  // the drafts' passes write rows of the head).
  std::vector<std::vector<int32_t>> draft(const int *slot, const int *row, const int32_t *next, const uint8_t *want, int n, int depth) {
    std::vector<std::vector<int32_t>> out(static_cast<size_t>(n));
    std::vector<int> held;  // the drafting sequences, as indexes of slot[]
    for (int g = 0; g < n && depth > 0; ++g) {
      const Slot &s = s_[static_cast<size_t>(slot[g])];
      if (want[g] && s.on && !s.tok.empty() && (s.row >= 0 ? s.row + static_cast<int>(s.tok.size()) - 1 == row[g] : s.kept)) held.push_back(g);
    }
    if (held.empty()) return out;
    std::vector<Job> jobs;
    for (const int g : held) add_known(jobs, slot[g], next[g], true);
    for (int i = 0; i < static_cast<int>(s_.size()); ++i)
      if (std::none_of(held.begin(), held.end(), [&](int g) { return slot[g] == i; })) add_parked(jobs, i);
    std::vector<std::vector<int32_t>> got = run(jobs, depth);
    for (size_t j = 0; j < held.size(); ++j) out[static_cast<size_t>(held[j])] = std::move(got[j]);
    return out;
  }

  // A snapshot of the slot at position pos: the passes of its waiting rows but the last run, the last row is the
  // state's kept row (and still a row of the head). on = false: the drafter does not follow the slot, or it is not at
  // the boundary (the pass of row pos - 1 ran): a sequence continued from the snapshot gets no drafts.
  Snap save(int slot, int64_t pos) {
    Slot &s = s_[static_cast<size_t>(slot)];
    if (!s.on || s.tok.empty() || s.fed + static_cast<int64_t>(s.tok.size()) != pos) return {};
    const int cnt = static_cast<int>(s.tok.size());
    if (!s.kept) d_.keep(state(slot), s.row + cnt - 1);
    s.kept = true;
    if (cnt > 1) {
      std::vector<Job> jobs{Job{slot, cnt - 1, s.tok[static_cast<size_t>(cnt - 1)], false}};
      run(jobs, 0);
    }
    return Snap{true, s.fed, gen_[static_cast<size_t>(state(slot))]};
  }

  // Slot dst continues from a snapshot of slot src (the caller put the snapshot's ring, kept row and cursor into dst's
  // drafter state, and for another slot src's pages below the cursor). False: the drafter does not follow dst (the
  // snapshot had no drafter rows, or src's state went to another sequence).
  bool load(int dst, int src, const Snap &sn) {
    drop(dst);
    if (!sn.on || gen_[static_cast<size_t>(state(src))] != sn.gen) return false;
    if (shared_)
      for (Slot &o : s_) o.on = false;
    Slot &s = s_[static_cast<size_t>(dst)];
    s.on = true;
    s.fed = sn.fed;
    s.kept = true;
    s.tok.assign(1, 0);  // the kept row's own token: no pass reads it
    // a copy: a sequence of its own (one state for all slots: it writes the state's pages from the cursor up, so the
    // later snapshots of src's sequence are not valid any more)
    if (shared_ ? dst != src : state(dst) != state(src)) gen_[static_cast<size_t>(state(dst))] = ++gens_;
    return true;
  }

 private:
  struct Slot {
    bool on = false;      // the drafter follows the slot's sequence
    int64_t fed = 0;      // its passes of positions [0, fed) ran
    int row = -1;         // the head's row of position fed; -1 = not in the head
    bool kept = false;    // the last waiting row is the state's kept row
    std::vector<int32_t> tok;  // the tokens at the waiting rows' positions [fed, fed + size)
  };
  struct Job {
    int slot = 0;
    int rows = 0;       // the first `rows` waiting rows
    int32_t next = 0;   // the token after the last of them
    bool draft = false;
    bool parked = false;  // the head's row of the one that stays is not read again
  };

  // every waiting row of the slot, the token after the last one known
  void add_known(std::vector<Job> &jobs, int slot, int32_t next, bool draft) {
    const Slot &s = s_[static_cast<size_t>(slot)];
    if (s.on && !s.tok.empty()) jobs.push_back(Job{slot, static_cast<int>(s.tok.size()), next, draft});
  }
  // the head's rows of a slot whose next token is not known: all but the last run, the last one is kept
  void add_parked(std::vector<Job> &jobs, int slot) {
    Slot &s = s_[static_cast<size_t>(slot)];
    if (!s.on || s.tok.empty() || s.row < 0) return;
    const int cnt = static_cast<int>(s.tok.size());
    if (!s.kept) d_.keep(state(slot), s.row + cnt - 1);
    s.kept = true;
    if (cnt > 1) jobs.push_back(Job{slot, cnt - 1, s.tok[static_cast<size_t>(cnt - 1)], false, true});
    else s.row = -1;
  }

  // the tokens after the job's rows
  std::vector<int32_t> follow(const Job &j) const {
    const Slot &s = s_[static_cast<size_t>(j.slot)];
    std::vector<int32_t> f(s.tok.begin() + 1, s.tok.begin() + j.rows);
    f.push_back(j.next);
    return f;
  }

  // one sequence's rows of the head through the one-sequence calls
  std::vector<int32_t> run_one(const Job &j, int depth) {
    const Slot &s = s_[static_cast<size_t>(j.slot)];
    const std::vector<int32_t> f = follow(j);
    d_.use(state(j.slot));
    d_.rollback(s.fed);  // the last draft's chain passes go
    std::vector<int32_t> drafts;
    for (int r = 0; r < j.rows; r += kMtpStepRows) {
      const int n = std::min(kMtpStepRows, j.rows - r);
      if (j.draft && r + n == j.rows) drafts = d_.draft_head_chain(s.row + r, f.data() + r, s.fed + r, n, depth);
      else d_.draft_rows_head(s.row + r, f.data() + r, s.fed + r, n, false);
    }
    ++calls_;
    return drafts;
  }

  std::vector<std::vector<int32_t>> run(const std::vector<Job> &jobs, int depth) {
    std::vector<std::vector<int32_t>> out(jobs.size());
    if (jobs.empty()) return out;
    const auto in_head = [&](const Job &j) { return s_[static_cast<size_t>(j.slot)].row >= 0; };
    if (jobs.size() == 1 && in_head(jobs[0])) {
      out[0] = run_one(jobs[0], depth);
    } else {
      // A run of more than kMtpSegRows rows (a prompt's last step: every other sequence's row is a kept one) through the
      // one-sequence calls first: they write the head. Then one call for the other segments.
      for (size_t i = 0; i < jobs.size(); ++i)
        if (jobs[i].rows > kMtpSegRows) out[i] = run_one(jobs[i], depth);
      std::vector<MtpSeg> segs;
      std::vector<std::vector<int32_t>> toks;
      std::vector<size_t> at;
      for (size_t i = 0; i < jobs.size(); ++i) {
        const Job &j = jobs[i];
        if (j.rows > kMtpSegRows) continue;
        const Slot &s = s_[static_cast<size_t>(j.slot)];
        toks.push_back(follow(j));
        segs.push_back(MtpSeg{state(j.slot), s.fed, j.rows, s.row, nullptr, j.draft});
        at.push_back(i);
      }
      for (size_t k = 0; k < segs.size(); ++k) segs[k].tok = toks[k].data();
      if (!segs.empty()) {
        std::vector<std::vector<int32_t>> got = d_.draft_segs(segs, depth);
        ++calls_;
        for (size_t k = 0; k < at.size(); ++k) out[at[k]] = std::move(got[k]);
      }
    }
    for (const Job &j : jobs) {
      Slot &s = s_[static_cast<size_t>(j.slot)];
      s.fed += j.rows;
      s.tok.erase(s.tok.begin(), s.tok.begin() + j.rows);
      if (s.tok.empty()) s.row = -1, s.kept = false;
      else s.row = j.parked ? -1 : s.row + j.rows;  // (save: the last row is kept and still in the head)
    }
    return out;
  }

  D &d_;
  bool shared_;
  std::vector<Slot> s_;
  std::vector<uint64_t> gen_;  // [state]
  uint64_t gens_ = 0, calls_ = 0;
};

}  // namespace xenithium::arch::glm53
