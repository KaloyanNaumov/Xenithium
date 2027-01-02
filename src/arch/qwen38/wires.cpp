// Xenithium · qwen38: a wait between the cards that expired (wires.hpp).
//
// Each wire has a word in pinned host memory (arch::WireWords). They are read where the host has just waited for the
// cards: at a step's end, at each part of a prompt call and at its end. When one is set, every row of that call is
// suspect, since a card that gave up hands wrong rows on and the others' waits for it may expire too. The call's slots
// are marked, the wires put back to their first state, and util::WireTimeoutError names the slots. What all slots share
// survives: the parities and indices advance on the host alike for a good and a bad call, the flag numbers go on, and
// the mailboxes, flag lines, counts and activations are written anew (WireBufs). When that fails, the device is gone: the
// error goes out as it is and the server ends.
//
// The shape (words in host memory read after each call, the mailboxes put back, a typed error, the requests computed
// again by the batch engine) is khr0za's, 71f499c7 and its follow-ups (github.com/khr0za/Xenithium), written for two cards.
#include "xenithium/arch/qwen38/model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "kv_tier.hpp"
#include "model_internal.hpp"
#include "xenithium/arch/qwen38/wires.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/wire_timeout_error.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

static_assert(wires::kLanes == kPfLanesMax, "a word per prompt lane");
static_assert(WireWords::kStride >= k::kWireCapAt + k::kWireCapWords, "a word's record stays within its stride");

void Model::wires_init() {
  wire_mem_ = fab_.alloc_host(WireWords::bytes(nc_));
  wires_ = WireWords(wire_mem_, nc_);
  if (const std::string at(util::env_text("XEN_WIRE_FAULT").value_or("")); !at.empty()) {  // "step:N" or "prompt:N"
    const size_t colon = at.find(':');
    const std::string kind = at.substr(0, colon);
    wire_fault_at_ = colon == std::string::npos ? 0 : std::strtoull(at.c_str() + colon + 1, nullptr, 10);
    if ((kind != "step" && kind != "prompt") || wire_fault_at_ == 0) throw std::invalid_argument("XEN_WIRE_FAULT: step:N or prompt:N, N from 1");
    wire_fault_prompt_ = kind == "prompt";
  }
}

// XEN_WIRE_FAULT: the N-th step or prompt call after the warm-up counts as one with an expired wait.
void Model::wire_fault(bool prompt) {
  if (wire_fault_at_ == 0 || !learn_ || prompt != wire_fault_prompt_ || --wire_fault_at_ > 0) return;
  __atomic_store_n(wires_.at(nc_ - 1, prompt ? wires::kLaneShare : wires::kDecodeSum), 1u, __ATOMIC_RELAXED);
}

void Model::wires_count(const std::vector<WireWords::Hit> &hits) {
  for (const WireWords::Hit &h : hits) ++wire_counts_[static_cast<size_t>(wires::kind_of(h.wire))].n;
}

// The drafter's rows of these slots may be wrong: its guesses only get worse, but no state is kept from the slots.
void Model::wires_taint(uint64_t slots) {
  for (int s = 0; s < this->slots(); ++s)
    if (slots >> s & 1) seqs_[static_cast<size_t>(s)].tainted = true;
}

void Model::wires_reset(bool step, bool prompt) {
  try {
    if (kv_tier_) kv_tier_->settle();  // the block copies of the steps before
    for (int c = 0; c < nc_; ++c) {
      fab_.compute(c).wait_and_throw();
      if (auto &side = cards_[static_cast<size_t>(c)]->pf.side) side->wait_and_throw();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));  // a store to another card may still be on the link after its kernel ended
    if (step) dec_wire_bufs_.reset(fab_);
    if (prompt) pf_wire_bufs_.reset(fab_);
    head_->reset();
    if (dflash_) dflash_->reset_wires();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "qwen38: after an expired wait the cards could not be readied again (%s): the server ends\n", e.what());
    throw;
  }
}

// The flag lines behind an expired wait of a prompt lane, and the last number sent on them: a line that holds a later
// number than the one waited for was overwritten, an earlier one never came.
std::string Model::wires_lines(const std::vector<WireWords::Hit> &hits) {
  std::string s;
  for (const WireWords::Hit &h : hits) {
    if (h.wire < wires::kLaneSum) continue;
    const int lane = wires::lane_of(h.wire);
    const bool sel = h.wire >= wires::kLaneSelect;
    const auto &pf = cards_[static_cast<size_t>(h.card)]->pf;
    const uint32_t *flags = (sel ? pf.sel[lane] : pf.lane[lane]).flags;
    if (!flags) continue;
    std::array<uint32_t, k::kPairSplitFlagBytes / sizeof(uint32_t)> w{};
    fab_.compute(static_cast<size_t>(h.card)).memcpy(w.data(), flags, sizeof w).wait();
    auto line = [&](int at) {
      std::string l;
      for (int c = 0; c < nc_; ++c)
        if (c != h.card) l += " " + std::to_string(w[static_cast<size_t>(at + (nc_ > 2 ? 4 * c : 0))]);
      return l;
    };
    s += (s.empty() ? "" : "; ") + std::string(sel ? "selection" : "lane") + " lines " + std::to_string(lane) + " on card " + std::to_string(h.card) + ": sums" +
         line(k::kPairSplitRecvWord) + ", shares" + line(k::kPairSplitOutWord) + ", last sent " +
         (sel ? std::to_string(pf_seq_.last_lists(lane)) + " and " + std::to_string(pf_seq_.last_select(lane)) : std::to_string(pf_seq_.last_lane(lane)));
  }
  return s;
}

namespace {
double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
double limit_ms(uint64_t cycles) { return static_cast<double>(cycles) / static_cast<double>(rt::wait_bound_cycles(1)); }
uint64_t bit(int slot) { return uint64_t{1} << slot; }
}  // namespace

void Model::wires_note_draft(int slot) { draft_slots_ |= bit(slot); }

void Model::wires_check_step(const std::vector<SeqRows> &segs, std::chrono::steady_clock::time_point t0) {
  ++wire_steps_;
  wire_fault(false);
  const bool idle = !pf_run_;  // no prompt call between its parts: its wires are idle too
  const uint32_t mask = wires::kStep | wires::kPicks | wires::kLists | wires::kDrafter | (idle ? wires::kContext : 0u);
  const uint64_t drafted = draft_slots_ | (idle ? ctx_slots_ : 0);
  draft_slots_ = 0;
  if (idle) ctx_slots_ = 0;
  if (!wires_.any(mask)) return;
  wires::Report r{.hits = wires_.take(mask), .seqs = {}, .number = wire_steps_, .ms = since(t0), .limit_ms = limit_ms(cards_[0]->pw.wait_cycles), .detail = {}};
  std::vector<int> slots;
  for (const SeqRows &g : segs) {
    r.seqs.push_back({g.slot, g.rows, seqs_[static_cast<size_t>(g.slot)].pos});
    r.rows += g.rows;
    slots.push_back(g.slot);
  }
  wires_count(r.hits);
  const auto in = [&](uint32_t m) { return std::ranges::any_of(r.hits, [m](const WireWords::Hit &h) { return (m >> h.wire & 1) != 0; }); };
  const bool bad = in(wires::kStep | wires::kPicks | wires::kLists);
  if (!bad) r.detail = "the drafter's guesses only: the answers go on, no state is kept from its slots";
  const std::string what = wires::text(r);
  std::fprintf(stderr, "%s\n", what.c_str());
  wires_taint(drafted);
  wires_reset(true, in(wires::kContext));
  if (!bad || !learn_) return;  // (the warm-up's tokens are thrown away)
  for (const int s : slots) seqs_[static_cast<size_t>(s)].broken = true;
  throw util::WireTimeoutError(what, std::move(slots), false);
}

void Model::wires_check_prompt(bool end) {
  PfRun &R = *pf_run_;
  if (end) wire_fault(true);
  const uint32_t mask = wires::kPrompt | wires::kLists | wires::kContext | (end ? wires::kPicks | wires::kDrafter : 0u);
  if (!wires_.any(mask)) {
    ctx_slots_ = 0;
    return;
  }
  wires::Report r{.prompt = true,
                  .hits = wires_.take(mask),
                  .seqs = {},
                  .number = pf_calls_,
                  .rows = R.m,
                  .lanes = static_cast<int>(R.lanes.size()),
                  .part = R.wire_part,
                  .layer0 = R.wire_l0,
                  .layer1 = R.l,
                  .layers = cfg_.layers,
                  .end = end,
                  .ms = since(R.wire_t0),
                  .limit_ms = limit_ms(cards_[0]->pf.pw.wait_cycles),
                  .detail = wires_lines(r.hits)};
  if (R.members.empty()) r.seqs.push_back({R.slot, R.m, R.pos0});
  for (const pf_merge::Member &mb : R.members) r.seqs.push_back({mb.slot, mb.rows, mb.pos});
  wires_count(r.hits);
  const bool bad = std::ranges::any_of(r.hits, [](const WireWords::Hit &h) { return (wires::kDrafter >> h.wire & 1) == 0; });
  const std::string what = wires::text(r);
  std::fprintf(stderr, "%s\n", what.c_str());
  wires_taint(ctx_slots_ | (end ? draft_slots_ : 0));
  ctx_slots_ = 0;
  if (!bad || !learn_) {  // (the warm-up's tokens are thrown away; between its parts sums are still under way)
    if (end) wires_reset(false, true);
    return;
  }
  std::vector<int> slots;
  for (const auto &q : r.seqs) slots.push_back(q.slot);
  prefill_abort();  // marks the slots
  if (end) step_parity_ ^= 1;  // the head holds the call's indices already, as after a good call
  wires_reset(false, true);
  throw util::WireTimeoutError(what, std::move(slots), true);
}

// A prompt call's part starts: what the report of an expired wait in it names.
void Model::wires_part_begin() {
  PfRun &R = *pf_run_;
  ++R.wire_part;
  R.wire_l0 = R.l;
  R.wire_t0 = std::chrono::steady_clock::now();
}

std::span<const core::WireTimeouts> Model::wire_timeouts() const { return wire_counts_; }

}  // namespace xenithium::arch::qwen38
