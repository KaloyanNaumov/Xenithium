// The serving engine's step loop over any model that can run several sequences per decode
// step. Model-agnostic: the model is reached only through StepModel; each arch
// provides an adapter (qwen38: src/arch/qwen38/step_model.cpp).
//
// One thread owns the model. Per loop:
//   1. take new submits and cancels (a cancel frees its slot at once);
//   2. drop requests past the queue deadline, admit waiting requests into free slots (the
//      admission policy: fifo or sjf, core/admission.hpp);
//   3. one prefill call: the admitted requests with at most 512 prompt tokens left in the order they came, then the
//      one with the fewest left (so prompts finish one after another instead of all at the end; pfplan::shorter). A
//      longer one that had no call for pfplan::kLongWaitMs takes the next from the short ones, never twice in a row.
//      While other requests decode, the call is sized to the stall budget (prefill_stall_ms): the
//      decoding streams wait at most about that long per loop. With max_num_batched_tokens the call is instead
//      the loop's token budget less the decode rows, and with max_num_partial_prefills above 1 the prompts in flight
//      take the calls in turn (core/prefill_plan.hpp). A request whose prompt completes
//      gets its first token from that call and joins this loop's step (4). A short prompt's single call
//      predicted longer than prefill_part_ms while others decode runs in parts of whole layers, one part per loop
//      (parts of about one decode step when the steps are longer: prefill_part_budget_ms).
//      A prompt whose inputs need work first (StepModel::prefill_inputs_begin: images to encode) has it done before
//      its call: while others decode in parts, one per loop, no other prefill call between; a part is about
//      prefill_part_budget_ms, or, with max_num_batched_tokens, the time of the call that budget gives that prompt, if longer;
//   4. one shared decode step over every request that has a token to feed (one row each); with a
//      drafter (StepModel::draft_depth(1) > 0) a speculative step instead: each request's token and
//      its drafts verified in one step, the accepted prefix plus one more token emitted (several
//      requests in one step);
//   5. retire finished requests and hand the step's events to the sink (one call).
// With StepModel::kv_pool_tokens > 0 the slots share a pool of KV pages. Admission reserves a
// prompt's pages (+ max_rows of headroom) before the request takes a slot (it waits while the pool cannot); before each
// decode step every decoding request reserves the positions the step and its drafts write, oldest admitted first. When
// the pool is out the youngest other request is preempted: its pages go back at once, and after the step it leaves its
// slot and waits (ahead of new requests) to be prefilled again over its prompt + every token it emitted, then continues
// (no output is repeated; its first token after the recompute comes from that prefill). With room in the model's host
// memory (StepModel::kv_host_tokens) its pages move there instead: it keeps its slot and live state while it waits, and
// continues where it stopped once the pool has pages for it again (nothing is read twice).
// The prefix cache (StepModel::snap_capacity() > 0, BatchConfig::prefix_cache). A finished request
// leaves its sequence on its slot (parked: its KV pages, its live state, and the model's snapshots of its state taken after
// its prefill calls at multiples of snap_align(), thinned per slot and held in a store of snap_capacity()). Admission looks
// for the longest prefix of the new prompt that a slot holds a usable state for (any slot's snapshot; a parked slot's live
// state when it is made of prefill rows at the alignment, or with prefix_live; with a drafter the token after the prefix
// must match too) and continues it: in place on a parked slot (when that keeps at least half of what the slot could
// continue), else as a copy of the source's KV pages into another slot (snap_fork; the source may be running). The
// prompt's rest is prefilled in calls that keep a cold prefill's numerics (pf_call_rows), and a request's prefix_mark cuts
// a call near there (pc_cut: its snapshot is where the conversation's next turn starts to differ). Parked sequences give
// their pages up first (least recently used) when admission or a decode step needs them, before any running request is
// preempted. Prompt-logprob requests start cold. Alone, every output is bit-identical to the cache off where the model's
// snap_align holds its promise (qwen35: Model::call_align; measured with the served kernels, round 101).
// Greedy requests use the model's own picks (no logits leave the device); sampling,
// penalties, logit_bias, logprobs and constraints read the step's logits on the host
// (core:Sampler), one host thread per row.
#pragma once

#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <cstdio>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/core/admission.hpp"
#include "xenithium/core/constraint_budget.hpp"
#include "xenithium/core/engine.hpp"
#include "xenithium/core/kv_offload.hpp"
#include "xenithium/core/prefix_disk.hpp"
#include "xenithium/core/sampler.hpp"
#include "xenithium/core/wire_timeouts.hpp"
#include "xenithium/util/wire_timeout_error.hpp"
#include "xenithium/model/kv_spill.hpp"

namespace xenithium::core {

// A drafter's candidates per draft position, best first: position j's are ids[j * width, j * width + width).
struct DraftCands {
  std::span<const int32_t> ids;
  int width = 0;
  int positions() const { return width > 0 ? static_cast<int>(ids.size()) / width : 0; }
};

class StepModel {
 public:
  virtual ~StepModel() = default;
  virtual int slots() const = 0;            // sequences the model holds state for
  virtual int64_t capacity() const = 0;     // tokens per slot (prompt + output)
  virtual int64_t vocab() const = 0;        // logits row length
  virtual int max_rows() const = 0;         // rows per decode step (one per sequence here)
  // Rows a step of `sequences` sequences may carry, <= max_rows(): a model whose largest step shape pays only from some
  // sequence count on keeps the smaller budget below it (the drafts per sequence and the unequal layouts follow it).
  virtual int step_rows_at(int sequences) const { (void)sequences; return max_rows(); }
  // Rows one sequence's verify segment may carry (the fed token + its drafts), <= max_rows(): a model whose kernels
  // hold fewer rows per sequence than per step refuses a longer segment, so every draft source stops one row short.
  virtual int seg_rows_max() const { return max_rows(); }
  virtual int prefill_chunk() const = 0;    // most prompt tokens per prefill call
  virtual void begin(int slot) = 0;         // a fresh sequence on the slot (position 0)
  // A model call threw e. true = the model recovered (its device and host work is idle, every slot is ready for begin()):
  // the engine ends every running request with Finish::error and goes on with the queue. false (the default) = e leaves
  // the engine's loop (the server stops), as before.
  virtual bool recover(const std::exception &e) { (void)e; return false; }
  // A model call whose waits between the cards expired throws util::WireTimeoutError instead, with its wires ready again:
  // the engine computes that call's requests again. The expired waits so far, by wire (empty = not counted).
  [[nodiscard]] virtual std::span<const WireTimeouts> wire_timeouts() const { return {}; }
  // Activation steering. steering_profiles: the bundle's profile names, none without a bundle. steer_begin: the request
  // on a slot, before its prompt's calls (replied: the tokens at the prompt's end it wrote before a preemption);
  // steer_end: it leaves the slot (keep: it comes back under the same id).
  [[nodiscard]] virtual std::optional<std::vector<std::string>> steering_profiles() const { return std::nullopt; }
  virtual void steer_begin(int slot, uint64_t id, const SamplingParams &p, std::span<const int32_t> replied) { (void)slot, (void)id, (void)p, (void)replied; }
  virtual void steer_end(int slot, bool keep) { (void)slot, (void)keep; }
  // Token ids some requests may not pick. deny_tokens(bits): the set (bit t of word t / 64, vocab() ids), once after the
  // load; false = the model cannot. deny_slot: whether the request now on the slot is held to it, before its prompt's
  // calls. Its logits then hold -inf at those ids for every reader: picks, candidates, logits(), the check of drafts.
  virtual bool deny_tokens(std::span<const uint64_t> bits) { (void)bits; return false; }
  virtual void deny_slot(int slot, bool on) { (void)slot, (void)on; }
  // Optional model metadata; does not influence admission, matching or batching.
  virtual void note_prompt(int,int64_t,int64_t) {}  // slot, input length, logical restored length
  // n prompt tokens (1..prefill_chunk) on the slot after what it holds; then prefill_pick /
  // prefill_logits read the row of the last of them. next: the prompt token after these n (-1 =
  // they end the prompt); a drafter needs it for the call's last row.
  virtual void prefill(int slot, const int32_t *tokens, int n, int32_t next) = 0;
  // A hint before a prefill call of slot's tokens cur[0..n_cur): the slot's prompt goes on with ahead[0..n_ahead) in its
  // next call(s). A model may start reading what those tokens need from slow storage (the n-gram table) while the call
  // runs. Changes no state and no result: the default ignores it.
  virtual void prefill_ahead(int slot, const int32_t *cur, int n_cur, const int32_t *ahead, int n_ahead) {
    (void)slot, (void)cur, (void)n_cur, (void)ahead, (void)n_ahead;
  }
  // The same with every row's logits (prompt logprobs): on_rows(row0, rows, logits [rows][vocab])
  // for consecutive groups of rows, row0 counted from tokens[0]. Only when prompt_logprobs().
  using RowsFn = std::function<void(int row0, int rows, const float *logits)>;
  virtual bool prompt_logprobs() const { return false; }
  virtual void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) {
    (void)slot, (void)tokens, (void)n, (void)next, (void)on_rows;
  }
  // Logprobs computed on the model's side: only small per-row results leave it instead of
  // full logits rows. When device_logprobs():
  //   row_logprobs: the raw logprob of targets[r] (< 0: no target, out[r] untouched) with rank and the
  //     top_n best, for the rows of the last step / verify (rows in picks() order) or, inside
  //     prefill_each's callback, of that group of prompt rows;
  //   prefill_logprobs: the same for the row of the last prompt token of the last prefill call;
  //   prefill_each: prefill with a callback after each group of rows (row0 counted from tokens[0]).
  using EachFn = std::function<void(int row0, int rows)>;
  virtual bool device_logprobs() const { return false; }
  virtual void row_logprobs(int rows, const int32_t *targets, int top_n, TokenLogprob *out) { (void)rows, (void)targets, (void)top_n, (void)out; }
  virtual void prefill_logprobs(int32_t token, int top_n, TokenLogprob &out) { (void)token, (void)top_n, (void)out; }
  virtual void prefill_each(int slot, const int32_t *tokens, int n, int32_t next, const EachFn &on_rows) {
    (void)slot, (void)tokens, (void)n, (void)next, (void)on_rows;
  }
  // Prefill with every row's logprobs from one many-row head pass per chunk (instead of
  // prefill_each + row_logprobs per 4-row group): out[r] for row r of the n tokens scores targets[r]
  // (< 0: none, out[r] untouched). Returns false (nothing run) when the model cannot; the engine then
  // takes prefill_each.
  virtual bool prefill_row_logprobs(int slot, const int32_t *tokens, int n, int32_t next, const int32_t *targets, int top_n, TokenLogprob *out) {
    (void)slot, (void)tokens, (void)n, (void)next, (void)targets, (void)top_n, (void)out;
    return false;
  }
  // Speculative decoding (several sequences). A model with a drafter proposes up
  // to draft_depth(n) tokens per sequence in a step of n sequences (0: plain one-row segments, the
  // drafter still follows them); draft_depth(1) > 0 means a drafter is loaded, and the engine then
  // runs every decode step through verify + accept.
  //   first_drafts: `depth` drafts after a prompt (0..), given its first output token; `sequences` = the decoding
  // sequences of the step it joins (a model with two drafters picks one by it).
  //   verify: one segment per sequence (the fed token + its drafts), every segment the same rows;
  //     picks / logits then read the rows segment after segment.
  //   accept: per segment in verify's order, keep its first n rows; next[r] (r < n) is the token
  //     that follows row r (the accepted drafts, then the correction or bonus token); returns each
  //     segment's next `depth` drafts (fewer near the capacity; none for depth 0).
  // A model whose drafter drafts a tree (draft_parents) verifies the tree in its segment: SpecSeg::parent[r] = row r's
  // parent row (parent[0] = -1, parent[r] < r; null = a chain). Row r's picks then follow the tokens of its ancestors
  // only; accept takes the walked rows (SpecAccept::path[i] = the row of next[i]: 0, then each one a child of the one
  // before; null = rows 0 .. n - 1).
  struct SpecSeg {
    int slot = 0;
    const int32_t *tokens = nullptr;
    int rows = 1;
    const int *parent = nullptr;
  };
  struct SpecAccept {
    int n = 1;
    const int32_t *next = nullptr;
    int depth = 0;
    const int *path = nullptr;
  };
  // The parent rows of the slot's last drafts (first_drafts / accept) when they are a tree: [0] = -1 (the fed
  // token's row), [r] = draft r's parent row (drafts are rows 1..; any prefix is a tree); empty = a chain.
  virtual std::vector<int> draft_parents(int slot) const { (void)slot; return {}; }
  // Whether the next verify, of these sequences with these rows each, may carry draft trees. A
  // model drafts trees only where it verifies them, but a sequence it did not know of at the draft can join the step
  // (one that just finished its prefill); when the step then cannot take trees the model answers false and the engine
  // verifies each tree's first path as a chain (exact: a tree's leading rows whose parents are the rows before them
  // are a chain). qwen35: a tree step attends densely, so not once a sequence of the step passes the page budget.
  virtual bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const { (void)slots, (void)rows; return true; }
  virtual int draft_depth(int sequences) const { (void)sequences; return 0; }
  // A lone drafting sequence drafts wide_depth() (> draft_depth(1): a
  // 16-row tree and verify) after a verify that accepted wide_from() or more of its drafts, else draft_depth(1)'s pick;
  // 0 / 0 = never. The engine reserves KV for the wider step too.
  virtual int wide_depth() const { return 0; }
  virtual int wide_from() const { return 0; }
  // A speculative step's relative cost at `sequences` x `rows` rows each (any unit; only
  // ratios at one sequence count are used, to scale the engine's measured time of another depth). 0 = unknown: the
  // adaptive depth then only chooses among the shapes it has measured.
  virtual double spec_cost(int sequences, int rows) const { (void)sequences; (void)rows; return 0; }
  // depth_fixed: the engine drafts draft_depth(sequences) at that count, whatever adaptive_depth says (a forced depth).
  // depth_probe: at that count the adaptive depth's exploring steps (two in a row, so that one whole step runs at the
  // probed depth) draft each depth in [0, draft_depth(sequences)] in turn instead of the full depth: for a model with no
  // spec_cost, whose lower depths the engine would never time.
  virtual bool depth_fixed(int sequences) const { (void)sequences; return false; }
  virtual bool depth_probe(int sequences) const { (void)sequences; return false; }
  // True when the last verify recorded a step graph (a first use of its shape / bound); the adaptive depth then
  // leaves that step out of its measured times.
  virtual bool step_recorded() const { return false; }
  // Unequal segments. true = verify takes segments of B rows (the first ones) and then one-row
  // segments in one step (rows <= max_rows()), and accept() takes a depth per segment; the engine then gives each
  // request its own depth (BatchConfig::unequal_segments). spec_cost_rows: the relative cost of a step of `sequences`
  // segments and `rows` rows in all, `drafting` = some segment drafts after it (0 = unknown).
  virtual bool unequal_segments() const { return false; }
  // The deepest drafts pick_layout gives a request in a step of `sequences` (default: the
  // drafter's one-sequence depth). A model whose drafter at that count costs more per extra draft than the engine's
  // measured accept time shows (qwen35's MTP chain: one chained pass per further draft) caps it.
  virtual int layout_depth(int sequences) const { (void)sequences; return draft_depth(1); }
  virtual double spec_cost_rows(int sequences, int rows, bool drafting) const { (void)sequences, (void)rows, (void)drafting; return 0; }
  // Two classes of segments. unequal_classes: verify also takes the first segments B rows each and
  // then B2 rows each, 1 <= B2 <= B (not only one row). deep_depth: in a step of `sequences` whose one depth d leaves rows
  // free (sequences x (1 + d) < max_rows()), some requests may draft up to this many (> d; 0 = one depth for all).
  // draft_pass_ms: the model's cost of the accept's drafting pass at that count when the deepest request drafts `depth`
  // (the engine's measured accept time per (sequences, depth) replaces it; 0 = unknown: no second class).
  virtual bool unequal_classes() const { return false; }
  virtual int deep_depth(int sequences) const { (void)sequences; return 0; }
  virtual double draft_pass_ms(int sequences, int depth) const { (void)sequences, (void)depth; return 0; }
  // Rows by the drafts' confidence (BatchConfig::conf_rows). A step of `sequences` decoding requests takes one of a
  // fixed set of layouts (k requests b rows, the rest b2; k == sequences: every one b rows) whose verify replays a
  // step graph recorded ahead, and gives the b rows to the requests whose drafts the drafter is surest of.
  //   conf_layouts: the set at that count, today's layout included (empty: the mode does not apply there);
  //   conf_replays: whether a verify of these slots with these rows each (widest first) replays a recorded graph now
  //     (a layout that would record one while serving is not taken);
  //   conf_update_ms: the update's ms (verify + the drafter's pass) of `rows` rows at that count, for the pick's
  //     tokens per ms (0 = unknown: the mode stays off);
  //   draft_probs: each of the slot's last drafts' probability under the drafter (empty: unknown).
  struct RowClasses {
    int b = 1, k = 0, b2 = 1;
    int rows(int sequences) const { return k * b + (sequences - k) * b2; }
  };
  virtual std::vector<RowClasses> conf_layouts(int sequences) const { (void)sequences; return {}; }
  virtual bool conf_replays(std::span<const int> slots, std::span<const int> rows) const { (void)slots, (void)rows; return false; }
  virtual double conf_update_ms(int sequences, int rows) const { (void)sequences, (void)rows; return 0; }
  virtual std::vector<float> draft_probs(int slot) const { (void)slot; return {}; }
  // The drafter's candidates at each of the slot's last draft positions, best first (grammar draft pick,
  // XEN_GRAMMAR_DRAFT_LOG). None by default.
  virtual DraftCands draft_cands(int slot) const {
    (void)slot;
    return {};
  }
  // KV positions one decode step of a sequence at draft depth d writes past its position (the verify rows and the drafter
  // passes after it, up to the next drafts; d 0: the one row). Default: the MTP drafter's.
  virtual int64_t kv_ahead(int depth) const { return depth > 0 ? 2 + 2 * static_cast<int64_t>(depth) : 1; }
  virtual std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) { (void)slot, (void)first, (void)depth, (void)sequences; return {}; }
  // A sampled request's drafter noise for its next drafts (Sampler::draft_noise; inv_t 0 = argmax drafts),
  // set before first_drafts / accept on every drafting request. A model without coupled drafting ignores it.
  virtual void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) { (void)slot, (void)key, (void)pos, (void)inv_t; }
  // Whether requests with min_p or top_p and no top_k are coupled as well (Sampler): it changes what a seed writes.
  virtual bool couples_filtered() const { return false; }
  // Whether the slot's next drafter passes keep their candidates (draft_cands), set with draft_sampling: on for a
  // request whose grammar walks its drafts. A drafter decodes none for the other slots.
  virtual void want_draft_cands(int slot, bool on) { (void)slot, (void)on; }
  virtual void verify(const std::vector<SpecSeg> &segs) { (void)segs; }
  virtual std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) { return std::vector<std::vector<int32_t>>(a.size()); }
  // A prefill call in parts: prefill_begin as prefill (n <= prefill_chunk), then
  // prefill_advance(layers) per part until it returns true; prefill_pick / prefill_logits / the
  // drafts are then as after prefill(). Between parts the engine may run decode steps of OTHER slots
  // (only those). prefill_abort drops a pending call (the slot needs begin() before reuse).
  // prefill_layers() = the layers one call spans (0: no split calls; the engine then calls prefill).
  virtual int prefill_layers() const { return 0; }
  // true = while others decode, prompt calls stay whole prefill_chunk calls (not the stall
  // budget's) and every call runs in parts of whole layers sized to prefill_part_ms, long prompts too. For a model whose
  // call has a large fixed cost (the dense 27B), small budget calls waste it.
  virtual bool prefill_long_parts() const { return false; }
  virtual void prefill_begin(int slot, const int32_t *tokens, int n, int32_t next) { (void)slot, (void)tokens, (void)n, (void)next; }
  virtual bool prefill_advance(int layers) { (void)layers; return true; }
  virtual void prefill_abort() {}
  // Work a prompt's inputs need before its prefill calls can use them (the images its tokens name, encoded). The
  // engine asks once per request, over the rest of its prompt, before its next call:
  //   prefill_inputs_begin: whether such work is left (true: the model holds it pending, nothing ran yet);
  //   prefill_inputs_advance(budget_ms): the next part, about budget_ms of it (at least one unit of the work; <= 0: all
  //     of it); true = none left;
  //   prefill_inputs_abort: the pending work dropped (a later call does it again).
  // While work is pending the engine starts no prefill call and runs decode steps of other slots only between its parts.
  // The work holds no slot state and changes no bits: a call computes the same rows whether its inputs were made ahead
  // or inside it (the default: nothing to do ahead, a call does its inputs' work itself).
  virtual bool prefill_inputs_begin(int slot, const int32_t *tokens, int n) {
    (void)slot, (void)tokens, (void)n;
    return false;
  }
  virtual bool prefill_inputs_advance(double budget_ms) {
    (void)budget_ms;
    return true;
  }
  virtual void prefill_inputs_abort() {}
  // The vision tower's placement (--vision-tower dynamic; core/tower_placement.hpp). A model with a dynamic tower answers
  // tower_facts().dynamic; the engine then keeps the tower in host memory until a prompt names an image not encoded yet
  // (prefill_inputs_need_tower over the rest of the prompt), uploads it (tower_upload: "" or why not) after the KV pool
  // gave the room, and sends it back (tower_release) after the idle time. vram_free_bytes: the tightest card's free VRAM now
  // (-1: not known); kv_page_bytes: the physical bytes of one KV page on a card (0: not known).
  struct TowerFacts {
    bool dynamic = false;
    bool resident = true;  // on the cards now
    uint64_t bytes_per_card = 0, host_bytes = 0;
    uint64_t host_weight_bytes = 0;  // the CPU encode's fp32 weights in host RAM now
  };
  virtual TowerFacts tower_facts() const { return {}; }
  virtual bool tower_busy() const { return false; }  // an image encode under way or waiting
  virtual bool prefill_inputs_need_tower(const int32_t *tokens, int n) {
    (void)tokens, (void)n;
    return false;
  }
  virtual std::string tower_upload() { return "this model has no dynamic vision tower"; }
  // Images that begin to encode from now run on the host CPU (policy host) with `threads` threads; false: on the cards again. "" or why not.
  virtual std::string tower_set_host_encode(bool on, int threads) {
    (void)on, (void)threads;
    return "this model has no vision tower that can encode on the CPU";
  }
  virtual void tower_release() {}
  virtual int64_t vram_free_bytes() { return -1; }
  virtual int64_t kv_page_bytes() const { return 0; }
  // One prefill call for several requests (EngineConfig::prefill_merge). A model whose call
  // can carry several sequences answers prefill_merge_max() > 1; prefill_mergeable(slot, tokens, n) = this slot's
  // call of n rows may share a call (it must be the call the slot would run alone: the model keeps a sequence's rows
  // bit for bit); the members' rows, each padded to a multiple of prefill_merge_pad(), stay within
  // prefill_merge_rows(). prefill_begin_many starts the call (prefill_advance as for one; prefill_abort breaks every
  // member's slot). After the call prefill_result(slot) selects the member whose row prefill_pick / prefill_logits /
  // prefill_logprobs read: every member's are read before the first first_drafts (which reuses the head).
  struct PrefillSeg {
    int slot = 0;
    const int32_t *tokens = nullptr;
    int n = 0;
    int32_t next = -1;
  };
  virtual int prefill_merge_max() const { return 1; }
  virtual int prefill_merge_rows() const { return 0; }
  virtual int prefill_merge_pad() const { return 1; }
  virtual bool prefill_mergeable(int slot, const int32_t *tokens, int n) const { (void)slot, (void)tokens, (void)n; return false; }
  virtual void prefill_begin_many(const std::vector<PrefillSeg> &segs) { (void)segs; }
  virtual void prefill_result(int slot) { (void)slot; }
  virtual int32_t prefill_pick() = 0;
  virtual void prefill_logits(std::vector<float> &row) = 0;
  // One decode step: row i = tokens[i] on slot slots[i] (each slot at most once).
  virtual void step(const std::vector<int> &slots, const int32_t *tokens) = 0;
  virtual void picks(int rows, int32_t *out) = 0;                 // greedy picks of the last step
  virtual void logits(int rows, std::vector<float> &out) = 0;     // [rows][vocab]
  // A model whose output is frames of codes (speech): a token is the first code of a frame, and a step that feeds one
  // completes its frame (the other codes are drawn inside the step). frame_width(): codes per frame, 0 = a text model.
  // step_frames(): after step(), the frames its rows completed, [rows][frame_width], code 0 = the row's fed token. Such a
  // model runs plain steps only (no drafter), holds its own per-slot state (no shared KV pool, no prefix cache: a
  // sequence is never re-prefilled from its tokens), and its prompt ids may lie past the vocabulary (the model's own
  // encoding of a prompt row; left out of the penalties like image ids, BatchConfig::media_token -1).
  virtual int frame_width() const { return 0; }
  virtual void step_frames(int rows, int32_t *out) { (void)rows, (void)out; }
  // The request on a slot, before its prompt's calls (where steer_begin is called): its sampling parameters, which a
  // frame model applies to the codes it draws inside the step (a seeded request seeds them).
  virtual void frame_begin(int slot, const SamplingParams &p) { (void)slot, (void)p; }
  // The rows' sampling candidates instead of logits(): ids / vals [rows][n] (n returned),
  // each row's k best (value descending, lower id first, values rounded as logits()) for every k <= T. cand_tiles() = the
  // largest T the model serves (0 = none: logits() only). The engine uses it when every host request of the step reads
  // only its top_k (Sampler::cands_ok, no mask, no logprobs).
  virtual int cand_tiles() const { return 0; }
  // The equal parts logits_cands' rows come in (cards: each part's top T tiles of 16 per HeadCands::run, a part's tiles
  // together). 0 = unknown: no masked candidates (BatchEngine::masked_cands needs each part's bound).
  virtual int cand_cards() const { return 0; }
  virtual int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
    (void)rows, (void)T, (void)ids, (void)vals;
    return 0;
  }
  // Candidates under token masks: masks[r] = row r's allowed tokens (bit t of word t / 64; null = no mask). Each part
  // then selects its T tiles by their best allowed value (a tile with none allowed ranks below every other), so a
  // masked row's allowed candidates decide it (BatchEngine::masked_cands, selected = true). The values returned are
  // still all 16 of each tile. A model without it ignores the masks (cand_masks() false).
  virtual bool cand_masks() const { return false; }
  virtual int logits_cands_masked(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *const *masks) {
    (void)masks;
    return logits_cands(rows, T, ids, vals);
  }
  // Shared KV pages. kv_pool_tokens() > 0: the slots share a pool of that many tokens of KV, and a
  // sequence holds pages only for the positions it reserved: kv_reserve(slot, tokens) gives positions [0, tokens) of
  // the slot's sequence pages (all or nothing; false = the pool cannot now, nothing changed); kv_release(slot) returns
  // them (begin() does too). 0 (the default): every slot owns capacity() tokens and kv_reserve always succeeds.
  virtual int64_t kv_pool_tokens() const { return 0; }
  virtual int64_t kv_free_tokens() const { return 0; }
  virtual bool kv_reserve(int slot, int64_t tokens) { (void)slot, (void)tokens; return true; }
  virtual void kv_release(int slot) { (void)slot; }
  // Runtime resize of the pool (qwen38's extensible pool; memory/kv_resize.hpp has the rules). The engine calls these
  // between steps, on its own thread:
  //   kv_resizable(): the pool can change size while serving;
  //   kv_resize_state(): the numbers the plan takes: pool, high water, least, most, and what the cards hold now (fit);
  //   kv_resize_to(pages): grow or shrink the pool to `pages` (a size the plan allowed: at or above the high water, within
  //     what fits), moving the physical memory; false with a reason leaves the pool as it was;
  //   kv_slot_high_pages(slot): 1 + the highest page the slot holds (the engine drops parked sequences above a target).
  struct KvResizeDone {
    bool ok = false;
    std::string reason;
    int64_t released_bytes = 0;   // physical bytes given back, per card (the tightest)
    int64_t committed_bytes = 0;  // physical bytes the pool holds now, per card (the tightest)
  };
  virtual bool kv_resizable() const { return false; }
  virtual memory::KvResizeState kv_resize_state() { return {}; }
  virtual KvResizeDone kv_resize_to(int64_t pages) { (void)pages; return {false, "the pool is fixed", 0, 0}; }
  virtual int kv_slot_high_pages(int slot) const { (void)slot; return 0; }
  virtual int64_t kv_committed_bytes() const { return 0; }
  // The prefix cache. snap_capacity() > 0: the model keeps snapshots of a slot's sequence state (what
  // is not in its KV pages: the recurrent states, a drafter's rings) and a request may continue another's sequence:
  //   snap_save(slot): the slot's state at its position, right after a prefill call, into the store: an id, or -1 when
  //     the store is full (the engine frees one and asks again), or -2 when this state is none to continue from;
  //   snap_restore(slot, id): the slot back at the snapshot's position. Its KV pages below that position must be the ones
  //     the snapshot was taken over (the same slot, no write below it since);
  //   snap_fork(dst, src, id): slot dst gets a copy of slot src's KV pages below the snapshot's position (dst reserved
  //     them) and the snapshot's state (src may be decoding: it writes only at or past its own position);
  //   snap_free(id);
  //   snap_live(slot) / resume(slot): the slot's own live state (its last sequence at its position) can take a prefill
  //     call next / resume it there instead of begin();
  //   kv_trim(slot, tokens): keep the pages of positions [0, tokens) only; kv_held_tokens: positions the slot holds pages for;
  //   prefix_strict(): a state at position p continues only a sequence whose token p is the one the slot saw there (a
  //     drafter wrote its KV row p - 1 from it); snap_align(): see below.
  virtual int snap_capacity() const { return 0; }
  // One snapshot's pinned host bytes over every card (the store keeps each card's part in host memory); nullopt = not
  // reported (the engine's stats then carry no host RAM for the prefix cache).
  virtual std::optional<uint64_t> snap_host_bytes() const { return std::nullopt; }
  virtual int snap_save(int slot) { (void)slot; return -1; }
  virtual void snap_restore(int slot, int id) { (void)slot, (void)id; }
  virtual void snap_fork(int dst, int src, int id) { (void)dst, (void)src, (void)id; }
  virtual void snap_free(int id) { (void)id; }
  // Optional disk tier (off unless a model names a key and the engine is given a directory). A checkpoint is the
  // model's state at `pos` (the snapshot `snap_id` plus the slot's KV pages) in an opaque byte blob; the engine adds
  // token matching and the file format. An empty key means the model does not support disk checkpoints.
  virtual std::string snap_disk_key() const { return {}; }
  virtual size_t snap_disk_bytes(int slot, int64_t pos) const { (void)slot, (void)pos; return 0; }
  virtual bool snap_disk_export(int slot, int snap_id, int64_t pos, uint8_t *dst, size_t bytes) {
    (void)slot, (void)snap_id, (void)pos, (void)dst, (void)bytes;
    return false;
  }
  virtual bool snap_disk_import(int slot, int64_t pos, const uint8_t *src, size_t bytes) {
    (void)slot, (void)pos, (void)src, (void)bytes;
    return false;
  }
  // Whether snap_save can take the slot's state now; false after decode steps on a model that saves only behind a prefill
  // call.
  virtual bool snap_savable(int slot) const { (void)slot; return true; }
  virtual bool snap_live(int slot) const { (void)slot; return false; }
  virtual void resume(int slot) { (void)slot; }
  virtual void kv_trim(int slot, int64_t tokens) { (void)slot, (void)tokens; }
  virtual int64_t kv_held_tokens(int slot) const { (void)slot; return 0; }
  virtual int kv_page_tokens() const { return 64; }
  // Sequences in host memory. kv_host_tokens() > 0: a pool of that many tokens beside the KV pool; the sequence of a
  // parked slot or of a running one between its calls may leave its KV pages for it and keeps everything else it holds
  // (live state, snapshots).
  //   kv_move_out(slot, tokens): positions [0, tokens) go to host memory and the slot's KV pages go back to the pool;
  //     false = the host pool has too few free pages (nothing changed);
  //   kv_move_in(slot, tokens): positions [0, tokens) back into the KV pages the slot reserved, the host pages freed.
  //     Before the slot's resume / snap_restore, or a running sequence's next prefill call or step, which then continues
  //     as if it had never moved; a snap_fork reads a source in host memory from there;
  //   kv_host_held_tokens(slot): the positions it holds there (0: not in host memory). kv_release drops them too.
  virtual int64_t kv_host_tokens() const { return 0; }
  virtual int64_t kv_host_free_tokens() const { return 0; }
  virtual int64_t kv_host_held_tokens(int slot) const { (void)slot; return 0; }
  virtual bool kv_move_out(int slot, int64_t tokens) { (void)slot, (void)tokens; return false; }
  virtual void kv_move_in(int slot, int64_t tokens) { (void)slot, (void)tokens; }
  // Work the model does while the engine has nothing to run (qwen38: KV lending's refills), at most `budget`
  // units per call (a few ms); returns the units done (0: none left). The engine calls it until 0 or a request arrives.
  virtual int idle_work(int budget) { (void)budget; return 0; }
  // Prefix-cache startup pinning: pins the host buffers of up to `n` snapshot ids ahead of first use and returns how
  // many were pinned (0 when all are pinned, or when the model has no prefix cache). snap_prepin_done() reports whether
  // every snapshot host buffer is already pinned (true by default for models without host-buffer prepinning).
  // BatchEngine finishes this before advertising ready() (/health -> 200) or admitting requests.
  virtual int snap_prepin(int n) { (void)n; return 0; }
  virtual bool snap_prepin_done() const { return true; }
  // KV offloading to the file-system tier (BatchConfig::kv_spill_dir, model/kv_spill.hpp; the server's
  // --kv-offloading-size and the `fs` secondary tier of --kv-transfer-config): what the engine is about to throw away goes
  // to the tier and comes back on the next turn of the same conversation, instead of the whole prompt being prefilled again.
  //   spill_on(): the model has an open store (off by default, and then none of these run).
  //   snap_spill(slot, id): the bytes behind a snapshot - its pinned host buffers plus the host-side state (position, the
  //     YaRN rope delta, the PLE context) - are written to the store; a key, 0 = nothing was written. The id stays the
  //     engine's to free as usual: what the tier wins back is the slot's KV pages and the table's place, not
  //     driver-pinned bytes (nothing in this codebase releases a snapshot's host buffers; the store reuses them).
  //   kv_spill(slot, tokens): the slot's KV pages of positions [0, tokens) are copied out to the store while the slot
  //     still holds them; a key, 0 = nothing written.
  //   kv_restore(slot, key, tokens): the bytes of a KV record go into slot's pages, which the caller has reserved for
  //     them (kv_reserve(slot, tokens) or more). false = the record is gone (the cap took it, or a bad file).
  //   snap_restore_disk(slot, key): the snapshot's bytes come back from the store and the slot stands at its position,
  //     as after snap_restore. false = gone; the caller takes the cold path.
  virtual bool spill_on() const { return false; }
  virtual uint64_t spill_model_tag() const { return static_cast<uint64_t>(vocab()); }
  virtual void spill_clear() {}
  virtual uint64_t snap_spill(int slot, int id) { (void)slot, (void)id; return 0; }
  virtual uint64_t kv_spill(int slot, int64_t tokens) { (void)slot, (void)tokens; return 0; }
  virtual bool kv_restore(int slot, uint64_t key, int64_t tokens) { (void)slot, (void)key, (void)tokens; return false; }
  virtual bool snap_restore_disk(int slot, uint64_t key) { (void)slot, (void)key; return false; }
  // The bytes of a record the engine has consumed (they live on a slot now) leave the store: the space is the cap's to
  // keep for the sequences still spilled. A key of 0 is skipped; a record already gone is not an error.
  virtual void spill_drop(uint64_t kv_key, uint64_t snap_key) { (void)kv_key, (void)snap_key; }
  // kv_spill of an image that belongs to the snapshot record snap_key (a store may keep or evict the two
  // together, and stop a save whose snapshot is already gone). The default ignores the pairing.
  virtual uint64_t kv_spill_for(int slot, int64_t tokens, uint64_t snap_key) {
    (void)snap_key;
    return kv_spill(slot, tokens);
  }
  // kv_spill_for for a slot whose pages the caller gives back right after this call (an eviction, a preemption): a model
  // that can copy the image off the engine thread does, and returns the record's key at once with the record still being
  // written. It keeps the physical pages out of the pool until they are copied (kv_release(slot) then frees nothing the
  // copy still reads) and hands them back as the copy goes. Until the record commits, spill_has(key) is true and
  // spill_ready says false (a request that wants it waits for it; no one reads half of it); a spill_drop cancels it.
  // The default is the synchronous kv_spill_for.
  // keep: the slot keeps its pages (a write-ahead copy of a parked sequence, BatchConfig::store_policy ahead): the copy still reads them in
  // blocks, but none come back to the pool, so the saves-in-flight accounting below (kv_save_pending, kv_save_wait) leaves it out until the
  // slot's pages are released (kv_release / kv_trim), when it counts as any other save.
  virtual uint64_t kv_spill_async(int slot, int64_t tokens, uint64_t snap_key, bool keep = false) {
    (void)keep;
    return kv_spill_for(slot, tokens, snap_key);
  }
  // Pages held back for saves in flight (kv_spill_async): true while any are. The engine does not evict another
  // sequence for pages that are on their way back.
  virtual bool kv_save_pending() const { return false; }
  // The engine needs pages the saves in flight hold: waits (a few ms at most) until some come back. true = a save is still
  // in flight, ask kv_reserve again; false = none (evict, or fail, as before). The model counts the time it waited
  // (KvOffloadIo::save_wait_s: the time the scheduler spent waiting for a save).
  virtual bool kv_save_wait() { return false; }
  // Engine thread, once per loop: pages of finished saves come back, a failed save's record is forgotten.
  virtual void spill_poll() {}
  // the store still holds record `key` (a reload checks the snapshot before it reads a multi-GiB KV image). The
  // default says yes, and the reload itself answers the miss.
  virtual bool spill_has(uint64_t key) const {
    (void)key;
    return true;
  }
  // Read-ahead of the file-tier records of a sequence the engine is about to continue (admission): the model starts the reads on
  // its reader threads, so the reload at placement is a copy out of memory. Idempotent; a model without the tier ignores it.
  virtual void spill_prefetch(uint64_t kv_key, uint64_t snap_key) { (void)kv_key, (void)snap_key; }
  // false while one of the two records is still being written or read ahead: the engine leaves the request waiting rather than
  // wait for it on the engine thread (the other slots keep stepping). A model without the tier says true.
  virtual bool spill_ready(uint64_t kv_key, uint64_t snap_key) const {
    (void)kv_key, (void)snap_key;
    return true;
  }
  // Until the background writers have nothing queued (shutdown's flush: its saves must not be dropped for a full queue).
  virtual void spill_drain() {}
  // The store's bytes on disk now (its cap's accounting), for the engine's stats.
  virtual uint64_t spill_disk_bytes() const { return 0; }
  // The n-gram table's row cache, for the engine's Stats::ple_cache (on = false: none).
  virtual PleCacheInfo ple_cache() const { return {}; }
  // The live expert exchange's counters, for the engine's Stats::expert_exchange (on = false: none).
  virtual ExpertExchangeInfo expert_exchange() const { return {}; }
  // The model's part of the runtime control (core/runtime_control.hpp), called by the engine thread between two steps: the expert
  // planner's eplb.* verbs, kv.set's grow floor and debug.set's pf_profile. Default: the model has none of them. runtime_params:
  // its settings with their values now (the engine caches them after each verb, for the schema and the state readout).
  virtual CtlResult runtime_set(const std::string &verb, const CtlArgs &args) {
    (void)args;
    return CtlResult::refuse("this model has no runtime `" + verb + "`");
  }
  virtual std::vector<CtlParam> runtime_params() const { return {}; }
  // The recorded step graphs' events (recorded, evicted, re-recorded, held) by kind, for the engine's Stats::graph_cache.
  // Read on the engine thread, which is the thread that records and evicts: no lock.
  virtual GraphCacheInfo graph_cache() const { return {}; }
  // The expert store's per-drive read counters, for the engine's Stats::expert_store (null: no store). Called every step: the
  // implementation hands out a snapshot that it refreshes now and then.
  virtual std::shared_ptr<const ExpertStoreInfo> expert_store() const { return nullptr; }
  // Records the store's cap or record bound removed, for the engine's Stats::spill_evictions.
  virtual uint64_t spill_evictions() const { return 0; }
  // The CPU primary tier (the store's host-RAM backend): its occupancy gauges and eviction counters, the payload bytes its
  // records hold, and the KV bytes one token takes over every card (what turns the pool's bytes into tokens). Zero / empty
  // for a model whose store is the directory alone.
  virtual model::KvCpuTierStats cpu_tier_stats() const { return {}; }
  virtual uint64_t spill_ram_bytes() const { return 0; }
  virtual uint64_t kv_token_bytes() const { return 0; }
  // The store's transfer counters (cumulative): the engine reads them around each save and reload for the offloading
  // metrics (core/kv_offload.hpp).
  virtual KvOffloadIo spill_io() const { return {}; }
  // The live expert exchange: why none runs (empty: one does), and holding it. Paused, no new round starts (one that
  // started is finished); the reads made meanwhile are not counted when it goes on. Called between steps.
  virtual std::string expert_exchange_missing() const { return "this model has no expert exchange"; }
  virtual void pause_expert_exchange(bool paused) { (void)paused; }
  // KV lending (qwen38). kv_blocks_lend(slot): the slot holds KV pages above the lend keep (they keep lent
  // experts out of VRAM); kv_reserve_lends(slot, tokens): that reservation would give lent experts back.
  virtual bool kv_blocks_lend(int slot) const { (void)slot; return false; }
  virtual bool kv_reserve_lends(int slot, int64_t tokens) const { (void)slot, (void)tokens; return false; }
  virtual bool kv_lending() const { return false; }  // lending is on: the two above can answer true
  // snapshots only at multiples of this, and prefill calls that start and end at its multiples with at least this many
  // rows compute every row as a cold prefill does (qwen35: 64): the engine sizes a
  // continued prompt's calls so (pf_call_rows, pc_cut)
  virtual int snap_align() const { return 1; }
  // > 0: a prefill call computes every row as a cold prefill does whatever its size, down to this many rows. A
  // continuation then needs only this many rows after it, and no call of a longer prompt is smaller: a chunk that would
  // leave fewer behind gives some of its rows up, and a cut that would end a shorter call is not taken. 0 = snap_align's
  // own rule. A multiple of snap_align, or a divisor of it that snap_align holds a whole number of times.
  virtual int prefill_min_rows() const { return 0; }
  // A budgeted prefill may need larger batches than the snapshot granularity.
  // A stricter override must be a multiple of snap_align and fit twice in a chunk.
  virtual int prefill_budget_align() const { return std::max(snap_align(), prefill_min_rows()); }
  // YaRN per request. Tier t holds positions < rope_tier_limit(t), ascending (the last = the
  // capacity); a fresh sequence runs in the tier set_rope_tier names (after begin, before its first prefill). One tier =
  // one factor for every request.
  virtual int rope_tiers() const { return 1; }
  virtual int64_t rope_tier_limit(int t) const { (void)t; return capacity(); }
  virtual void set_rope_tier(int slot, int t) { (void)slot, (void)t; }
  virtual bool prefix_strict() const { return draft_depth(1) > 0; }
  // Snapshots from inside a prefill call. snap_inside(): the model can; snap_arm(slot,
  // pos) before the slot's next prefill call (pos a multiple of snap_align strictly inside it): the call also captures the
  // state at pos; snap_take() right after the call stores it (an id; -1 = the store is full: free one and ask again; -2 =
  // nothing captured). The engine then keeps a request's prefix_mark cut inside one call instead of ending a call there.
  virtual bool snap_inside() const { return false; }
  virtual void snap_arm(int slot, int64_t pos) { (void)slot, (void)pos; }
  virtual int snap_take() { return -2; }
  // Whether continuing slot's state (snapshot id, -1 = its live state) keeps the model's own derived per-position state
  // complete (qwen35: the trained sparse-attention selector's resident index; false = the continuation runs without it).
  // Reported by the XEN_PC_LCP_LOG diagnostic.
  virtual bool prefix_tracked(int slot, int id) const { (void)slot, (void)id; return true; }
  // snap_fork maps dst's pages below the snapshot onto the source's (refcounted) and accepts a dst holding fewer pages
  // than that (BatchConfig::prefix_fork_unshared then reserves the rest after the fork)
  virtual bool kv_fork_shares() const { return false; }
  // A line for the engine's periodic log (BatchConfig::log_interval_s), printed after it: the model's own counters over
  // the same interval (qwen38: XEN_EXPERT_STATS). step_ms: the interval's median decode step; tokens: generated in it.
  // Empty = nothing to print.
  virtual std::string status_note(double step_ms, uint64_t tokens) {
    (void)step_ms, (void)tokens;
    return {};
  }
};

struct BatchConfig {
  ModelInfo model;              // name, max_model_len (0 = the model's capacity), defaults
  std::vector<int32_t> eos_ids; // generation stops at these (unless ignore_eos)
  AdmissionConfig admission;
  double log_interval_s = 10.0; // stderr status line while busy; 0 = off
  // While any request decodes, a prefill call is sized so that it takes about this long
  // (ms), from a cost model (fixed + per row) fitted to the engine's own recent prefill calls.
  // 0 = off: full prefill_chunk calls always.
  double prefill_stall_ms = 0;
  std::string tower_policy = "dynamic";  // the vision tower's policy at start: dynamic | host (--vision-tower; card has no placement)
  int tower_host_threads = 1;            // the CPU encode's threads (policy host; tower.set host_threads)
  double tower_demote_idle_s = 1800;  // --vision-tower dynamic: idle seconds on the cards before the tower goes back to host memory (tower.set demote_idle_s)
  // vLLM's chunked-prefill knobs, over the same loop (core/prefill_plan.hpp). While any request decodes, a prefill call
  // takes max_num_batched_tokens less the rows of the loop's decode step (a token and its drafts per stream), whole
  // quanta, and replaces the stall budget's time sizing. 0 = off: prefill_stall_ms sizes the call.
  int max_num_batched_tokens = 0;
  // The prompts in flight at once: this many (small ones as they came, then those with the fewest tokens left) take the
  // calls in turn, the one served longest ago first. 1 = the first of them runs to its end.
  int max_num_partial_prefills = 1;
  // A prompt longer than this takes at most this many rows per call beside decoding. 0 = off.
  int long_prefill_token_threshold = 0;
  // While any request decodes, a prompt prefilled in one call (it fits the call: a short
  // prompt) whose call is predicted longer than this (ms) runs in parts of whole layers with a decode
  // step between them (bit-identical to one call; its first token comes those steps later). Longer
  // prompts keep whole stall-budget calls. 0 = off. Calls with prompt logprobs never split.
  // When the recent decode steps take longer than this, a part takes about one step instead
  // (prefill_part_budget_ms).
  double prefill_part_ms = 0;
  // The longest time (ms) between two decode steps of the streams while a prompt is read, about: a prompt call stays a whole
  // chunk (not the token budget's or the stall budget's) and runs in parts of whole layers, a part G less the decode step's time
  // (core/prefill_plan.hpp part_ms), a decode step between the parts. Bit-identical to one call. Replaces max_num_batched_tokens
  // and prefill_stall_ms (and prefill_part_ms for prompt calls) while above 0; a model without split calls (prefill_layers 0)
  // is not affected. 0 = off.
  double max_decode_gap_ms = 0;
  // The waiting prompts one prefill call may carry (StepModel::prefill_begin_many; 0 / 1 = one
  // request per call). A member's rows are those of its own call, so replies do not change.
  int prefill_merge = 0;
  int sample_threads = 4;       // host threads sampling the rows of a step (1 = serial)
  // Prompt ids >= the vocabulary name image rows (the model's image input); the host sampler's penalties see
  // this token there (the input id of an image position in the model's format; -1: such ids are left out of the
  // penalties).
  int32_t media_token = -1;
  // The same per id (videos name the video token); empty = media_token for every id >= the vocabulary.
  std::function<int32_t(int32_t)> media_token_of;
  // The prefix cache, when the model has one (StepModel::snap_capacity() > 0). A finished request
  // leaves its sequence on its slot (parked: its KV pages, its live state and the snapshots taken after its prefill
  // calls); a new request continues the longest prefix of its prompt some slot holds a usable state for (in place on a
  // parked slot, or a copy of the KV into another slot), and prefills only the rest. false = every request from position 0.
  bool prefix_cache = true;
  int prefix_min_tokens = 256;   // a shorter common prefix is not reused (a slot's history is not given up for it)
  // A request's SamplingParams::prefix_mark (the server: where a chat's generation prompt starts) cuts a prefill call near
  // there (pc_cut: a snapshot the conversation's next turn continues from) when the mark is at least this far into the
  // prompt. The cut costs an extra call; below the mark the prompt is cheap to redo.
  int prefix_mark_min = 1024;
  // KV offloading to the file-system tier (model/kv_spill.hpp), from --kv-offloading-size and the `fs` secondary tier of
  // --kv-transfer-config (serve/kv_offload.hpp parses them). What the prefix cache's RAM tier gives up - a parked sequence
  // whose KV pages were handed to another request, a preempted request, an evicted cache entry - is written to the
  // directory (one file per record, .tmp + fsync + rename, so a reader sees a whole record or none) and its tokens kept in
  // the engine's index (a record is one "chunk" of the tiering metrics). The next request whose prompt starts with those
  // tokens reads the bytes back onto a slot and prefills only its new tail. Off ("") by default: then no part of it runs.
  // The names inside the engine and the store are b-line's (kv_spill_*) so its fixes still diff; the surfaces (flags,
  // settings, log lines, metrics) take vLLM's.
  // The CPU primary tier (--kv-offloading-size, native backend): the model's store is a pinned host pool of kv_cpu_bytes;
  // kv_spill_dir, when also named, is the file-system tier behind it. With a pool and no directory nothing is written to disk
  // and nothing outlives the process (no index file, no shutdown flush).
  bool kv_cpu_tier = false;
  uint64_t kv_cpu_bytes = 0;
  std::string kv_spill_dir;
  double kv_spill_gib = 0;    // the cap over the directory (the tier entry's xen_max_bytes); 0 = uncapped
  int kv_spill_records = 64;  // at most this many sequences held on disk (xen_max_records; least recently used first; 0 = no bound)
  int64_t kv_spill_min_tokens = 1024;  // a sequence shorter than this is not worth a write (xen_min_tokens)
  // When a sequence's state goes to the RAM / file-system tier (kv_store_policy; kv.set store_policy, store_after_requests):
  //   "fast"  eviction and preemption drop a sequence at once and never copy it; one whose state is already in the tier comes back from
  //           there on its next request, one that is not is prefilled again.
  //   "ahead" fast, plus a write-ahead copy of a parked sequence (its newest snapshot and the KV image below it, copied off the engine
  //           thread, the pages kept) once it has served store_after_requests requests that each continued the one before.
  //   "evict" the copy is made at eviction or preemption (the scheduler waits for pages the copy holds).
  // The BatchConfig default is the previous behaviour; the server's default is "fast" (serve::Options::kv_store_policy).
  std::string store_policy = "evict";
  int store_after_requests = 2;  // ahead: the Nth request of a sequence (a request that continues the previous one's state) is the first copied
  KvOffloadInfo kv_offload_info;       // what vllm:kv_offload_config_info reports (filled by the server's options)
  // With a model that snapshots inside a prefill call (StepModel:snap_inside), the cut's
  // snapshot is taken inside the call that spans it instead of ending a call there (the same state bits, no extra call).
  // false = the cut calls (an A/B switch for probes; no server setting).
  bool prefix_inside = true;
  // In-flight prefix sharing: a waiting request whose prompt starts like the prompt a running request is still
  // prefilling waits for that prefill to pass their common part (its snapshot is taken there) and forks from it,
  // instead of prefilling the same tokens again in another slot (BatchEngine::pc_leader). Only for a common part of
  // prefix_min_tokens or more that the running request has not prefilled yet. false = every request placed at once (an
  // A/B switch for tests and probes; no server setting).
  bool prefix_share = true;
  // A parked sequence's live state after its decode steps is a valid continuation, but its output rows were computed by
  // decode steps where the run without the cache prefills them: other last bits, so a reply can differ from the cold
  // run's. false = a request continues from the snapshot at its previous prompt's mark instead and prefills
  // the reply again (results identical to the run without the cache); true = no reply re-prefill, and the live state
  // continues a prompt however few rows follow it (no snap_align rule for it: its numerics are not a cold prefill's).
  bool prefix_live = false;
  // Optional second prefix-cache tier: checkpoints persisted in a directory across server restarts. Empty dir / 0 GiB
  // = off. The model must support disk checkpoints (StepModel::snap_disk_key).
  std::string prefix_disk_dir;
  std::optional<double> prefix_disk_gib;  // the directory's size cap; nullopt = auto (BatchEngine::disk_open)
  int64_t prefix_disk_max_age_s = 0;
  // Snapshot policy switches (all off = the policy above, bit for bit). The server turns prefix_mark_last and
  // prefix_slot_reserve on unless told otherwise (serve::Options::pc_mark_last / pc_slot_reserve) and takes
  // prefix_fork_unshared from XEN_PC_FORK_UNSHARED. See pc_cut / pc_free_one / place.
  // prefix_mark_last (XEN_PC_MARK_LAST=1): the mark's own aligned position is the request's cut also when it is the cold
  // run's last call start (the prompt ends less than snap_align after it), and the snapshot at the prompt's last aligned
  // call end is a mark too. Today's rule keeps snap_align rows after a cut, so with snap_align == prefill_chunk the cut
  // lands one chunk below the snapshot the next turn continues from, and that one stays plain: once the store is full of
  // marks a plain save finds nothing it may displace and is not taken at all. No call boundary moves: outputs are unchanged.
  bool prefix_mark_last = false;
  // prefix_mark_head (XEN_PC_MARK_HEAD=1): a request's SamplingParams::prefix_head (aligned down to snap_align) also ends a
  // prefill call, and the snapshot there is a mark (pc_head). A model with recurrent state continues only from a
  // snapshot, and the reply-start mark alone is past where a new conversation with the same system prompt and tools
  // differs: without it such prompts are read from the start every time. Costs one call boundary per cold prompt;
  // both sides keep a cold prefill's numerics (aligned, snap_align rows or more after it).
  bool prefix_mark_head = false;
  // prefix_slot_reserve (XEN_PC_SLOT_RESERVE=1): one snapshot per slot is never given up for another slot's snapshot: a
  // parked slot's newest one its next turn can continue from (below its last prompt's end with a drafter, at or below
  // it without: prefix_strict), a running slot's newest. The store's LRU runs over the rest; the asking slot's own
  // snapshots are thinned as before; marks keep their rule.
  bool prefix_slot_reserve = false;
  // prefix_fork_unshared (XEN_PC_FORK_UNSHARED=1): a fork onto another slot whose pages below the snapshot the model
  // shares (StepModel:kv_fork_shares) counts and reserves the pages past it only, after the fork. The same pages end up
  // mapped (the outputs are unchanged); only the transient double reservation of [0, R) goes.
  bool prefix_fork_unshared = false;
  // KV lending vs the prefix cache (qwen38, StepModel::kv_blocks_lend). lend_park_s: a parked sequence holding pages above
  // the lend keep is dropped after this many seconds parked (its experts are lent again while idle; 0 = never).
  // lend_pressure: when a reservation would give lent experts back, first drop parked sequences holding pages above the
  // keep, least recently used first: "kv" = never (KV wins, the experts go), "lru" = any such parked sequence, "idle" =
  // those parked at least lend_grace_s.
  double lend_park_s = 3600;
  std::string lend_pressure = "kv";
  double lend_grace_s = 60;
  // The thinking budget (--thinking-budget / XEN_THINKING_BUDGET; a request's own `thinking_token_budget` as
  // SamplingParams::thinking_budget). A request whose prompt ends inside its reasoning block (SamplingParams::reasoning_open,
  // the server sets it for a thinking chat) and has a budget N >= 0 may emit N reasoning tokens; at the Nth the engine closes
  // the block itself: the request's pending drafts are dropped, its closing string (thinking_close, the encoded
  // --thinking-end-str) is emitted one token per step in place of the model's picks, and the request keeps generating its
  // answer with the tokens `max_tokens` still leaves it. The same cut fires earlier when the budget would otherwise run out
  // inside the close and leave the answer empty: fewer than thinking_close.size() + kThinkingHeadroom tokens of `max_tokens`
  // left. A request that closes its own block first (it emits thinking_end) is never touched. thinking_budget is the budget
  // of a request that names none (0 = none: such a request is not touched and the engine decodes exactly as before). With
  // neither a closing string nor the block's end token there is nothing to inject and no request is cut. A
  // request with a structured-output constraint (response_format, a guided_* field, a forced tool call) is cut the same way, and
  // its close ends at thinking_end: its grammar starts right after that token and takes no whitespace first.
  int thinking_budget = 0;
  std::vector<int32_t> thinking_close;  // --thinking-end-str encoded with the checkpoint's tokenizer (empty = no cut)
  int32_t thinking_end = -1;            // the id of "</think>" (the block's own end; -1: the tokenizer has no such token)
  static constexpr int kThinkingHeadroom = 8;  // answer tokens the close must leave room for
  // The draft depth of a speculative step chosen from the running requests' acceptance
  // (per request: an average of each draft position's acceptance given the ones before it, over its recent steps) and the
  // engine's own step times per (sequences, rows per sequence): the depth in [0, StepModel::draft_depth(n)] with the most
  // tokens per ms, held unless another is better by depth_margin; every depth_explore-th step drafts the full depth (the
  // positions past a lower depth keep being measured), at most one change per depth_hold steps at a sequence count.
  // false = always draft_depth(n).
  bool adaptive_depth = true;
  double depth_margin = 0.10;
  int depth_hold = 32;  // spec steps at one sequence count between two depth changes
  int depth_explore = 16;
  // With a model that takes unequal segments (StepModel::unequal_segments) and adaptive_depth,
  // a depth per request: the k requests with the most expected tokens draft d tokens each, the rest none, the (k, d) with
  // the most expected tokens per ms (also where one depth for all is 0). false = one depth for all.
  bool unequal_segments = true;
  // Lookup drafting: with a drafter loaded, a step's drafts may come from the
  // request's own tokens instead: the latest earlier occurrence of its last `lookup` tokens (prompt + output) proposes the
  // tokens that followed it (up to the step's depth). Used for a step when, for every decoding request, the lookup's recent
  // yield (each proposal scored against the tokens that came, also on steps it did not draft) beats the drafter's; the
  // model's drafter pass of that step is skipped (its context deferred). Lossless: drafts only decide how many tokens a
  // verify keeps. 0 = off; else the match length (2..8).
  int lookup = 0;
  // Deep lookup: a copying request's lookup proposes as many tokens as the step's rows can carry for one sequence (up
  // to kDepthMax), not only the drafter's depth for this many sequences. A copy is right far more often than a draft,
  // so at 2-4 streams it fills segments the depth table keeps short. Needs `lookup`; lossless like it.
  bool lookup_deep = true;
  // Jump-forward: a constrained request whose grammar forces its next tokens (TokenConstraint::forced: a key, a
  // closing bracket, a fixed literal) verifies those as its drafts, instead of the drafter's, when the drafter's first
  // draft is not allowed there. Lossless: they are drafts, checked like any other.
  bool jump_forward = true;
  // Grammar draft pick: where a constrained request's draft is ruled out by its grammar, the drafter's best candidate
  // there that the grammar allows takes its place (StepModel::draft_cands, best first) and the drafts after it are
  // checked as before. Lossless: they are drafts, checked like any other.
  bool grammar_draft_pick = true;
  // The time a request's output constraint may take to match (core/constraint_budget.hpp): past it the request ends with
  // an error (an optional constraint, the server's tool-call grammar, stops constraining and the request goes on), so one
  // slow grammar cannot hold every step of the batch. Off by default (per_token 0).
  MatchBudget grammar_match{};
  // Rows by the drafts' confidence: with a model that offers it (StepModel::conf_layouts), a step's rows go to the
  // drafts most likely accepted - k requests verify b rows, the rest b2 - among a fixed set of layouts whose step
  // graphs were recorded ahead, the one of the most expected tokens per ms (StepModel::conf_update_ms). A draft's
  // chance is learned per (draft position, the drafter's probability of it). Lossless: the rows only decide how many
  // drafts a verify can keep. false = off.
  bool conf_rows = false;
};

// A scratch request of the warm-up: its output is dropped.
struct WarmRequest {
  std::vector<int32_t> prompt;
  SamplingParams params;
};

class BatchEngine final : public Engine {
 public:
  static constexpr int kIdleBudget = 64;  // StepModel::idle_work units per call (qwen38: 64 lent experts)
  BatchEngine(StepModel &m, BatchConfig cfg);
  ~BatchEngine() override;

  void start(EventSink *sink) override;
  void stop() override;
  void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams &params) override;
  void cancel(uint64_t id) override;
  // The step thread resizes the pool between steps and answers (without a running thread: the caller's, at once). Waits at
  // most kResizeWaitS for the thread; a late answer is dropped, the resize still happens.
  memory::KvResizeResult kv_resize(const memory::KvResizeAsk &ask) override;
  static constexpr int kResizeWaitS = 120;
  // The drafter's runtime state: a cap on the draft tokens per step (-1: none), read by the step thread at the start of each
  // speculative step (an atomic: a change lands at the next step boundary). 0 = off. Never above the start number.
  SpecResult spec_set(const SpecAsk &ask) override;
  // sched.set, kv.set, defaults.set (thinking budget), debug.set, eplb.*: posted to the step thread, applied between two steps (a
  // job like kv_resize's), answered; waits at most kResizeWaitS. Without a running thread the caller's, at once.
  CtlResult runtime_set(const std::string &verb, const CtlArgs &args) override;
  std::vector<CtlParam> runtime_params() const override;
  // The vision tower's placement (core/tower_placement.hpp): the step thread does it between steps (queued like kv_resize; run on
  // the caller's thread before start() / after stop()). Without a dynamic tower: Engine's answer.
  TowerResult tower_op(const TowerAsk &ask) override;
  Stats stats() const override;
  std::vector<SlotInfo> slots() const override;
  const ModelInfo &model() const override { return cfg_.model; }
  bool ready() const override { return ready_.load(std::memory_order_acquire); }
  // Pins every prefix-cache snapshot host buffer now, on the calling thread; returns the ids pinned. The backend's start
  // calls it before the warm-up and the listener, while no step runs (the pin cannot race a copy-engine transfer). Without
  // it, loop() finishes the pinning before it admits a request, and ready() stays false until then.
  int prepin();
  std::optional<Controls> controls() const override;
  uint64_t control(const ControlValues &next) override;
  // Warm-up before serving: the first use of a shape pays one-time costs
  // (the first prefill call, step / drafter graph recording). Runs the waves through the step
  // loop one after another (a wave's requests submitted together, the next wave once all finished),
  // output dropped, then clears what they leave behind: the stats and the prefill cost model's
  // samples. Call before start(), not while serving. Returns the wall time in ms; throws if a
  // request ended in an error.
  double warm_up(const std::vector<std::vector<WarmRequest>> &waves);
  // Re-read the model's KV pool into stats() (kv_pool_tokens, kv_used_tokens) after the model re-sized it outside a step
  // (qwen35's kv_fit after the warm-up); /v1/models reports it. Call before start(), not while serving.
  void kv_refresh() { kv_stats(); }
  // Rows of the next prefill call while requests decode (the stall budget through the cost model).
  int budget_rows() const;
  std::pair<double, double> pf_fit() const;  // prefill call ms = a + b rows, from the recent calls

 private:
  // A prompt token's logprob target: an image id (>= the vocabulary) scores the image token (the input id of an image
  // position in the model's format); -1 (no target) without BatchConfig::media_token
  int32_t media_lp(int32_t t) const { return t < m_.vocab() ? t : cfg_.media_token_of ? cfg_.media_token_of(t) : cfg_.media_token; }
  using clock = std::chrono::steady_clock;
  struct Submit {
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    SamplingParams params;
    clock::time_point t_submit;
    // in-flight prefix sharing: it waits for request hold_id's prefill to reach hold_len (pc_leader)
    bool held = false;
    uint64_t hold_id = 0;
    int64_t hold_len = -1;
    uint32_t save_defers = 0;  // loops its placement was put off for pages a slot save still held (RequestFacts::save_defers)
    clock::time_point lookup_wait{};  // when its placement first waited for its offload record's read-ahead (vllm:kv_offload_lookup_async_delay_seconds)
  };
  struct Req {
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    SamplingParams params;
    std::unique_ptr<Sampler> sampler;  // host path only
    std::vector<Sampler::Row> prep;  // its verify rows, prepared in parallel (spec_step)
    std::vector<Sampler::LpStats> prep_lp;  // their logprob statistics (host rows with logprobs)
    std::unique_ptr<TokenConstraint> constraint;
    int slot = -1;
    size_t prefilled = 0;              // prompt tokens on the model
    int64_t pos = 0;                   // tokens on the slot
    int32_t next = -1;                 // the last emitted token (fed by the next decode step)
    int32_t generated = 0;
    bool host = false;                 // needs logits on the host
    std::vector<TokenLogprob> prompt_lps;  // prompt logprobs, sent with the first event
    std::vector<int32_t> drafts;           // speculative: the drafts for the next step
    std::vector<int> tree;  // their parent rows when they are a tree (StepModel::draft_parents)
    clock::time_point t_submit, t_admit;
    uint64_t pf_served = 0;            // the loop stamp of this request's last prefill call (pf_seq_); prompts in flight rotate on it
    clock::time_point pf_t{};          // when that call started: a long prompt waiting too long since then (or since t_admit) gets one (pfplan::pick)
    RequestFacts fx;                   // what it alone saw (core/request_facts.hpp): plain counters, the engine thread's, sent on its last event
    clock::time_point t_first{};       // XEN_REQ_LOG: its first emitted token
    size_t cached = 0;                 // prompt tokens continued from the prefix cache (first event, XEN_REQ_LOG)
    uint32_t dec_steps = 0;            // XEN_REQ_LOG: decode steps it took part in
    uint64_t dec_peers = 0;            // XEN_REQ_LOG: the other requests in those steps, summed
    // (shared KV pool): the emitted tokens, the submitted prompt's length; a preempted request (its pages taken
    // for another) waits in resume_ and recomputes its KV: prompt = the submitted prompt + every emitted token
    std::vector<int32_t> out;
    size_t prompt_len = 0, prompt_counted = 0;  // prompt_counted: prompt tokens already in Stats::prompt_tokens
    // The prompt tokens its first placement continued, by where from (Stats::prompt_src_*): a parked slot's live state or a snapshot,
    // or an offload record. Tokens counted into prompt_tokens up to their sum are cache hits, the rest computed.
    size_t hit_local = 0, hit_ext = 0;
    clock::time_point lookup_wait{};  // as Submit::lookup_wait
    clock::time_point t_last_tok{};   // its previous token event (vllm:inter_token_latency_seconds)
    uint64_t itl_epoch = ~0ull;       // the itl_epoch_ of its last emitted token: one sample per event, however many tokens it carries
    bool resumed = false;  // re-prefilling after a preemption (no prompt logprobs, no TTFT sample)
    int64_t snap_armed = -1;  // the cut position its current prefill call captures a snapshot at (snap_arm)
    int64_t share_cut = -1;   // a snapshot is taken here: waiting requests continue from it (pc_leader; set per loop)
    bool preempt = false;  // marked in this loop's KV check: moves to resume_ after the step
    bool paused = false;   // preempted with its KV in host memory: it keeps its slot and state (pause_to_host)
    int wire_timeouts = 0;  // the model calls of its whose waits between the cards expired (wire_recover)
    int tier = 0;  // its YaRN tier (StepModel::rope_tiers); past the tier's positions it resumes in the next
    bool aborted = false;  // its split prefill call was dropped (the slot's live state is undefined)
    bool no_cache = false;  // its slot's state was out of step with the engine's (KvCapacityError): placed again without the prefix cache
    bool inputs_ready = false;  // its prompt's input work is done (StepModel::prefill_inputs_begin)
    bool pc_dropped = false;  // finished, its pages taken in this loop's KV check: nothing to park
    // draft position j's acceptance given j - 1 accepted (-1: unseen); 15 positions (kDepthMax)
    float acc_p[15] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
    int acc_n[15] = {};  // its observations
    // lookup drafting (BatchConfig::lookup): the request's tokens (prompt, then each emitted one), the index of its
    // `lookup`-token windows (hash -> the position after the latest occurrence whose next token is known), the proposals
    // not yet scored (position, tokens), each drafter's recent yield (tokens per step) and whether this step's drafts are
    // the lookup's
    std::vector<int32_t> lk_hist;
    std::unordered_map<uint64_t, int32_t> lk_idx;
    size_t lk_indexed = 0;  // windows ending before this position are in lk_idx
    std::deque<std::pair<size_t, std::vector<int32_t>>> lk_pend;
    float lk_yield = 1.f, df_yield = 4.f;
    bool lk_used = false;
    bool jf_used = false;  // the drafts from jf_from on are the grammar's forced tokens (jump_forward)
    int jf_from = 0;
    // XEN_GRAMMAR_DRAFT_LOG: the step's first draft the grammar rules out (pos -1: none), its drafter candidates and
    // which of them the grammar allows there; logged with the target's token at that position after the verify
    struct Rejected {
      int pos = -1, forced = 0;
      int32_t draft = -1;
      int32_t cand[16] = {};
      uint16_t allowed = 0;
      bool have = false, tree = false;
    } rej;
    // how often its allowed candidates could not decide a row (an average: a miss counts 1); above kCandMiss the
    // request asks for full rows, with a step on candidates every kCandProbe to see whether that changed
    mutable float cand_miss = 0.0f;
    mutable uint32_t cand_probe = 0;  // the steps it asked for full rows since (kCandProbe)
    bool lay_draft = false;  // drafting in pick_layout's last layout (kept unless another leads by kLayStick)
    bool lay_deep = false;  // in pick_deep's deeper class (kept likewise)
    std::vector<float> conf;  // its drafts' probabilities under the drafter (StepModel::draft_probs; empty: unknown)
    // The thinking budget (BatchConfig::thinking_budget): reasoning tokens the request may still emit before the engine
    // closes its reasoning block (-1: not counting, because the request has no budget, does not start inside its
    // reasoning, already closed the block itself, or the engine cut it), and the closing tokens still to emit.
    int32_t think_left = -1;
    std::vector<int32_t> think_force;
    bool think_forced_tail = false;  // the last token emitted was the engine's close, not the model's pick (its drafts would continue the pick)
  };
  // A row to sample on the host: in (logits row), out (token, its logprob).
  struct Pick {
    Req *r = nullptr;
    const float *row = nullptr;
    const int32_t *cid = nullptr;  // the row's candidates instead of row (cn > 0)
    const float *cval = nullptr;
    int cn = 0;
    bool cmasked = false;  // the candidates were selected under the request's mask (StepModel::logits_cands_masked)
    int32_t tok = -1;
    TokenLogprob lp;
    bool has_lp = false;
  };

  void loop();
  bool is_stop(const Req &r, int32_t tok) const;
  // A frame model (StepModel::frame_width > 0) with something it cannot run (a drafter, the lookup, a shared KV pool,
  // the prefix cache, rope tiers, a media token): std::invalid_argument naming it.
  void check_frame_model() const;
  bool jump_forward(Req &r);
  // One request's drafts against its grammar (jump_forward).
  struct DraftWalk {
    DraftCands cands{};  // the drafter's candidates per position
    bool tree = false;   // the drafts came as a tree
    int rejected = 0;    // drafts ruled out: from the first to the chain's end, or a tree's dropped nodes
    int picked = 0;      // of those, replaced by a candidate
    bool forced = false;  // the grammar's forced tokens were put in
  };
  static constexpr int kLogForced = 4;  // the forced tokens XEN_GRAMMAR_DRAFT_LOG looks ahead
  // The candidate of that rank (0 = best), or -1 when it is outside the vocabulary: a mask has no bit for it and a
  // verify row no embedding.
  int32_t draft_cand(const DraftCands &c, int pos, int rank) const;
  void log_rejected(Req &r, const DraftWalk &w, int pos, const uint64_t *mask, TokenConstraint &c);
  // Puts the best candidate c allows at the ruled-out draft (c accepts it); false = none.
  bool pick_draft(Req &r, const DraftWalk &w, int pos, TokenConstraint &c) const;
  // r's chain on c (the state before its first draft), at most `rows` drafts after it.
  void walk_chain(Req &r, DraftWalk &w, TokenConstraint &c, int rows);
  // A constraint that cannot copy itself: the first draft only, against its mask.
  void check_first_draft(Req &r, DraftWalk &w);
  // Which nodes of r's tree the grammar allows (index 0 = the root, always kept); a dropped node takes those under it.
  static std::vector<char> allowed_nodes(const Req &r, std::unique_ptr<TokenConstraint> root);
  void walk_tree(Req &r, DraftWalk &w, std::unique_ptr<TokenConstraint> root);
  static constexpr float kCandMiss = 0.15f;
  static constexpr int kMaskedTiles = 32;  // the least T of a step with a constrained request (cands_for)
  static constexpr uint32_t kCandProbe = 16;
  static void cand_observe(const Req &r, bool decided);
  // Emits token `tok` for r (appends to ev); returns the finish reason (none = continues). `forced`: the engine's own
  // token (a thinking close) rather than the model's pick, so the request's stop tokens do not end it. `itl_out`: when
  // set, the request's inter-token gap goes there instead of into itl_add_ (spec_step's walks run on the sampling pool;
  // the engine thread merges their slots after the walks). The engine thread's own callers leave it null.
  Finish emit(Req &r, int32_t tok, TokenLogprob *lp, Event &ev, bool forced = false, double *itl_out = nullptr);
  // ---- the thinking budget (BatchConfig::thinking_budget) ----
  // The feature can do its one job: close the block. With neither a closing string nor the block's end token there is
  // nothing to inject, so every request runs as if it had no budget.
  bool think_on() const { return cfg_.thinking_end >= 0 || !cfg_.thinking_close.empty(); }
  // The request's reasoning block is still the engine's to close (a thinking request with a budget, no close armed;
  // a constrained one needs the block's end token, where its grammar starts).
  bool think_open(const Req &r) const {
    return think_on() && r.params.reasoning_open && r.think_left >= 0 && r.think_force.empty() && (!r.constraint || cfg_.thinking_end >= 0);
  }
  // The close is armed: its tokens go out one per step in place of the model's picks.
  bool think_pending(const Req &r) const { return !r.think_force.empty(); }
  // The next token to emit: the model's pick, or the armed close's next token when one is pending.
  int32_t think_take(Req &r, int32_t tok) {
    if (r.think_force.empty()) return tok;
    const int32_t t = r.think_force.front();
    r.think_force.erase(r.think_force.begin());
    return t;
  }
  // The block ran out its budget, or `max_tokens` no longer leaves room for the close and an answer.
  bool think_due(const Req &r) const;
  // Arm the close: drop the request's pending drafts (they continue the reasoning the cut abandons), queue its closing
  // tokens and count the cut.
  void think_cut(Req &r);
  // Logprobs on the model's side (device_logprobs) for the rows of the last step / verify:
  // row i belongs to reqs[i] (null: no logprobs wanted) and emitted toks[i]. Fills lps[i] (one model call).
  void device_lps(const std::vector<const Req *> &reqs, const int32_t *toks, std::vector<TokenLogprob> &lps);
  // the T of StepModel:logits_cands for a step's requests (the largest top_k of its host requests),
  // or 0 when one of them reads more than its top_k (a mask, a modifier, top_k off or above cand_tiles(), logprobs
  // without device_logprobs() or above kDevLpTop best).
  int cands_for(const std::vector<const Req *> &reqs) const;

 public:
  // A constrained row on the candidate path. ids / vals: the row's n candidates, `parts` equal blocks of whole 16-column
  // tiles, each block holding its part's T best tiles (by tile maximum; HeadCands). Keeps the allowed candidates in
  // fid / fval and says whether a draw over them is the draw over the masked full row: every allowed token is a
  // candidate, or the need-th best allowed candidate (need = top_k, 1 for greedy) beats every part's bound strictly (a
  // token outside the candidates is at most its part's T-th best tile maximum). An all-zero mask is no mask (as
  // Sampler::prepare): every candidate kept, exact. selected: the tiles were selected by their best ALLOWED value
  // (logits_cands_masked): with need <= T they always decide the row, ties included. A tile a part left out ranks after its
  // T selected ones (best allowed value, then the lower tile), so each of those holds an allowed token that comes before
  // every allowed token left out; a part with fewer than T tiles with an allowed token returned all of them.
  static bool masked_cands(const uint64_t *allowed, int64_t vocab, const int32_t *ids, const float *vals, int n, int T, int parts, int need,
                           std::vector<int32_t> &fid, std::vector<float> &fval, bool selected = false);

 private:
  // A request's draw on its candidate row under its constraint (sample_rows): -1 = the full row decides.
  int32_t masked_pick(Req &r, const int32_t *ids, const float *vals, int n, bool selected);
  // The masks of a step's rows for logits_cands_masked (row_mask_, row_masked_): a constrained request's row j has the
  // mask of the state its path leaves (the drafts before it accepted on a copy of its constraint); null = none.
  // parents[k] = request k's tree (null = a chain). Returns whether any row has a mask.
  bool step_masks(const std::vector<Req *> &reqs, const std::vector<int> &rr, const std::vector<int> &off, const int32_t *toks,
                  const std::vector<const int *> &parents, int rows);
  int cands_masked(int rows, int T, bool masks);
  std::vector<uint64_t> mask_buf_;          // the rows' masks (step_masks)
  std::vector<const uint64_t *> row_mask_;  // per row: into mask_buf_, or null
  std::vector<uint8_t> row_masked_;         // per row: its candidates were selected under its mask
  // Whether the constraint constrains a step whose rows carry these tokens (drafts): it constrains now, or it waits for a
  // token among them (a draft </think>: the rows after it are constrained).
  static bool constrains(const Req &r, const int32_t *t, int n);
  static constexpr int kDevLpTop = 20;  // the most top_logprobs the model's records carry (kernels::kLpMaxTop)
  void retire(size_t i, Finish f);
  // The request's counters as an event's `facts` (shared, read-only).
  static std::shared_ptr<const RequestFacts> facts_of(const Req &r) { return std::make_shared<const RequestFacts>(r.fx); }
  void fail_active(const std::string &what);  // after StepModel::recover
  // A model call threw util::WireTimeoutError: nothing it wrote counts. Each of its requests gives its slot back with all
  // the slot holds (no snapshot, no copy in the offload tier) and leaves as a preempted one: it reads its prompt and its
  // tokens so far again, which were all checked before they went out. It ends with an error instead at its
  // kWireTimeoutsMax-th time, or when its tokens were not kept. The other requests are not touched.
  void wire_recover(const util::WireTimeoutError &x, std::vector<std::pair<size_t, Finish>> &done);
  static constexpr int kWireTimeoutsMax = 8;  // 1 to 4 s each
  std::vector<util::WireTimeoutError> wire_late_;  // thrown where no stage of the loop handles it (a request left a shared call)
  void recover_late(std::vector<std::pair<size_t, Finish>> &done);  // wire_recover for each of them
  [[nodiscard]] bool lost_late(const Req &r) const;  // r's slot was in such a call: its state must not be kept
  // pages for the next decode step of the requests in cand (indexes in active_), oldest admitted first; when
  // the pool is out, the youngest other request is preempted (marked; pages released now). While a prefill call of the
  // youngest is under way and host memory could take it, the request that needs the pages sits the step out instead: the
  // call ends within a few loops and the prompt read so far is kept. A request no preemption can
  // serve ends with length (appended to done). Returns the requests that decode this step.
  std::vector<size_t> kv_ensure(const std::vector<size_t> &cand, std::vector<std::pair<size_t, Finish>> &done);
  void preempt_now(size_t i);  // mark + release the pages (+ abort its split prefill)
  // preempt_now, but the pages go to host memory; false (nothing changed): no room there, a prefill call of its is
  // under way, or one was lost (lost_late).
  [[nodiscard]] bool pause_to_host(size_t i);
  [[nodiscard]] bool in_prefill_call(const Req &r) const;  // a call of its runs in parts now: its pages cannot move
  // Host memory has room for r's whole prompt, the parked sequences there given up for it.
  [[nodiscard]] bool host_could_hold(const Req &r) const;
  // A paused request's pages back from host memory; false (nothing changed for it): the pool has no room for it yet.
  [[nodiscard]] bool unpause(Req &r);
  int64_t kv_step_ahead() const;  // the positions a decode step may write past a request's own
  // The pool's room past a returning request's own pages, per running request (at most the tokens it may still
  // generate): a sequence's move out and back takes ~0.2 s at 131,072 tokens, this many tokens take a stream seconds,
  // so a full pool does not move one back and forth.
  static constexpr int64_t kUnpauseRunwayTokens = 1024;
  void kv_stats();
  void sample_rows(std::vector<Pick> &picks);   // host picks of a step, rows in parallel
  void parallel(size_t n, const std::function<void(size_t)> &fn);
  void record_prefill(int rows, double ms);
  // One speculative step over the decoding requests dec (indexes in active_,: all of them
  // in one verify); appends their events, and (i, reason) to done.
  void spec_step(const std::vector<size_t> &dec, std::vector<std::pair<size_t, Finish>> &done, uint64_t &gen_add);
  // Adaptive draft depth (BatchConfig::adaptive_depth).
  // kDepthMax 15: a whole 16-row segment of one sequence (XEN_SEG_ROWS 16, XEN_DRAFT_DEPTHS); the
  // model's depth table (7 by default) caps every pick.
  static constexpr int kDepthMax = 15, kSeqMax = 64;  // kSeqMax: 64 sequences (qwen38 on four cards)
  static constexpr float kLkAlpha = 0.3f;  // lookup drafting: the weight of a step in each drafter's recent yield
  static_assert(sizeof(Req::acc_p) / sizeof(float) == kDepthMax && sizeof(Req::acc_n) / sizeof(int) == kDepthMax, "acc_p / acc_n per draft position");
  int pick_depth(const std::vector<size_t> &going, int depth_max);
  void depth_observe(Req &r, int drafted, int accepted);
  // Unequal segments on (BatchConfig::unequal_segments, the model's, adaptive depth).
  bool unequal_on() const { return cfg_.unequal_segments && cfg_.adaptive_depth && m_.unequal_segments(); }
  // the next step's depth per going request (their order); expected tokens of a step of r at depth d
  std::vector<int> pick_layout(const std::vector<size_t> &going);
  double expected_tokens(const Req &r, int d) const;
  static constexpr int kHetRows = 128;  // a layout's rows at most (qwen38's 128-row step)
  // A request drafting in the layout keeps its place unless another's expected tokens lead by this factor: a request
  // that starts drafting reads every context row deferred while it ran plain.
  static constexpr double kLayStick = 1.15;
  // A layout change needs this much more expected tokens per ms (below depth_margin's 10 %; depth_hold still
  // spaces the changes).
  static constexpr double kLayMargin = 0.03;
  // EMAs of a step's verify ms (the step without the accept) per (sequences, rows) and of its accept (commit + the
  // drafter's pass) per (sequences, drafts after it); counts < 0: warm-up steps to skip (constructor)
  double ver_ms_[kSeqMax + 1][kHetRows + 1] = {}, pass_ms_[kSeqMax + 1][2] = {};
  int ver_n_[kSeqMax + 1][kHetRows + 1], pass_n_[kSeqMax + 1][2];
  int cur_k_[kSeqMax + 1], cur_d_[kSeqMax + 1] = {};  // the held layout (cur_k_ -1: none yet, the constructor)
  uint64_t lay_since_[kSeqMax + 1] = {};
  // Two classes where the one depth for all is > 0 and leaves rows free (StepModel::deep_depth):
  // k requests draft dhi, the rest the one depth d; depth[i] of going[i] is raised in place. The (k, dhi) with the most
  // expected tokens per ms: ms = the verify of the layout's rows (ver_est) + the accept at its deepest draft (deep_ms_,
  // else the model's draft_pass_ms difference to a measured depth). Held as pick_layout's (kLayMargin, depth_hold).
  void pick_deep(const std::vector<size_t> &going, int d, std::vector<int> &depth);
  double ver_est(int N, int rows) const;  // the verify of N segments and `rows` rows: measured, else a measured neighbour scaled by the model's cost, else 0
  double deep_ms_[kSeqMax + 1][kDepthMax + 1] = {};  // EMA of the accept's ms per (sequences, deepest draft after it)
  int deep_n_[kSeqMax + 1][kDepthMax + 1] = {};
  int cur_k2_[kSeqMax + 1] = {}, cur_d2_[kSeqMax + 1] = {};  // the held deeper class (0 requests: none)
  uint64_t deep_since_[kSeqMax + 1] = {};
  bool explore_now_ = false;  // this step's layout is pick_layout's drafting explore (its accept not timed)
  bool lay_steady_ = true;    // this step's drafting requests drafted after the last step too (its pass timed)
  // Rows by the drafts' confidence (BatchConfig::conf_rows). conf_p_[j][b]: draft position j's acceptance given j
  // accepted before it, for drafts whose probability under the drafter falls in bin b of kConfBins over [0, 1] (-1:
  // unseen; the position's engine-wide mean glob_p_ then stands in); conf_tokens: a request's expected tokens at d
  // drafts by them; conf_observe: a verify's outcome; conf_layout: the step's rows per request (dec's order) from the
  // model's layout set, false = the mode does not apply to this step (rr stays).
  static constexpr int kConfBins = 10;
  float conf_p_[kDepthMax][kConfBins];
  double conf_tokens(const Req &r, int d) const;
  void conf_observe(const Req &r, int drafted, int accepted);
  bool conf_layout(const std::vector<size_t> &dec, const std::vector<int> &drafts_held, std::vector<int> &rr) const;
  // lookup drafting: index r.lk_hist's new windows, score the pending proposals, and propose up to k tokens after it
  void lk_index(Req &r);
  void lk_score(Req &r);
  std::vector<int32_t> lk_propose(Req &r, int k);
  void drafts_in_vocab(Req &r);
  double spec_ms_[kSeqMax + 1][kDepthMax + 2] = {};  // EMA of a spec step's ms per (sequences, rows per sequence)
  static constexpr int kWarmSteps = 2;
  int step_n_[kSeqMax + 1][kDepthMax + 2];  // timed steps per shape; < 0: warm-up steps still to skip (constructor)
  int cur_depth_[kSeqMax + 1];  // -1: none yet (the constructor)
  uint64_t depth_since_[kSeqMax + 1] = {};  // spec_steps_ at the last change
  float glob_p_[kDepthMax] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};  // every request's, the prior of a new one
  uint64_t spec_steps_ = 0;
  // The prefix cache. place: a free slot for a prompt (positions [0, need) of pages), continuing the longest
  // cached prefix when use_cache: returns the slot and sets start (prompt tokens already on it), or -1 (the pages are not
  // free even after evicting parked sequences: nothing changed).
  int place(const std::vector<int32_t> &prompt, int64_t need, bool use_cache, int64_t &start, int tier);
  // the smallest YaRN tier holding n tokens plus room to grow: the rest of max_tokens up to a quarter of the
  // tier, and at least a page and the step's writes ahead (rem: the tokens it may still generate)
  int tier_for(int64_t n, int64_t rem) const;
  struct Snap {
    int64_t pos = 0;
    int id = -1;
    bool mark = false;  // at a request's cut (pc_cut) or its prompt's end (kept over the plain call-end ones)
    uint64_t tag = 0;   // unique per snapshot, so a queued disk write cannot mistake a reused id for its own
  };
  struct SlotCache {
    std::vector<int32_t> hist;  // parked: the tokens behind the slot's state, and the one after them (pc_park)
    int64_t live = -1;          // parked: the position its live state continues from (-1: none)
    std::vector<Snap> snaps;    // ascending positions; valid while the slot holds its pages
    uint64_t tick = 0;          // last use
    std::chrono::steady_clock::time_point parked{};  // when it was parked (lend_park_s / lend_grace_s)
    int tier = -1;  // the YaRN tier of its sequence (a prefix is reused in that tier only)
    int64_t pend = -1;  // parked: its last prompt's length (prefix_slot_reserve; -1: none)
    // kv store policy (BatchConfig::store_policy): requests this sequence has served, each going on from the whole prompt of the one
    // before (pc_follows; 1 = the first; a request that only shares a prefix with another sequence starts at 1); the record its write-ahead copy made
    // (KvSpillIndex::Entry::id, 0: none) and the position that copy stands at.
    int chain = 0;
    uint64_t ahead_rec = 0;
    int64_t ahead_pos = 0;
    int64_t head = -1;  // parked: where its last prompt's shared head ends (pc_head; -1: none)
    // parked: its last prompt up to the header of the reply (SamplingParams::prefix_mark; a prompt without one: all of it), which
    // the next request of the same conversation repeats; served: that prompt was read to its end (-1 / false: nothing parked)
    int64_t turn = -1;
    bool served = false;
  };
  const Req *busy(int slot) const;  // the active or paused request on the slot (null: free)
  bool is_free(int slot) const;
  int64_t pc_tip(int slot) const;   // the furthest position the slot's cache continues from (-1: nothing)
  size_t pc_next_snaps(int slot) const;  // how many of its snapshots, oldest first, its next turn can continue from
  int pc_follows(const std::vector<int32_t> &T) const;  // the store policy's count for a request with prompt T, by the parked sequences (1: a new one)
  bool pc_other_chat(int slot, int64_t R) const;  // a prompt continuing slot's parked sequence from R is another chat's
  void pc_park(Req &r, Finish f);   // a retired request's slot keeps its sequence
  void pc_evict(int slot);          // a free slot's cache and pages dropped
  void pc_drop(int slot, int64_t above);  // snapshots past a position dropped (the slot writes there next)
  void pc_free_snaps(int slot);     // every snapshot of the slot
  void pc_snapshot(const Req &r, int64_t pos, bool mark, bool inside = false);  // inside: the call's capture (snap_take)
  // A saved snapshot into the slot's list, thinned out, a marked one queued for the disk. sequence: the slot's tokens.
  void pc_add_snap(int slot, Snap snap, const std::vector<int32_t> &sequence, int tier);
  int pc_pick_free(int not_this) const;  // the free slot a new sequence takes: an empty one, else the least recently used
  bool pc_inside(const Req &r) const;  // r's cut goes inside a call (StepModel:snap_inside)
  int64_t pc_tail_rows() const;        // the prompt rows a continuation needs after it (prefill_min_rows, else snap_align)
  int pf_call_rows(const Req &r) const;  // the next prefill call's rows when nothing decodes
  int64_t pc_head(const Req &r) const;  // where r's prefill is cut for the shared head's snapshot (-1: nowhere)
  bool wants_draft_cands(const Req &r) const;  // r's grammar walks its drafts with the drafter's candidates
  int64_t pc_cut(const Req &r) const;  // where r's prefill is cut for the next turn's snapshot (-1: nowhere)
  struct PcCand {  // a cached state a prompt can continue from
    int src = -1;   // its slot (-1: none)
    int64_t R = 0;  // the position
    int snap = -1;  // index in the source's snapshots; -1 = its live state (src -2: the record's place in spill_idx_ when chosen)
    int rank = -1;  // 2 a parked slot's live state, 1 its snapshot, 0 a running slot's snapshot
    uint64_t rec = 0;  // src -2: the offload record's id (KvSpillIndex::Entry::id), what pc_tier2_in reloads by
    int64_t ram_R = 0;  // the position the RAM tier alone continues (0: none); the file-system tier's query covers the tokens past it
  };
  PcCand pc_find(const std::vector<int32_t> &T, int tier) const;
  Req *pc_leader(const std::vector<int32_t> &T, int tier, int64_t &cut) const;  // the running request T waits for (null: none)
  bool pc_free_one(int current, bool mark);    // one snapshot out of the store (the least used slot's least useful); false: none
  bool pc_free_balanced(int current);  // the same with StepModel::prefill_min_rows
  size_t pc_victim(const SlotCache &c) const;
  size_t pc_spare(const SlotCache &c) const;
  bool pc_evict_lru(int keep_a, int keep_b);  // the least recently used parked slot's KV pages back; false: none holds any
  // A parked slot's KV pages back to the pool: its sequence moved to host memory when the model has room there (older
  // ones dropped for it, never keep_a / keep_b), else dropped.
  void pc_yield_pages(int slot, int keep_a, int keep_b);
  bool pc_host_room(int slot, int64_t tokens, int keep_a, int keep_b);  // makes it; false (nothing dropped): cannot
  // KV lending: parked sequences above the lend keep dropped (BatchConfig::lend_park_s / lend_pressure)
  void lend_park_timeout();
  void lend_pressure(int slot, int64_t tokens, int keep_a, int keep_b);
  double lend_park_wait_s() const;  // seconds until the next park timeout (< 0: none pending)
  void pc_clear();                  // every cache (the warm-up's end)
  memory::KvResizeResult kv_resize_now(const memory::KvResizeAsk &ask);  // engine thread, between steps
  CtlResult ctl_apply(const std::string &verb, const CtlArgs &args);     // engine thread, between steps
  CtlResult ctl_sched(const CtlArgs &args);
  std::string ctl_no_effect(const std::string &name) const;  // why the setting does nothing now (CtlParam::no_effect; empty: it acts)
  CtlResult ctl_kv(const CtlArgs &args);
  CtlResult ctl_defaults(const CtlArgs &args);
  CtlResult ctl_debug(const CtlArgs &args);
  void ctl_refresh();  // engine thread: the settings' values now, for runtime_params()
  std::vector<CtlParam> ctl_build() const;
  mutable std::mutex ctl_mu_;
  std::vector<CtlParam> ctl_params_;  // under ctl_mu_
  int cfg0_thinking_budget_ = 0;      // the thinking budget at start (defaults.set none)
  std::string cfg0_store_policy_;     // the store policy and its request count at start (kv.set store_policy / store_after_requests)
  int cfg0_store_after_ = 2;
  int max_active_ = 0;                // sched.set max_num_active_seqs: requests running at once; 0 = every slot (engine thread)
  // The most draft tokens request r may be given now: 0 for a request that opted out (SamplingParams::speculative) and while the
  // drafter is off, else the runtime cap (INT_MAX: none).
  static int spec_allow(const Req &r, int cap);
  std::atomic<int> spec_cap_{-1};  // spec_set: the cap on draft tokens per step (-1: none, 0: off)
  std::mutex spec_mu_;             // one spec_set at a time
  TowerResult tower_run(const TowerAsk &ask);  // engine thread, between steps
  std::unique_ptr<TowerPort> tower_port_;      // over m_ and the KV pool (built with the engine when the model has a dynamic tower)
  std::unique_ptr<TowerPlacement> tower_;
  void pc_stats();

  StepModel &m_;
  BatchConfig cfg_;
  EventSink *sink_ = nullptr;
  std::thread thread_;

  mutable std::mutex mu_;  // the inbox, the controls and stop_
  std::condition_variable cv_;
  std::vector<Submit> submits_;
  std::vector<uint64_t> cancels_;
  struct KvResizeJob {
    memory::KvResizeAsk ask;
    std::promise<memory::KvResizeResult> done;
  };
  std::vector<std::shared_ptr<KvResizeJob>> resizes_;  // asked of the pool, drained between steps
  struct CtlJob {
    std::string verb;
    CtlArgs args;
    std::promise<CtlResult> done;
  };
  std::vector<std::shared_ptr<CtlJob>> ctls_;  // runtime_set's verbs, drained between steps
  struct TowerJob {
    TowerAsk ask;
    std::promise<TowerResult> done;
  };
  std::vector<std::shared_ptr<TowerJob>> towers_;  // asked of the tower's placement, drained between steps
  Controls ctl_;
  bool stop_ = false;

  mutable std::mutex stats_mu_;
  std::FILE *draft_log_ = nullptr;  // XEN_GRAMMAR_DRAFT_LOG (Req::rej)
  Stats stats_;
  LoopClock loop_clock_;              // under stats_mu_
  std::vector<SlotInfo> slots_pub_;  // under stats_mu_: the active requests as of the last loop
  // The step thread's phase while it is in scope (a prefill call, a snapshot copied back), the one before it after.
  class PhaseScope {
   public:
    PhaseScope(BatchEngine &e, LoopClock::Phase p) : e_(e) { prev_ = e_.switch_phase(p); }
    ~PhaseScope() { e_.switch_phase(prev_); }
    PhaseScope(const PhaseScope &) = delete;
    PhaseScope &operator=(const PhaseScope &) = delete;

   private:
    BatchEngine &e_;
    LoopClock::Phase prev_ = LoopClock::Phase::decode;
  };
  LoopClock::Phase switch_phase(LoopClock::Phase p);
  void publish_slots();  // under stats_mu_

  // engine thread only
  std::deque<Submit> waiting_;
  std::vector<std::unique_ptr<Req>> active_;
  std::deque<std::unique_ptr<Req>> resume_;  // preempted requests, readmitted before waiting_ (a paused one holds a slot)
  bool kv_shared_ = false;                   // the model's slots share a KV pool
  std::vector<int> free_slots_;
  bool pc_on_ = false;                       // the prefix cache
  std::unique_ptr<PrefixDiskCache> disk_;    // optional disk tier (null = off)
  struct DiskJob {
    int slot = -1;
    int snap = -1;
    int64_t pos = 0;
    uint64_t tag = 0;
    std::vector<int32_t> tokens;
    bool has_guard = false;
    int32_t guard = 0;
    int tier = 0;
  };
  uint64_t snap_tag_ = 0;
  std::deque<DiskJob> disk_jobs_;            // marks waiting for an idle write
  void disk_open();                          // the tier of cfg_.prefix_disk_dir, when the model has disk checkpoints
  bool disk_idle_work();                     // one unit of disk work while idle (true = more)
  void disk_queue(int slot, const Snap &snap, const std::vector<int32_t> &sequence, int tier);  // its idle write
  int place_from_disk(const std::vector<int32_t> &T, int64_t need, int64_t ram_tokens, int tier, int64_t &start);
  // Whether the first n tokens name an image or a video. Those ids (past the vocabulary) are numbered anew by every
  // server process, so after a restart the same ids are another picture: such a prefix neither goes to disk nor comes
  // from it.
  [[nodiscard]] bool names_media(const std::vector<int32_t> &tokens, int64_t n) const;
  int tiers_ = 1;  // the model's YaRN tiers
  std::vector<SlotCache> pc_;                // per slot
  uint64_t pc_tick_ = 0;
  int pc_count_ = 0;                         // snapshots held
  std::optional<uint64_t> snap_host_bytes_;  // one snapshot's pinned host bytes (StepModel::snap_host_bytes), read once
  // KV offloading (BatchConfig::kv_spill_dir): the sequences the RAM tier gave up, with the model's store keys of their
  // bytes. spill_on_ is false unless the model has a store and the config names a directory: then none of this runs.
  bool spill_on_ = false;
  KvOffloadInfo kv_info_;  // BatchConfig::kv_offload_info once the tier is on (Stats::kv_offload)
  model::KvSpillIndex spill_idx_;
  model::KvSpillIndexFlusher idx_flush_;  // index.bin is written on this thread, never fsynced on the scheduler's (file-system tier only)
  // The state a slot gives up goes to the tier: its newest snapshot's bytes and the KV page image below it, with the
  // tokens behind them in spill_idx_. `hist` is the sequence's tokens (a parked entry's history, or for a preempted
  // request its prompt and output).
  // release_after: the caller gives the slot's pages back right after (pc_evict, preempt_now): the image may be copied off the
  // engine thread (StepModel::kv_spill_async). Every other caller keeps the pages and its copy is synchronous.
  void poll_saves();
  // place() leaves here what it did for the request it placed (the engine thread, read by the admission right after): a KV record
  // reloaded onto the slot, or the reason it answered -1. Reset at each call.
  RequestFacts place_fx_;
  bool place_save_defer_ = false;  // -1 because pages a slot save holds are not back yet
  bool place_ext_ = false;          // the placement continued from an offload record (not from a slot's own state)
  bool place_record_wait_ = false;  // -1 because the record's file is still being read ahead
  uint64_t itl_epoch_ = 0;          // bumped at every hand-off of events to the sink: tokens emitted between two bumps are one event
  InterTokenHistogram itl_add_;     // the token events' gaps since the last stats publish (engine thread; merged under stats_mu_)
  LookupSyncHistogram lookup_sync_add_;
  LookupAsyncHistogram lookup_async_add_;
  ExpertExchangeInfo xchg_seen_;   // the exchange's counters at the last loop: the difference is what the running requests went through
  bool save_busy_ = false;  // a KV image is being copied off this thread (the model's worker): the loop watches it until it is done
  // why a state goes to the tier: an eviction or preemption (done only under store_policy evict) or a write-ahead copy of a parked sequence
  // (store_policy ahead: the pages stay, the copy is off the engine thread)
  enum class Tier2Why { evict, ahead };
  void pc_tier2_write(int slot, const std::vector<int32_t> &hist, bool save_idx = true, bool release_after = false, Tier2Why why = Tier2Why::evict);
  void pc_store_ahead(int slot);  // pc_park's hook: the write-ahead copy of the slot's parked sequence when the policy and its request count ask for it
  void note_eviction(const std::vector<int32_t> &hist);  // a sequence's GPU state was dropped: with or without its copy in the tier (stats)
  enum StoreMode : int { kStoreFast = 0, kStoreAhead = 1, kStoreEvict = 2 };
  std::atomic<int> store_mode_{kStoreEvict};  // BatchConfig::store_policy as a number; the engine thread writes it (kv.set), stats() reads it
  std::atomic<int> store_after_{2};
  // The record c names comes back onto dst: its KV image into the pages place() reserved, its snapshot as snap_restore
  // would; found by its id (place()'s own evictions write and trim records, so the index's places move) and checked to
  // continue the prompt T. false = the cold prefill runs; start = the position the prompt continues from.
  bool pc_tier2_in(const PcCand &c, int dst, const std::vector<int32_t> &T, int tier, int64_t &start);
  // the model's transfer counters into the stats after a save or a reload, and the bytes the op moved into the size histogram
  KvOffloadIo tier2_publish_io(const KvOffloadIo &before, bool store);  // returns the counters it read
  // The persisted index of the file-system tier ("" without one: the CPU tier alone keeps its index in memory only), and the
  // CPU tier's housekeeping after a write: records the pool gave up leave the index, and their other half leaves the store.
  std::string spill_idx_path() const { return cfg_.kv_spill_dir.empty() ? std::string() : cfg_.kv_spill_dir + "/index.bin"; }
  void tier2_prune_gone();
  bool pc_reserved(int slot, size_t k, int current) const;  // prefix_slot_reserve: slot's snapshot k kept for it
  std::vector<Event> events_;
  // Events handed to the sink before the iteration ends - a step's tokens before
  // its drafter pass, a prompt's first token before its first drafts and the other requests' step. Only events that do
  // not finish their request: a finish still goes out at the iteration's end, after retire and the stats. A prompt's
  // first token does not keep its request out of the step that follows it.
  void publish_early(std::vector<Event> &evs);
  std::vector<float> logits_;
  int cand_T_ = 0;  // the T of the step's candidate rows
  std::vector<int32_t> cand_ids_;  // the step's candidate rows (StepModel:logits_cands)
  std::vector<float> cand_vals_;
  std::deque<std::pair<int, double>> pf_samples_;  // recent prefill calls: (rows, ms)
  bool pf_skipped_ = false;  // the last call's sample was left out of the fit (record_prefill)
  uint64_t pf_seq_ = 0;      // prefill calls started (stamps Req::pf_served)
  bool pf_long_last_ = false;  // the last one went to a prompt with more than pfplan::kSmallRows left (pfplan::pick)
  struct PfPending {  // a prefill call split into parts
    bool active = false;
    uint64_t id = 0;   // its request
    int n = 0, layers = 0, parts = 0;
    size_t depth = 0;
    double ms = 0;     // the parts' time so far
    std::pair<double, double> fit;
    clock::time_point t0;
    // a call for several requests (StepModel::prefill_begin_many); n = its rows with the padding
    struct Member {
      uint64_t id = 0;
      int n = 0;
      size_t depth = 0;
      bool read = false;       // its first token was read (pf_group_read)
      std::vector<float> row{};  // a sampled request's logits
      int32_t tok = -1;
      bool has_lp = false;
      TokenLogprob lp{};
    };
    std::vector<Member> group;  // empty: the call is id's alone
    bool finished = false;      // the model's call ended; the members complete in the loop's prefill stage
  };
  PfPending pf_pend_;
  // A prompt's input work in parts (StepModel::prefill_inputs_begin): its request, the parts run and their time.
  struct InputsPending {
    uint64_t id = 0;
    int parts = 0;
    double ms = 0;
  };
  std::optional<InputsPending> in_pend_;
  // Whether r's next prefill call waits for its prompt's input work. The first ask begins the work: with a budget (others
  // decode) one part runs now and the rest in later loops; without (budget_ms <= 0) all of it runs now and the call
  // need not wait.
  bool inputs_wait(Req &r, double budget_ms);
  void inputs_part(double budget_ms);  // the next part of the pending work (budget_ms <= 0: the rest)
  void inputs_drop(uint64_t id);       // id leaves (cancel, preemption): the work pending for it is dropped
  void pf_group_read();
  bool pf_group_leave(uint64_t id);
  // Runtime controls. take_control: the step thread, between two steps.
  [[nodiscard]] bool control_waits() const { return ctl_.applied_revision != ctl_.revision; }  // under mu_
  void take_control(const ControlValues &v);
  // A value one of the other verbs (runtime_set, spec_set) has changed: controls() shows it, and the next control(), which
  // asks for the whole set, keeps it. Any thread; not under mu_.
  template <class Set>
  void note_control(const Set &set) {
    std::lock_guard<std::mutex> lk(mu_);
    const bool waits = control_waits();
    const ControlValues before = ctl_.asked;
    set(ctl_.asked);
    if (ctl_.asked == before) return;
    ++ctl_.revision;
    if (!waits) ctl_.applied_revision = ctl_.revision;
  }
  // The step thread's copy of spec_cap_; drafts made under a larger one are dropped.
  void take_draft_cap();
  // The model's depths under draft_cap_ (one cap for both controls: spec_cap_ is asked, draft_cap_ is what the step thread took).
  static constexpr int kNoDraftCap = std::numeric_limits<int>::max();
  int draft_cap_ = kNoDraftCap;  // the most drafts a request verifies per step (ControlValues)
  [[nodiscard]] int draft_depth(int sequences) const { return std::min(m_.draft_depth(sequences), draft_cap_); }
  [[nodiscard]] int wide_depth() const { return m_.wide_depth() <= draft_cap_ ? m_.wide_depth() : 0; }
  // sampling workers
  struct Pool;
  std::unique_ptr<Pool> pool_;
  // status line
  clock::time_point log_at_;
  clock::time_point last_step_end_;  // the last decode step's end (XEN_PF_LOG)
  double pf_credit_ms_ = 0;          // XEN_PREFILL_SHARE: prefill time credit while others decode
  clock::time_point pf_loop_t_{};    // XEN_PREFILL_SHARE: when the previous loop decided
  std::vector<double> step_ms_;
  StepHistogram draft_add_;  // the drafting passes since the last stats publish (engine thread; merged under stats_mu_ with the step's)
  double dec_step_ms_ = 25;           // the decode step's time, smoothed (max_decode_gap_ms sizes the parts from it)
  // The last decode steps' ms, for the prompt-part length. A ring: recent_steps_ counts the steps written since the
  // engine last had no decoding request (the ring holds the last min(recent_steps_, kRecentSteps) of them).
  static constexpr size_t kRecentSteps = 8;
  std::array<double, kRecentSteps> recent_step_ms_{};
  size_t recent_steps_ = 0;
  void note_step_ms(double ms);
  // The median of the recent decode steps (0 before the first).
  [[nodiscard]] double recent_step_ms() const;
  // The length of a prompt part while others decode: BatchConfig::prefill_part_ms, or the recent decode step when that
  // is longer. Why: the decoders lose the call's whole time whatever the part count, while every part adds a step to
  // the new request's first token; a part no longer than the step keeps the decoders' gap within two steps.
  // 0 = parts off.
  [[nodiscard]] double prefill_part_budget_ms() const;
  uint64_t log_prefill_tokens_ = 0;
  uint64_t log_gen_tokens_ = 0;  // generated in the log interval (StepModel::status_note)
  double log_prefill_s_ = 0;
  uint64_t log_prefill_calls_ = 0;
  std::atomic<bool> ready_{true};
};

}  // namespace xenithium::core
