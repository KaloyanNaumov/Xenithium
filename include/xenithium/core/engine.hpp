// The core's interface to everything above it (server/, tools).
//
// Threading contract: the engine owns its step loop on its own thread. Callers only
// submit, cancel and read stats; all of those are thread-safe and never block on a
// step. Results come back through EventSink::on_events, called from the engine
// thread once per step with every request's tokens for that step, so the server pays
// one wake-up per step, not one per token.
//
// Every submitted id receives exactly one event with finish != Finish::none (its
// last); after it the id is never mentioned again. cancel() of an id still running
// produces that final event with Finish::cancelled; cancel() of an unknown or
// finished id is a no-op.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/core/graph_cache.hpp"
#include "xenithium/core/kv_offload.hpp"
#include "xenithium/core/expert_exchange.hpp"
#include "xenithium/core/runtime_control.hpp"
#include "xenithium/core/ple_cache.hpp"
#include "xenithium/core/request_facts.hpp"
#include "xenithium/core/tower_placement.hpp"
#include "xenithium/core/wire_timeouts.hpp"
#include "xenithium/memory/kv_resize.hpp"

namespace xenithium::core {

// Whether bitset m (bit t of word t / 64) allows token t; null = any token.
inline bool mask_allows(const uint64_t* m, int32_t t) { return !m || ((m[static_cast<size_t>(t) >> 6] >> (t & 63)) & 1); }

// A token-level constraint on a request's output (structured output). The engine starts
// one per request from SamplingParams::constraint, asks it for the allowed tokens before every pick
// and feeds it every emitted token.
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;
  // Bitset over the vocabulary (bit t of word t / 64) of the tokens allowed next; null = any token.
  virtual const uint64_t* allowed() = 0;
  virtual void accept(int32_t token) = 0;
  // Accepts the token when the constraint allows it (true); else the state stays as it was (false). The engine walks
  // drafts with it: a constraint that can check one token without its whole mask overrides it.
  virtual bool try_accept(int32_t token) {
    if (!mask_allows(allowed(), token)) return false;
    accept(token);
    return true;
  }
  // The token the constraint waits for before it constrains anything (a thinking chat's </think>), -1 = constraining
  // now. While it waits allowed() is null and the request decodes as an unconstrained one (the engine's fast paths).
  virtual int32_t waiting_for() const { return -1; }
  // Whether this token ends the wait (waiting_for() >= 0): the awaited one, or another that opens the constrained part.
  virtual bool starts_at(int32_t token) const { return token == waiting_for(); }
  // The constraint stopped constraining (its grammar library failed, or a token it does not allow was accepted): the
  // rest of the output may not follow the format. The engine ends the request with an error (SamplingParams::constraint_optional).
  virtual bool failed() const { return false; }
  // Why it failed, in words for the client's error (failed() true); empty = no reason beyond the failure itself.
  virtual std::string failure() const { return {}; }
  // The tokens the grammar forces next (jump-forward), at most max, without changing the state: a continuation no
  // other output may take before it, split into the longest allowed tokens. Empty = none (or not known). The engine
  // only proposes them as drafts: a different tokenization of the same text by the model is a rejected draft.
  virtual void forced(std::vector<int32_t>& out, int max) {
    (void)max;
    out.clear();
  }
  // An independent copy of the state (the engine steps it along a step's drafts for their rows' masks); null = the
  // constraint cannot copy itself (those rows are then selected without their masks).
  virtual std::unique_ptr<TokenConstraint> clone() const { return nullptr; }
};

// Immutable and shared by every request that uses it (the server caches compiled grammars).
class ConstraintSpec {
 public:
  virtual ~ConstraintSpec() = default;
  virtual std::unique_ptr<TokenConstraint> start() const = 0;
};

// Activation steering of a reply (a server started with --steering; ModelInfo::steering). Off: the reply is the plain
// model's.
struct SteerParams {
  bool on = false;
  std::string profile;  // one of the bundle's, empty = by the request's tools and effort
  bool tools = false;
  std::string effort;   // reasoning_effort, empty = not given
  std::optional<int32_t> think_open, think_close;  // the thinking block's tokens, when the tokenizer has them
  bool in_think = false;  // the prompt ends inside an open thinking block
};

struct SamplingParams {
  float temperature = 1.0f;  // 0 = greedy
  float top_p = 1.0f;
  int32_t top_k = 0;  // 0 = off
  float min_p = 0.0f;
  bool has_seed = false;
  uint64_t seed = 0;
  int32_t max_tokens = 16;
  bool ignore_eos = false;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  std::vector<int32_t> stop_token_ids;  // in addition to the model's EOS ids
  int32_t logprobs = -1;         // >= 0: each generated token's logprob + this many top alternatives
  int32_t prompt_logprobs = -1;  // >= 0: the prompt's logprobs (echo) + this many top alternatives
  std::unordered_map<int32_t, float> logit_bias;  // added to the logits before sampling (OpenAI logit_bias)
  std::shared_ptr<const ConstraintSpec> constraint;  // structured output: only allowed tokens are picked
  bool constraint_optional = false;  // the constraint fails mid-request: true = go on without it, false = Finish::error
  // Prefix cache: a prompt position worth a snapshot of the sequence state (the server sets it to
  // where a chat request's generation prompt starts: the conversation's next turn shares everything before it). -1 = none.
  int32_t prefix_mark = -1;
  // The prompt ends inside the request's reasoning block (a thinking chat: the template opened it): a reasoning-token
  // budget acts on it, the engine then closes the block for the request (Stats::thinking_cuts; BatchConfig::thinking_budget).
  bool reasoning_open = false;
  // This request's reasoning-token budget (the request's `thinking_token_budget`): >= 0 = that many tokens, -1 = no
  // budget for it, -2 = the engine-wide BatchConfig::thinking_budget (none when that is 0).
  int32_t thinking_budget = -2;
  // Whether this request may be drafted for (Xenithium's own request field `xen_speculative`, not a vLLM one: vLLM has no
  // per-request speculative setting). false: its decode steps carry one row, no drafts, whatever the drafter's global state;
  // true (the default) follows the drafter's runtime state (Engine::spec_set). An engine without a drafter ignores it.
  bool speculative = true;
  SteerParams steer;
  bool deny_tokens = false;  // the picks never take one of the ids the model was given to deny (StepModel::deny_tokens)
  // Prefix cache: where the conversation's fixed head ends (the server: the system message with the tools, when the
  // prompt starts with one). Every conversation with the same head renders the same tokens up to here, so a snapshot
  // here is continued by the next one (a new chat of the same agent, the next step of a stateless agent). -1 = none.
  int32_t prefix_head = -1;

  // Plain greedy decoding: the device's own picks, no logits leave the cards.
  bool greedy() const {
    return temperature <= 0.0f && repetition_penalty == 1.0f && presence_penalty == 0.0f &&
           frequency_penalty == 0.0f && logit_bias.empty() && !constraint;
  }
};


// Logprob of one token (natural log, over the full vocabulary after penalties and
// temperature) and the top alternatives, best first.
struct TokenLogprob {
  float logprob = 0.0f;
  int32_t rank = 0;  // 1 + the tokens with a larger logit
  std::vector<std::pair<int32_t, float>> top;
};

// `expired`: the request waited in the queue past the deadline (--queue-timeout) and was
// never admitted; it produced no output.
enum class Finish : uint8_t { none, stop, length, cancelled, error, expired };

const char* finish_name(Finish f);  // "stop", "length", ... ("" for none)

// Sampling defaults from a checkpoint's generation_config.json (temperature, top_p,
// top_k, min_p, repetition_penalty), applied to requests that do not set
// them. Missing file or keys leave `sp` unchanged; returns false only on a parse error.
bool load_generation_defaults(const std::string& model_dir, SamplingParams& sp, std::string& err);

// Who proposed the draft tokens a speculative step verified: the drafter (MTP, DFlash, ...) or the lookup over the
// request's own tokens (BatchConfig::lookup).
enum class DraftSource : uint8_t { drafter, lookup };

// One request's output for one step. MTP depth 3 accepts at most 4 tokens per step;
// the inline array keeps the per-step path free of allocations.
struct Event {
  static constexpr int kMaxTokens = 16;  // a step's tokens for one request (a 16-row verify keeps up to 16)
  uint64_t id = 0;
  uint8_t n = 0;
  int32_t tokens[kMaxTokens] = {};
  Finish finish = Finish::none;
  // The last token is a stop token (an EOS or stop_token_ids): counted in the usage but not
  // part of the text.
  bool stop_token = false;
  std::string error;  // set with Finish::error
  // With Finish::error: the HTTP status the request's error is (0 = an engine fault, 500). A request that cannot fit its slot is the
  // client's (400) and names its token counts in `error`.
  uint16_t error_status = 0;
  // Only when the request asked for them (SamplingParams::logprobs / prompt_logprobs):
  std::vector<TokenLogprob> logprobs;         // one per token in `tokens`
  std::vector<TokenLogprob> prompt_logprobs;  // once, on the request's first event: one per prompt
                                              // token, [0] has NaN (nothing predicts it)
  // Once, on the request's first event: the prompt tokens its prefill continued from the
  // prefix cache instead of computing (0 on a cold start); -1 on every other event.
  int32_t cached_tokens = -1;
  // Once, on the request's first event: seconds it waited for a slot (submit to admission); negative on every other.
  float queue_s = -1.0f;
  // A speculative step's verify: the draft tokens it checked for this request and how many it accepted. The accepted
  // drafts are the leading `min(accepted, n)` tokens, the rest are the model's own; 0 / 0 on a step without drafts.
  uint8_t drafted = 0;
  uint8_t accepted = 0;
  DraftSource draft_source = DraftSource::drafter;
  // Once, on the request's last event, when it ran on a slot (null on every other event, and on a request that never ran): what the
  // engine counted for this request alone (core/request_facts.hpp). A pointer, so an event of a step carries 16 bytes for it.
  std::shared_ptr<const RequestFacts> facts;
  // A speech model's step (StepModel::frame_width > 0): the frame its fed token completed, frame_width codes, code 0
  // first. Empty on a text model's events and on a speech request's first event (its prompt completes no frame).
  std::vector<int32_t> frame;
};

class EventSink {
 public:
  virtual ~EventSink() = default;
  // Engine thread. Must not block: copy and hand off.
  virtual void on_events(const Event* events, size_t n) = 0;
};

// Seconds histogram with fixed bounds (Prometheus le buckets), cheap to copy with Stats.
template <const auto &Bounds>
struct BasicHistogram {
  static constexpr int kBounds = static_cast<int>(std::size(Bounds));
  static constexpr const auto &bounds = Bounds;
  uint64_t bucket[kBounds + 1] = {};  // per bucket (not cumulative); the last one is +Inf
  double sum = 0;
  uint64_t count = 0;
  void observe(double seconds) {
    int i = 0;
    while (i < kBounds && seconds > bounds[i]) ++i;
    ++bucket[i];
    sum += seconds;
    ++count;
  }
  void merge(const BasicHistogram &other) {
    for (int i = 0; i <= kBounds; ++i) bucket[i] += other.bucket[i];
    sum += other.sum;
    count += other.count;
  }
};

// Request latencies: a millisecond to minutes.
inline constexpr double kRequestSecondsBounds[] = {0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 300};
using Histogram = BasicHistogram<kRequestSecondsBounds>;
// Decode steps: a few milliseconds each, so the buckets are 1 ms apart up to 16 ms (where a step's percentiles are read
// from them) and wider past it.
inline constexpr double kStepSecondsBounds[] = {0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011,
                                                0.012, 0.013, 0.014, 0.015, 0.016, 0.018, 0.020, 0.025, 0.030, 0.040, 0.050,
                                                0.075, 0.100, 0.150, 0.250, 0.500, 1.0};
using StepHistogram = BasicHistogram<kStepSecondsBounds>;

// Histograms under vLLM's names and buckets (vllm/v1/metrics/buckets.py, Loom code-vllm-upstream): tokens per request
// (build_1_2_5_buckets up to max_model_len; fixed here at 200000, what vLLM builds for a 262144-token window), tokens per
// engine step (ITERATION_TOKENS_BUCKETS), seconds between a request's token events (INTER_TOKEN_LATENCY_BUCKETS), and the
// offload connector's lookup delays (offloading/metrics.py).
inline constexpr double kRequestTokensBounds[] = {1,    2,    5,    10,    20,    50,    100,   200,    500,
                                                  1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000};
using RequestTokensHistogram = BasicHistogram<kRequestTokensBounds>;
inline constexpr double kIterationTokensBounds[] = {1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
using IterationTokensHistogram = BasicHistogram<kIterationTokensBounds>;
// inter-token latency: every ms from 1 to 50, then vLLM's INTER_TOKEN_LATENCY_BUCKETS (every vLLM le is kept: 0.01, 0.025 and
// 0.05 are among the ms steps). A decode ITL sits in 10-50 ms, where vLLM's three bounds made histogram_quantile's linear
// interpolation err by several percent (b-line 27789900: +4.8 % at p50, +6.7 % at p99 with 2-10 ms steps).
inline constexpr double kInterTokenSecondsBounds[] = {
    0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01,  0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017,
    0.018, 0.019, 0.02,  0.021, 0.022, 0.023, 0.024, 0.025, 0.026, 0.027, 0.028, 0.029, 0.03,  0.031, 0.032, 0.033, 0.034,
    0.035, 0.036, 0.037, 0.038, 0.039, 0.04,  0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.049, 0.05,  0.075,
    0.1,   0.15,  0.2,   0.3,   0.4,   0.5,   0.75,  1.0,   2.5,   5.0,   7.5,   10.0,  20.0,  40.0,  80.0};
using InterTokenHistogram = BasicHistogram<kInterTokenSecondsBounds>;
inline constexpr double kLookupSyncSecondsBounds[] = {0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1};
using LookupSyncHistogram = BasicHistogram<kLookupSyncSecondsBounds>;
inline constexpr double kLookupAsyncSecondsBounds[] = {0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10};
using LookupAsyncHistogram = BasicHistogram<kLookupAsyncSecondsBounds>;

// The step thread's wall time by what it did, in seconds: prefill calls, copying prefix-cache snapshots back into a
// slot (restore), decode steps with the loop's own bookkeeping (decode), and waiting for requests (idle). Every moment
// of the thread goes to exactly one of them, so they add up to its running time.
struct LoopSeconds {
  double prefill_s = 0, restore_s = 0, decode_s = 0, idle_s = 0;
};

// Splits a step thread's time into LoopSeconds. The step thread switches the phase as the loop moves on; whoever reads it
// (stats()) gets the open phase's time up to now. Not thread-safe: the engine guards it with its stats lock.
class LoopClock {
 public:
  using clock = std::chrono::steady_clock;
  enum class Phase : uint8_t { prefill, restore, decode, idle };

  // Charges the time since the last switch to the current phase and makes `next` current; returns the phase left.
  Phase switch_to(Phase next, clock::time_point now = clock::now());
  [[nodiscard]] LoopSeconds read(clock::time_point now = clock::now()) const;

 private:
  static void charge(LoopSeconds &to, Phase p, double seconds);
  LoopSeconds total_{};
  Phase phase_ = Phase::idle;
  clock::time_point since_ = clock::now();
};

// What a slot holds now, as the step thread last published it (Engine::slots).
enum class SlotState : uint8_t { prefill, decode };
struct SlotInfo {
  int32_t slot = -1;
  uint64_t request_id = 0;  // the caller's id (Engine::submit)
  SlotState state = SlotState::prefill;
  int64_t context_tokens = 0;    // positions on the slot: the prompt prefilled so far, then every generated token
  int64_t prompt_tokens = 0;     // the prompt's length
  int64_t prefilled_tokens = 0;  // of it on the slot now, the prefix-cache hit included
};

// Counters are monotonic; the server exports them as Prometheus metrics.
struct Stats {
  uint64_t steps = 0;
  uint64_t spec_drafts = 0;           // one per request per speculative step
  uint64_t spec_accepted_tokens = 0;  // accepted draft tokens (bonus token excluded)
  uint64_t spec_draft_tokens = 0;     // proposed draft tokens (depth per speculative step)
  // Accepted drafts by position: [i] counts steps that accepted
  // draft i, so [i] / [i - 1] is position i's conditional acceptance ([0] / spec_drafts).
  static constexpr int kSpecPositions = 8;
  uint64_t spec_accepted_at[kSpecPositions] = {};
  // Drafted by position: [i] counts the steps whose draft reached position i (the depth varies per step, so a position's
  // acceptance rate is spec_accepted_at[i] / spec_drafted_at[i], not / spec_drafts).
  uint64_t spec_drafted_at[kSpecPositions] = {};
  // The deepest draft the drafter is set up to make (0: none); filled when the stats are read, for the exports to list
  // every position up to it.
  int spec_depth_max = 0;
  // The drafter's runtime state (Engine::spec_set; vLLM's spec.set): the draft tokens per step now (0 = off; at most
  // spec_depth_max), filled when the stats are read. spec_mark: the counters above at the last `reset_stats`, so the runtime
  // control's acceptance readout counts since it while the monotonic exports above stay monotonic.
  int spec_tokens_now = 0;
  struct SpecMark {
    uint64_t drafts = 0, draft_tokens = 0, accepted_tokens = 0;
    uint64_t accepted_at[kSpecPositions] = {};
    uint64_t drafted_at[kSpecPositions] = {};
  } spec_mark;
  // The vision tower's placement (--vision-tower dynamic; core/tower_placement.hpp): present = false on an engine without one.
  TowerView tower;
  // Lookup drafting (BatchConfig::lookup): speculative steps whose drafts came from the requests' own tokens, and the
  // tokens of those drafts accepted (included in the spec_* counters above).
  uint64_t lookup_steps = 0, lookup_accepted_tokens = 0;
  uint64_t lookup_image_stops = 0;   // lookup proposals that stopped before a prompt's image
  uint64_t drafts_out_of_vocab = 0;  // drafts outside the vocabulary dropped before a step (a drafter's bug; logged)
  // Jump-forward (BatchConfig::jump_forward): steps whose drafts were a grammar's forced tokens, and those accepted.
  uint64_t jf_steps = 0, jf_accepted_tokens = 0;
  // Drafts the request's grammar rules out (BatchEngine::jump_forward): steps with one, and the drafts from the first
  // such one to the end of the chain (a tree: the nodes it drops). Of those, the drafts replaced by the drafter's best
  // candidate the grammar allows (BatchConfig::grammar_draft_pick), and the rows the step no longer verifies (a chain
  // cut short, a tree's dropped nodes, less what jump-forward put in).
  uint64_t grammar_rejected_steps = 0, grammar_rejected_drafts = 0;
  uint64_t grammar_picked_drafts = 0, grammar_trimmed_drafts = 0;
  uint64_t prompt_tokens = 0;
  uint64_t generation_tokens = 0;
  uint64_t requests_finished = 0;
  uint32_t running = 0;
  uint32_t waiting = 0;
  uint32_t slots = 0;  // requests that run at once; 0 = unlimited (nothing ever waits)
  // Shared KV pool (0 = none: every slot owns its context): tokens in the pool, tokens held by the
  // running requests' pages, and requests preempted to free pages (their KV dropped; they wait and recompute it).
  // kv_used_tokens counts every physical page in use, a parked prefix-cache sequence's too; kv_cached_free_tokens is the part
  // of it that parked sequences hold: free for a request that needs pages (they are dropped first), so vLLM's usage
  // counts it as free (vllm:kv_cache_usage_perc = (used - cached free) / pool).
  int64_t kv_pool_tokens = 0, kv_used_tokens = 0, kv_cached_free_tokens = 0;
  uint64_t preemptions = 0;
  // The pool's runtime resizes (runtime control, kv.resize / kv.fit): grown, shrunk, refused; the physical KV memory it holds
  // per card now (the tightest card), bytes (0: the model does not report it).
  uint64_t kv_resize_grows = 0, kv_resize_shrinks = 0, kv_resize_refusals = 0;
  int64_t kv_committed_bytes = 0;
  uint64_t yarn_retiers = 0;  // of them, requests that grew past their YaRN tier (re-prefilled in the next)
  // Prefix cache: prompt tokens of the requests that could use it (queries) and the tokens they
  // continued from a cached state instead of prefilling (hits); requests continued by kind (in place from the slot's live
  // state, in place from a snapshot, a copy into another slot); snapshots held now.
  uint64_t prefix_queries = 0, prefix_hits = 0;
  uint64_t prefix_live = 0, prefix_restores = 0, prefix_forks = 0;
  uint64_t prefix_disk_restores = 0;  // requests continued from a disk checkpoint
  uint64_t prefix_holds = 0;  // requests that waited for a running request's prefill of their common prefix
  uint32_t prefix_snapshots = 0;
  // The pinned host RAM those snapshots fill (snapshots x StepModel::snap_host_bytes); nullopt = the model does not
  // report its snapshots' bytes (no prefix cache, the stub engine).
  std::optional<uint64_t> prefix_host_bytes;
  // Sequences in host memory (StepModel::kv_host_tokens; 0 = no host pool): its size, the tokens held there, the
  // sequences moved out and back (a fork from one counts as back), and those dropped there for newer ones.
  int64_t kv_host_tokens = 0, kv_host_used_tokens = 0;
  uint64_t kv_host_moves_out = 0, kv_host_moves_in = 0, kv_host_drops = 0;
  uint64_t preemptions_paused = 0;  // of the preemptions, requests whose KV waited there (nothing recomputed)
  // KV lending (qwen38): parked sequences dropped for the lent experts, by the park timeout / under reservation pressure
  uint64_t lend_park_drops = 0, lend_pressure_drops = 0;
  // The n-gram table's row cache (qwen38 --ple-cache-gib): rows asked for that it held / did not, rows it pushed out, bytes held.
  PleCacheInfo ple_cache;
  // The live expert exchange (qwen38 --expert-exchange): rounds, experts and bytes moved, experts in VRAM; on = false: none.
  ExpertExchangeInfo expert_exchange;
  // The expert store's drives (glm53, deepseek41: the cold experts' reads); null = no such store.
  std::shared_ptr<const ExpertStoreInfo> expert_store;
  std::vector<WireTimeouts> wire_timeouts;  // StepModel::wire_timeouts
  uint64_t wire_recomputed = 0;     // requests computed again because a wait between the cards expired in a call of theirs
  uint64_t kv_state_retries = 0;    // prefill calls the model refused for a prompt that fits (its slot's state was ahead): the request ran again from token 0
  uint64_t kv_capacity_errors = 0;  // requests a prefill call refused (position + rows past the slot's KV): failed alone with a 400
  // KV offloading to the file-system tier (BatchConfig::kv_spill_dir; names after vLLM's offloading metrics, which
  // /metrics emits from these: core/kv_offload.hpp). A record is one chunk: one sequence's state at one position.
  KvOffloadInfo kv_offload;                  // the static configuration (vllm:kv_offload_config_info); on = false: the tier is off
  KvOffloadIo kv_offload_io;                 // GPU <-> offload buffer and offload buffer <-> tier transfers, cumulative
  model::KvCpuTierStats kv_cpu;              // the CPU primary tier's gauges and counters (vllm:kv_offload_cpu_*)
  BasicHistogram<kOffloadSizeBounds> kv_offload_store_size, kv_offload_load_size;  // bytes per save / per reload
  uint64_t spill_saves = 0, spill_restores = 0;  // records written / reloaded onto a slot (a reload that continues a request)
  uint64_t spill_queries = 0, spill_hits = 0;    // placements that consulted the tier (chunk queries) / that it served (chunk hits)
  // The kv store policy (BatchConfig::store_policy, kv.set store_policy / store_after_requests): what it is now, the copies it made by when
  // (a write-ahead copy of a parked sequence / a copy at eviction or preemption), the parked sequences it left uncopied because they had
  // served fewer than store_after_requests requests, and the sequences whose GPU state was dropped with / without a copy in the tier.
  std::string store_policy;
  int store_after_requests = 0;
  uint64_t store_copies_ahead = 0, store_copies_evict = 0, store_skipped_one_shot = 0;
  uint64_t evictions_with_copy = 0, evictions_without_copy = 0;
  uint64_t external_prefix_queries = 0, external_prefix_hits = 0;  // prompt tokens the tier was asked about / continued from it
  uint64_t spill_evictions = 0;  // records the store's byte cap or record bound removed
  uint64_t spill_bytes = 0;      // payload bytes the directory holds now (the file-system tier)
  uint64_t cpu_bytes = 0;        // payload bytes the CPU tier's records hold now
  // reloads whose record had moved in the index between its choice and its reload (place's own evictions wrote and
  // trimmed records: the index's places move; the reload goes by the record's id, so this is a diagnostic, not an error)
  uint64_t spill_index_moved = 0;
  // writes of the file-system tier's index (index.bin, on its own thread) that failed: the file kept the last index written
  uint64_t spill_index_write_failures = 0;
  // Thinking budget: reasoning blocks the engine closed early (a request's budget ran out, or its max_tokens left no room
  // for the close and an answer); each forced its closing string into the request's output.
  uint64_t thinking_cuts = 0;
  // Request timing, from submit(): time in the queue, admission to the first token
  // (prefill), submit to the first token (TTFT), submit to the last event.
  Histogram queue_time, prefill_time, ttft, e2e;
  // vllm:prompt_tokens_by_source{source}: the prompt tokens counted into prompt_tokens, split by where they came from (vLLM's
  // PromptTokenStats): computed by the model (local_compute), continued from the prefix cache (local_cache_hit: a parked
  // slot's live state or a snapshot), reloaded from an offload record (external_kv_transfer: the RAM or file-system tier).
  // The three add up to prompt_tokens at every publish.
  uint64_t prompt_src_compute = 0, prompt_src_local = 0, prompt_src_external = 0;
  // Of `waiting`, the requests held for a running request's prefill of their common prefix (vllm:num_requests_waiting_by_reason
  // reason="deferred"); the rest wait for capacity.
  uint32_t waiting_deferred = 0;
  // Per finished request that held a slot: its prompt tokens, and the ones the model computed (prompt - prefix-cache hits).
  RequestTokensHistogram request_prompt_tokens, request_prefill_computed;
  InterTokenHistogram inter_token;            // seconds between one request's token events (a step that emitted tokens is one event)
  IterationTokensHistogram iteration_tokens;  // prompt tokens computed + tokens generated, per engine step that did either
  // The offload tier's lookup (BatchEngine::place): the call's time, and for a request that had to wait for its record's read-ahead,
  // the time from the first wait to its placement.
  LookupSyncHistogram lookup_sync;
  LookupAsyncHistogram lookup_async;
  // Every submitted request's last event by reason, indexed by Finish (queue cancels and
  // queue-deadline expiries included, so the sum is all requests that ended).
  static constexpr int kFinishKinds = 6;
  uint64_t finished_by[kFinishKinds] = {};
  LoopSeconds loop_s;           // since start (LoopClock)
  StepHistogram decode_step;    // each decode step's wall time (a speculative verify with its accept, or a plain step)
  StepHistogram drafter_step;   // each speculative step's drafting pass (the accept's), steps that drafted only
  GraphCacheInfo graph_cache;   // the recorded step graphs' events by kind (a model without graphs: zeros)
  uint64_t prompt_tokens_computed = 0;  // prompt rows the model prefilled: cached ones not, a recompute after a preemption again
};

struct ModelInfo {
  std::string name;  // served model name
  int32_t max_model_len = 0;
  SamplingParams default_sampling;  // generation_config.json defaults
  bool prompt_logprobs = true;      // the engine can return the prompt's logprobs (echo + logprobs)
  // What vllm:cache_config_info reports of the cache configuration (CacheConfig's names): the ceiling the KV pool was
  // sized under, the pool size when it was given as a number (-1 = measured), the dtype, whether the prefix cache is on.
  double gpu_memory_utilization = 1.0;
  int64_t num_gpu_blocks_override = -1;
  std::string cache_dtype = "auto";
  bool enable_prefix_caching = true;
  // The steering bundle's profile names (SamplingParams::steer); none: the model holds no bundle.
  std::optional<std::vector<std::string>> steering;
};

// What an operator may change while the engine serves (POST /xenithium/v1/control).
struct ControlValues {
  double prefill_stall_ms = 0;  // BatchConfig's
  double prefill_part_ms = 0;
  bool drafting = true;       // false: no drafts of any source; the drafter stays loaded and follows the requests
  int max_draft_tokens = 0;   // the most drafts a request verifies per step while drafting (0 without a drafter)
  bool exchange_paused = false;  // no new round of the expert exchange
  bool operator==(const ControlValues &) const = default;
};

// The controls of an engine that has them: the limits are fixed from start() on, so a caller can judge a change before
// asking for it.
struct Controls {
  ControlValues start;  // as start() found them
  ControlValues asked;  // after the last change asked for
  uint64_t revision = 0, applied_revision = 0;  // that change, and the last one the step thread took
  int draft_tokens_limit = 0;    // 0: no drafter
  std::string exchange_missing;  // why no expert exchange runs; empty: one does
};

class Engine {
 public:
  virtual ~Engine() = default;
  virtual void start(EventSink* sink) = 0;  // spawns the step thread
  virtual void stop() = 0;                  // joins it; outstanding ids are dropped
  // `id` is caller-chosen and unique among live requests.
  virtual void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams& params) = 0;
  virtual void cancel(uint64_t id) = 0;
  virtual Stats stats() const = 0;
  virtual const ModelInfo& model() const = 0;
  // The occupied slots as of the last step (copied under the engine's stats lock: the step thread publishes, the
  // caller never waits on a step). An engine that does not report slots returns none.
  virtual std::vector<SlotInfo> slots() const { return {}; }
  // Resize the shared KV pool while serving (vLLM's runtime control: kv.resize, kv.fit; memory/kv_resize.hpp for the rules).
  // Done by the step thread between steps; the caller waits for the answer. The default: this engine's pool is fixed.
  virtual memory::KvResizeResult kv_resize(const memory::KvResizeAsk &ask) {
    memory::KvResizeResult r;
    r.blocks_asked = ask.blocks;
    r.reason = "this engine's KV pool cannot be resized";
    return r;
  }
  // Steer the drafter while serving (vLLM's runtime control spec.set: `num_speculative_tokens` up to the start number, `enabled`,
  // `reset_stats`). Takes effect at the next step; off = no drafts, the drafter stays loaded (on again is instant). The default:
  // this engine has no drafter.
  struct SpecAsk {
    std::optional<int> tokens;
    std::optional<bool> enabled;
    bool reset_stats = false;
  };
  struct SpecResult {
    bool ok = false;
    bool restart_required = false;  // refused: only a restart with other flags gets there (the reason names it)
    std::string reason;
    int tokens_before = 0, tokens_after = 0, tokens_max = 0;  // draft tokens per step (0: off) and the start number
    bool stats_reset = false;
  };
  virtual SpecResult spec_set(const SpecAsk &ask) {
    (void)ask;
    SpecResult r;
    r.restart_required = true;
    r.reason = "no drafter in this engine: the drafter is loaded, and its buffers and graphs are sized, at start (--drafter)";
    return r;
  }
  // The rest of the runtime control's settings (core/runtime_control.hpp): `verb` is one of sched.set, kv.set, defaults.set (the
  // engine's part: the thinking budget), debug.set, eplb.set, eplb.pause, eplb.resume, eplb.rearrange, eplb.save, eplb.load. The
  // step thread checks and applies it between two steps and answers; a refusal changes nothing. Default: this engine has none.
  virtual CtlResult runtime_set(const std::string &verb, const CtlArgs &args) {
    (void)args;
    return CtlResult::refuse("this engine has no runtime `" + verb + "`");
  }
  // Every setting the engine's verbs take, with its value now, range and whether it can change while serving.
  virtual std::vector<CtlParam> runtime_params() const { return {}; }
  // The vision tower's placement while serving (vLLM's runtime control tower.set, tower.promote, tower.demote; core/tower_placement.hpp).
  // The engine thread does the move between steps (the KV pool gives or takes the room); the answer says what changed or why not.
  struct TowerAsk {
    enum class Op : uint8_t { set, promote, demote };
    Op op = Op::set;
    std::optional<std::string> policy;       // set: dynamic | card | host
    std::optional<double> demote_idle_s;     // set
    std::optional<int> card_reserve_mib;     // set
    std::optional<int> host_threads;         // set: the CPU encode's threads
  };
  struct TowerResult {
    bool ok = false;
    bool restart_required = false;  // refused: only a start with --vision-tower dynamic or host gets there
    std::string reason;
    std::map<std::string, std::pair<std::string, std::string>> changes;
  };
  virtual TowerResult tower_op(const TowerAsk &ask) {
    (void)ask;
    TowerResult r;
    r.restart_required = true;
    r.reason = "no movable vision tower in this engine: the tower's placement is chosen at start (--vision 1 --vision-tower dynamic or host)";
    return r;
  }
  // Ready to serve traffic (default true; BatchEngine returns false until startup prefix-cache pinning completes).
  virtual bool ready() const { return true; }
  // Runtime controls; nullopt: this engine has none. control() asks for `next` as a whole (within the limits above) and
  // returns its revision; the step thread takes it between two steps, at once when it is idle. The caller never waits.
  virtual std::optional<Controls> controls() const { return std::nullopt; }
  virtual uint64_t control(const ControlValues& next) { (void)next; return 0; }
};

}  // namespace xenithium::core
