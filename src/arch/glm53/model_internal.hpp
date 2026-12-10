// Xenithium · glm53 Model internals (model.cpp). Not a public header.
#pragma once

#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "ffn.hpp"
#include "layers.hpp"
#include "moe.hpp"
#include "xenithium/arch/glm53/model.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::arch::glm53 {

// A graph's finalize failed (device memory); the host state is the recording's start again.
struct GraphRecordError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Model::Sets {
  MhcSet mhc;
  KdaSet kda;
  MlaSet mla;
  FfnSet ffn;
  MoeSet moe;
};

// One card's per-step buffers, the sequence's states and the wires. Step buffers hold kStepRows32 rows, zeroed, so rows
// past a step's live rows stay finite for the GEMMs' row shapes.
struct Model::Card {
  using bf16 = sycl::ext::oneapi::bfloat16;
  std::vector<void *> mem;               // every allocation below (released by the model)
  bf16 *x = nullptr;                     // [rows][hidden]: a block's input (mHC pre)
  bf16 *y = nullptr;                     // [rows][hidden]: a block's output (both cards the same)
  kernels::MhcMix *mix = nullptr;        // [rows]
  kernels::MhcScratch hsc;
  int32_t *seg = nullptr;                // the step's segment records (rows.hpp), kMaxSlots of them: [kSegPos] = position of a segment's row 0, [kSegSlot] = its state slot
  uint32_t *err = nullptr;               // the wires' error words: [0] pw, [16] mw
  kernels::PairWire pw;                  // the attention and dense-FFN two-card sums
  kernels::KdaScratch ksc;
  std::vector<kernels::KdaState> kst;    // [layer] (KDA layers): one copy per slot (kda.hpp KdaSegs)
  float *snap = nullptr;                 // spec_save's copy of one slot: per KDA layer S, then the conv tail (null: spec off)
  // A step of 2..spec_rows rows of one sequence writes each KDA layer's projections here instead of ksc (spec_recover
  // runs the layers' cores again from them): per KDA layer row_shape(spec_rows) rows of proj, of lr (null: spec off).
  float *kproj = nullptr, *klr = nullptr;
  kernels::MlaScratch lsc;
  std::vector<kernels::MlaCache> lc;     // [layer] (MLA layers)
  int32_t *pages = nullptr;              // the MLA page table [slots][capacity / 64]: slot s owns pages [s P, s P + P)
  FfnScratch fsc;
  kernels::MoeScratch msc;               // msc.route: one record per MoE slot
  kernels::MoeWire mw;
  const uint8_t **tab = nullptr;         // [slot][experts]: hot = the card blob, cold = IqExpertStore::handle
  uint8_t *cold = nullptr;               // [slot][experts]: 0 hot, 2 cold (the CPU pool's)
  bf16 *bx = nullptr, *by = nullptr;     // moe_only: [slot][32][hidden] inputs and outputs, made on first use
};

struct Model::Graphs {
  using Exec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct Entry {
    std::vector<Exec> exec;  // [card]
    int end_pair = 0, end_moe = 0;  // parities after the recorded step
  };
  std::map<std::tuple<int, int, int, int64_t>, Entry> map;  // rows, pair parity, MoE parity, MLA bound
  std::map<std::tuple<int, int, int>, std::vector<Exec>> spec;  // slot, kept, the segment's place: spec_copy's launches, [card]
};

// The marks of one profiled step (Model::set_part_profile): card 0's barriers, each after the launches of one part.
struct Model::PartRun {
  std::vector<std::pair<int, sycl::event>> marks;  // (part, barrier); marks[0] = the step's start (part -1)
  std::vector<kernels::MoeEvents> moe;             // card 0's moe_decode events
  // a step of XEN_PROFILE_STEP only (StepProf)
  std::vector<PartRun> more;                       // cards 1 and up; empty = only card 0 has marks
  std::vector<std::pair<int, sycl::event>> wire;   // (part, the launch of its card exchange: pair_reduce)
};

// XEN_PROFILE_STEP: one decode step in `period` runs as single launches with a barrier after each part on every card
// (the part profile's marks, on all cards). Each kBlock of them gives one stderr line per card and one for the host.
// Per card, device ms: a part's time is the time between its barrier and the one before, less its wire launches.
struct Model::StepProf {
  static constexpr int kBlock = 16;
  struct CardSum {
    double kda = 0, mla = 0, hot = 0, cold = 0, wait = 0, wire = 0, other = 0, total = 0, total_max = 0;
    int slowest = 0;  // profiled steps in which the card had the most time of its own (total - wire)
  };
  int period = 32;
  int64_t decode_steps = 0;       // since the load
  int steps = 0;                  // profiled steps of the block
  CardSum card[kMaxCards];
  double busy0[kMaxCards] = {};   // each card's pool busy time before the profiled step (us)
  double wall = 0;                // the profiled steps' host time, submit + wait (ms)
  bool plain_last = false;        // the last step was a decode step without marks
  int64_t plain = 0;              // such steps of the block, and their host time
  double plain_wall = 0;
  // the exchange's and the MTP profile's counters at the last look; the MTP sums of the block
  double xchg_tick = 0, xchg_score = 0;
  int64_t xchg_steps = 0;
  uint64_t m_drafts = 0, m_recovers = 0, drafts = 0, recovers = 0;
  double m_draft_ms = 0, m_recover_ms = 0, draft_ms = 0, recover_ms = 0;
};

// The group's buffers. Device, per card: each chunk's residual streams, block input / output and mHC mix (the step
// buffers' layout, chunk c at rows [c x step_cap, ...)), the chunks' position records, pass A's request counter. Pinned
// host, per card: the chunks' mailboxes and the group's x rows (the route launch writes both).
struct Model::Group {
  int rows = 0, chunks = 0;
  struct PerCard {
    sycl::ext::oneapi::bfloat16 *res = nullptr, *x = nullptr, *y = nullptr;
    kernels::MhcMix *mix = nullptr;
    int32_t *seg = nullptr;    // [chunks][kSegRec]
    kernels::MoeRoute *route = nullptr;  // [chunks]: pass A's route records of the layer (the group kernel's picks)
    uint32_t *state = nullptr;  // pass A's route state (moe_cpu_state_init: on)
    kernels::MoeCpuMail *mail = nullptr;  // pinned [chunks]
    sycl::ext::oneapi::bfloat16 *xh = nullptr;         // pinned [chunks x kMoeCpuRows][hidden]
    std::vector<void *> mem;
  } card[kMaxCards];
  int32_t *seg_host = nullptr;  // pinned [chunks][kSegRec]
  kernels::MoeCpuGroup pool[kMaxCards];
  // The stream path (the cold experts to the card; XEN_PROMPT_STREAM, default on): per MoE layer, when the group's cold
  // pairs are at least `ratio` x its cold experts. Per card: the picks of the group (moe_route_picks of each chunk's
  // record), the fp32 partial, moe_rows_picks' scratch for pass_rows rows, the hot table of each MoE slot (a cold expert:
  // null), the ring (two halves of `slots` blobs: pinned host, which the pool fills, and VRAM, which the card copies it
  // to), and one table per ring piece of the layer (device, and its pinned host copy).
  bool stream = false;
  bool hot_only = false;  // every expert is in VRAM (no CPU pool): each MoE layer = the hot call, no pool request, no ring
  // XEN_PROMPT_STREAM_OVERLAP=1: the ring copies run on the card's copy engine (Fabric::copy), so piece k + 1's copy runs
  // while piece k's call runs on the compute queue. 0 (the model's default; the server sets 1): the copies run on the
  // compute queue.
  bool overlap = false;
  // XEN_PROMPT_STREAM_FEW=N (0 = off, the default): in a stream layer, each card's cold experts with fewer than N pairs
  // in the group (at most few_cap pairs, fewest first) go to the CPU pool (run_group); the rest stream. The pool's
  // outputs go to the card in one copy (few_pin -> ring half 1) and moe_pairs_add adds them after the hot experts' call.
  int few = 0, few_cap = 0;
  // XEN_PROMPT_STREAM_XCHG=1 with the live expert exchange: the stream path stays on and prefill_group rebuilds each
  // card's hot tables at its start (the exchange changes the hot sets only at decode step boundaries)
  bool rehot = false;
  int slots = 0, pass_rows = 512, pieces_max = 0;
  double ratio = 12;
  size_t stride = 0;
  struct StreamCard {
    float *yf = nullptr;
    int32_t *ids = nullptr;
    float *topw = nullptr, *sg = nullptr;
    kernels::MoeRowsScratch rsc;
    const uint8_t **hot = nullptr;  // device [MoE slots][experts]
    const uint8_t **tab = nullptr;  // device [pieces_max][experts]
    const uint8_t **tab_host = nullptr;  // pinned [pieces_max][experts]
    uint8_t *vram[2] = {}, *pin[2] = {};
    std::vector<uint64_t> cold;  // the layer's cold experts (handles, first-seen order)
    kernels::MoeCpuFill fill;
    sycl::event dma[2];
    sycl::event cmp[2];  // overlap: the compute queue's barrier after the call that read vram[h]
    // few: pinned [few_cap][hidden] fp32 outputs, then int32 pe [few_cap], urow [few_cap], uoff [few_cap + 1] (the same
    // layout at vram[1]); the layer's pairs and rows (0: none)
    uint8_t *few_pin = nullptr;
    int few_n = 0, few_u = 0;
  } st[kMaxCards];
};

}  // namespace xenithium::arch::glm53
