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
  int32_t *seg = nullptr;                // the step's segment record (rows.hpp): [kSegPos] = position of row 0
  uint32_t *err = nullptr;               // the wires' error words: [0] pw, [16] mw
  kernels::PairWire pw;                  // the attention and dense-FFN two-card sums
  kernels::KdaScratch ksc;
  std::vector<kernels::KdaState> kst;    // [layer] (KDA layers)
  kernels::MlaScratch lsc;
  std::vector<kernels::MlaCache> lc;     // [layer] (MLA layers)
  int32_t *pages = nullptr;              // the MLA page table: identity, [capacity / 64]
  FfnScratch fsc;
  kernels::MoeScratch msc;               // msc.route: one record per MoE slot
  kernels::MoeWire mw;
  const uint8_t **tab = nullptr;         // [slot][experts]: hot = the card blob, cold = IqExpertStore::handle
  uint8_t *cold = nullptr;               // [slot][experts]: 0 hot, 2 cold (the CPU pool's)
  bf16 *bx = nullptr, *by = nullptr;     // bench M1 (moe_only): [slot][32][hidden] inputs and outputs, made on first use
};

struct Model::Graphs {
  using Exec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct Entry {
    std::vector<Exec> exec;  // [card]
    int end_pair = 0, end_moe = 0;  // parities after the recorded step
  };
  std::map<std::tuple<int, int, int, int64_t>, Entry> map;  // rows, pair parity, MoE parity, MLA bound
};

// The marks of one profiled step (Model::set_part_profile): card 0's barriers, each after the launches of one part.
struct Model::PartRun {
  std::vector<std::pair<int, sycl::event>> marks;  // (part, barrier); marks[0] = the step's start (part -1)
  std::vector<kernels::MoeEvents> moe;             // card 0's moe_decode events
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
  } card[2];
  int32_t *seg_host = nullptr;  // pinned [chunks][kSegRec]
  kernels::MoeCpuGroup pool[2];
};

}  // namespace xenithium::arch::glm53
