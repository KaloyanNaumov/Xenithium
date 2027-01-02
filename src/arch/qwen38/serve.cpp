// Xenithium · Qwen3.8 Flash-Next's serving backend: TP2 + EP2 (its experts spread over both cards), TP4, or TP1 on one
// card (every expert whole); the hot-expert placement, the MTP drafter checkpoint (--mtp, TP2), step graphs recorded
// ahead for every QSA bound bucket.
#include "xenithium/arch/qwen38/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

#include "xenithium/arch/common/vision.hpp"
#include "xenithium/core/prefill_plan.hpp"
#include "xenithium/arch/qwen38/decode_ksplits.hpp"
#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/arch/qwen38/mtp.hpp"
#include "xenithium/arch/qwen38/settings.hpp"
#include "xenithium/arch/qwen38/kv_split.hpp"
#include "xenithium/arch/qwen38/step_budget.hpp"
#include "xenithium/arch/qwen38/step_model.hpp"
#include "xenithium/arch/qwen38/step_rows_fit.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"
#include "xenithium/kernels/gemm/onednn_pf.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/memory/demand.hpp"
#include "xenithium/memory/kv_sizing.hpp"
#include "xenithium/arch/qwen38/prefill_moe_rule.hpp"
#include "xenithium/memory/plan.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/kv_offload_plan.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/serve/tp_split.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::arch::qwen38 {

namespace {

constexpr int kDenseOneDnnRows = 1024;  // rows per call from which the int8 trunk runs on oneDNN

// The rows a decode step may carry when --step-rows is 0 (the model's default): step_budget (step_budget.hpp), the
// largest compiled shape the gates allow. Where rows run by owner (four cards) that is the 64-row shape, whose budget
// follows the stream count (StepModelAdapter::step_rows_at: 16 rows below 6 streams, 32 from 6, 64 from 9), so few
// streams keep their narrow steps; on two cards the default is the 32-row shape (measured there: +13..+29 % decode from 16
// streams), on one card 16, and wider steps are asked for (--step-rows 64). Its cost is the shape's scratch (plan(): 0.42 GiB per card at 64 rows, 3-4 % of the KV
// pool's tokens), so the gates set the widest shape the default may take and the memory plan's fit decides how far up
// that ladder the free memory goes (resolve_step_rows_of, below: the options resolve before the cards are opened and
// after the plan is fitted, by --plan and by the load alike) and is carried as the options' step_rows; without it
// (a caller that did not resolve) the gates decide alone.
ExpertForm expert_form_of(const Config &c) { return c.w8_experts() ? ExpertForm::w8 : ExpertForm::int4; }
Budget step_budget_of(const serve::Options &o, const Config &c) {
  return step_budget({.layout = wide_layout_of(o.tp), .form = expert_form_of(c)});
}
int step_rows_of(const serve::Options &o, const Config &c) { return o.step_rows_or(step_budget_of(o, c).rows); }
// The model's step capacity for it (ModelOptions::step_rows_cap): 0 = its 32-row default, or the wide shape asked for.
int step_rows_cap_of(const serve::Options &o, const Config &c) {
  const int rows = step_rows_of(o, c);
  return rows > kernels::kStepRows32 ? kernels::row_shape(rows) : 0;
}
// The banner's words after the step rows: the budget, the leg that set it (a gate or the memory) and the free memory it
// was fitted to. An explicit --step-rows is judged against the most an explicit ask takes (the model refuses past it).
std::string budget_note(const serve::Options &o, const Config &c, const std::optional<StepRowsChoice> &choice) {
  if (choice) return " (" + choice_text(*choice) + ")";  // the default, resolved (o.step_rows then carries its rows)
  if (o.step_rows > 0) return " (--step-rows; " + budget_text(explicit_budget(wide_layout_of(o.tp), expert_form_of(c))) + ")";
  return " (" + budget_text(step_budget_of(o, c)) + ")";
}

// Whether every card's span of the expert columns has the W4A8 block kernels' form: their instances are per column
// count, and the cards of one call must all run one form (the forms' int8 groups differ).
bool every_card_runs_w4a8_blocks(const Config &c, int cards, const util::CardSpans &expert_spans) {
  kernels::MoeShape shape = moe_shape(c, cards, true, expert_spans);
  shape.rot = c.w_rotate;
  for (shape.card = 0; shape.card < cards; ++shape.card)
    if (!kernels::moe_rows_blk8_shape(shape)) return false;
  return true;
}

// The prefill experts' form (--prefill-moe; the rule is prefill_moe_choose, prefill_moe_rule.hpp). FP8 experts have one
// form, W8A16 (experts_option_conflict refuses the int4 forms); int8 experts take theirs from --w8-expert-act.
PrefillMoeChoice prefill_moe_pick(const serve::Options &o, const Config &c, const util::CardSpans &expert_spans) {
  // one card: the W4A8 block kernels serve the expert columns of Qwen4-35B-A3B's 512 (Niluthon/Xenithium 27a73a62)
  const bool one_card_a8_blocks = o.tp == 1 && !c.w8_experts() && every_card_runs_w4a8_blocks(c, 1, expert_spans);
  return prefill_moe_choose(o.prefill_moe, o.tp, !c.w8_experts(), one_card_a8_blocks);
}
std::string prefill_moe_of(const serve::Options &o, const Config &c, const util::CardSpans &expert_spans) {
  return prefill_moe_pick(o, c, expert_spans).form;
}

// ModelOptions::prefill_moe_a8: the int4 experts' W4A8 (--prefill-moe), or the int8 experts' W8A8 (--w8-expert-act int8).
bool prefill_moe_a8_of(const serve::Options &o, const Config &c, const util::CardSpans &expert_spans) {
  const bool w8a8 = o.w8_expert_act == "int8";
  if (w8a8 && !c.int8_experts())
    throw serve::OptionError(backend_rule(BackendRule::experts), "--w8-expert-act int8 needs int8 experts (xenithium-bake rtn --bits 8); this checkpoint has none");
  if (!c.int8_experts()) return prefill_moe_of(o, c, expert_spans) == "w4a8";
  if (o.prefill_moe == "w4a8")
    throw serve::OptionError(backend_rule(BackendRule::experts),
                             "int8 experts have no W4A8 form (--prefill-moe w4a8; take auto, and --w8-expert-act int8 for int8 activations)");
  return w8a8;
}

// --mtp DIR, or self: the MTP layer shipped in the model's own checkpoint (Qwen4: mtp.*, in the target's expert format),
// refused before the load when the checkpoint has none. The layer's routed experts are checked as a set here too: the
// drafter reads the target's expert count in the form its expert 0 shows, so an export that quantised only part of the
// layer, or carried fewer experts than the target, is refused as an option naming its expert - one line and exit 2,
// for --plan and the launcher's preview as for a start - instead of part-way through the load as one missing tensor.
std::string mtp_dir_of(const serve::Options &o, int target_experts) {
  if (o.mtp.empty()) return {};
  const std::string &dir = o.mtp == "self" ? o.model_dir : o.mtp;
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  const bool has_layer = ck.find(std::string(kMtpLayer) + "mlp.gate.weight") != nullptr;
  if (!has_layer) {
    if (o.mtp != "self") return dir;  // a drafter folder of its own: its dense plan names the tensor it misses
    throw serve::OptionError(backend_rule(BackendRule::mtp_self),
                             "--mtp self: " + o.model_dir + " ships no MTP layer (no " + kMtpLayer + "* tensors); give the drafter's directory instead");
  }
  try {
    static_cast<void>(mtp_check_experts(ck, target_experts));  // the check is the point; the drafter's load reads the form itself
  } catch (const std::runtime_error &e) {  // mtp_check_experts only reads tensor names: what it throws is the set's refusal
    throw serve::OptionError(backend_rule(BackendRule::mtp_experts), "--mtp " + o.mtp + ": " + e.what());
  }
  return dir;
}

// --vision 1 (serve::vision_plan): the tower's VRAM kept free through the reserve while the hot experts fill the cards;
// the tower loads after the model.
serve::VisionPlan vision_plan(const serve::Options &o, const model::ModelConfig &cfg) { return serve::vision_plan(o, cfg, o.tp); }

// Card 0's attention shape as the model will build it (the QSA kernels' refusals and scratch sizes before the load).
kernels::QsaShape qsa_shape_of(const serve::Options &o, const Config &c, kernels::QsaKv kv, kernels::QsaKvSplit split) {
  kernels::QsaShape s;
  s.hidden = c.hidden, s.q_heads = c.q_heads, s.kv_heads = c.kv_heads, s.cards = o.tp, s.kv = kv, s.split = split;
  return s;
}

// --qsa-prefill / --qsa-prefill-rows / --qsa-index-keys into the model's options. simd is the line's default. auto
// (upstream's default) takes xmx where its kernel is built for this card's shape (int8 / int8-v4 KV; the heads split at
// a group of kQsaPfXmxGroups, or the split by tokens at kQsaPfXmxSplitGroup) and simd elsewhere; an explicit xmx, xmx16
// or xmx16p8 is refused before the load where its kernel is not built. Rows auto: xmx launches kQsaPfXmxAutoRows rows
// at once (its row form's work-groups are one per row and kv head: 64 rows leave the card mostly idle; measured
// upstream on Flash-Next, two cards, attention per 32K prompt 1,030 ms at 64 rows, 377 at 256, 379 at 4,096; four
// cards split by tokens 908 / 425 / 284), simd keeps one batch (its tiles fill the card at 64 rows: 996 ms, 972 at
// 1,024). The rows give the same bits at any value.
constexpr int kQsaPfXmxAutoRows = 256;
void qsa_prefill_options(const serve::Options &o, const Config &c, ModelOptions &mo) {
  mo.qsa_index_keys = o.qsa_index_keys == "int8" ? kernels::QsaIndexKeys::int8 : kernels::QsaIndexKeys::bf16;
  const kernels::QsaShape s = qsa_shape_of(o, c, mo.kv, mo.kv_split);
  if (o.qsa_prefill == "auto") {
    if (kernels::qsa_pf_xmx_fits(s)) mo.qsa_prefill = kernels::QsaPrefillAttn::xmx;
  } else if (o.qsa_prefill == "xmx" || o.qsa_prefill == "xmx16" || o.qsa_prefill == "xmx16p8") {
    const kernels::QsaPrefillAttn kind = o.qsa_prefill == "xmx16p8" ? kernels::QsaPrefillAttn::xmx16p8
                                         : o.qsa_prefill == "xmx16" ? kernels::QsaPrefillAttn::xmx16 : kernels::QsaPrefillAttn::xmx;
    if (!kernels::qsa_pf_xmx_fits(s) || !kernels::qsa_pf_xmx_form_fits(s, kernels::qsa_pf_xmx_form(kind)))
      throw serve::OptionError(backend_rule(BackendRule::qsa_prefill_xmx),
                               "--qsa-prefill " + o.qsa_prefill + ": the integer-XMX prompt attention is built for --kv int8 or int8-v4 at 6, 8 or 12 q heads "
                               "per kv head on a card, or with --kv-split tokens at one kv head and its 12 (xmx16 and xmx16p8: int8-v4 at 12 without the split); "
                               "here --kv " + o.kv + ", " + std::to_string(s.lgrp()) + " q heads per kv head at --tp " + std::to_string(o.tp) + " (" +
                               std::to_string(s.kv_ways()) + " KV ways): take auto or simd");
    mo.qsa_prefill = kind;
  }
  constexpr int B = kernels::kQsaRowsBatch;
  if (o.qsa_prefill_rows == serve::kQsaPrefillRowsAuto) {
    mo.qsa_prefill_rows = kernels::qsa_pf_is_xmx(mo.qsa_prefill) ? kQsaPfXmxAutoRows : B;
    return;
  }
  if (o.qsa_prefill_rows < B || o.qsa_prefill_rows % B)
    throw serve::OptionError(backend_rule(BackendRule::qsa_prefill_rows),
                             "--qsa-prefill-rows " + std::to_string(o.qsa_prefill_rows) + ": auto or a multiple of " + std::to_string(B) +
                             " rows (auto: " + std::to_string(kQsaPfXmxAutoRows) + " on xmx, " + std::to_string(B) + " on simd)");
  mo.qsa_prefill_rows = o.qsa_prefill_rows;
}

// The load's options with the routed experts on `spans` (ModelOptions::expert_spans): what model_options hands the
// load and the plan once it resolved the table, and what --tp-split auto plans each legal table with.
ModelOptions model_options_at(const serve::Options &o, const model::ModelConfig &cfg, const util::CardSpans &spans) {
  ModelOptions mo;
  mo.slots = o.slots;
  mo.deny_tokens = o.cjk_mask != 0;
  mo.step_rows_cap = step_rows_cap_of(o, Config::parse(cfg));  // wide steps: the budget's, or the shape asked for (the model refuses past its budget)
  mo.context = o.context;
  mo.yarn_tiers = o.yarn_tiers == "on";  // YaRN per request past the trained positions
  mo.kv = o.kv == "bf16" ? kernels::QsaKv::bf16 : o.kv == "int8-v4" ? kernels::QsaKv::i8v4 : kernels::QsaKv::i8;
  mo.kv_split = effective_kv_split(Config::parse(cfg), o.tp, o.kv_split == "tokens" ? kernels::QsaKvSplit::tokens : kernels::QsaKvSplit::heads);
  mo.index_split = o.index_split == "blocks" ? kernels::QsaIndexSplit::blocks : kernels::QsaIndexSplit::replicated;
  mo.kv_v_mean = o.kv_v4_centre && mo.kv == kernels::QsaKv::i8v4;  // (off by default on our line: another KV has nothing to centre)
  qsa_prefill_options(o, Config::parse(cfg), mo);
  // The MTP layer's KV in the target's dtype; its KV per token as a target QSA layer's (bf16: 1,088 B per card).
  mo.mtp_kv = mo.kv;
  mo.hot = o.hot > 0 ? o.hot : -1;  // 0 = measured from the free VRAM
  mo.reserve_gib = o.reserve_gib + vision_plan(o, cfg).max_gib();  // the tower's VRAM stays free for it
  mo.graphs = o.graphs;
  mo.prefill_graphs = o.prefill_graphs;
  mo.prefill_owner_rows_tp2 = o.prefill_owner_rows;
  mo.prefill_merge = o.prefill_merge > 1;
  mo.dec_owner_rows_tp2 = o.decode_owner_rows;
  mo.ple_read_ahead = o.ple_read_ahead;
  mo.ple_ram = o.ple_ram;
  mo.ple_read_ahead = o.ple_read_ahead && !o.ple_ram;  // (in RAM: nothing to read ahead)
  mo.prefill_chunk = o.prefill_chunk > 0 ? o.prefill_chunk : 4096;
  // The routed experts' columns per card, resolved once for the load and its plan (expert_spans_of): every shape, blob
  // layout and size below reads this table.
  mo.expert_spans = spans;
  mo.prefill_moe_a8 = prefill_moe_a8_of(o, Config::parse(cfg), mo.expert_spans);
  mo.prefill_moe_bias = o.prefill_moe == "w4a16-fast";
  mo.prefill_dense_a8 = o.prefill_dense == "w8a8" || o.prefill_dense == "w8a8-row";
  mo.prefill_dense_a8_row = o.prefill_dense == "w8a8-row";
  mo.prefill_wire_bf16 = o.prefill_wire == "bf16";  // auto = fp32 (a numerics change: opt-in)
  // --prefill-gemm onednn = the int8 trunk's prefill calls of >= kDenseOneDnnRows rows on oneDNN (same bits), only with
  // prefill chunks of >= 2 x kDenseOneDnnRows rows (below, the per-call repack outweighs it)
  mo.prefill_dense_onednn = o.prefill_gemm == "onednn" && mo.prefill_chunk >= 2 * kDenseOneDnnRows ? kDenseOneDnnRows : 0;
  mo.decode_moe_a8 = o.decode_moe == "auto" ? -1 : o.decode_moe == "w4a8" ? 1 : 0;
  mo.prefill_cold_stage = o.prefill_cold_stage;
  mo.prefill_fetch = o.prefill_fetch;
  mo.ple_dir = o.ple_dir;  // --ple-dir: the n-gram table from another folder (empty: the model's)
  mo.ple_cache_gib = o.ple_cache_gib;  // --ple-cache-gib: the rows of the table read from the drive that stay in RAM
  mo.ple_resident = o.ple_resident;  // --ple-resident: the table held in memory by mapping its files
  if (o.lm_head == "int4") throw std::invalid_argument("qwen38: --lm-head int4 alone is not served (use int4-rescore)");
  mo.head_rescore = o.lm_head == "int4-rescore" ? Head::kRescoreTiles : 0;  // auto / int8 = the int8 head
  if (o.lm_head == "int4") throw std::invalid_argument("qwen38: --lm-head int4 alone is not served (use int4-rescore)");
  mo.head_rescore = o.lm_head == "int4-rescore" ? Head::kRescoreTiles : 0;  // auto / int8 = the int8 head
  // the decode k-split tuning switches (decode_ksplits.hpp: 0 = the kernels' own; a bad value is refused)
  std::tie(mo.moe_gu_ksplit, mo.moe_dn_ksplit) = parse_decode_ksplits("XEN_MOE_DEC_KS", util::env_text("XEN_MOE_DEC_KS"), "gate_up,down");
  std::tie(mo.hc_dec_down_ksplit, mo.hc_dec_up_ksplit) = parse_decode_ksplits("XEN_HC_DEC_KS", util::env_text("XEN_HC_DEC_KS"), "down,up");
  std::tie(mo.gdn_dec_qkvz_ksplit, mo.gdn_dec_out_ksplit) = parse_decode_ksplits("XEN_GDN_DEC_KS", util::env_text("XEN_GDN_DEC_KS"), "qkvz,out");
  mo.kv_lend = o.kv_lend == "on", mo.kv_lend_keep = o.kv_lend_keep;
  mo.exchange = o.expert_exchange == "on";
  mo.expert_cache = o.expert_cache;  // -1 auto: Model::expert_cache_start after the warm-up
  mo.expert_cache_keep_gib = o.expert_cache_keep_gib;
  mo.expert_stats = util::env_flag("XEN_EXPERT_STATS") || util::env_flag("XEN_DEC_PROFILE");  // diagnostics (environment)
  mo.gdn_w4 = o.gdn_w4 == "int4" ? 3 : o.gdn_w4 == "int4-qkvz" ? 1 : 0;
  mo.gdn_pf_a8 = o.prefill_w4 == "a8";  // the int4 GDN's prompt reads (--prefill-w4 exact / dequant: W4A16)
  mo.threads = o.threads;
  mo.steering = o.steering;  // one card only: the settings profile refuses more (steering.one-card)
  mo.mtp_dir = mtp_dir_of(o, Config::parse(cfg).experts);
  // --drafter-model DIR = the DFlash 2 block drafter instead of the MTP layer (with --drafter-defer / --drafter-cut);
  // its depth is the block's 7 (adaptive below). With --mtp too and --drafter-mtp-from N > 0, both drafters: DFlash
  // drafts steps of fewer than N sequences, the MTP layer steps of N or more
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!arch::DFlashConfig::is_dflash(o.drafter_model))
      throw serve::OptionError(backend_rule(BackendRule::drafter_not_dflash2),
                               "--drafter-model " + o.drafter_model + ": config.json does not name DFlash2DraftModel");
    const auto dc = arch::DFlashConfig::load(o.drafter_model);
    const auto tc = Config::parse(cfg);
    if (!dc.fits_target(tc.hidden, tc.layers))  // e.g. the 27B's drafter from an env shared with qwen35
      throw serve::OptionError(backend_rule(BackendRule::drafter_other_target),
                               "--drafter-model " + o.drafter_model + ": a drafter for another target (hidden " + std::to_string(dc.hidden) + ", " +
                               dc.target_layers_text() + "; this model: " + std::to_string(tc.hidden) + ", " + std::to_string(tc.layers) + ")");
    mo.dflash_dir = o.drafter_model;
    mo.dflash_a8 = o.drafter_int8 == "w8a8";  // --drafter-int8: its int8 matrices with int8 activations (W8A8)
    if (o.drafter_mtp_from > 0 && !o.mtp.empty()) mo.mtp_from = o.drafter_mtp_from;
    else mo.mtp_dir.clear();
    mo.dflash_ctx_defer = o.drafter_defer;
    mo.dflash_conf_cut = o.drafter_cut;
    // draft trees (XEN_DRAFTER_TREE / _SEQS); chains beside the MTP layer (its pass 1 writes KV over the verify's rows)
    mo.dflash_tree = mo.mtp_dir.empty() ? o.drafter_tree : 0;
    mo.dflash_tree_seqs = o.drafter_tree_seqs;
    mo.dflash_tree_noise = arch::tree_noise_of(o.drafter_tree_noise);
    mo.dflash_feature = o.drafter_feature == "attention-input" ? DFlashFeature::attention_input : DFlashFeature::stream_mean;
  }
  // a KV pool shared by the slots; auto = min(slots, 4) contexts, each counted at most at the trained positions, and at
  // least one whole context (past the trained positions the max context runs on YaRN), as its least: grown into the
  // VRAM every expert leaves, or under it for the step graphs' room (memory::pool_after_experts)
  mo.kv_pool_tokens = o.kv_pool_tokens >= 0 ? o.kv_pool_tokens : serve::shared_pool_auto(o.slots, o.context, Config::parse(cfg).max_positions);
  mo.kv_pool_fill = o.kv_pool_tokens < 0;  // auto: also the VRAM every routed expert leaves (ModelOptions::kv_pool_fill)
  mo.gpu_memory_utilization = o.gpu_memory_utilization;  // the ceiling of that fill, measured after the graph capture
  mo.kv_commit_debug = util::env_flag("XEN_KV_COMMIT_DEBUG");
  mo.snap_gib = o.prefix_cache ? o.prefix_cache_gib : 0;  // the prefix cache's snapshot store
  mo.kv_host_gib = o.prefix_cache ? o.kv_host_gib : 0;
  mo.mtp_vocab = o.draft_vocab;  // the drafter's lm_head on the draft vocabulary (0 = all)
  mo.rank_file = o.hot_rank;  // read when it exists (the placement), recorded while serving
  {  // the expert planner: vLLM's --enable-eplb and --eplb-config, mapped onto the exchange (model/expert_planner.hpp)
    model::EplbConfig ec;
    std::string eerr;
    if (!model::parse_eplb_config(o.eplb_config, ec, eerr)) throw serve::OptionError(backend_rule(BackendRule::experts), eerr);
    if (o.enable_eplb && o.expert_exchange != "on")
      throw serve::OptionError(backend_rule(BackendRule::experts),
                               "--enable-eplb is the expert planner on and --expert-exchange off is it off: give one of them");
    if (!ec.state_path.empty()) mo.rank_file = ec.state_path;  // --eplb-config state_path: the ranking file, in place of --hot-rank's
    if (ec.window_size > 0) mo.exchange_half_life = ec.window_size / 2.0;
    if (ec.step_interval > 0) mo.exchange_period = ec.step_interval;
    if (ec.max_moves_per_rank > 0) mo.exchange_max_moves = ec.max_moves_per_rank;
    if (ec.tier_hysteresis > 0) mo.exchange_hysteresis = ec.tier_hysteresis;
    mo.exchange_min_gain = ec.move_min_gain;
    mo.exchange_global = ec.scope == model::PlanScope::global;
    mo.exchange_round_mib = ec.round_mib;
    mo.exchange_log = ec.log_balancedness;
    if (ec.decode_token_weight >= 0) mo.exchange_decode_weight = ec.decode_token_weight;
    if (ec.prefill_token_weight >= 0) mo.exchange_prefill_weight = ec.prefill_token_weight;
    mo.exchange_paused = ec.paused;
  }
  mo.moe_cpu.mode = o.moe_cpu;  // the decode MoE's CPU path for cold experts
  mo.moe_cpu.threads = o.moe_cpu_threads;
  mo.moe_cpu.pct = o.moe_cpu_pct;
  mo.moe_cpu.min_rows = o.moe_cpu_min_rows;
  mo.moe_cpu.min_cold = o.moe_cpu_min_cold;
  mo.moe_cpu.timeout_ms = o.moe_cpu_timeout_ms;
  if (!o.moe_cpu_cores.empty()) {
    std::stringstream ss(o.moe_cpu_cores);
    for (std::string t; std::getline(ss, t, ',');)
      if (!t.empty()) mo.moe_cpu.cores.push_back(std::atoi(t.c_str()));
  }
  if (const auto why = experts_option_conflict(Config::parse(cfg), mo)) throw serve::OptionError(backend_rule(BackendRule::experts), *why);
  return mo;
}

// The expert blobs a load sets aside on `card` out of the hot experts' VRAM when `cold` experts stay cold before the
// set-aside (cold_vram: the sizes the load allocates), with their tables counted as whole blobs of the card's stride.
int64_t cold_set_aside_blobs(const Config &c, const ModelOptions &mo, int cards, int card, int64_t cold) {
  const ColdVram cv = cold_vram(c, mo, cards, cold);
  const size_t stride = cv.blob_bytes[static_cast<size_t>(card)];
  return cv.blobs + static_cast<int64_t>((cv.table_bytes + stride - 1) / stride);
}

// --plan: what a launch takes, before it (memory::Demand; the memory calculator fits it to the cards). An ESTIMATE of the
// load's own arithmetic, per card:
//   room    = the card - the weights - the runtime (scratch, states, graphs, staging) - the reserve
//   KV pool = a number: that many tokens; auto: memory::pool_after_experts: min(slots, 4) contexts of at most the
//             trained length (serve::shared_pool_auto) while experts stay cold, else the room every routed expert and
//             the step graphs leave, at least one context, at most slots x max context
//   hot     = what the room holds after the pool, at most every expert (a pinned --hot is cut to it)
// Experts come before the pool: while some stay cold, every pool GiB is ~800 experts read over PCIe, so the auto pool
// grows past its least only once every expert has its place (TP4 here). Every size the code fixes is the load's own:
// the weights from the dense plans sized from the checkpoints' tensors (dense_plan_of, mtp_dense_plan_of,
// load::dense_card_bytes) and the experts' blobs (expert_card_layout); the runtime's buffers (model_vram, cold_vram:
// the functions the load sizes them with); the KV bytes per token from the arch budget (the QSA pages' K, V, scales and
// compressed keys); the DFlash drafter from its checkpoint and config (DFlash::vram). Fitted to loads, as no code sizes
// it (graphs, queues, the kernels' first-use workspaces, the driver's own): the Unsized parts below (TP2 and TP4 at 4
// to 32 slots, with and without the DFlash or MTP drafter, the plan at or below each load; what splits over the cards
// scales by 2 / cards, TP1 is that extrapolation, not measured here).
// Host RAM: the pinned set (cold experts, embedding, the prefix cache), and while the load runs the early expert
// reader's layers read ahead of their packing plus the packing's staging per card, fitted to the same loads
// (MemAvailable sampled every 0.2 s through each load). `mo`: the load's options, their expert table among them.
memory::Demand demand_at(const serve::Options &o, const model::ModelConfig &cfg, const ModelOptions &mo) {
  constexpr double G = memory::kGiB;
  const int cards = o.tp;  // TP1, TP2 or TP4
  const double split = 2.0 / cards;  // a TP2 card's share of what splits over the cards
  // What no size function counts (step and prompt graphs, queues and command lists, the kernels' first-use workspaces,
  // the driver's own), fitted so the plan's room stays 0.05 GiB under the loads' (their run-to-run spread): a part every
  // card holds whole and a part split over the cards; a drafter's graphs and kernels add theirs. The step graphs a load
  // records once its pool grows past the least (every expert hot) take what Model::pool_fill_keep_gib keeps free, down
  // to the VRAM floor: no part of their own. Measured: TP2 at 4 and 16 slots, TP4 at 4, 16 and 32 (both with and
  // without the DFlash drafter), the MTP drafter at TP2 and TP4 with 16 slots.
  struct Unsized {
    double whole_gib{}, split_gib{};
    [[nodiscard]] double gib(double split_share) const { return whole_gib + split_gib * split_share; }
  };
  constexpr Unsized kTargetUnsized{.whole_gib = 0.323, .split_gib = 0.0}, kMtpUnsized{.whole_gib = 0.0, .split_gib = 0.116},
                    kDFlashUnsized{.whole_gib = 0.050, .split_gib = 0.0};
  constexpr double kLoadStagingGibPerCard = 1.8;  // host staging of the experts' packing and upload, per card
  const auto c = Config::parse(cfg);
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  model::DeployParams p;
  p.cards = cards, p.context = o.context, p.seqs = o.slots, p.kv_bytes = o.kv == "bf16" ? 2 : 1, p.kv_v4 = o.kv == "int8-v4", p.drafter = !mo.mtp_dir.empty();
  p.kv_shard = mo.kv_split == kernels::QsaKvSplit::tokens ? model::DeployParams::KvShard::tokens : model::DeployParams::KvShard::heads;
  p.index_keys_split = mo.index_split == kernels::QsaIndexSplit::blocks;
  if (mo.moe_tp) {  // the decode floor counts the card that reads the most of every expert: the widest span
    int widest = 0;
    for (int card = 0; card < mo.expert_spans.cards; ++card) widest = std::max(widest, mo.expert_spans[card].len);
    p.expert_share = static_cast<double>(widest) / c.moe_inter;
  }
  const model::Budget b = arch->budget(ck, p);
  // each card holds its span of every expert (one card: whole experts), int4 or FP8, in its own blob stride
  const std::vector<size_t> strides = expert_card_strides(c, moe_shape(c, cards, mo.moe_tp, mo.expert_spans));
  // the weights as the load reads them: the dense store's plans sized from the checkpoints' tensors; the MTP layer also
  // holds its own routed experts in the target's blob layout (the card with the largest blobs counts)
  double weights_gib = static_cast<double>(std::ranges::max(load::dense_card_bytes(ck, dense_plan_of(ck, *arch, mo, cards).specs, cards))) / G;
  if (!mo.mtp_dir.empty()) {
    const bool kv_by_tokens = mo.kv_split == kernels::QsaKvSplit::tokens && c.kv_heads < cards;  // (QsaShape::kv_ways() > 1)
    const auto mck = model::Checkpoint::open(mo.mtp_dir);
    const size_t mtp_dense = std::ranges::max(load::dense_card_bytes(mck, mtp_dense_plan_of(mck, mo, kv_by_tokens).specs, cards));
    weights_gib += static_cast<double>(mtp_dense + static_cast<size_t>(c.experts) * std::ranges::max(strides)) / G;
  }
  // the runtime as the load allocates it (model_vram: the functions its buffers are sized with), the image tower, and
  // what no function sizes
  const ModelVram mv = model_vram(c, mo, cards);
  double state_gib = static_cast<double>(mv.state_bytes) / G;
  double runtime_gib = static_cast<double>(mv.scratch_bytes) / G + vision_plan(o, cfg).max_gib() + kTargetUnsized.gib(split);
  if (!mo.mtp_dir.empty()) {
    if (model::Checkpoint::open(mo.mtp_dir).find(kMtpDraftHeadCodes)) {  // the int2 draft head beside the dense store
      const MtpDraftHeadBytes h = mtp_draft_head_bytes(c, cards);
      weights_gib += static_cast<double>(h.codes + h.scales) / G;
    }
    runtime_gib += kMtpUnsized.gib(split);
  }
  if (!mo.dflash_dir.empty()) {  // the DFlash drafter as its load builds it (no KV pages in the pool)
    const arch::DFlashVram dv = arch::DFlash::vram(mo.dflash_dir, o.model_dir, c.eos, cards, slot_capacity(mo), dflash_options_of(mo));
    weights_gib += dv.weights_bytes / G;
    state_gib += (dv.slot_bytes * o.slots + dv.capacity_bytes) / G;
    runtime_gib += dv.prompt_bytes / G + kDFlashUnsized.gib(split);
    // the prefix cache's snapshot stage holds one slot's drafter rings too (Model::snap_bytes; model_vram counts the
    // target's pieces)
    if (mo.snap_gib > 0) runtime_gib += static_cast<double>(dv.snap_ring_bytes) / G;
  }
  if (mo.prefill_dense_onednn > 0)  // the oneDNN route's repack slots at the largest int8 matrix (the PLE kv)
    runtime_gib += static_cast<double>(kernels::onednn_dense_scratch_bytes(static_cast<size_t>(c.hc + 1) * c.hidden * c.ple_dim)) / G;
  if (!mo.steering.empty()) {  // the steering bundle's directions on the card, fp16 (steer.cpp)
    size_t values = 0;
    for (const auto &[name, t] : model::Ocast::load(mo.steering).tensors) values += t.data.size();
    runtime_gib += static_cast<double>(values) * 2 / G;
  }
  // the KV pool in 64-token pages (Model::kv_pool_pages_for): a pool of a set size holds at most every slot's context
  constexpr int64_t kPage = 64;
  const int64_t all_tokens = static_cast<int64_t>(o.slots) * ((o.context + kPage - 1) / kPage) * kPage;
  const memory::PoolSizing sizing = mo.kv_pool_fill            ? memory::PoolSizing::after_experts
                                    : mo.kv_pool_tokens > 0 ? memory::PoolSizing::fixed
                                                            : memory::PoolSizing::per_slot;
  return {.arch = "qwen38",
          .cards = cards,
          .slots = o.slots,
          .context = o.context,
          .split = {.requested = o.tp_split, .effective = mo.moe_tp ? expert_spans_text(c, mo.expert_spans) : std::string()},
          .card = {.weights_gib = weights_gib, .state_gib = state_gib, .runtime_gib = runtime_gib, .reserve_gib = o.reserve_gib},
          .kv = {.sizing = sizing,
                 .bytes_per_token = b.kv_bytes_per_token,
                 .page_tokens = kPage,
                 .asked_tokens = std::min(mo.kv_pool_tokens, all_tokens),
                 .least_tokens = mo.kv_pool_tokens,
                 // a pool of a set size: the load books it with the rest, the reserve kept free
                 .first_check_keep_gib = o.reserve_gib,
                 .grown_keep_gib = Model::pool_fill_keep_gib((o.context + kPage - 1) / kPage * kPage) + Model::drafter_warm_up_gib(mo)},
          .experts = memory::ExpertDemand{.total = static_cast<int64_t>(c.layers) * c.experts,
                                          .moe_layers = c.layers,
                                          .card_bytes_each = std::vector<double>(strides.begin(), strides.end()),
                                          // a cold expert pins every card's blob
                                          .host_bytes_each = static_cast<double>(std::reduce(strides.begin(), strides.end())),
                                          .pinned_hot = mo.hot >= 0 ? std::optional<int64_t>(mo.hot) : std::nullopt,
                                          .cold_set_aside = [c, mo, cards](int64_t cold, int card) { return cold_set_aside_blobs(c, mo, cards, card, cold); },
                                          .keep_gib = Model::drafter_warm_up_gib(mo)},
          .host = {.embed_gib = static_cast<double>(c.vocab) * c.hidden * 2 / G,
                   .prefix_gib = mo.snap_gib,
                   .kv_host_gib = mo.kv_host_gib,
                   .process_gib = util::kLoadHostOverheadGib,
                   .keep_gib = util::kHostKeepGib,
                   // the reader holds at most kExpertReadAhead layers (fewer on a host with less than four times that free)
                   .load_peak_gib = (reads_experts_ahead(o.model_dir, c, mo.moe_tp, mo.expert_spans, c.int8_experts())
                                         ? kExpertReadAhead * expert_read_bytes_per_layer(c) / G
                                         : 0.0) +
                                    kLoadStagingGibPerCard * cards},
          .decode_step_bytes = model::least_decode_step_bytes(*arch, ck, p)};
}

// The default step rows (--step-rows 0) of this load against the memory `a`: the gates' ceiling, then each shape's plan
// (the demand with that shape's scratch) fitted to `a`. The one function --plan (resolve_options, through
// serve::plan_backend) and the load (Backend::Backend) both call, before the cards are opened.
memory::Demand demand(const serve::Options &o, const model::ModelConfig &cfg, std::string_view);

StepRowsChoice resolve_step_rows_of(const serve::Options &o, const model::ModelConfig &cfg, const memory::Available &a) {
  return resolve_step_rows(wide_layout_of(o.tp), expert_form_of(Config::parse(cfg)), a, [&](int rows) {
    serve::Options oo = o;
    oo.step_rows = rows;
    return demand(oo, cfg, {});
  });
}

serve::Options resolve_options(const serve::Options &o, const model::ModelConfig &cfg, std::string_view, const memory::Available &a) {
  serve::Options r = o;
  if (o.step_rows == 0) r.step_rows = resolve_step_rows_of(o, cfg, a).budget.rows;
  return r;
}

// --tp-split auto: the legal table that keeps the most routed experts hot on the setup's two cards, by the plan's own
// fit of this load at each table (memory::fit over demand_at): the equal split unless another table holds more. The
// cards count as idle cards of their kinds (what the card table gives each kind, an emulated card as the card it runs
// as), not by what other processes hold on them now: the split moves the output's last bits, so two starts on one
// pair of cards must resolve alike. Cards of one kind take the equal split without a fit.
util::CardSpans most_hot_expert_spans(const serve::Options &o, const model::ModelConfig &cfg) {
  const Config c = Config::parse(cfg);
  const util::CardSpans even = expert_spans(c, o.tp);
  memory::Available cards = memory::read_available({.cards = o.tp, .card_spec = o.cards, .emu_card = o.emu_card});
  if (!memory::cards_differ_in_memory(cards)) return even;
  for (memory::CardMemory &card : cards.cards) card.free_gib = card.idle_free_gib;
  util::CardSpans most_hot = even;
  int64_t most_hot_fit = -1;
  for (const util::CardSpans &table : legal_expert_spans(c)) {  // the equal split first: a later table must hold more
    const int64_t hot_fit = memory::fit(demand_at(o, cfg, model_options_at(o, cfg, table)), cards).hot_fit;
    if (hot_fit > most_hot_fit) most_hot = table, most_hot_fit = hot_fit;
  }
  return most_hot;
}

// The routed experts' table of a load (--tp-split), resolved in this one place for the server's load and its plan:
// the equal split, the legal table nearest the given card weights, or auto's pick. Anything but `even` is two cards'
// (the settings profile refuses the other card counts before a backend is asked).
util::CardSpans expert_spans_of(const serve::Options &o, const model::ModelConfig &cfg) {
  const Config c = Config::parse(cfg);
  const std::optional<serve::TpSplit> split = serve::parse_tp_split(o.tp_split);
  if (!split) throw serve::OptionError(backend_rule(BackendRule::tp_split), serve::tp_split_form_refusal(o.tp_split));
  if (split->mode == serve::TpSplit::Mode::even) return expert_spans(c, o.tp);
  if (o.tp != serve::kTpSplitCards)
    throw serve::OptionError(backend_rule(BackendRule::tp_split),
                             "--tp-split " + o.tp_split + ": a split other than even is built for two cards, and --tp is " + std::to_string(o.tp) +
                             ": set --tp-split even, or --tp 2");
  return split->mode == serve::TpSplit::Mode::weights ? expert_spans_by_weights(c, split->weights) : most_hot_expert_spans(o, cfg);
}

// The expert columns the uneven split is gated at: Flash-Next's int4 experts.
constexpr int kUnevenSplitGatedColumns = 640;

// What a load whose cards take unequal spans of the routed experts does not run with, and the way out (nullopt: it
// runs). Two kinds of reason: the cards would run kernel forms that differ in bits or in their int8 groups, or the
// combination was never run through the whole-model gates at an uneven table.
std::optional<std::string> uneven_experts_conflict(const serve::Options &o, const Config &c, const ModelOptions &mo) {
  const std::string first_expert_tensor = layer_experts_prefix(0) + "0.gate_proj.qweight";
  if (!c.fp8_experts() && native_blob_dir(o.model_dir) && !model::Checkpoint::open(o.model_dir).find(first_expert_tensor))
    return "the model directory holds its experts packed ahead as two equal halves (native/) and no expert tensors to pack another split from (no " +
           first_expert_tensor + "): set --tp-split even";
  if (c.fp8_experts()) return "FP8 experts are not gated at an uneven split (their kernels are checked card by card only): set --tp-split even";
  if (c.moe_inter != kUnevenSplitGatedColumns)
    return "an uneven split is gated on experts of " + std::to_string(kUnevenSplitGatedColumns) + " columns, and this checkpoint's have " +
           std::to_string(c.moe_inter) + ": set --tp-split even";
  if (c.w_rotate) return "rotated experts (a baked checkpoint) are not gated at an uneven split: set --tp-split even";
  if (mo.prefill_moe_a8)
    return "--prefill-moe w4a8: the W4A8 prompt kernels' forms and int8 groups would differ between the cards: take --prefill-moe w4a16 (auto on two "
           "cards), or --tp-split even";
  if (mo.prefill_moe_bias)
    return "--prefill-moe w4a16-fast: its block form and the segment kernels a card of another width runs differ in bits: take --prefill-moe w4a16, or "
           "--tp-split even";
  if (o.decode_moe != "w4a16")
    return "--decode-moe " + o.decode_moe + ": the W4A8 decode experts are not gated at an uneven split: take --decode-moe w4a16, or --tp-split even";
  if (o.prefill_owner_rows) return "--prefill-owner-rows 1: prompt calls by owner rows are not gated at an uneven split: set --prefill-owner-rows 0, or --tp-split even";
  return std::nullopt;
}

// The load's options (and the plan's): the expert table resolved, and an uneven one refused with what it cannot run with.
ModelOptions model_options(const serve::Options &o, const model::ModelConfig &cfg) {
  const Config c = Config::parse(cfg);
  const ModelOptions mo = model_options_at(o, cfg, expert_spans_of(o, cfg));
  if (mo.expert_spans != expert_spans(c, o.tp))
    if (const auto why = uneven_experts_conflict(o, c, mo))
      throw serve::OptionError(backend_rule(BackendRule::tp_split), "--tp-split " + o.tp_split + " (" + expert_spans_text(c, mo.expert_spans) + "): " + *why);
  return mo;
}

memory::Demand demand(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  serve::Options unranked = o;
  unranked.hot_rank.clear();  // the ranking does not move the counts
  return demand_at(o, cfg, model_options(unranked, cfg));
}

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &o, const model::ModelConfig &cfg) : o_(o) {
    if (o_.drafter != 0 && !o_.drafter_model.empty()) o_.mtp_depth = 7;  // DFlash drafts its block - 1 (the adapter caps it)
    if (o_.mtp_depth < 1 || o_.mtp_depth > (o_.drafter_model.empty() || o_.drafter == 0 ? StepModelAdapter::kDepth : 7))
      throw serve::OptionError(backend_rule(BackendRule::mtp_depth),
                               "--mtp-depth takes 1.." + std::to_string(StepModelAdapter::kDepth) + " (the MTP depth of one decoding sequence)");
    {  // the KV offloading tiers judged before the minutes of loading (the model opens the store again below): the pool against
       // the host's memory (the n-gram table's cache is counted once the model is loaded), and --kv-transfer-config's fs directory
      model::KvOffloadPlan kp;
      std::string kerr;
      if (!model::plan_kv_offload(o_.kv_offloading_size, o_.kv_offloading_backend, o_.kv_transfer_config, o_.model_dir,
                               model::KvFsNative{o_.kv_fs_dir, o_.kv_fs_gib, o_.kv_fs_records, o_.kv_fs_min_tokens, o_.kv_fs_read_threads,
                                                 o_.kv_fs_write_threads, o_.kv_fs_stage_mib, o_.kv_fs_queue_depth},
                               kp, kerr))
        throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory), kerr);
      if (kp.ram && o_.kv_host_gib > 0)  // (the settings' rule reads the sizes; --kv-transfer-config can name the pool too)
        throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory), "--kv-host-gib and the CPU tier of KV offloading both keep conversations in pinned host memory: set one of them to 0");
      if (kp.ram) {
        model::KvRamBudget hb;
        if (!model::read_host_memory(hb.mem_total, hb.mem_available))
          throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory), "--kv-offloading-size: /proc/meminfo cannot be read, so the host's room for a pinned pool cannot be checked");
        if (!model::check_kv_ram_tier(kp.ram_bytes, hb, kerr)) throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory), kerr);
      }
      if (kp.fs) {
        model::KvSpill probe;
        if (!probe.open(kp.root_dir, kp.max_bytes, &kerr))
          throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory), "--kv-transfer-config: the fs tier's root_dir " + kp.root_dir + ": " + kerr);
        probe.close();
      }
    }
    if (o_.step_rows == 0) {  // the default step rows: the plan's fit to the cards' free memory (read without opening them), as --plan does
      const memory::Available free_now = memory::read_available({.cards = o_.tp, .card_spec = o_.cards, .emu_card = o_.emu_card, .figures = memory::CardFigures::measured});
      step_choice_ = resolve_step_rows_of(o_, cfg, free_now);
      o_.step_rows = step_choice_->budget.rows;
      if (step_choice_->memory_unread)
        std::fprintf(stderr,
                     "server: warning: %.2f GiB free per card was read before the load, too little for it even at 16-row steps: the step rows (%d) were decided by the gates, "
                     "not by memory (the cards are held by another process, or a previous run is still releasing them)\n",
                     step_choice_->free_gib, o_.step_rows);
    }
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, o_.tp, o_.cards, "qwen38", true, true);  // TP2 + EP2, TP1 or TP4
    const ModelOptions mo = model_options(o_, cfg);
    // queue profiling only for XEN_PF_PROFILE (its phase splits read event times)
    fab_ = std::make_unique<Fabric>(*loader_, cards, util::env_flag("XEN_PF_PROFILE"));
    model_ = std::make_unique<Model>(*loader_, *fab_, o_.model_dir, mo);
    const Model &m = *model_;
    const auto &ls = m.load_stats();
    // how a routed expert sits on the cards: whole, in equal parts, or in the cards' unequal spans (--tp-split)
    const bool uneven_spans = mo.expert_spans != expert_spans(m.config(), m.cards());
    const std::string expert_parts = m.cards() == 1   ? "whole on the card"
                                     : m.cards() == 4 ? "each split over the four cards"
                                     : uneven_spans   ? "each split " + expert_spans_text(m.config(), mo.expert_spans) + " over the two cards"
                                                      : "each split over both cards";
    const std::string tp_note = serve::tp_name(o_);  // names the chosen cards when XEN_CARD specced a set
    std::fprintf(stderr, "server: model loaded in %.1f s (%s); %d slots x %lld tokens, KV %s; hot experts %lld of %lld (%s); graphs %s%s%s\n",
                 ls.total_s, tp_note.c_str(), m.slots(), static_cast<long long>(m.capacity()), o_.kv.c_str(), static_cast<long long>(ls.hot[0]),
                 static_cast<long long>(ls.hot[0] + ls.cold[0]), expert_parts.c_str(), o_.graphs ? "on" : "off",
                 m.has_dflash()  ? ("; DFlash 2 drafter " + o_.drafter_model + " (block " + std::to_string(model_->dflash()->config().block) + (o_.drafter_int8 == "w8a8" ? ", W8A8" : "") + ")" +
                                     (m.dual_drafters() ? " + the MTP layer for steps of " + std::to_string(m.mtp_from()) + "+ sequences" : std::string())).c_str()
                 : m.has_drafter() ? ("; MTP drafter (depth " + std::to_string(o_.mtp_depth) + ")").c_str()
                                   : "",
                 m.has_dflash() && m.dflash()->draft_vocab() > 0 ? (" (draft vocabulary " + std::to_string(m.dflash()->draft_vocab()) + ")").c_str()
                 : m.mtp_draft_vocab() > 0                       ? (" (draft vocabulary " + std::to_string(m.mtp_draft_vocab()) + ")").c_str()
                                                                 : "");
    if (o_.tp_split != "even")  // --tp-split: what was asked for and the table the load runs
      std::fprintf(stderr, "server: routed experts split between the cards (--tp-split): %s requested, %s effective\n", o_.tp_split.c_str(),
                   expert_spans_text(m.config(), mo.expert_spans).c_str());
    if (ls.hot_asked >= 0)
      std::fprintf(stderr, "server: --hot %lld cut to %lld: that is what the VRAM left after the KV pool, drafter and states holds minus --reserve %.2f GiB "
                           "(more would make the driver evict and page: every step many times slower)\n",
                   static_cast<long long>(ls.hot_asked), static_cast<long long>(ls.hot[0]), o_.reserve_gib);
    if (ls.onednn_gib > 0)
      std::fprintf(stderr, "server: prefill trunk GEMMs on oneDNN from %d rows per call (--prefill-gemm onednn; %.3f GiB per card of repack slots)\n",
                   mo.prefill_dense_onednn, ls.onednn_gib);
    if (ls.warm_up_keep_gib > 0)
      std::fprintf(stderr, "server: %.3f GiB per card kept out of the hot experts for the drafter's warm-up graphs\n", ls.warm_up_keep_gib);
    serve::log_rope(m.capacity(), m.config().max_positions, m.yarn_factor(), nullptr, m.rope_tiers() > 1);
    {
      std::vector<std::pair<int64_t, double>> tiers;
      for (int i = 0; i < m.rope_tiers(); ++i) tiers.emplace_back(m.rope_tier_limit(i), m.rope_tier_factor(i));
      serve::log_rope_tiers(tiers);
    }
    serve::log_ranking(m.ranking(), m.ranking() ? m.ranking()->path() : o_.hot_rank);
    std::fprintf(stderr, "server: MoE CPU path %s\n", ls.moe_cpu.c_str());  // --moe-cpu
    std::fprintf(stderr, "server: KV lending %s\n", ls.kv_lend.c_str());  // --kv-lend
    std::fprintf(stderr, "server: expert exchange %s\n", ls.exchange.c_str());  // --expert-exchange
    if (m.has_dflash())  // --drafter-feature
      std::fprintf(stderr, "server: the DFlash drafter reads the target's %s (--drafter-feature %s)\n",
                   o_.drafter_feature == "attention-input" ? "attention inputs (the HC mix)" : "streams' mean", o_.drafter_feature.c_str());
    const PrefillMoeChoice pf_pick = prefill_moe_pick(o_, m.config(), mo.expert_spans);
    const std::string pf_moe = m.config().fp8_experts()    ? "w8a16 (FP8 experts)"
                               : !m.config().int8_experts() ? pf_pick.form
                               : o_.w8_expert_act == "int8" ? "w8a8 (int8 experts, --w8-expert-act int8)"
                                                            : "w8a16 (int8 experts)";
    std::fprintf(stderr, "server: prompt reads run the experts %s (--prefill-moe %s%s%s)\n", pf_moe.c_str(), o_.prefill_moe.c_str(),
                 !m.config().w8_experts() && o_.prefill_moe == "auto" ? ": " : "", !m.config().w8_experts() && o_.prefill_moe == "auto" ? pf_pick.why.c_str() : "");
    std::fprintf(stderr, "server: prompt attention on %s, %d rows per launch (--qsa-prefill %s)\n",
                 kernels::qsa_pf_is_xmx(mo.qsa_prefill) ? "integer XMX over the KV codes" : "bf16 SIMD over the widened KV", mo.qsa_prefill_rows,
                 o_.qsa_prefill.c_str());
    if (ls.prefill_fetch > 0)  // --prefill-fetch
      std::fprintf(stderr, "server: prompt reads fetch each layer's cold experts ahead: %d blobs x %d per card (--prefill-fetch %s)\n", ls.prefill_fetch,
                   ls.prefill_fetch_bufs, o_.prefill_fetch < 0 ? "auto" : std::to_string(o_.prefill_fetch).c_str());
    else
      std::fprintf(stderr, "server: prompt reads fetch no cold experts ahead\n");
    if (o_.prefill_graphs)  // --prefill-graphs
      std::fprintf(stderr, "server: prompt calls of fewer than %d rows replay recorded graphs (a shape recorded on its run %d, up to %d kept)\n", kPfGraphMaxRows,
                   kPfGraphRecordAt, kPfGraphsMax);
    if (const model::Ocast *s = m.steering()) {
      std::string names;
      for (const auto &r : s->route_names) names += (names.empty() ? "" : ", ") + r;
      std::fprintf(stderr, "server: steering %s: %d routes (%s) read after layer %d, %d experts on layers %d-%d, %zu token gates; %.1f MiB on the card (--steering)\n",
                   o_.steering.c_str(), s->routes, names.c_str(), s->router_layer, s->experts, s->first, s->last, s->gates.size(), m.steering_mib());
    }
    adapter_ = std::make_unique<StepModelAdapter>(*model_);
    adapter_->set_depth(o_.mtp_depth);
    adapter_->set_step_rows(step_rows_of(o_, Config::parse(cfg)));  // --step-rows / XEN_STEP_ROWS, 0 = the step budget
    std::fprintf(stderr, "server: steps of up to %d rows%s\n", adapter_->max_rows(), budget_note(o_, Config::parse(cfg), step_choice_).c_str());
    // --prefill-long-parts, auto = the adapter's default (StepModelAdapter::default_long_parts); a decode gap above 0 decides before it
    if (o_.prefill_long_parts != "auto") adapter_->set_long_parts(o_.prefill_long_parts == "on");
    const double gap = o_.max_decode_gap_ms < 0 ? max_decode_gap_ms() : o_.max_decode_gap_ms;
    std::fprintf(stderr, "server: long prompts beside decoding streams: %s\n",
                 gap > 0 || adapter_->prefill_long_parts() ? "whole chunks in parts of whole layers" : "calls sized by the token or the stall budget");
    if (o_.conf_rows != 0 && m.has_dflash()) model_->dflash()->keep_draft_probs(true);  // --conf-rows: what the steps rank by
    // the drafter's top-16 per position: the engine's grammar draft pick (--grammar-draft-pick) and its log
    if (m.has_dflash() && (o_.grammar_draft_pick != 0 || util::env_set("XEN_GRAMMAR_DRAFT_LOG"))) model_->dflash()->keep_draft_cands(true);
    std::fprintf(stderr, "server: KV %s, %lld tokens (%.2f / %.2f GiB on the cards); one request up to %lld tokens (max_model_len)\n",
                 m.kv_shared() ? "pool shared by the slots" : "fixed per slot", static_cast<long long>(m.kv_pool_tokens()), m.kv_bytes(0) / 1073741824.0,
                 m.kv_bytes(m.cards() - 1) / 1073741824.0, static_cast<long long>(m.capacity()));
    serve::log_prefix_cache(m.snap_capacity(), static_cast<double>(m.snap_bytes(0)), m.cards() > 1 ? static_cast<double>(m.snap_bytes(1)) : 0.0, o_, false,
                            std::max(0, m.cards() - 2));  // TP4
    // --kv-offloading-size (the CPU primary tier: a pinned host pool, src/arch/qwen38/kv_spill.cpp) and, behind it, the `fs`
    // tier of --kv-transfer-config. The operator asked for them: a pool the host cannot spare, or a directory the store
    // refuses (not the server's own, group or other access, a symlink, /dev/shm), stops the start; it does not run without.
    {
      model::KvOffloadPlan kp;
      std::string kerr;
      if (!model::plan_kv_offload(o_.kv_offloading_size, o_.kv_offloading_backend, o_.kv_transfer_config, o_.model_dir,
                               model::KvFsNative{o_.kv_fs_dir, o_.kv_fs_gib, o_.kv_fs_records, o_.kv_fs_min_tokens, o_.kv_fs_read_threads,
                                                 o_.kv_fs_write_threads, o_.kv_fs_stage_mib, o_.kv_fs_queue_depth},
                               kp, kerr))
        throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory), kerr);
      if (kp.on) {
        std::string note;
        // the two tiers are independent: the pool (with the directory behind it when named), or the directory alone (the T1b store;
        // its pinned staging is --kv-fs-stage-mib). The tier's I/O (writer and reader threads, staging, queue depth) is the plan's.
        model::KvIoConfig io;
        io.n_read = kp.n_read_threads;
        io.n_write = kp.n_write_threads;
        io.write_stage_bytes = io.read_stage_bytes = kp.stage_bytes;
        io.queue_depth = kp.queue_depth;
        const bool opened = kp.ram ? model_->ram_tier_init(kp.ram_bytes, kp.fs ? kp.root_dirs : std::vector<std::string>{}, kp.max_bytes, io, &note)
                                   : model_->spill_init(kp.root_dirs, kp.max_bytes, io, &note);
        if (!opened)
          throw serve::OptionError(backend_rule(BackendRule::kv_offload_directory),
                                   kp.fs ? "KV offloading (the fs tier's directory " + kp.root_dir + "): " + note : note);
        if (kp.fs && o_.kv_offload_purge) {
          model_->spill_purge();
          std::fprintf(stderr, "server: KV offloading: --kv-offload-purge emptied %s\n", kp.root_dir.c_str());
        }
        if (kp.ram) std::fprintf(stderr, "server: KV offloading: CPU tier: %s%s%s\n", note.c_str(), kp.fs ? "; the fs tier behind it: " : "",
                                 kp.fs ? model_->spill_dir().c_str() : "");
        else std::fprintf(stderr, "server: KV offloading: fs tier %s (%s)\n", model_->spill_dir().c_str(), note.c_str());
        if (kp.fs)
          std::fprintf(stderr,
                       "server: KV offloading: fs tier I/O off the engine thread: %d writer threads, %d reader threads, staging %.2f GiB a side, queue depth %d records, "
                       "%zu director%s (a write that finds no room is dropped and counted)\n",
                       kp.n_write_threads, kp.n_read_threads, static_cast<double>(kp.stage_bytes) / 1073741824.0, kp.queue_depth, kp.root_dirs.size(),
                       kp.root_dirs.size() == 1 ? "y" : "ies");
      }
    }
    if (const serve::VisionPlan vp = vision_plan(o_, cfg); vp.on) {  // the tower in the VRAM the reserve kept
      vis_ = serve::load_vision(*fab_, o_, vp, m.config().vocab);
      model_->set_vision(vis_.get());
      hook_ = serve::make_vision_hook(*vis_, o_);
    }
  }

  core::StepModel &step_model() override { return *adapter_; }
  server::MediaHook *media() override { return hook_.get(); }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override {  // the --mtp checkpoint, a block drafter, or both (--drafter-mtp-from)
    const bool block = o_.drafter != 0 && !o_.drafter_model.empty();
    return serve::drafter_name(block ? o_.drafter_model : std::string(), !o_.mtp.empty() && (!block || o_.drafter_mtp_from > 0));
  }
  int64_t vocab() const override { return model_->config().vocab; }
  // four cards: parts of 90 ms; one / two cards 12 ms (a decode step where that is longer). Whether long prompts run in
  // whole chunks too: step_model.hpp default_long_parts.
  double prefill_part_ms() const override { return model_->cards() == 4 ? 90 : 12; }
  // two cards (and one): a decode gap of 40 ms with whole-chunk prompt calls in parts of whole layers beside decoding streams
  // (core/prefill_plan.hpp part_ms); four cards keep their 90 ms parts above, the gap off. --max-decode-gap-ms 40 turns the gap on
  // at four cards (a four-card burst of prompts took the two decoders to 16 % of their idle speed with the 90 ms parts, n=1;
  // not measured with the gap on).
  double max_decode_gap_ms() const override { return model_->cards() == 4 ? 0 : core::pfplan::kQwen38DefaultGapMs; }
  void drain() override { model_->drain(); }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    be.prepin();  // every snapshot's host buffers pinned before the listener opens or a request runs
    if (model_->centres_v()) calibrate_v_means(tok);  // before any request and any graph (Model::calibrate_v_means)
    if (warmup) warm_and_capture(be, tok);
    commit_kv(be, warmup);
  }

  // The extensible KV pool (--kv-pool-tokens auto): its pages are committed now, from the memory the cards have free once the
  // warm-up ran and the graphs are captured, under --gpu-memory-utilization. Without a warm-up the runtime's first-use
  // memory is not taken yet: keep it free too.
  void commit_kv(core::BatchEngine &be, bool warmup) {
    Model &m = *model_;
    if (!m.kv_extensible()) return;
    const int64_t t = m.kv_commit_after_capture(warmup ? 0.0 : 1.5);
    be.kv_refresh();  // stats() and /v1/models report the committed pool from the first request on
    char gib[64];
    std::snprintf(gib, sizeof gib, "%.2f GiB per card", static_cast<double>(m.kv_bytes(0)) / 1073741824.0);
    std::fprintf(stderr, "server: %s\n", memory::kv_boot_line(t, static_cast<double>(m.kv_bytes(0)) / 1073741824.0, o_.context).c_str());
    std::fprintf(stderr, "server: KV pool committed after the graph capture: %lld tokens (%s), utilization %.2f, reserve %.2f GiB; VRAM free %.2f GiB\n",
                 static_cast<long long>(t), gib, o_.gpu_memory_utilization, o_.reserve_gib, serve::vram_free_gib(*loader_, *fab_));
  }

  void warm_and_capture(core::BatchEngine &be, const text::Tokenizer &tok) {
    Model &m = *model_;
    const int g0 = m.graphs_recorded(), d0 = m.mtp_graphs_recorded();
    m.set_learning(false);  // synthetic warm-up traffic does not enter the recorded ranking
    const double ms = be.warm_up(serve::warm_plan(tok, adapter_->prefill_chunk(), adapter_->capacity(), be.model().prompt_logprobs, m.slots()));
    m.set_learning(true);
    std::fprintf(stderr, "server: warm-up took %.0f ms (step graphs recorded %d, drafter graphs %d)\n", ms, m.graphs_recorded() - g0, m.mtp_graphs_recorded() - d0);
    serve::log_warm_up_wire_errors(m.wire_errors());
    // The same graphs at every longer QSA bound bucket, recorded without running, so the first request past 65,536
    // tokens (131,072, ...) does not record them. With --conf-rows the layout set comes between: first the buckets
    // the layouts cover (up to kLayoutBoundMax), then the layouts there, then the longer buckets. The graph VRAM the
    // floors leave thus goes to the layouts that every step of an agent conversation can take before graphs that only
    // steps past kLayoutBoundMax replay (those record on first use once the floor is reached).
    const auto buckets = m.bound_buckets();
    const bool conf_layouts = o_.conf_rows != 0;
    const auto split = conf_layouts ? std::upper_bound(buckets.begin(), buckets.end(), kLayoutBoundMax) : buckets.begin();
    record_buckets_ahead({buckets.begin(), split});
    if (conf_layouts) record_conf_layouts();
    record_buckets_ahead({split, buckets.end()});
    // the VRAM still free now holds copies of cold experts (--expert-cache), down to --expert-cache-keep
    std::fprintf(stderr, "server: expert cache %s\n", m.expert_cache_start().c_str());
  }

 private:
  // int8-v4 V centring: the V means from the server's fixed calibration text (serve::calibration_tokens), cut to the
  // context; the ranking of hot experts does not learn from it.
  void calibrate_v_means(const text::Tokenizer &tok) {
    Model &m = *model_;
    std::vector<int32_t> tokens = serve::calibration_tokens(tok);
    tokens.resize(static_cast<size_t>(std::min<int64_t>(static_cast<int64_t>(tokens.size()), m.capacity())));
    const auto t0 = std::chrono::steady_clock::now();
    m.set_learning(false);
    const int rows = m.calibrate_v_means(tokens);
    m.set_learning(true);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "server: int8-v4 V means from %d calibration tokens (%.0f ms)\n", rows, ms);
  }

  // The layouts' buckets: the first (2,048 tokens: rows that select every block) and the one up to 65,536 tokens
  // (Model::bound_bucket), which together hold every step whose rows sit within 64K tokens.
  static constexpr int64_t kLayoutBoundMax = 65536;

  // The step and drafter graphs of these bound buckets for every key recorded so far, recorded ahead without running.
  // Bucket by bucket, ascending, while the tighter card keeps kGraphVramFloorGiB free: the graphs hold VRAM outside the
  // placement budget. Buckets past the floor record on first use. The floor is checked before a bucket, whose graphs
  // took up to 0.12 GiB (Qwen4-35B-A3B, one card): twice the graph room, so the room is still free after the last one.
  void record_buckets_ahead(std::span<const int64_t> buckets) {
    if (buckets.empty()) return;
    constexpr double kGraphVramFloorGiB = 2 * kGraphRoomMiB / 1024;
    Model &m = *model_;
    const int g1 = m.graphs_recorded(), d1 = m.mtp_graphs_recorded();
    const double v0 = serve::vram_free_gib(*loader_, *fab_);
    const auto tb = std::chrono::steady_clock::now();
    int nb = 0;
    size_t done = 0;
    int64_t upto = 0;
    bool floor_hit = false;
    for (const int64_t b : buckets) {
      const double f = serve::vram_free_gib(*loader_, *fab_);
      if (f >= 0 && f < kGraphVramFloorGiB) {
        floor_hit = true;
        break;
      }
      nb += m.record_bucket_graphs(b);
      upto = b;
      ++done;
    }
    std::fprintf(stderr, "server: bound-bucket graphs recorded ahead: %d (step %d, drafter %d) in %.0f ms, %zu of %zu buckets, up to %lld of %lld tokens%s; VRAM free %.3f -> %.3f GiB\n",
                 nb, m.graphs_recorded() - g1, m.mtp_graphs_recorded() - d1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count(), done,
                 buckets.size(), static_cast<long long>(upto), static_cast<long long>(m.capacity()), floor_hit ? " (stopped at the VRAM floor)" : "", v0,
                 serve::vram_free_gib(*loader_, *fab_));
  }

  // --conf-rows: the step graphs of the layouts the steps may take (StepModelAdapter::conf_layouts) at the bound
  // buckets up to kLayoutBoundMax, recorded now so that no step records one while serving (a layout without its graph
  // is not taken). They stop where the tighter card would keep less than kLayoutGraphFloorMiB free: the room first-use
  // recordings keep (kGraphRoomMiB) plus a margin, so serving still records its first new shapes before evicting any.
  void record_conf_layouts() {
    constexpr double kLayoutGraphFloorMiB = kGraphRoomMiB + 32;
    Model &m = *model_;
    const auto layouts = adapter_->conf_graph_layouts();
    if (layouts.empty()) {
      std::fprintf(stderr, "server: rows by the drafts' confidence: off (it needs the DFlash drafter alone and steps of 4-row blocks)\n");
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const double v0 = serve::vram_free_gib(*loader_, *fab_);
    const int n = m.record_layout_graphs(layouts, kLayoutBoundMax, kLayoutGraphFloorMiB);
    std::fprintf(stderr, "server: rows by the drafts' confidence: %zu layouts, %d step graphs (bound buckets up to %lld tokens) recorded in %.0f ms; VRAM free %.3f -> %.3f GiB\n",
                 layouts.size(), n, static_cast<long long>(kLayoutBoundMax), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), v0,
                 serve::vram_free_gib(*loader_, *fab_));
  }
  serve::Options o_;
  std::optional<StepRowsChoice> step_choice_;  // the default step rows' resolution (empty with an explicit --step-rows)
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<StepModelAdapter> adapter_;
  std::unique_ptr<arch::VisionStore> vis_;  // --vision 1: destroyed before the fabric
  std::unique_ptr<server::MediaHook> hook_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"qwen38", {"qwen38"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> { return std::make_unique<Backend>(o, cfg); },
          demand,
          {},
          resolve_options};
}

}  // namespace xenithium::arch::qwen38
