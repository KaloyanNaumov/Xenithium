// Xenithium · every setting of xenithium-server, parsed once and handed to the serving backend of the checkpoint's arch
// (serve/backend.hpp). Each bound field has one entry in the settings catalog (src/settings/catalog/: its key, flag,
// bounds and description; the default is the initialiser here). A backend reads the fields that apply to it;
// arch-specific resolution of shared settings (e.g. flint's prefill numerics for `auto`) happens in its backend, never
// in the server.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::serve {

// Options::qsa_prefill_rows's `auto` (the catalog's word for it): the runtime picks the rows per launch.
inline constexpr int kQsaPrefillRowsAuto = -1;

struct Options {
  // ---- what and where ----
  std::string model_dir;
  std::string chat_template = "auto";  // auto | builtin | jinja | FILE
  std::string host = "0.0.0.0";
  int port = 8000;
  std::string served_name = "xenithium";
  std::string model_alias;  // comma-separated extra names a request's "model" may carry besides served_name; empty = none
  bool stub = false;  // GPU-less scripted engine behind the real server
  // --plan [idle]: print the load's memory plan as JSON (no model load) and exit, on the cards' free VRAM now (measured)
  // or on idle cards (the card table's figure: a launch that first stops the server holding them, the gates)
  enum class Plan : uint8_t { off, measured, idle };
  Plan plan = Plan::off;
  bool report_launch = false;  // --report-launch: GET /v1/models shows the command line and XEN_ variables (benchmarks: run this yourself)
  double stub_step_ms = 2;
  int stub_tokens_per_step = 1;

  // ---- sequences, KV, cards ----
  int slots = 4;
  int64_t context = 262144;  // the max context: one request's most tokens (max_model_len); YaRN past the trained positions
  int64_t kv_pool_tokens = -1;  // -1 = auto, N = a pool of N tokens shared by the slots (the server refuses 0)
  // --gpu-memory-utilization: the fraction (0, 1] of each card the server may occupy (vLLM's flag; one single-model server
  // takes the whole card, the engine managing the headroom with --reserve). The auto KV pool is what that ceiling leaves
  // after the weights, experts, warm-up and graph capture; a pool size given as a number ignores it.
  double gpu_memory_utilization = 1.0;
  std::string kv = "int8";  // int8 | bf16 | int8-v4
  // qwen38 int8-v4: V centred on per-layer, per-kv-head means taken from a fixed prompt at start (XEN_KV_V4_CENTRE);
  // another KV has nothing to centre and ignores it. Off by default on our line: it changes what the serving engine
  // computes (upstream's default is on, 97c17cc1); 1 turns it on.
  bool kv_v4_centre = false;
  std::string kv_split = "heads";  // qwen38 TP4: heads | tokens (the two cards of a kv head split its tokens)
  std::string index_split = "replicated";  // qwen38 on 2 or 4 cards: replicated | blocks (each index key on one card)
  double reserve_gib = 0.25;
  int tp = 2;
  // XEN_CARD: the cards this setup runs on, tp of them in rank order (the forms: util::card_plan). Empty = the first
  // tp cards (0 at TP1, 0 and 1 at TP2, 0-3 at TP4): the choice-free behaviour of the first engines.
  std::string cards;
  // off | b70 | b65 | b60 | b50, one key for every card or one per card ("off,b60"): each card runs as that card
  // (XEN_EMU_CARD, util/cards.hpp, rt/card.hpp)
  std::string emu_card = "off";
  // auto | b70 | b65 | b60 | b50: the launch shapes of that card's Xe cores on this card's memory (XEN_LAUNCH_PROFILE,
  // rt/launch_profile.hpp); auto = from the card (or the emulated card)
  std::string launch_profile = "auto";
  // even | auto | A:B: how two cards share the parts that can follow unequal card weights (XEN_TP_SPLIT,
  // serve/tp_split.hpp parses it; the arch's backend resolves each part's split). even = equal shares, the split
  // every part had before the setting
  std::string tp_split = "even";
  std::string wire = "bf16";
  std::string yarn_tiers = "on";  // qwen35 / qwen38 / llama: YaRN per request past the trained positions, or one factor
  std::string prefill_wire = "auto";  // the prefill two-card sums: bf16 partials or fp32; auto = qwen35 bf16, qwen38 fp32
  int threads = 16;
  bool graphs = true;
  bool prefill_graphs = false;  // qwen38: prompt calls of fewer than 128 rows replay recorded graphs (--prefill-graphs)
  bool prefill_owner_rows = false;  // qwen38, two cards: prompt calls by owner rows (--prefill-owner-rows)
  bool decode_owner_rows = false;   // qwen38, two cards: decode steps of 6+ rows by owner rows (--decode-owner-rows)
  bool ple_ram = false;  // qwen38: the whole n-gram table read into host RAM at load (--ple-ram)
  bool ple_read_ahead = true;  // qwen38: the next prompt call's n-gram table rows read while this one runs (--ple-read-ahead)

  // ---- prefill ----
  int prefill_chunk = 0;  // 0 = the arch's
  double prefill_stall_ms = 100;  // the time budget of a prefill call beside decoding; unused while max_num_batched_tokens > 0
  int max_num_batched_tokens = 1024;  // vLLM's name: a prefill call beside decoding takes this less the decode rows; 0 = the stall budget
  int max_num_partial_prefills = 1;  // vLLM's name: prompts in flight that take the calls in turn; 1 = the shortest remaining runs to its end
  int long_prefill_token_threshold = 0;  // vLLM's name: a prompt longer than this takes at most this many rows per call; 0 = off
  double prefill_part_ms = -1;  // -1 = the arch's
  std::string prefill_long_parts = "auto";  // qwen38: long prompts beside decoding in whole chunks run in parts (auto | on | off; auto = four cards); max_decode_gap_ms above 0 decides instead
  double max_decode_gap_ms = -1;  // ours: the longest gap between the streams' steps while a prompt is read; whole-chunk calls in parts; -1 = the arch's, 0 = off
  int prefill_merge = 0;  // qwen35 / qwen38: the waiting prompts one prefill call may carry; 1 = one each, 0 = the arch's
  std::string prefill_attn = "auto";  // auto | exact | fast | int8 | int8-fast (auto kept: backends resolve it)
  std::string prefill_w4 = "a8";  // exact | dequant | a8
  int attn_tail = 2;  // qwen35 / llama prefill attention context splits: 1 = the last wave's work-groups, 2 = + calls under one wave, 0 = none
  int attn_dec_fa = 1;  // qwen35 decode: a long chain or a wide tree on the fa attention body (0 = the segment kernels)
  int fa_muse_wide = 0;   // muse_glimmer prefill: the wide attention body (kernels::gqa_muse_wide_set)
  int dec_muse_wide = 0;  // muse_glimmer decode: a 2..16-row step shares one read of the context (kernels::gqa_muse_wide_set)
  std::string codec_conv = "bf16";  // qwen3_tts: bf16 | fp32, the speech codec's convolutional blocks (CodecOptions::conv)
  int prefill_gemm_rows = 1024;  // qwen35: rows per call from which the wide W4A8 GEMMs take oneDNN (128..4096; below 1024 a numerics change that pays with KV lending)
  int prefill_short = 32;  // qwen35: prefill calls of <= N rows run their int4 GEMMs on the decode kernels (0 off, 1..32)
  std::string prefill_gemm = "onednn";  // onednn | onednn-all | esimd: qwen35 W4A8 prefill GEMMs n >= 6144 (onednn-all: every one) on oneDNN; qwen38 int8 trunk with chunks >= 2048
  std::string prefill_a8_keep;
  std::string prefill_a8_body = "auto";  // auto | slm | direct: qwen35 W4A8 prefill GEMM body
  std::string prefill_moe = "auto";  // qwen38: auto | w4a8 | w4a16 | w4a16-fast (auto: w4a8 on two and four cards and on one card where the W4A8 block kernels serve its expert columns, else w4a16)
  std::string w8_expert_act = "bf16";  // qwen38 int8 experts: bf16 | int8, their activations while reading the prompt
  std::string prefill_dense = "w8a8-row";  // qwen38
  // qwen38: simd | xmx | xmx16 | xmx16p8 | auto, the prompt attention's kernel (ModelOptions::qsa_prefill; xmx: int8 /
  // int8-v4 KV at 6, 8 or 12 q heads per kv head on a card, or the split by tokens at one kv head and its 12; xmx16 /
  // xmx16p8: int8-v4 at 12; auto = xmx where it is built, else simd). simd stays the default: the line's serving
  // numerics (upstream's default is auto). Its rows per launch: kQsaPrefillRowsAuto = 256 on xmx, 64 on simd; else a
  // multiple of 64 (the same bits at any value).
  std::string qsa_prefill = "simd";
  int qsa_prefill_rows = kQsaPrefillRowsAuto;
  // qwen38: bf16 | int8, how the indexer's compressed keys are stored and scored (ModelOptions::qsa_index_keys)
  std::string qsa_index_keys = "bf16";
  int prefill_cold_stage = 128;  // qwen38
  int prefill_fetch = -1;       // qwen38: -1 = auto (one card with cold experts), 0 = off, N blobs per layer
  std::string kv_lend = "on";  // qwen38: the KV pool's free pages hold cold experts (on|off)
  int64_t kv_lend_keep = 32768;  // qwen38: KV tokens kept free below the lent pages
  double kv_lend_park_s = 3600;  // qwen38: a parked prefix above the keep is dropped after this long (0 = never)
  std::string kv_lend_pressure = "kv";  // qwen38: kv | lru | idle (core:BatchConfig:lend_pressure)
  double kv_lend_grace_s = 60;  // qwen38: with idle, parked at least this long
  std::string expert_exchange = "on";  // qwen38: the hot experts follow the decode traffic while serving (on|off)
  bool enable_eplb = false;  // qwen38: vLLM's --enable-eplb (given = the expert planner on; refused beside --expert-exchange off)
  std::string expert_store_config;  // glm53, deepseek41: vLLM's --expert-store-config JSON, a subset (arch/common/iq_stripe.hpp): the experts on several drives
  std::string eplb_config;  // qwen38: vLLM's --eplb-config JSON, a subset (model/expert_planner.hpp parse_eplb_config)
  int expert_cache = -1;               // qwen38: the decode expert cache in the VRAM left after the warm-up: -1 auto, 0 off, N blobs
  double expert_cache_keep_gib = 1.0;  // qwen38: VRAM per card the expert cache leaves free

  // ---- weights ----
  std::string lm_head = "auto";  // auto | int8 | int4 | int4-rescore
  int lm_head_tiles = 32;
  std::string draft_head = "auto";
  std::string decode_moe = "w4a16";  // qwen38: auto | w4a8 | w4a16
  std::string gdn_w4 = "int8";  // qwen38
  int w4_items = 1024;  // qwen35
  int attn_select = 0;  // qwen35
  int prefill_select = 0;  // qwen35, muse_glimmer: page-selected prefill attention, pages; 0 = dense
  std::string prefill_select_grow = "1/3";  // muse_glimmer: the share of the pages prefill_select grows to; 0 = fixed
  int prefill_select_recent = 512;  // muse_glimmer: the last pages before a row it always reads
  std::string select_heads = "auto";  // qwen35: auto = each sequence measures its heads' page counts (--attn-select) | same
  std::string decode_attn = "auto";  // qwen35: auto | exact | fast | int8 | int8-fast; auto = int8-fast on the int8 KV with dense attention, else exact
  std::string decode_w4 = "exact";  // qwen35: exact | a8: the decode int4 GEMMs on int8 activations; opt-in

  // ---- MoE placement ----
  long long hot = 0;  // routed experts held in VRAM over ALL layers (each split over the cards); 0 = as many as fit
  std::string hot_rank;
  // qwen38: the decode MoE's CPU path for cold experts; off by default
  std::string moe_cpu = "off";  // off | auto | avx512 | avx2
  int moe_cpu_threads = 8;  // per card
  std::string moe_cpu_cores;  // first core per card, "A,B" (empty = 0 and threads; -1 = unpinned)
  int moe_cpu_pct = 70;
  int moe_cpu_min_rows = 1;
  int moe_cpu_min_cold = 2;
  int moe_cpu_timeout_ms = 500;
  int wait_warm_s = 0;  // deepseek41, glm53: wait up to this long for the cold-expert warm read before serving (0 = no wait)

  // ---- drafters ----
  std::string mtp;  // qwen38: the MTP drafter checkpoint
  std::string ple_resident = "off";  // qwen38: off | map | lock: the n-gram table held in memory by mapping its shard files (--ple-resident)
  double ple_cache_gib = 8;  // qwen38: GiB of n-gram table rows kept in host RAM when the table is read from the drive; 0 = none (--ple-cache-gib)
  std::string ple_dir;  // qwen38: the n-gram table's shard files from another directory (e.g. a copy on an SSD); empty = the model's
  int mtp_depth = 3;  // qwen38
  int drafter = 1;  // qwen35: the checkpoint's own MTP layer
  int draft_vocab = 98304;
  std::string drafter_model;  // qwen35: a DFlash 2 checkpoint
  int drafter_defer = 64;
  double drafter_cut = 0.02;
  int drafter_tree = 7;  // DDTree: qwen35's DFlash 2 tree nodes per pass, one greedy stream (0 = the chain)
  int drafter_tree_seqs = 2;  // trees in steps of up to this many sequences (1 = one stream only)
  // auto | on | off: a sampled request's DSpine tree scores carry its draws (DFlashOptions::tree_noise: by_temperature,
  // always, off)
  std::string drafter_tree_noise = "auto";
  // qwen38 DFlash 2: stream-mean | attention-input, what the drafter reads as a target feature (DFlashFeature)
  std::string drafter_feature = "stream-mean";
  // qwen35 step rows:
  // step_rows: a step's rows in all, 8, 16 or 32 (llama / flint run 8 at any setting; 8 needs slots <= 8);
  // seg_rows: one sequence's verify, 8 or 16 (16 = the default: a drafter trained on a 16-token block, DSpine b16;
  // the GDN's pending logs hold 16 rows per slot: more VRAM per slot; 8 = a drafter trained on an 8-token block,
  // DFlash 2; llama / flint run 8 at any setting);
  // draft_depths: drafts per sequence in a step of 1, 2... sequences ("15,7,4,3": comma list, at most 16; missing
  // entries and "" keep the default table 7,7,4,3,1,1,1,1,0..); each <= seg_rows - 1, n x (depth + 1) <= step_rows;
  // drafter_wide: with seg_rows 16, one stream drafts 15 (a 16-row tree of drafter_tree_wide nodes, or a chain without
  // trees) after a verify that accepted this many drafts or more, else the table's pick (0 = the table only).
  // step_rows 0 ("auto") = the model's default (qwen35 32; qwen38: its step budget, step_budget.hpp);
  // step_rows_or(d) reads it
  int step_rows = 0;  // llama / flint run 8 at any setting above 8
  int step_rows_or(int def) const { return step_rows > 0 ? step_rows : def; }
  int seg_rows = 16;  // llama / flint run 8 at any setting
  std::string draft_depths;
  int drafter_wide = 7;
  int drafter_tree_wide = 15;
  // With a block drafter: the block drafter drafts steps of fewer sequences than this, the checkpoint's MTP layer
  // steps from this many on (the default 9: the block drafter for 1-8 sequences)
  int drafter_mtp_from = 9;
  // The block drafter's q, o, gate | up and down matrices as int4 (round-to-nearest per 128-k group
  // at load) on the W4A16 decode GEMMs, 0 = int8 per row. Drafts only (the output is the same); arch flint keeps int8.
  int drafter_int4 = 1;
  // The block drafter's int8 matrices (a compressed-tensors W8A8 export, or the bf16 file's rows rounded to int8 at load) on
  // bf16 activations (w8a16) or int8 ones, one dynamic scale per row, on s8 x s8 DPAS (w8a8; vLLM's quantization name). Drafts
  // only (the output is the same).
  std::string drafter_int8 = "w8a16";
  int adaptive_depth = 1;
  int unequal_segments = 1;  // a draft depth per request (qwen38 with DFlash)
  int lookup = 4;  // lookup drafting: the match length (0 = off)
  int jump_forward = 1;  // a constrained request verifies its grammar's forced tokens as drafts (0 = off)
  int grammar_draft_pick = 1;  // a ruled-out draft is replaced by the drafter's best candidate the grammar allows (0 = off)
  int lookup_deep = 1;  // a copying request's lookup proposes as many tokens as one sequence's rows carry (0 = the drafter's depth)
  int conf_rows = 1;  // rows by the drafts' confidence (0 = off, 1 = on, the default; qwen38 with the DFlash drafter)

  // ---- adapters ----
  std::string lora;  // a PEFT LoRA adapter directory (adapter_model.safetensors + adapter_config.json); qwen35 / llama only
  std::string steering;  // an OpenCAST activation-steering bundle (.ocast); qwen38 on one card only

  // ---- prefix cache ----
  int prefix_cache = 1;
  double prefix_cache_gib = 8;
  std::string prefix_cache_disk;            // optional disk tier directory (empty = off)
  double prefix_cache_disk_gib = -1;        // disk tier cap (-1 = auto, 0 = off)
  int64_t prefix_cache_disk_max_age_s = 0;  // remove disk checkpoints unused for this long (0 = never)
  double kv_host_gib = 0;  // qwen38: pinned host RAM for finished conversations the KV pool has no room for (0 = drop them)
  int prefix_mark_min = 1024;
  int prefix_live = 0;
  // the snapshot store's policy (core::BatchConfig::prefix_mark_last / prefix_slot_reserve): the resume point of a
  // chat prompt is a mark, and each slot keeps the snapshot its next turn continues from; 0 = the plain LRU store
  int pc_mark_last = 1;
  int pc_slot_reserve = 1;
  int pf_resume_align = 0;  // muse_glimmer: snapshots at multiples of this many tokens (ModelOptions::resume_align); 0 = the prefill chunk
  int pc_mark_head = 1;  // core::BatchConfig::prefix_mark_head: a snapshot where a chat's system message and tools end
  int constraint_in_prompt = 0;  // server::Config::constraint_in_prompt (off here: it changes a constrained request's prompt)
  std::string tool_grammar = "syntax";  // server::Config::tool_grammar: off | syntax | strict
  int cjk_mask = 0;  // requests can be held to answers without Han characters (text/han_mask.hpp): builds the set of those token ids
  std::string cjk_mask_default = "auto";  // server::Config::cjk_mask, for requests that send no cjk_mask: auto | on | off
  // The most ms a request's grammar may take to match per generated token (core::BatchConfig::grammar_match) and per mask
  // in the grammar check (server::Config::grammar_match); 0 = no bound. The default is of the order of a decode step on
  // the cards (13-17 ms measured on Qwen3.8 Flash-Next, four B70, 1-4 streams), which a grammar past it adds again to
  // every step of the batch.
  int grammar_match_ms = 20;

  // ---- KV offloading (vLLM's flags; core::BatchConfig::kv_spill_*, model/kv_offload_plan.hpp, model/kv_spill.hpp) ----
  // What the cards give up (a parked conversation evicted for pages, a preempted request) is kept in a pinned host pool and
  // comes back when the conversation returns. 0 / empty = off. kv_offloading_size is the pool in GiB (vLLM's CPU primary tier
  // size), kv_transfer_config the connector JSON whose secondary_tiers entry of type "fs" names the directory behind it
  // (model/kv_offload_plan.hpp spells it out).
  double kv_offloading_size = 0;
  std::string kv_offloading_backend = "native";
  std::string kv_transfer_config;
  int kv_offload_purge = 0;  // 1: empty the tier's directory (records and index) at start
  // the file-system tier's own switch (the native spelling; the secondary_tiers entry of kv_transfer_config is its alias): a directory
  // turns it on, independent of kv_offloading_size
  std::string kv_fs_dir;
  double kv_fs_gib = 64;           // its byte cap (0 = uncapped)
  long long kv_fs_records = 0;     // sequences held (0 = no bound)
  long long kv_fs_min_tokens = 1024;  // shorter sequences are not written
  // the tier's own I/O: writer and reader threads (vLLM's n_write_threads / n_read_threads), the bound of each side's staging, the queue depth
  long long kv_fs_write_threads = 16;
  long long kv_fs_read_threads = 16;
  long long kv_fs_stage_mib = 4096;
  long long kv_fs_queue_depth = 16;
  // when a sequence's state is copied to the offload tier (core::BatchConfig::store_policy; kv.set store_policy / store_after_requests change them live):
  // fast = at eviction nothing is copied; ahead = fast plus a background copy of a parked sequence from its Nth request; evict = copy at eviction
  std::string kv_store_policy = "fast";
  long long kv_store_after_requests = 2;

  // ---- image input ----
  int vision = 0;  // load the checkpoint's vision tower (qwen38); 0 = text only
  long long vision_max_pixels = 1048576;  // an image is scaled down to at most this many pixels (~1,024 tokens at 1M)
  int vision_images = 16;  // images of the largest size the image rows hold at once (per card)
  int vision_tower_threads = 0;  // host: the CPU encode's threads; 0 = the host's threads minus the ones the engine uses
  std::string vision_tower = "card";  // where the tower lives: card (on the cards from the load) | dynamic (host memory until an image needs it; qwen38 with an extensible KV pool) | host (the CPU encodes)
  double vision_tower_idle_s = 1800;  // dynamic: idle seconds on the cards before the tower goes back to host memory
  int vision_profile = 0;  // 1 = the encode's log line splits the tower's time by op kind (a host wait after every op)
  // media URLs (image_url / input_image / video_url): http(s) fetched by the server; data: always
  int media_urls = 1;  // 0 = data: URLs only
  std::string media_domains;  // comma-separated host names a URL may name (empty = any)
  double media_timeout_s = 30;  // one fetch (connect, redirects, body)
  // video input (video_url parts) through an ffmpeg subprocess
  std::string vision_ffmpeg = "ffmpeg";  // ffmpeg executable (path or name on PATH; ffprobe beside it); empty = video off
  long long video_max_pixels = 25165824;  // pixels over all sampled frames of one video (the checkpoints' video processor)
  double video_fps = 2;  // frames sampled per second of video (at most 30)

  // ---- sampling defaults: a request's value where it sends none; empty = the checkpoint's
  // generation_config.json (the engine's defaults for what that file leaves out: temperature 1, top_p 1, top_k off,
  // min_p 0, penalties off). A request's own value always wins.
  std::string temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty;
  // auto | on | off: whether a chat request that sends neither enable_thinking nor reasoning_effort thinks (auto = the
  // chat format's default: on for every shipped model)
  std::string thinking = "auto";
  // Thinking budget (core::BatchConfig::thinking_budget, SamplingParams::reasoning_open): reasoning tokens a thinking chat
  // request may spend before the engine closes the block with thinking_end_str. thinking_budget is the budget of a request
  // that names none (a request's own `thinking_token_budget`, vLLM's field, wins); 0 = none: such a request is not touched
  // and the engine decodes exactly as before. thinking_budget_table = "minimal=512,low=1024,...,default=8192" budgets per
  // reasoning effort (empty = off; a `default` entry covers a request with no or an unlisted effort; -1 or an empty value =
  // no budget for that effort; it replaces thinking_budget for chat requests). thinking_end_str is what the engine writes
  // to end the block (the block's own </think> follows when the string lacks it); empty = the built-in sentence
  // (server::kDefaultThinkingEnd): a settings file holds one line, so the default is not spelled here.
  int thinking_budget = 0;
  std::string thinking_budget_table;
  std::string thinking_end_str;

  // ---- serving loop ----
  bool warmup = true;
  int sample_threads = 4;
  int max_queue = -1;  // server::kMaxQueueAuto: 8 waiting requests per slot
  std::string queue_policy = "fifo";
  double queue_aging_s = 10, queue_timeout_s = 0;
  int idle_timeout_s = 300;
  int sse_keepalive_ms = 5000;
  std::string cors_origin = "*";
  double log_interval_s = 10;
  // ---- the console's access (GET /xenithium/v1/*, API keys) ----
  std::string admin_token;    // the bearer token of the admin endpoints (requests log, drain); empty = loopback callers only
  bool runtime_control = false;  // GET / POST /xenithium/v1/control: an admin changes the engine while it serves
  bool loopback_admin = true;  // a program of this machine is an admin without the token; false = the token only (a proxy here)
  bool enable_runtime_control = false;  // --enable-runtime-control: GET /runtime_control, POST /runtime_control/kv.resize | kv.fit (admins)
  std::string api_keys_file;  // the API keys file (format xenithium.keys/1); empty = no keys, every request is served
  std::string preset_name;    // the preset the launcher started from, echoed by GET /xenithium/v1/status; empty = none
  // Request tracing (server/otel.hpp): the OTLP/HTTP URL the per-request spans go to; empty = off.
  std::string otlp_traces_endpoint;
};

// ServeOptions:draft_depths parsed ("" = none; false on a bad list: not 0..15 integers, more than 16)
// --prefill-select-grow: "A/B" with 0 < A <= B <= 4096 -> {A, B}; "0" -> {0, 1}. False on any other text.
inline bool parse_page_share(std::string_view s, int &num, int &den) {
  if (s == "0") return num = 0, den = 1, true;
  const size_t cut = s.find('/');
  if (cut == std::string_view::npos) return false;
  int a = 0, b = 0;
  const auto whole = [](std::string_view t, int &v) {
    const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), v);
    return ec == std::errc() && end == t.data() + t.size();
  };
  if (!whole(s.substr(0, cut), a) || !whole(s.substr(cut + 1), b) || a < 1 || b < a || b > 4096) return false;
  return num = a, den = b, true;
}
inline bool parse_draft_depths(const std::string &s, std::vector<int> &out) {
  out.clear();
  if (s.empty()) return true;
  size_t p = 0;
  while (p <= s.size()) {
    const size_t e = std::min(s.find(',', p), s.size());
    const std::string t = s.substr(p, e - p);
    if (t.empty() || t.size() > 2 || t.find_first_not_of("0123456789") != std::string::npos) return false;
    const int d = std::stoi(t);
    if (d > 15 || out.size() >= 16) return false;
    out.push_back(d);
    p = e + 1;
  }
  return true;
}

}  // namespace xenithium:serve
