// Xenithium · the catalog's "Prompt processing & cache" settings: prompt reading and the prefix cache.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kPrefillChunkChoices[] = {{"0", "arch default"}, {"512"}, {"1024"}, {"2048"}, {"4096"}};
constexpr Choice kPrefillStallMsChoices[] = {{"0", "whole chunks"}, {"100"}, {"150"}};
constexpr Choice kMaxNumBatchedTokensChoices[] = {{"0", "off (the stall budget)"}, {"512"}, {"1024"}, {"2048"}, {"4096"}};
constexpr Choice kMaxNumPartialPrefillsChoices[] = {{"1", "one prompt at a time"}, {"2"}, {"4"}, {"8"}};
constexpr Choice kLongPrefillThresholdChoices[] = {{"0", "off"}, {"512"}, {"1024"}, {"2048"}};
constexpr Choice kPrefillPartMsChoices[] = {{"-1", "arch default"}, {"0", "whole calls"}, {"6"}, {"12"}, {"25"}, {"90"}};
constexpr Choice kMaxDecodeGapMsChoices[] = {{"-1", "arch default"}, {"0", "off (the token budget)"}, {"40"}, {"50"}, {"100"}, {"200"}};
constexpr Choice kPrefillLongPartsChoices[] = {{"auto", "auto (on with four cards)"}, {"on"}, {"off"}};
constexpr Choice kPrefillMergeChoices[] = {{"0", "the model's default"}, {"1", "off (a call per prompt)"}, {"4"}, {"8"}, {"16"}};
constexpr Choice kPrefillColdStageChoices[] = {{"0", "off"}, {"16"}, {"32"}, {"64"}, {"128"}};
constexpr Choice kPrefillFetchChoices[] = {{"auto", "auto (one card with cold experts)"}, {"0", "off"}, {"96"}, {"160"}};
constexpr std::string_view kPrefillFetchWords[] = {"auto"};
constexpr Choice kPrefixCacheGibChoices[] = {{"2"}, {"4"}, {"8"}, {"16"}};
constexpr std::string_view kPrefixCacheDiskGibWords[] = {"auto"};
constexpr Choice kKvHostGibChoices[] = {{"0", "off"}, {"8"}, {"16"}, {"32"}};
constexpr Choice kResumeAlignChoices[] = {{"0", "the prefill chunk"}, {"64"}, {"256"}, {"1024"}};
constexpr Choice kPrefixMarkMinChoices[] = {{"0", "every chat prompt"}, {"1024"}, {"2048"}, {"8192"}};
constexpr Choice kPrefillShareChoices[] = {{"0.33"}, {"0.5"}};
constexpr Choice kKvOffloadingSizeChoices[] = {{"0", "off"}, {"4"}, {"8"}, {"16"}};
constexpr Choice kKvOffloadingBackendChoices[] = {{"native"}};
constexpr Choice kKvFsGibChoices[] = {{"0", "uncapped"}, {"64"}, {"256"}, {"1024"}};
constexpr Choice kKvFsRecordsChoices[] = {{"0", "no bound"}, {"64"}, {"256"}};
constexpr Choice kKvFsMinTokensChoices[] = {{"1024"}, {"4096"}};
constexpr Choice kKvFsThreadsChoices[] = {{"4"}, {"8"}, {"16"}, {"32"}};
constexpr Choice kKvFsStageChoices[] = {{"1024"}, {"4096"}, {"16384"}};
constexpr Choice kKvFsQueueChoices[] = {{"4"}, {"16"}, {"64"}};
constexpr Choice kKvStorePolicyChoices[] = {{"fast"}, {"ahead"}, {"evict"}};
constexpr Choice kKvStoreAfterChoices[] = {{"1"}, {"2"}, {"3"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_PREFILL_CHUNK", .flag = "--prefill-chunk", .label = "Prefill chunk", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .multiple_of = 4, .choices = kPrefillChunkChoices}, .bind = bind<&serve::Options::prefill_chunk>(), .unit = "rows",
     .value_hint = "N", .moves_memory = true,
     .brief = "How many prompt tokens are processed in one go.\n"
         "\n"
         "`0`  the model's default: qwen38 and nemochonk 4,096, qwen35 2,048\n"
         "\n"
         "Gives (bigger): + prompt reading speed on long prompts.\n"
         "Takes (bigger): - VRAM for the prompt buffers.\n"
         "KV context (qwen35): the buffers come out of the auto KV pool: against 2,048, a chunk of 4,096 holds a few percent fewer tokens, 8,192 "
         "about a tenth fewer, 16,384 over a quarter fewer.",
     .docs = "How many prompt tokens are processed in one go.<br><br>`0`  the model's default: qwen38 / nemochonk 4,096, qwen35 / llama / "
        "flint 2,048<br><br>Gives (bigger): + prompt reading speed on long prompts.<br>Takes (bigger): - VRAM for the prompt buffers.<br>KV context "
        "(qwen35): the buffers come out of the auto KV pool: against 2,048, a chunk of 4,096 holds a few percent fewer tokens, 8,192 about a "
        "tenth fewer, 16,384 over a quarter fewer."},
    {.key = "XEN_PREFILL_STALL_MS", .flag = "--prefill-stall-ms", .label = "Prefill stall budget", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kPrefillStallMsChoices}, .bind = bind<&serve::Options::prefill_stall_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "While other streams are generating, a new long prompt is read in pieces of about this many ms. The running streams then pause at most "
         "about that long per token.\n"
         "\n"
         "`100`  short pauses\n"
         "`0`  whole chunks: the longest pauses, the fastest first token\n"
         "\n"
         "Gives (lower, above 0): + smoothness of the running streams.\n"
         "Takes (lower, above 0): - time to first token of the new request.\n"
         "Note: used only with `XEN_MAX_NUM_BATCHED_TOKENS` 0. qwen38: also not while `XEN_MAX_DECODE_GAP_MS` is on, nor on four cards with parts "
         "(`XEN_PREFILL_PART_MS`)."},
    {.key = "XEN_MAX_NUM_BATCHED_TOKENS", .flag = "--max-num-batched-tokens", .label = "Prefill tokens per loop", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kMaxNumBatchedTokensChoices}, .bind = bind<&serve::Options::max_num_batched_tokens>(), .unit = "tokens", .value_hint = "N",
     .brief = "While other streams are generating, a prompt is read in calls of this many tokens less the rows the streams' own step carries (a token "
         "and its drafts per stream). vLLM's chunked-prefill budget. A call has a fixed cost (the weights and the cold experts are read once per call), "
         "so a small call reads few prompt tokens per second: the time budget `--prefill-stall-ms` can land on the smallest call and starve the prompt.\n"
         "\n"
         "`0`  off: `--prefill-stall-ms` sizes the call\n"
         "`1024`  one call is a few hundred ms at most; the streams step between calls\n"
         "`4096`  the whole chunk: the fastest prompt, the longest pauses\n"
         "\n"
         "Gives (bigger): + prompt reading speed beside running streams.\n"
         "Takes (bigger): - smoothness of the running streams (they step once between calls).\n"
         "Note: replaces `--prefill-stall-ms` while above 0. Calls of a prompt read with nothing decoding stay whole chunks. The call stays a multiple of "
         "64 tokens and within `--prefill-chunk`. Not used while `--max-decode-gap-ms` is above 0 (qwen38 on one and two cards: the default); set that to 0 for this budget. qwen38 on four cards: not used while `--prefill-part-ms` cuts the calls. "
         "A request for prompt logprobs is the exception: its calls keep this budget."},
    {.key = "XEN_MAX_NUM_PARTIAL_PREFILLS", .flag = "--max-num-partial-prefills", .label = "Prompts in flight", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 64, .choices = kMaxNumPartialPrefillsChoices}, .bind = bind<&serve::Options::max_num_partial_prefills>(), .unit = "prompts",
     .value_hint = "N",
     .brief = "How many waiting prompts are read at once: this many take the prefill calls in turn, the one "
         "served longest ago first, so their first tokens come close together. vLLM's `max_num_partial_prefills`.\n"
         "\n"
         "Which ones: prompts with 512 tokens or fewer left come first, in the order they arrived; then those with the fewest tokens left. A longer "
         "prompt that has had no call for 2 seconds takes the next one from the short ones, never two such calls in a row.\n"
         "\n"
         "`1`  the first of them is read to its end, then the next: first tokens one after another\n"
         "`4`  four prompts in turn\n"
         "\n"
         "Gives (more): + a short prompt is not held up by a long one; + first tokens of equal prompts arrive together.\n"
         "Takes (more): - the mean time to first token of equal prompts (all wait for the last call); the read-ahead of the next call's cold experts "
         "is skipped while prompts take turns."},
    {.key = "XEN_LONG_PREFILL_TOKEN_THRESHOLD", .flag = "--long-prefill-token-threshold", .label = "Long prompt call size", .group = Group::prompt,
     .kind = Kind::integer, .bounds = {.lo = 0, .choices = kLongPrefillThresholdChoices}, .bind = bind<&serve::Options::long_prefill_token_threshold>(),
     .unit = "tokens", .value_hint = "N",
     .brief = "A prompt longer than this many tokens is read at most this many tokens per call beside running streams, so shorter prompts and the "
         "streams get their turn sooner. vLLM's `long_prefill_token_threshold`.\n"
         "\n"
         "`0`  off\n"
         "\n"
         "Gives (lower): + shorter prompts and the streams are not held behind a long call.\n"
         "Takes (lower): - reading speed of the long prompt (more calls, each with its fixed cost).\n"
         "Note: applies beside running streams only, and never below 64 tokens."},
    {.key = "XEN_PREFILL_PART_MS", .flag = "--prefill-part-ms", .label = "Prefill part length", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = -1, .choices = kPrefillPartMsChoices}, .bind = bind<&serve::Options::prefill_part_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "Splits a long prompt's processing, and the encoding of its images, into parts of about this many ms, with a generation step for the "
         "other streams in between, so running streams stay smooth. When the generation steps take longer than this (many streams, or experts "
         "read from host memory), a part takes about one step instead.\n"
         "\n"
         "`-1`  the model's default (12-90 ms)\n"
         "`0`  no parts\n"
         "No effect while `--max-decode-gap-ms` is above 0.\n"
         "\n"
         "The images' encoding takes at least the time of the call `--max-num-batched-tokens` gives its prompt (an image takes the share of the "
         "loop a text call takes), where that budget sizes the calls.\n"
         "\n"
         "Gives (shorter parts): + smoothness and speed of the running streams.\n"
         "Takes (shorter parts): - time to first token of the new request, growing with the number of running streams.\n"
         "Note: `XEN_MAX_DECODE_GAP_MS` above 0 replaces it.\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_LONG_PARTS", .flag = "--prefill-long-parts", .label = "Long prompts in parts", .group = Group::prompt, .kind = Kind::choice,
     .bounds = {.choices = kPrefillLongPartsChoices}, .bind = bind<&serve::Options::prefill_long_parts>(), .value_hint = "auto|on|off",
     .needs = {Capability::arch_listed},
     .brief = "qwen38: how a long prompt is read while other streams are generating. Every call of a prompt has a cost that does not depend on its "
         "length (the weights, and the experts read from host memory), so many short calls read slowly.\n"
         "\n"
         "`on`  in whole chunks (`XEN_PREFILL_CHUNK`), each split into parts of whole layers (`XEN_PREFILL_PART_MS`) with a generation step for the "
         "other streams after every part. `XEN_PREFILL_STALL_MS` is not used\n"
         "`off`  in short calls of about `XEN_PREFILL_STALL_MS`, one generation step after each\n"
         "`auto`  on with four cards, and with two for Qwen3.8-Flash-Next; off otherwise\n"
         "\n"
         "Gives (on): + speed of the running streams while a prompt is read, and + prompt reading speed where a short call costs nearly as much as a "
         "long one (many experts in host memory).\n"
         "Takes (on): - prompt reading speed where short calls are cheap: the running streams get about half of the time. A longer "
         "`XEN_PREFILL_PART_MS` gives it back to the prompt. - a short prompt that arrives while a chunk is being read waits for the rest of that chunk.\n"
         "Note: `XEN_MAX_DECODE_GAP_MS` above 0 decides instead.\n"
         "Output: identical. The parts compute the rows of the whole chunk."},
    {.key = "XEN_MAX_DECODE_GAP_MS", .flag = "--max-decode-gap-ms", .label = "Longest pause of running streams", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = -1, .choices = kMaxDecodeGapMsChoices}, .bind = bind<&serve::Options::max_decode_gap_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "While other streams are generating, the longest time between two of their steps is about this many ms. A new prompt is read in whole "
         "chunks, each run in parts of whole layers (a part is this less the decode step's time) with a generation step for the streams between "
         "the parts. Splitting a call by layers does not repeat its fixed cost (the weights and the cold experts are read once per layer either "
         "way), so the prompt keeps its chunk-sized reading speed and the streams step every part: the pause is bought with the steps alone.\n"
         "\n"
         "`-1`  the model's default (qwen38 on one and two cards: 40; on four cards 0, the 90 ms parts of `--prefill-part-ms`; `40` turns the gap on there)\n"
         "`0`  off: `--max-num-batched-tokens` sizes the calls (a few calls of 1,024 tokens, the streams step once between them)\n"
         "`40`  the default: the streams run at about 44 % of their idle speed, the prompt reading speed does not change with the gap (QFN, two cards; "
         "measured: 36-40 % at 50)\n"
         "\n"
         "Gives (lower): + smoothness and speed of the running streams.\n"
         "Takes (lower): - prompt reading speed and time to first token (the streams' steps take the loop's time).\n"
         "Note: replaces `--max-num-batched-tokens` and `--prefill-stall-ms` while above 0; `--long-prefill-token-threshold` and "
         "`--max-num-partial-prefills` still apply. Output: identical.",
     .docs = "While other streams are generating, the longest time between two of their steps is about this many ms. A new prompt is read in whole "
         "chunks, each run in parts of whole layers (a part is this less the decode step's time) with a generation step for the streams between "
         "the parts. Splitting a call by layers does not repeat its fixed cost, so the prompt keeps its chunk-sized reading speed and the "
         "streams step every part.<br><br>`-1`  the model's default (qwen38 on one and two cards: 40; on four cards 0, the 90 ms parts of "
         "`--prefill-part-ms`; `40` turns the gap on there)<br>`0`  off: `--max-num-batched-tokens` sizes the calls<br>`40`  the default: the streams run at about 44 % of their idle speed "
         "and the prompt reading speed does not change with the gap (QFN, two cards; measured: 36-40 % at 50)<br><br>Gives (lower): + smoothness and speed "
         "of the running streams.<br>Takes (lower): - prompt reading speed and time to first token.<br>Note: replaces `--max-num-batched-tokens` and "
         "`--prefill-stall-ms` while above 0; `--long-prefill-token-threshold` and `--max-num-partial-prefills` still apply. Output: identical."},
    {.key = "XEN_PREFILL_MERGE", .flag = "--prefill-merge", .label = "Prompts per prefill call", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 16, .choices = kPrefillMergeChoices}, .bind = bind<&serve::Options::prefill_merge>(), .unit = "prompts",
     .value_hint = "0..16", .needs = {Capability::arch_listed},
     .brief = "qwen35, qwen38: short prompts that are waiting together are read in one call instead of one call each. Most of a short call's time does "
         "not depend on its length, so a burst of new requests gets its first tokens sooner.\n"
         "\n"
         "`0`  the model's default: qwen35 16, qwen38 1\n"
         "`1`  a call per prompt\n"
         "`4`  up to 4 prompts per call\n"
         "`8`  up to 8\n"
         "`16`  up to 16\n"
         "\n"
         "Gives: + tokens per second in all and + mean time to first token when many short requests arrive at once.\n"
         "Takes: - time to first token of the earliest prompts of a small burst: the prompts of a shared call get their first token together.\n"
         "Output: identical. Each prompt's rows are computed as in its own call.\n"
         "Note: qwen35: only prompts of 33 to 511 tokens share a call, up to 1,023 rows in all. qwen38: only text prompts of 64 to 512 tokens that end "
         "within the first 2,048 of their conversation, on two or four cards, without `XEN_MTP`."},
    {.key = "XEN_PREFILL_COLD_STAGE", .flag = "--prefill-cold-stage", .label = "Cold-expert staging", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kPrefillColdStageChoices}, .bind = bind<&serve::Options::prefill_cold_stage>(), .unit = "blobs", .value_hint = "N",
     .needs = {Capability::expert_tiering}, .moves_memory = true,
     .brief = "qwen38: VRAM for this many expert blobs per card, used to copy cold experts once per long prompt instead of reading them over PCIe "
         "again and again. Taken only when some experts stay in host RAM (nothing on four cards, where every expert fits).\n"
         "\n"
         "`0`  off\n"
         "`16` / `32` / `64`  less VRAM; long prompts slower when many experts are cold\n"
         "`128`  enough for 4,096-token chunks\n"
         "\n"
         "Gives: + prompt reading speed when many experts are cold: the more experts live in host RAM, the more `128` gains over `16`-`64`; "
         "nothing when nearly all fit.\n"
         "Takes: - this many experts' worth of VRAM per card (`128`: 0.16 GiB on two cards) out of the experts kept in VRAM: a little decode "
         "speed.\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_FETCH", .flag = "--prefill-fetch", .label = "Prompt experts fetched ahead", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 512, .choices = kPrefillFetchChoices, .words = kPrefillFetchWords}, .bind = bind_auto<&serve::Options::prefill_fetch, -1>(),
     .unit = "blobs per layer", .value_hint = "auto|N", .needs = {Capability::expert_tiering}, .moves_memory = true,
     .brief = "qwen38 with experts that do not all fit in VRAM: VRAM for this many experts per layer, in three buffers per card (two on one card). "
         "While a long prompt is read in one go (4,096 tokens and more on two cards, 1,792 on one), each layer's experts that live in host memory are "
         "copied to the card in the background while the layers before it compute, so the prompt's experts wait less on PCIe.\n"
         "\n"
         "`auto`  one card: as many as cover a layer's cold experts beside `XEN_PREFILL_COLD_STAGE` (up to 160); two and four cards: off\n"
         "`0`  off: the prompt reads those experts over PCIe in place\n"
         "`96`  enough for 4,096-token chunks on two cards (`XEN_PREFILL_CHUNK` 0 / 4096)\n"
         "`160`  for 8,192-token chunks\n"
         "\n"
         "Worth turning on when many experts are cold and prompts are long (agents, documents): it adds to what `XEN_PREFILL_COLD_STAGE` gives. "
         "One card (a 16 GB card holds about a third of the experts) reads each cold expert once per layer and chunk, beside the compute.\n"
         "\n"
         "Gives: + prompt reading speed on long prompts (two cards: 32K tokens and more, much more with `XEN_PREFILL_CHUNK=8192` and `160`; one "
         "card: every prompt of 1,024 tokens and more).\n"
         "Takes: - 3 x this many experts' worth of VRAM per card (one card: 2 x) out of the experts kept in VRAM (160: 480 experts, 0.6 GiB "
         "per card on two cards): - decode speed (most with several streams), - short prompts; 8,192-token chunks take 2.1 GiB more per card on top.\n"
         "Output: identical. Nothing to do on four cards (every expert in VRAM) or with the MoE CPU path."},
    {.key = "XEN_PREFIX_CACHE", .flag = "--prefix-cache", .label = "Prefix cache", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefix_cache>(), .value_hint = "0|1", .moves_memory = true,
     .brief = "Remembers finished conversations, so the next turn with the same start (an agent session, a chat history) only reads what is new.\n"
         "\n"
         "`on`  remember\n"
         "`off`  every prompt is read from the start\n"
         "\n"
         "Gives: + time to first token on every later turn of a conversation. Several requests at once on one document read it once and share it.\n"
         "Takes: - host RAM for the snapshots (`XEN_PREFIX_CACHE_GIB`). - bit-exactness: a reply continued from the cache can differ from one "
         "that read the same prompt from the start.\n"
         "KV context (27B): its staging buffers take 0.2 GiB of VRAM per card from the auto KV pool, 0.3 with DFlash 2, 0.5 with DSpine.\n"
         "Careful: one cache serves every client, API keys too: a request's `cached_tokens` and its time to first token tell whether any client "
         "sent the same start before. Turn it off where clients must not learn of each other's prompts.",
     .docs = "Remembers finished conversations, so the next turn with the same start (an agent session, a chat history) only reads what is "
        "new.<br><br>`on`  remember<br>`off`  every prompt is read from the start<br><br>Gives: + time to first token on every later turn of a "
        "conversation. Several requests at once on one document read it once and share it.<br>Takes: - host RAM for the snapshots "
        "(`XEN_PREFIX_CACHE_GIB`). - bit-exactness on Flash-Next: a reply continued from the cache can differ from one that read the same prompt "
        "from the start. Qwen3.8-27B: the same reply, bit for bit (a request alone); the cache continues from a multiple of 64 tokens, or of the "
        "prefill chunk while `XEN_ATTN_TAIL` is 1 or 2 or the library prefill GEMMs run (`XEN_PREFILL_GEMM`).<br>KV context (27B): its staging "
        "buffers take 0.2 GiB of VRAM per card from the auto KV pool, 0.3 with DFlash 2, 0.5 with DSpine.<br>Careful: one cache serves every "
        "client, API keys too: a request's `cached_tokens` and its time to first token tell whether any client sent the same start before. Turn "
        "it off where clients must not learn of each other's prompts."},
    {.key = "XEN_PREFIX_CACHE_GIB", .flag = "--prefix-cache-gib", .label = "Prefix cache host memory", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kPrefixCacheGibChoices}, .bind = bind<&serve::Options::prefix_cache_gib>(), .unit = "GiB", .value_hint = "F",
     .moves_memory = true,
     .brief = "Host RAM for the prefix cache's snapshots, shared by all cards.\n"
         "\n"
         "Gives (more): + conversations remembered, so fewer prompts are read again from the start (it matters with many agents at once).\n"
         "Takes (more): - host RAM. One snapshot takes roughly 60-160 MiB, depending on the model and its drafter."},
    {.key = "XEN_PREFIX_CACHE_DISK", .flag = "--prefix-cache-disk", .label = "Prefix cache disk directory", .group = Group::prompt, .kind = Kind::path,
     .bounds = {.empty_ok = true}, .bind = bind<&serve::Options::prefix_cache_disk>(), .value_hint = "DIR",
     .needs = {Capability::arch_listed}, .unsupported = Unsupported::refused, .path = PathRole::created_directory,
     .brief = "Directory for the prefix cache's second tier on disk (nemochonk, qwen38): checkpoints survive a server restart (the directory is created, private, when missing). Empty = off.\n"
         "\n"
         "Gives: a repeated prompt or conversation can resume after a restart without reading its prefix again.\n"
         "Takes: - disk space, capped by `XEN_PREFIX_CACHE_DISK_GIB`; - the cache directory holds prompt tokens and KV state, so "
         "protect it from other users.\n"
         "Note: one server owns one directory; a second server pointed at the same directory fails at startup. Checkpoints are written while the "
         "engine is idle and expire by `XEN_PREFIX_CACHE_DISK_MAX_AGE`. With `XEN_PREFIX_LIVE` on, nemochonk writes the end of a finished reply too. "
         "A prompt with an image or a video is not kept on disk. Checkpoints belong to the model's folder name: empty the directory after "
         "replacing the files in that folder.",
     .docs = "Directory for the prefix cache's second tier on disk (nemochonk, qwen38): checkpoints survive a server restart (the directory is created, private, when missing). Empty = off.<br><br>Gives: a "
        "repeated prompt or conversation can resume after a restart without reading its prefix again.<br>Takes: - disk space, capped by "
        "`XEN_PREFIX_CACHE_DISK_GIB`; - the cache directory holds prompt tokens and KV state, so protect it from other users.<br>Note: one server "
        "owns one directory; a second server pointed at the same directory fails at startup. Checkpoints are written while the engine is idle and "
        "expire by `XEN_PREFIX_CACHE_DISK_MAX_AGE`. With `XEN_PREFIX_LIVE` on, nemochonk writes the end of a finished reply too. "
        "A prompt with an image or a video is not kept on disk. Checkpoints belong to the model's folder name: empty the directory after "
        "replacing the files in that folder."},
    {.key = "XEN_PREFIX_CACHE_DISK_GIB", .flag = "--prefix-cache-disk-gib", .label = "Prefix cache disk size", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .words = kPrefixCacheDiskGibWords}, .bind = bind_auto<&serve::Options::prefix_cache_disk_gib, -1>(), .unit = "GiB", .value_hint = "auto|F",
     .needs = {Capability::arch_listed}, .unsupported = Unsupported::refused,
     .brief = "Disk space cap for the prefix cache's disk tier. A conversation whose checkpoint is larger than the cap is not kept, and the server's log says so.\n"
         "\n"
         "`auto`  8 GiB, or one checkpoint of the longest prompt the context allows when that is larger (at 1M tokens about 15 GiB on qwen38, 23 on nemochonk)\n"
         "`0`  no disk tier even when a directory is set\n"
         "\n"
         "Gives (more): + checkpoints kept across restarts.\n"
         "Takes (more): - disk space. When full, least recently used checkpoints are removed first, after the new one is written: the "
         "directory needs room for one checkpoint over the cap."},
    {.key = "XEN_PREFIX_CACHE_DISK_MAX_AGE", .flag = "--prefix-cache-disk-max-age", .label = "Prefix cache disk max age", .group = Group::prompt,
     .kind = Kind::duration, .bounds = {.lo = 0}, .bind = bind_duration<&serve::Options::prefix_cache_disk_max_age_s>(), .unit = "seconds", .value_hint = "S",
     .needs = {Capability::arch_listed}, .unsupported = Unsupported::refused,
     .brief = "Remove disk checkpoints that have not been stored or restored for this long. `0` keeps them until the size cap needs the space.\n"
         "\n"
         "A whole number is seconds; suffixes `s`, `m`, `h` and `d` are accepted (`24h` = `86400`). Checkpoints in RAM do not expire, "
         "and a RAM hit does not refresh the disk checkpoint.\n"
         "\n"
         "Gives (lower): + disk space returned after unused conversations.\n"
         "Takes (lower): - a conversation can have to read its prefix again after a long pause."},
    {.key = "XEN_KV_HOST_GIB", .flag = "--kv-host-gib", .label = "Conversations in host memory", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvHostGibChoices}, .bind = bind<&serve::Options::kv_host_gib>(), .unit = "GiB", .value_hint = "F",
     .needs = {Capability::arch_listed}, .moves_memory = true,
     .brief = "qwen38: host RAM for conversations the KV pool has no room for. Without it the least recently used finished one is dropped and its "
         "next turn reads the whole prompt again, and a running request that must give its room up reads its prompt and its reply so far again; "
         "with it the conversation waits in host RAM and is copied back.\n"
         "\n"
         "`0`  off: conversations are dropped\n"
         "\n"
         "Gives (more): + time to first token of a conversation that returns after others filled the pool. + running requests that outgrow the pool "
         "go on where they stopped.\n"
         "Takes (more): - host RAM, pinned at start and cut to what the experts and the prefix cache leave. - a short pause of the running "
         "replies while a conversation is copied out or back.\n"
         "Output: identical.\n"
         "Needs: the prefix cache (XEN_PREFIX_CACHE 1), with snapshots for as many conversations (XEN_PREFIX_CACHE_GIB) and a slot for each "
         "(XEN_SLOTS)."},
    {.key = "XEN_PREFIX_MARK_MIN", .flag = "--prefix-mark-min", .label = "Prefix cache mark from", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kPrefixMarkMinChoices}, .bind = bind<&serve::Options::prefix_mark_min>(), .unit = "tokens", .value_hint = "N",
     .brief = "Chat prompts at least this long are split where the reply starts, so the next turn can resume exactly there.\n"
         "\n"
         "`0`  every chat prompt\n"
         "\n"
         "Gives: + time to first token of the next turn.\n"
         "Takes: - one extra short step per marked prompt."},
    {.key = "XEN_PREFIX_LIVE", .flag = "--prefix-live", .label = "Prefix cache live resumes", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefix_live>(), .value_hint = "0|1",
     .brief = "The next turn continues right after the previous reply instead of re-reading it.\n"
         "\n"
         "Gives: + time to first token of the next turn.\n"
         "Takes: - bit-exactness: late tokens may differ slightly from a cache-free run."},
    {.key = "XEN_PF_RESUME_ALIGN", .flag = "--pf-resume-align", .label = "Prefix cache resume points", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 64, .hi = 2048, .multiple_of = 64, .choices = kResumeAlignChoices, .zero_is_off = true},
     .bind = bind<&serve::Options::pf_resume_align>(), .unit = "tokens", .value_hint = "0|64..2048", .needs = {Capability::resume_align},
     .output = Output::numerics,
     .brief = "muse_glimmer: how finely the prefix cache can continue a conversation.\n"
         "\n"
         "`0`  at multiples of the prefill chunk (`XEN_PREFILL_CHUNK`): a follow-up turn reads up to a chunk again (the default)\n"
         "`64`  at multiples of 64 tokens: it reads its new text and at most about 190 tokens again\n"
         "`128` .. `2048`  coarser; the prefill chunk must be a multiple of it, at least twice as long\n"
         "\n"
         "Gives (64): + time to first token of follow-up turns.\n"
         "Takes (64): - a small numerics change: prompt calls of 128 rows or more all run the library's rounding, as with `XEN_PREFILL_GEMM_ROWS` "
         "128, which a value here overrides. - some speed of calls that short.\n"
         "Note: a continued prompt gives the reply of one read from the start.\n"
         "Needs: the prefix cache."},
    {.key = "XEN_PC_MARK_LAST", .flag = "--pc-mark-last", .label = "Prefix cache mark the resume point", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::pc_mark_last>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. The last aligned prompt-call end of a chat prompt, where the next turn resumes, becomes a protected snapshot (a "
         "mark) too; without it that snapshot stays plain, and once the store is full of marks a plain snapshot is not kept at all.\n"
         "\n"
         "`1`  mark it (the default)\n"
         "`0`  off: the plain store\n"
         "\n"
         "Gives (1): + time to first token of the next turns when the store is smaller than the conversations need (many agents, or a draft model "
         "whose snapshots are larger).\n"
         "Takes (1): - with a draft model and without XEN_PC_SLOT_RESERVE, fewer cache hits. Use the two together.\n"
         "Needs: the prefix cache. Output: the same as without the cache; no call boundary moves.",
     .docs = "Prefix cache policy. The last aligned prompt-call end of a chat prompt, where the next turn resumes, becomes a protected snapshot (a "
        "mark) too; without it that snapshot stays plain, and once the store is full of marks a plain snapshot is not kept at all.<br><br>`1`  "
        "mark it (the default)<br>`0`  off: the plain store<br><br>Gives (1): + time to first token of the next turns when the store is smaller "
        "than the conversations need (many agents, or a draft model whose snapshots are larger).<br>Takes (1): - with a draft model and without "
        "`XEN_PC_SLOT_RESERVE`, fewer cache hits (a host trace: 1,264 against 1,456 continued tokens). Use the two together.<br>Needs: the "
        "prefix cache. Output: the same as without the cache; no call boundary moves."},
    {.key = "XEN_PC_SLOT_RESERVE", .flag = "--pc-slot-reserve", .label = "Prefix cache one snapshot per slot", .group = Group::prompt,
     .kind = Kind::toggle, .bind = bind<&serve::Options::pc_slot_reserve>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. Each slot keeps its newest snapshot that its next turn can continue from against the other slots' snapshots; the "
         "store's least-recently-used rule runs over the rest.\n"
         "\n"
         "`1`  keep one per slot (the default)\n"
         "`0`  off: the plain store\n"
         "\n"
         "Gives (1): + time to first token of the next turns when several conversations share a small store.\n"
         "Takes (1): - a slot that finds the store full of other slots' kept snapshots saves none.\n"
         "Needs: the prefix cache. Output: the same as without the cache."},
    {.key = "XEN_KV_OFFLOADING_SIZE", .flag = "--kv-offloading-size", .label = "KV offloading size (CPU tier)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvOffloadingSizeChoices}, .bind = bind<&serve::Options::kv_offloading_size>(), .unit = "GiB", .value_hint = "GiB",
     .needs = {Capability::kv_offload}, .unsupported = Unsupported::refused, .moves_memory = true,
     .brief = "KV offloading, vLLM's flag of the same name: the size of the CPU primary tier, a pool of pinned host memory allocated once at start. "
         "What the cards give up (a parked conversation evicted for pages, a preempted request) is kept in it, with the snapshot state outside the KV "
         "pages, and the next request that starts with the same tokens reloads it over PCIe instead of prefilling it again. As in vLLM it does not "
         "extend the live KV pool.\n"
         "\n"
         "`0`  off: what the prefix cache gives up is dropped, the next turn of that conversation reads its prompt again from the start\n"
         "`a size`  on, at least 0.125; independent of the disk tier (`XEN_KV_FS_DIR`). Checked against the host before the model loads and again after: MemAvailable must cover the pool, the n-gram "
         "table's page cache and a 16 GiB floor, or the start is refused with the numbers\n"
         "\n"
         "Gives: + a conversation the cards no longer hold continues from its saved state: time to first token of its next turn.\n"
         "Takes: - this much pinned host RAM for the life of the server, - the scheduler's time for a save or a reload (host copies plus the PCIe transfer).\n"
         "Metrics: `vllm:kv_offload_cpu_*`, `vllm:kv_offload_{store,load}_*`, `vllm:kv_offload_config_info`, `vllm:external_prefix_cache_*`.\n"
         "Needs: the prefix cache. Output: the same as without the tier."},
    {.key = "XEN_KV_OFFLOADING_BACKEND", .flag = "--kv-offloading-backend", .label = "KV offloading backend", .group = Group::prompt,
     .kind = Kind::choice, .bounds = {.choices = kKvOffloadingBackendChoices}, .bind = bind<&serve::Options::kv_offloading_backend>(),
     .value_hint = "native", .needs = {Capability::kv_offload}, .hidden = true,
     .brief = "KV offloading, vLLM's flag of the same name. `native` is the only backend here (vLLM's `lmcache` is a separate server process)."},
    {.key = "XEN_KV_TRANSFER_CONFIG", .flag = "--kv-transfer-config", .label = "KV offloading tiers", .group = Group::prompt, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .bind = bind<&serve::Options::kv_transfer_config>(), .value_hint = "JSON",
     .needs = {Capability::kv_offload}, .unsupported = Unsupported::refused,
     .brief = "KV offloading, vLLM's flag of the same name: the connector's JSON, as a subset. The secondary tier behind the CPU tier is a directory; a record the pool has to drop for room is written there first and reloaded from there:\n"
         "\n"
         "`{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\","
         "\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"/var/lib/xenithium/kv\"}]}}`\n"
         "\n"
         "The tier entry also takes vLLM's `n_read_threads`, `n_write_threads` (the reader and writer threads of the tier; they are `XEN_KV_FS_READ_THREADS` "
         "and `XEN_KV_FS_WRITE_THREADS`) and `access_mode` (`readwrite`), and three keys of this engine: `xen_max_bytes` (the directory's byte cap; default "
         "68719476736 = 64 GiB, 0 = uncapped), `xen_max_records` (sequences held, default no bound: the pool bounds them), `xen_min_tokens` (shorter sequences are not "
         "written, default 1024). Any other key is refused.\n"
         "\n"
         "The directory holds users' prompts and replies: it must be absolute, owned by the server's user with no group or other access, not inside the "
         "model folder, not under /dev/shm, not on a shared mount (NFS, SMB, Ceph, FUSE). It survives a restart; encryption at rest is the volume's. The CPU tier alone writes nothing to disk and keeps nothing across a restart.\n"
         "The CPU tier's size comes from `XEN_KV_OFFLOADING_SIZE` (or `cpu_bytes_to_use`); this flag is the alias of `XEN_KV_FS_DIR` for the disk tier."},
    {.key = "XEN_KV_OFFLOAD_PURGE", .flag = "--kv-offload-purge", .label = "KV offloading purge at start", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::kv_offload_purge>(), .value_hint = "0|1", .needs = {Capability::kv_offload},
     .brief = "Empties the file-system tier's directory (every record and the index) when the server starts.\n"
         "\n"
         "`1`  start with an empty tier\n"
         "`0`  keep what the last run left (the default)\n"
         "\n"
         "Needs: the file-system tier."},
    {.key = "XEN_KV_FS_DIR", .flag = "--kv-fs-dir", .label = "KV offloading to disk (NVMe tier)", .group = Group::prompt, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .bind = bind<&serve::Options::kv_fs_dir>(), .value_hint = "PATH",
     .needs = {Capability::kv_offload}, .unsupported = Unsupported::refused, .moves_memory = false,
     .brief = "The file-system (NVMe) tier of KV offloading, with its own switch: a directory turns it on, independent of `XEN_KV_OFFLOADING_SIZE`. "
         "vLLM's spelling of the same tier, a `secondary_tiers` entry of type `fs` in `XEN_KV_TRANSFER_CONFIG`, is accepted as an alias; naming it both "
         "ways is refused.\n"
         "\n"
         "`empty`  off\n"
         "`a path`  on: what the cards give up is written to one file per record, and reloaded from there\n"
         "`a,b,c`  several directories (several NVMes): records are striped over them by key, the byte cap and the index are shared; the first holds the index\n"
         "\n"
         "Alone it is the directory store: records go from the cards to files. With `XEN_KV_OFFLOADING_SIZE` also on, the CPU pool is above it: a record "
         "the pool has to drop is written to a file first and reloads from there.\n"
         "The directory holds users' prompts and replies: it must be absolute, owned by the server's user with no group or other access, not inside the "
         "model folder, not under /dev/shm, not on a shared mount (NFS, SMB, Ceph, FUSE). It survives a restart.\n"
         "Gives: + conversations survive the pool and a restart. Takes: - the directory's disk, - the host memory of its staging (`XEN_KV_FS_STAGE_MIB`), - the scheduler's time for the device copies of a save or a reload (the file I/O is on `XEN_KV_FS_WRITE_THREADS` / `XEN_KV_FS_READ_THREADS`).\n"
         "Metrics: `vllm:kv_offload_tiering_*` (tier `1:fs`), `xenithium:kv_offload_fs_*`."},
    {.key = "XEN_KV_FS_GIB", .flag = "--kv-fs-gib", .label = "NVMe tier byte cap", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvFsGibChoices}, .bind = bind<&serve::Options::kv_fs_gib>(), .unit = "GiB", .value_hint = "GiB",
     .needs = {Capability::kv_offload},
     .brief = "The most payload bytes the NVMe tier's directory holds; every save keeps the total under it by removing the oldest-written records. "
         "`0` is uncapped. Default 64. The filesystem needs room for the cap plus the largest record being written.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_FS_RECORDS", .flag = "--kv-fs-records", .label = "NVMe tier record bound", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kKvFsRecordsChoices}, .bind = bind<&serve::Options::kv_fs_records>(), .unit = "sequences", .value_hint = "N",
     .needs = {Capability::kv_offload},
     .brief = "At most this many sequences held by the offload index, least recently used first (it counts the CPU pool's records too when both tiers "
         "are on). `0` is no bound: the byte cap and the pool bound them. Default 0.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_FS_MIN_TOKENS", .flag = "--kv-fs-min-tokens", .label = "NVMe tier shortest sequence", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kKvFsMinTokensChoices}, .bind = bind<&serve::Options::kv_fs_min_tokens>(), .unit = "tokens", .value_hint = "N",
     .needs = {Capability::kv_offload},
     .brief = "A sequence shorter than this is not worth a write and is not offloaded. Default 1024.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_FS_WRITE_THREADS", .flag = "--kv-fs-write-threads", .label = "NVMe tier writer threads", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 1024, .choices = kKvFsThreadsChoices}, .bind = bind<&serve::Options::kv_fs_write_threads>(), .unit = "threads", .value_hint = "N",
     .needs = {Capability::kv_offload},
     .brief = "Threads that write the NVMe tier's files (vLLM's `n_write_threads`). Every write to the tier, a record the CPU pool gives up or a save "
         "from the cards, goes through them: the engine thread copies the record into bounded staging and goes on, and each staging chunk is written "
         "(and its CRC computed) by one of these threads, so one big record uses all of them. Default 16.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_FS_READ_THREADS", .flag = "--kv-fs-read-threads", .label = "NVMe tier reader threads", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 1024, .choices = kKvFsThreadsChoices}, .bind = bind<&serve::Options::kv_fs_read_threads>(), .unit = "threads", .value_hint = "N",
     .needs = {Capability::kv_offload},
     .brief = "Threads that read the NVMe tier's files ahead (vLLM's `n_read_threads`). When a request that continues a record in a file is admitted, "
         "its file is read into staging on these threads (several records, and the chunks of each, in flight at once), so the reload at placement is a "
         "copy out of memory and the other slots keep stepping meanwhile. Default 16.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_FS_STAGE_MIB", .flag = "--kv-fs-stage-mib", .label = "NVMe tier staging", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 64, .hi = 1048576, .choices = kKvFsStageChoices}, .bind = bind<&serve::Options::kv_fs_stage_mib>(), .unit = "MiB", .value_hint = "MiB",
     .needs = {Capability::kv_offload},
     .brief = "The bound of the NVMe tier's staging memory, for each side: writes in flight (the pinned chunks a save copies into when the tier is alone, "
         "host memory for a record the CPU pool gives up) and files read ahead. A write that finds no room is dropped, not waited for, and counted in "
         "`vllm:kv_offload_tiering_backpressure_stores_dropped`; a record bigger than the staging is never written. A directory-only tier pins this much at "
         "start (`XEN_SPILL_STAGE_MIB`, the b-line name, wins when set); the other staging is taken as traffic needs it. Default 4096.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_FS_QUEUE_DEPTH", .flag = "--kv-fs-queue-depth", .label = "NVMe tier queue depth", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 4096, .choices = kKvFsQueueChoices}, .bind = bind<&serve::Options::kv_fs_queue_depth>(), .unit = "records", .value_hint = "N",
     .needs = {Capability::kv_offload},
     .brief = "Records in flight to the NVMe tier's writers at most (staged or being written). Past it a write is dropped and counted, as when staging "
         "is full. Default 16.\n"
         "Needs: `XEN_KV_FS_DIR`."},
    {.key = "XEN_KV_STORE_POLICY", .flag = "--kv-store-policy", .label = "KV offloading: when a sequence is copied", .group = Group::prompt, .kind = Kind::choice,
     .bounds = {.choices = kKvStorePolicyChoices}, .bind = bind<&serve::Options::kv_store_policy>(), .value_hint = "fast|ahead|evict",
     .needs = {Capability::kv_offload},
     .brief = "KV offloading: when what the cards hold of a conversation is copied into the offload tier (the CPU pool and the NVMe tier). vLLM's `store_trigger` "
         "(`on_compute`, `on_preemption`) and `store_threshold` do not map onto it: they act per block, and a conversation here is one record at one position.\n"
         "\n"
         "`fast`  an eviction or a preemption drops the conversation at once and copies nothing, so the scheduler never waits for a copy while the pool is short. One whose state is already in the tier "
         "comes back from there on its next request; any other is prefilled again\n"
         "`ahead`  `fast`, plus a copy made in the background while the conversation is parked between two requests, from its `XEN_KV_STORE_AFTER_REQUESTS`th request on\n"
         "`evict`  the copy is made at eviction or preemption, and the scheduler waits for the pages it holds\n"
         "\n"
         "Gives (ahead): + an evicted agent conversation reloads over PCIe instead of being prefilled again, with no copy at eviction.\n"
         "Takes (ahead): - pinned host RAM and PCIe time for conversations that may never return; a one-shot prompt is never copied.\n"
         "Changes while serving: `POST /runtime_control/kv.set` `store_policy`.\n"
         "Metrics: `xenithium:kv_store_policy_info`, `xenithium:kv_offload_store_copies_total`, `xenithium:kv_offload_store_skipped_total`, `xenithium:kv_offload_evictions_total`, `xenithium:kv_offload_reloads_total`.\n"
         "Needs: the prefix cache and KV offloading. Output: the same as without the tier."},
    {.key = "XEN_KV_STORE_AFTER_REQUESTS", .flag = "--kv-store-after-requests", .label = "KV offloading: requests before the copy", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 1048576, .choices = kKvStoreAfterChoices}, .bind = bind<&serve::Options::kv_store_after_requests>(), .unit = "requests", .value_hint = "N",
     .needs = {Capability::kv_offload},
     .brief = "With `XEN_KV_STORE_POLICY` `ahead`: the request of a conversation at which its parked state is first copied. A request counts when it repeats the whole prompt of the one "
         "before it and goes on (a tool round, a follow-up message); a request that only shares a prompt prefix with another conversation starts a count of its own.\n"
         "\n"
         "`1`  copy after every request, a one-shot prompt too\n"
         "`2`  the second request of a conversation (the default): a prompt that gets no follow-up is never copied\n"
         "\n"
         "Changes while serving: `POST /runtime_control/kv.set` `store_after_requests`.\n"
         "Needs: `XEN_KV_STORE_POLICY` `ahead`."},
    {.key = "XEN_PC_MARK_HEAD", .flag = "--pc-mark-head", .label = "Prefix cache mark the shared head", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::pc_mark_head>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. Where a chat prompt's system message (with its tools) ends becomes a protected snapshot too, so a new "
         "conversation with the same system prompt and tools, or the next step of an agent that sends only its newest turn, continues from "
         "there instead of reading the head again.\n"
         "\n"
         "`1`  mark it (the default)\n"
         "`0`  off\n"
         "\n"
         "Gives (1): + time to first token of every request that shares a long system prompt with an earlier one.\n"
         "Takes (1): - one extra prompt call per prompt read cold (Qwen4-35B-A3B on one card: about 20 ms), and a snapshot of host RAM per "
         "distinct head.\n"
         "Note: heads from 256 tokens on; `XEN_PREFIX_MARK_MIN` does not apply to them.\n"
         "Needs: the prefix cache. Output: the same as without the cache."},
    {.key = "XEN_PC_FORK_UNSHARED", .label = "Prefix cache reserve after a fork", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "Prefix cache policy. A snapshot that continues in another slot of a model that shares the pages below the snapshot (Qwen3.8-27B) "
         "reserves only the KV pages past it, after the fork. Without it the whole prompt is reserved first and the shared part given back, a "
         "transient that can evict parked conversations or turn the fork into a full prompt read when the KV pool is tight.\n"
         "\n"
         "`1`  reserve after the fork\n"
         "`0`  off (the default)\n"
         "\n"
         "Gives (1): + cache hits on a tight KV pool.\n"
         "Needs: the prefix cache. Output: the same as without the cache.",
     .docs = "Prefix cache policy. A snapshot that continues in another slot of a model that shares the pages below the snapshot (Qwen3.8-27B) "
        "reserves only the pages past it, after the fork. Today it reserves the whole prompt first and gives the shared part back, a transient "
        "that can evict parked conversations or turn the fork into a full prompt read when the KV pool is tight.<br><br>`1`  reserve after the "
        "fork<br>`0`  today's policy (the default)<br><br>Gives (1): + cache hits on a tight KV pool.<br>Needs: the prefix cache. Output: the "
        "same as without the cache."},
    {.key = "XEN_PREFILL_SHARE", .label = "Prompt time share while decoding", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .choices = kPrefillShareChoices, .empty_ok = true}, .delivery = Delivery::environment,
     .brief = "How the loop divides its time between reading new prompts and generating for the requests that are already answering. By default every "
         "loop turn runs one prompt call (or one part of a split call) next to the generation step, so a long prompt arriving slows down every "
         "stream that is generating while it is read. With a share `s` between 0 and 1, while any request generates, prompt reading gets about "
         "`s` of the loop's wall time and generation the rest; with nothing generating, prompts run at full speed again.\n"
         "\n"
         "`empty`  off: one prompt call or part every loop turn (the default)\n"
         "`0.33`  about a third of the time for prompts, two thirds for generation\n"
         "\n"
         "Gives: + steadier and faster generation for the users already answering while long prompts arrive (interactive serving with several "
         "users).\n"
         "Takes: - a long prompt can take longer to read while others generate (it gets at most its share).\n"
         "Note: every model. 0 and 1 also mean off.\n"
         "Output: the same."},
    // GLM-5.3-Flash / DeepSeek-V4.1-Flash (IQ experts)
    {.key = "XEN_PROMPT_GROUP", .label = "Prompt group rows (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash: the prompt group pass. A long prompt runs layer by layer for up to this many rows at once, and each MoE layer copies "
         "its cold experts to the cards once (the stream) instead of computing them row by row on the CPU. Empty: 4096 (the server's default). 0: "
         "off, the prompt runs in decode steps.\n"
         "\n"
         "Takes: - a cancel or a new request waits for the running group call."},
    {.key = "XEN_PROMPT_GROUP_MIB", .label = "Prompt group buffers (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: VRAM per card for the group's buffers; the group gets fewer rows when they do not fit. Empty: 400."},
    {.key = "XEN_PROMPT_GROUP_FLOOR_GIB", .label = "Prompt group VRAM floor (GLM-5.3)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: VRAM that each card keeps free after the group's buffers and the stream's ring. Empty: 3.0."},
    {.key = "XEN_PROMPT_GROUP_HOT", .label = "Prompt group with every expert in VRAM (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with every expert in VRAM (no CPU pool): the prompt group runs its hot call only. Empty or 1: on. 0: the prompt runs in "
         "decode steps."},
    {.key = "XEN_PROMPT_STREAM", .label = "Prompt group stream (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: the stream, in which each MoE layer copies its cold experts to the cards once per group call. Empty "
         "or 1: on. 0: the group computes the cold experts on the CPU pool."},
    {.key = "XEN_PROMPT_STREAM_EXPERTS", .label = "Prompt stream in expert passes (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: the streamed cold experts run in expert passes (each expert decoded about once per call) instead "
         "of row passes. Empty: on (the server's default). 0: row passes."},
    {.key = "XEN_PROMPT_STREAM_OVERLAP", .label = "Prompt stream copies on the copy engine (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: the copies of the streamed experts run on each card's copy engine, so the next copy runs while the "
         "card computes. Empty: on (the server's default). 0: the copies run on the compute queue."},
    {.key = "XEN_PROMPT_STREAM_XCHG", .label = "Prompt stream with the exchange (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group and the live expert exchange: the stream stays on, and each group call first rebuilds the hot "
         "tables from the experts in VRAM now. Empty: on (the server's default). 0: with the exchange on, the group computes the cold experts on "
         "the CPU pool."},
    {.key = "XEN_PROMPT_STREAM_PASS", .label = "Prompt stream rows per pass (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 32, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the stream: rows per streamed pass, at least 32. Empty: 512."},
    {.key = "XEN_PROMPT_STREAM_RATIO", .label = "Prompt stream layer ratio (GLM-5.3)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the stream: a layer streams when its cold (row, expert) picks are at least this many times its cold experts; else "
         "its cold experts run on the CPU pool. Empty: 12."},
    {.key = "XEN_PROMPT_STREAM_FEW", .label = "Prompt stream few-pick experts on the CPU (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: in a streamed layer, the cold experts with fewer than this many row picks run on the CPU pool "
         "instead of the stream. Empty or 0: off (the server's default)."},
    {.key = "XEN_PROMPT_STREAM_FEW_PAIRS", .label = "Prompt stream CPU pairs cap (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "GLM-5.3-Flash with XEN_PROMPT_STREAM_FEW: the most (row, expert) pairs per card and layer that go to the CPU pool; the rest stream as "
         "usual. Empty: 1024."},
    {.key = "XEN_DS_PROMPT_GROUP", .label = "Prompt group (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: the prompt group pass, as GLM-5.3-Flash's XEN_PROMPT_GROUP. Empty or 1: on (the default). 0: the prompt runs in "
         "decode steps."},
    {.key = "XEN_DS_PROMPT_GROUP_ROWS", .label = "Prompt group rows (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: the rows per group call, rounded down to a whole number of steps. Empty: 4096."},
    {.key = "XEN_DS_PROMPT_GROUP_MIB", .label = "Prompt group buffers (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: VRAM per card for the group's buffers; the group gets fewer rows when they do not fit. "
         "Empty: 512."},
    {.key = "XEN_DS_PROMPT_GROUP_FLOOR_GIB", .label = "Prompt group VRAM floor (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: VRAM that each card keeps free after the group's buffers. Empty: 3.0."},
    {.key = "XEN_DS_GROUP_CHECK", .label = "Prompt group wire checks (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 2, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: when the cards' wire error words are read, so that a timed-out mailbox wait stops the call "
         "at its layer. 1 (the default on two cards): after each layer's pass A wait. 2 (the default on four cards): also a wait and a check after "
         "each pass B. 0: only the check at the end."},
    {.key = "XEN_DS_PASSB_DRAIN", .label = "Prompt group wait after pass B (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: a wait after each pass B, without the check's reads. On by default on four cards, off on "
         "two. XEN_DS_GROUP_CHECK 2 always waits."},
    {.key = "XEN_DS_PROMPT_STREAM", .label = "Prompt group stream (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group, two cards: the stream, through a VRAM ring of XEN_DS_PROMPT_STREAM_MIB per card taken from "
         "the hot set. Off by default: the group computes the cold experts on the CPU pool. With the expert exchange on, it also needs "
         "XEN_DS_PROMPT_STREAM_XCHG."},
    {.key = "XEN_DS_PROMPT_STREAM_MIB", .label = "Prompt stream ring (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 64, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: VRAM per card for the ring and the stream's buffers, taken out of the hot-set budget at "
         "load. Empty: 1536. At least 64."},
    {.key = "XEN_DS_PROMPT_STREAM_EXPERTS", .label = "Prompt stream in expert passes (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: expert passes instead of row passes, as GLM-5.3-Flash's XEN_PROMPT_STREAM_EXPERTS. Off "
         "by default."},
    {.key = "XEN_DS_PROMPT_STREAM_OVERLAP", .label = "Prompt stream copies on the copy engine (DeepSeek-V4.1)", .group = Group::prompt,
     .kind = Kind::toggle, .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: the ring copies run on the copy engine, else on the compute queue. Off by default."},
    {.key = "XEN_DS_PROMPT_STREAM_XCHG", .label = "Prompt stream with the exchange (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: the stream stays on with the live expert exchange, and each group call rebuilds the hot "
         "tables. Off by default: the exchange turns the stream off."},
    {.key = "XEN_DS_PROMPT_STREAM_PASS", .label = "Prompt stream rows per pass (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 32, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: rows per pass, at least 32. Empty: 512."},
    {.key = "XEN_DS_PROMPT_STREAM_RATIO", .label = "Prompt stream layer ratio (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: a layer streams when its cold pairs are at least this many times its cold experts. "
         "Empty: 12."},
    {.key = "XEN_SPILL_BATCH", .label = "KV offloading batched copies", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::kv_offload}, .hidden = true,
     .brief = "KV offloading: the device copies of a saved or reloaded sequence go as runs of consecutive pages through a pinned buffer of "
         "`XEN_SPILL_BOUNCE_MIB`. On by default; `0` is the page-by-page path (a 4 MiB bounce, every write on the engine thread) and wins over "
         "`XEN_SPILL_ASYNC`."},
    {.key = "XEN_SPILL_SAVE_ASYNC", .label = "KV offloading saves off the scheduler", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::kv_offload}, .moves_memory = true, .hidden = true,
     .brief = "KV offloading, CPU tier (`--kv-offloading-size`): a slot's KV image the engine evicts or preempts is copied into the pool by a worker thread "
         "(on a copy queue of its own, never a compute queue a command graph may be recording) and its pages go back to the KV pool block by block as they are copied, so the scheduler does not wait for the copy "
         "(`xenithium:kv_offload_save_wait_seconds_total` counts the time it did wait for pages a save still held). On by default; `0` copies on the "
         "scheduler thread as before (a roughly one second stall for a 250K-token slot). Takes: - one pinned bounce of `XEN_SPILL_BOUNCE_MIB` and one thread. "
         "Needs `XEN_SPILL_BATCH` on and the shared KV pool."},
    {.key = "XEN_SPILL_ASYNC", .label = "KV offloading background writer", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::kv_offload}, .moves_memory = true, .hidden = true,
     .brief = "KV offloading: saves land in pinned host staging chunks (`XEN_KV_FS_STAGE_MIB`) and the writer threads (`XEN_KV_FS_WRITE_THREADS`) write the "
         "file, so the engine thread does not wait for the disk, and a save that finds no room in the staging is dropped and counted. On by default for "
         "the directory-only tier; `0` writes on the engine thread (the old behaviour, which blocks every running request for the whole write). "
         "Takes: - the staging's pinned RAM. Needs `XEN_SPILL_BATCH` on. The CPU tier's demotions to files always go through the writer threads."},
    {.key = "XEN_SPILL_BOUNCE_MIB", .label = "KV offloading copy buffer", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 1024, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::kv_offload},
     .moves_memory = true, .hidden = true,
     .brief = "KV offloading: the pinned host buffer one batched device copy goes through, and the size of a staging chunk. Empty: 64. 1 to 1024."},
    {.key = "XEN_SPILL_STAGE_MIB", .label = "KV offloading staging", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 128, .hi = 65536, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::kv_offload},
     .moves_memory = true, .hidden = true,
     .brief = "KV offloading, directory-only tier: the pinned host RAM of the staging chunks the background writer drains; wins over `XEN_KV_FS_STAGE_MIB`. Empty: that setting. 128 to 65536."},
    {.key = "XEN_SPILL_LOG", .label = "KV offloading log", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::kv_offload}, .hidden = true,
     .brief = "KV offloading: one stderr line for every save and reload with the time it held the engine thread; without it, only those over 1 s."},
};

}  // namespace

std::span<const Setting> prompt() { return kEntries; }

}  // namespace xenithium::settings::entries
